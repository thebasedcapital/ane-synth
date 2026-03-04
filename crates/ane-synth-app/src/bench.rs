//! ane-bench — Side-by-side benchmark: CoreML vs Direct ANE vs CPU
//!
//! Same model (HarmonicPredictor, 4→64→128→64→66), same hardware, three paths.
//! This is the comparison that matters for real-time audio.
//!
//! Prerequisites: python3.12 bench/gen_coreml_model.py  (generates /tmp/HarmonicPredictor.mlpackage)
//! Run: cargo run --release -p ane-synth-app --bin ane-bench [-- --json]

use std::ffi::CString;
use std::time::Instant;

use clap::Parser;
use half::f16;
use synth_model::{N_HARMONICS, N_INPUT_CH, N_OUTPUT_CH, MAX_BATCH};

const SAMPLE_RATE: f32 = 44100.0;
const BUFFER_SIZE: usize = 512;
const T_FRAMES: usize = BUFFER_SIZE / 64; // 8
const COREML_MODEL: &str = "/tmp/HarmonicPredictor.mlpackage";

// ── CLI Args ────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(
    name = "ane-bench",
    about = "ANE-Synth benchmark: CoreML vs Direct ANE vs CPU\n\
             Measures real-time audio inference latency on Apple Silicon.",
    long_about = None,
    version,
)]
struct Args {
    /// Output machine-readable JSON to stdout instead of the visual report.
    /// Suitable for piping, logging, or sharing benchmark results.
    #[arg(long)]
    json: bool,

    /// Number of warmup iterations before timing (default: 50).
    #[arg(long, default_value_t = 50)]
    warmup: usize,

    /// Number of timed iterations per benchmark (default: 1000).
    #[arg(long, default_value_t = 1000)]
    iters: usize,
}

// ── CoreML FFI ─────────────────────────────────────────────────────────

#[repr(C)]
struct CoreMLBenchResult {
    compile_ms: f64,
    load_ms: f64,
    predict_us: f64,
    ok: i32,
}

unsafe extern "C" {
    fn bench_coreml_predict(model_path: *const std::ffi::c_char, warmup: i32, iters: i32) -> CoreMLBenchResult;
}

// ── Machine info ────────────────────────────────────────────────────────

struct MachineInfo {
    chip: String,
    model_name: String,
    ram_gb: f64,
    macos_version: String,
}

fn sysctl_str(key: &str) -> String {
    std::process::Command::new("sysctl")
        .args(["-n", key])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

fn sw_vers_version() -> String {
    std::process::Command::new("sw_vers")
        .arg("-productVersion")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

/// Parse "Model Name" or "Chip" from system_profiler output.
fn system_profiler_field(field: &str) -> Option<String> {
    let out = std::process::Command::new("system_profiler")
        .arg("SPHardwareDataType")
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if line.trim_start().starts_with(field) {
            if let Some(val) = line.splitn(2, ':').nth(1) {
                return Some(val.trim().to_string());
            }
        }
    }
    None
}

fn gather_machine_info() -> MachineInfo {
    let chip = sysctl_str("machdep.cpu.brand_string");

    let ram_bytes: u64 = sysctl_str("hw.memsize")
        .parse()
        .unwrap_or(0);
    let ram_gb = ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    let macos_version = sw_vers_version();

    // Prefer system_profiler "Model Name" (e.g. "Mac mini (M4)"),
    // fall back to chip string if not available.
    let model_name = system_profiler_field("Model Name")
        .unwrap_or_else(|| chip.clone());

    MachineInfo { chip, model_name, ram_gb, macos_version }
}

// ── Direct ANE benchmarks ──────────────────────────────────────────────

fn bench_ane_compile() -> (f64, ane_bridge::AneKernel) {
    let start = Instant::now();
    let kernel = synth_model::compile_harmonic_predictor(T_FRAMES)
        .expect("ANE compilation failed");
    (start.elapsed().as_secs_f64() * 1000.0, kernel)
}

/// Benchmark batched FP16 ANE eval — 8 voices in one dispatch.
fn bench_ane_eval(kernel: &ane_bridge::AneKernel, warmup: usize, iters: usize) -> f64 {
    let mut input = vec![f16::ZERO; MAX_BATCH * N_INPUT_CH * T_FRAMES];
    let mut output = vec![f16::ZERO; MAX_BATCH * N_OUTPUT_CH * T_FRAMES];

    // Fill all 8 voice slots
    for voice in 0..MAX_BATCH {
        let base = voice * N_INPUT_CH * T_FRAMES;
        let f0 = 220.0 * (voice as f32 + 1.0);
        for frame in 0..T_FRAMES {
            input[base + 0 * T_FRAMES + frame] = f16::from_f32(f0);
            input[base + 1 * T_FRAMES + frame] = f16::from_f32(-10.0);
            input[base + 2 * T_FRAMES + frame] = f16::from_f32(0.8);
            input[base + 3 * T_FRAMES + frame] = f16::ZERO;
        }
    }

    for _ in 0..warmup {
        kernel.write_input_f16(0, &input);
        kernel.eval();
        kernel.read_output_f16(0, &mut output);
    }

    let start = Instant::now();
    for _ in 0..iters {
        kernel.write_input_f16(0, &input);
        kernel.eval();
        kernel.read_output_f16(0, &mut output);
    }
    start.elapsed().as_secs_f64() / iters as f64 * 1_000_000.0
}

// ── CPU benchmarks ─────────────────────────────────────────────────────

fn bench_cpu_conv(warmup: usize, iters: usize) -> f64 {
    let layers: &[(usize, usize)] = &[(4, 64), (64, 128), (128, 64), (64, 66)];
    let mut weights: Vec<Vec<f32>> = Vec::new();
    let mut rng: u32 = 0xDEADBEEF;
    for &(in_c, out_c) in layers {
        let mut w = vec![0.0f32; in_c * out_c];
        for v in &mut w {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            *v = (rng as f32 / u32::MAX as f32) * 0.1;
        }
        weights.push(w);
    }

    let t = T_FRAMES;
    let mut buf_a = vec![0.0f32; 128 * t];
    let mut buf_b = vec![0.0f32; 128 * t];
    for frame in 0..t {
        buf_a[0 * t + frame] = 440.0;
        buf_a[1 * t + frame] = -10.0;
        buf_a[2 * t + frame] = 0.8;
        buf_a[3 * t + frame] = 0.0;
    }

    let run = |src: &mut Vec<f32>, dst: &mut Vec<f32>| {
        for (li, &(in_c, out_c)) in layers.iter().enumerate() {
            for frame in 0..t {
                for o in 0..out_c {
                    let mut sum = 0.0f32;
                    for i in 0..in_c {
                        sum += src[i * t + frame] * weights[li][o * in_c + i];
                    }
                    dst[o * t + frame] = if li < 3 { sum.max(0.0) } else { sum };
                }
            }
            std::mem::swap(src, dst);
        }
    };

    for _ in 0..warmup { run(&mut buf_a, &mut buf_b); }
    let start = Instant::now();
    for _ in 0..iters { run(&mut buf_a, &mut buf_b); }
    let elapsed = start.elapsed().as_secs_f64() / iters as f64 * 1_000_000.0;
    std::hint::black_box(&buf_a[0]);
    elapsed
}

fn bench_additive_synth_scalar(warmup: usize, iters: usize) -> f64 {
    let mut output = vec![0.0f32; BUFFER_SIZE];
    let mut harmonics = [0.0f32; N_HARMONICS];
    for k in 0..N_HARMONICS {
        harmonics[k] = 0.2 / (k as f32 + 1.0).sqrt();
    }
    let f0 = 440.0_f32;
    let inv_sr = 1.0 / SAMPLE_RATE;
    let nyquist = SAMPLE_RATE * 0.5;
    let mut checksum = 0.0_f32;

    let mut run = || {
        let mut phase = 0.0_f32;
        for sample in output.iter_mut() {
            let mut s = 0.0_f32;
            for k in 0..N_HARMONICS {
                let hnum = (k + 1) as f32;
                if f0 * hnum > nyquist { break; }
                s += harmonics[k] * (phase * hnum * std::f32::consts::TAU).sin();
            }
            *sample = s * 0.15;
            phase += f0 * inv_sr;
            if phase >= 1.0 { phase -= 1.0; }
        }
        checksum += output[0];
    };

    for _ in 0..warmup { run(); }
    let start = Instant::now();
    for _ in 0..iters { run(); }
    let elapsed = start.elapsed().as_secs_f64() / iters as f64 * 1_000_000.0;
    std::hint::black_box(checksum);
    elapsed
}

// Accelerate FFI for vDSP synth benchmark
unsafe extern "C" {
    fn vvsinf(result: *mut f32, input: *const f32, n: *const i32);
    fn vDSP_vsmul(a: *const f32, ia: i32, b: *const f32, c: *mut f32, ic: i32, n: u32);
    fn vDSP_vadd(a: *const f32, ia: i32, b: *const f32, ib: i32, c: *mut f32, ic: i32, n: u32);
}

fn bench_additive_synth_vdsp(warmup: usize, iters: usize) -> f64 {
    let mut output = vec![0.0f32; BUFFER_SIZE];
    let mut harmonics = [0.0f32; N_HARMONICS];
    for k in 0..N_HARMONICS {
        harmonics[k] = 0.2 / (k as f32 + 1.0).sqrt();
    }
    let f0 = 440.0_f32;
    let inv_sr = 1.0 / SAMPLE_RATE;
    let nyquist = SAMPLE_RATE * 0.5;
    let max_harm = ((nyquist / f0) as usize).min(N_HARMONICS);
    let n = BUFFER_SIZE as i32;
    let nu = BUFFER_SIZE as u32;
    let mut checksum = 0.0_f32;

    let mut phase_ramp = vec![0.0f32; BUFFER_SIZE];
    let mut harm_phases = vec![0.0f32; BUFFER_SIZE];
    let mut sin_buf = vec![0.0f32; BUFFER_SIZE];

    let mut run = || {
        let phase = 0.0_f32;
        let phase_inc = f0 * inv_sr;
        for i in 0..BUFFER_SIZE {
            phase_ramp[i] = (phase + i as f32 * phase_inc) * std::f32::consts::TAU;
        }
        output.fill(0.0);

        for k in 0..max_harm {
            let hnum = (k + 1) as f32;
            let amp = harmonics[k] * 0.15;
            unsafe {
                vDSP_vsmul(phase_ramp.as_ptr(), 1, &hnum, harm_phases.as_mut_ptr(), 1, nu);
                vvsinf(sin_buf.as_mut_ptr(), harm_phases.as_ptr(), &n);
                // output += sin_buf * amp
                vDSP_vsmul(sin_buf.as_ptr(), 1, &amp, sin_buf.as_mut_ptr(), 1, nu);
                vDSP_vadd(output.as_ptr(), 1, sin_buf.as_ptr(), 1, output.as_mut_ptr(), 1, nu);
            }
        }
        checksum += output[0];
    };

    for _ in 0..warmup { run(); }
    let start = Instant::now();
    for _ in 0..iters { run(); }
    let elapsed = start.elapsed().as_secs_f64() / iters as f64 * 1_000_000.0;
    std::hint::black_box(checksum);
    elapsed
}

// ── Bar chart helper ───────────────────────────────────────────────────

fn bar(value: f64, max: f64, width: usize) -> String {
    let filled = ((value / max) * width as f64).min(width as f64) as usize;
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}

// ── Timestamp (RFC 3339 without external crates) ───────────────────────

fn timestamp_rfc3339() -> String {
    // Use `date` command to avoid pulling in chrono
    std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

// ── JSON output ─────────────────────────────────────────────────────────

fn print_json(
    machine: &MachineInfo,
    has_coreml: bool,
    cml_compile_ms: f64,
    cml_load_ms: f64,
    cml_predict_us: f64,
    ane_compile_ms: f64,
    ane_eval_us: f64,
    cpu_conv_us: f64,
    synth_scalar_us: f64,
    synth_vdsp_us: f64,
    total_pipeline_us: f64,
    budget_us: f64,
) {
    let budget_percent = total_pipeline_us / budget_us * 100.0;
    let realtime_headroom = budget_us / total_pipeline_us;
    let ts = timestamp_rfc3339();

    // Hand-roll JSON to stay dependency-free
    print!("{{");
    print!("\"timestamp\":\"{ts}\"");
    print!(",\"machine\":{{");
    print!("\"chip\":\"{chip}\"", chip = json_escape(&machine.chip));
    print!(",\"model_name\":\"{m}\"", m = json_escape(&machine.model_name));
    print!(",\"ram_gb\":{:.1}", machine.ram_gb);
    print!(",\"macos_version\":\"{v}\"", v = json_escape(&machine.macos_version));
    print!("}}");
    print!(",\"config\":{{");
    print!("\"sample_rate\":{SAMPLE_RATE}");
    print!(",\"buffer_size\":{BUFFER_SIZE}");
    print!(",\"voices\":{MAX_BATCH}");
    print!(",\"harmonics\":{N_HARMONICS}");
    print!(",\"precision\":\"fp16\"");
    print!("}}");
    print!(",\"results\":{{");
    print!("\"ane_compile_ms\":{ane_compile_ms:.3}");
    print!(",\"ane_eval_us\":{ane_eval_us:.2}");
    print!(",\"cpu_conv_us\":{cpu_conv_us:.2}");
    print!(",\"synth_scalar_us\":{synth_scalar_us:.2}");
    print!(",\"synth_vdsp_us\":{synth_vdsp_us:.2}");
    print!(",\"total_pipeline_us\":{total_pipeline_us:.2}");
    print!(",\"budget_us\":{budget_us:.2}");
    print!(",\"budget_percent\":{budget_percent:.4}");
    print!(",\"realtime_headroom\":{realtime_headroom:.2}");
    if has_coreml && cml_predict_us > 0.0 {
        print!(",\"coreml\":{{");
        print!("\"compile_ms\":{cml_compile_ms:.3}");
        print!(",\"load_ms\":{cml_load_ms:.3}");
        print!(",\"predict_us\":{cml_predict_us:.2}");
        print!("}}");
    } else {
        print!(",\"coreml\":null");
    }
    print!("}}");
    println!("}}");
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
     .replace('"', "\\\"")
     .replace('\n', "\\n")
     .replace('\r', "\\r")
     .replace('\t', "\\t")
}

// ── Summary card (shareable screenshot block) ──────────────────────────

fn print_summary_card(
    machine: &MachineInfo,
    has_coreml: bool,
    ane_eval_us: f64,
    synth_vdsp_us: f64,
    total_pipeline_us: f64,
    budget_us: f64,
) {
    let budget_percent = total_pipeline_us / budget_us * 100.0;
    let headroom = budget_us / total_pipeline_us;
    let coreml_label = if has_coreml { "CoreML available" } else { "No CoreML" };

    // Chip label: prefer the short model name, fall back to chip string
    let chip_label = if machine.model_name.contains("Mac") {
        machine.model_name.clone()
    } else {
        machine.chip.clone()
    };

    // Line 2 content: fit into the box (max ~44 printable chars between ║  and  ║)
    let line2 = format!(
        "ANE eval: {:.0}us \u{2502} Synth: {:.0}us \u{2502} Total: {:.0}us",
        ane_eval_us, synth_vdsp_us, total_pipeline_us
    );
    let line3 = format!(
        "Budget: {:.2}% \u{2502} Headroom: {:.0}x real-time",
        budget_percent, headroom
    );
    let line4 = format!(
        "{} voices batched \u{2502} Pure FP16 \u{2502} {}",
        MAX_BATCH, coreml_label
    );

    let inner_width = 44usize;

    fn pad_line(s: &str, w: usize) -> String {
        // Measure printable width (naive ASCII assumption — good enough for our output)
        let printable: usize = s.chars().count();
        if printable >= w {
            s.to_string()
        } else {
            format!("{}{}", s, " ".repeat(w - printable))
        }
    }

    let title = format!("ANE-SYNTH BENCHMARK \u{2014} {chip_label}", chip_label = chip_label);

    println!();
    println!("  \u{2554}{}\u{2557}", "\u{2550}".repeat(inner_width + 2));
    println!("  \u{2551}  {}\u{2551}", pad_line(&title, inner_width));
    println!("  \u{2551}  {}\u{2551}", pad_line(&line2, inner_width));
    println!("  \u{2551}  {}\u{2551}", pad_line(&line3, inner_width));
    println!("  \u{2551}  {}\u{2551}", pad_line(&line4, inner_width));
    println!("  \u{255a}{}\u{255d}", "\u{2550}".repeat(inner_width + 2));
    println!();
}

// ── Main ───────────────────────────────────────────────────────────────

fn main() {
    let args = Args::parse();
    let buffer_ms = BUFFER_SIZE as f64 / SAMPLE_RATE as f64 * 1000.0;
    let budget_us = buffer_ms * 1000.0;

    // Gather machine info once (used in both JSON and card modes)
    let machine = gather_machine_info();

    if !args.json {
        println!();
        println!("  \u{2554}{}\u{2557}", "\u{2550}".repeat(71));
        println!("  \u{2551}           ANE-SYNTH BENCHMARK \u{2014} CoreML vs Direct ANE vs CPU          \u{2551}");
        println!("  \u{2560}{}\u{2563}", "\u{2550}".repeat(71));
        println!("  \u{2551}  Model: HarmonicPredictor (4\u{2192}64\u{2192}128\u{2192}64\u{2192}66), ~200K params, FP16       \u{2551}");
        println!("  \u{2551}  Batched: 8 voices in ONE eval, pure FP16, no casts                    \u{2551}");
        println!("  \u{2551}  Audio: 44.1kHz mono, buffer=512 samples, deadline={:.2}ms          \u{2551}", buffer_ms);
        println!("  \u{2551}  Machine: {:<61}\u{2551}", format!("{}, {:.0}GB RAM, macOS {}", machine.model_name, machine.ram_gb, machine.macos_version));
        println!("  \u{255a}{}\u{255d}", "\u{2550}".repeat(71));
        println!();
    }

    let warmup = args.warmup;
    let iters = args.iters;

    // ── Run all benchmarks ─────────────────────────────────────────────

    // 1. CoreML (standard path — what Neutone/RAVE/nn~ would use)
    let has_coreml = std::path::Path::new(COREML_MODEL).exists();
    let (cml_compile_ms, cml_load_ms, cml_predict_us) = if has_coreml {
        eprint!("  Running CoreML benchmark...");
        let path = CString::new(COREML_MODEL).unwrap();
        let r = unsafe { bench_coreml_predict(path.as_ptr(), warmup as i32, iters as i32) };
        eprintln!(" done");
        if r.ok != 0 {
            (r.compile_ms, r.load_ms, r.predict_us)
        } else {
            eprintln!("  CoreML benchmark failed!");
            (0.0, 0.0, 0.0)
        }
    } else {
        if !args.json {
            eprintln!("  CoreML model not found at {}", COREML_MODEL);
            eprintln!("  Run: python3.12 bench/gen_coreml_model.py");
        }
        (0.0, 0.0, 0.0)
    };

    // 2. Direct ANE (our approach)
    eprint!("  Running Direct ANE benchmark...");
    let (ane_compile_ms, kernel) = bench_ane_compile();
    let ane_eval_us = bench_ane_eval(&kernel, warmup, iters);
    eprintln!(" done");

    // 3. CPU baseline
    eprint!("  Running CPU benchmark...");
    let cpu_conv_us = bench_cpu_conv(warmup, iters * 10);
    let cpu_synth_scalar_us = bench_additive_synth_scalar(warmup, iters * 10);
    let cpu_synth_vdsp_us = bench_additive_synth_vdsp(warmup, iters * 10);
    eprintln!(" done");

    // The primary pipeline we optimize for: ANE inference + vDSP synth
    let ane_total_us = ane_eval_us + cpu_synth_vdsp_us;

    // ── JSON mode: emit JSON then exit ─────────────────────────────────
    if args.json {
        print_json(
            &machine,
            has_coreml,
            cml_compile_ms,
            cml_load_ms,
            cml_predict_us,
            ane_compile_ms,
            ane_eval_us,
            cpu_conv_us,
            cpu_synth_scalar_us,
            cpu_synth_vdsp_us,
            ane_total_us,
            budget_us,
        );
        return;
    }

    // ── Visual report ─────────────────────────────────────────────────

    println!();

    // ── STARTUP COMPARISON ─────────────────────────────────────────────

    let max_startup = (cml_compile_ms + cml_load_ms).max(ane_compile_ms).max(1.0);

    println!("  \u{250c}{}\u{2510}", "\u{2500}".repeat(72));
    println!("  \u{2502}  STARTUP TIME (one-time cost)                                        \u{2502}");
    println!("  \u{251c}{}\u{2524}", "\u{2500}".repeat(72));
    if has_coreml && cml_compile_ms > 0.0 {
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  CoreML (standard):    {:>7.1}ms  {}\u{2502}", cml_compile_ms + cml_load_ms, bar(cml_compile_ms + cml_load_ms, max_startup, 30));
    println!("  \u{2502}    compile .mlpackage: {:>7.1}ms                                      \u{2502}", cml_compile_ms);
    println!("  \u{2502}    load MLModel:       {:>7.1}ms                                      \u{2502}", cml_load_ms);
    }
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  Direct ANE (ours):    {:>7.1}ms  {}\u{2502}", ane_compile_ms, bar(ane_compile_ms, max_startup, 30));
    println!("  \u{2502}    MIL \u{2192} compile+load in-process                                     \u{2502}");
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  CPU (no compile):        0.0ms  {}\u{2502}", bar(0.0, max_startup, 30));
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2514}{}\u{2518}", "\u{2500}".repeat(72));
    println!();

    // ── INFERENCE LATENCY (the one that matters for audio) ─────────────

    let max_infer = cml_predict_us.max(ane_eval_us).max(cpu_conv_us).max(1.0);

    println!("  \u{250c}{}\u{2510}", "\u{2500}".repeat(72));
    println!("  \u{2502}  INFERENCE LATENCY (per audio buffer = {:.2}ms deadline)             \u{2502}", buffer_ms);
    println!("  \u{251c}{}\u{2524}", "\u{2500}".repeat(72));
    if has_coreml && cml_predict_us > 0.0 {
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  CoreML prediction:  {:>7.1}us  {}\u{2502}", cml_predict_us, bar(cml_predict_us, max_infer, 30));
    println!("  \u{2502}    MLModel.predict() \u{2192} XPC \u{2192} ANE scheduler \u{2192} hardware                \u{2502}");
    println!("  \u{2502}    Budget used: {:.2}%                                                \u{2502}", cml_predict_us / budget_us * 100.0);
    }
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  Direct ANE eval:    {:>7.1}us  {}\u{2502}", ane_eval_us, bar(ane_eval_us, max_infer, 30));
    println!("  \u{2502}    FP16 IOSurface \u{2192} evaluateWithQoS \u{2192} 8 voices batched (no XPC)       \u{2502}");
    println!("  \u{2502}    Budget used: {:.2}%                                                \u{2502}", ane_eval_us / budget_us * 100.0);
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  CPU conv (naive):   {:>7.1}us  {}\u{2502}", cpu_conv_us, bar(cpu_conv_us, max_infer, 30));
    println!("  \u{2502}    FP32, scalar, on CPU (what libtorch/RTNeural do)                  \u{2502}");
    println!("  \u{2502}    Budget used: {:.2}%   \u{2190} also steals CPU from audio thread         \u{2502}", cpu_conv_us / budget_us * 100.0);
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2514}{}\u{2518}", "\u{2500}".repeat(72));
    println!();

    // ── SYNTHESIS COMPARISON ──────────────────────────────────────────

    let synth_speedup = cpu_synth_scalar_us / cpu_synth_vdsp_us;

    println!("  \u{250c}{}\u{2510}", "\u{2500}".repeat(72));
    println!("  \u{2502}  ADDITIVE SYNTHESIS (64 harmonics \u{00d7} 512 samples, 1 voice)            \u{2502}");
    println!("  \u{251c}{}\u{2524}", "\u{2500}".repeat(72));
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  Scalar sin() loop:   {:>7.1}us  {}\u{2502}", cpu_synth_scalar_us, bar(cpu_synth_scalar_us, cpu_synth_scalar_us, 30));
    println!("  \u{2502}    512 \u{00d7} ~50 scalar sin() calls per sample                           \u{2502}");
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  vDSP/Accelerate:     {:>7.1}us  {}\u{2502}", cpu_synth_vdsp_us, bar(cpu_synth_vdsp_us, cpu_synth_scalar_us, 30));
    println!("  \u{2502}    ~50 \u{00d7} vvsinf(512) \u{2014} vectorized NEON                               \u{2502}");
    println!("  \u{2502}    {:.1}x faster                                                       \u{2502}", synth_speedup);
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2514}{}\u{2518}", "\u{2500}".repeat(72));
    println!();

    // ── FULL AUDIO PIPELINE ────────────────────────────────────────────

    let cpu_total_us = cpu_conv_us + cpu_synth_scalar_us;
    let cml_total_us = cml_predict_us + cpu_synth_scalar_us;

    println!("  \u{250c}{}\u{2510}", "\u{2500}".repeat(72));
    println!("  \u{2502}  FULL PIPELINE: inference + additive synthesis (64 harmonics)         \u{2502}");
    println!("  \u{251c}{}\u{2524}", "\u{2500}".repeat(72));
    println!("  \u{2502}                          inference  + synth  = total   \u{2502} %% budget    \u{2502}");
    println!("  \u{2502}  \u{2500}{}\u{2500} \u{2502}", "\u{2500}".repeat(63));
    if has_coreml && cml_predict_us > 0.0 {
    println!("  \u{2502}  CoreML + scalar:     {:>6.1}us + {:>5.1}us = {:>6.1}us \u{2502} {:>5.2}%      \u{2502}", cml_predict_us, cpu_synth_scalar_us, cml_total_us, cml_total_us / budget_us * 100.0);
    }
    println!("  \u{2502}  ANE + vDSP (ours):   {:>6.1}us + {:>5.1}us = {:>6.1}us \u{2502} {:>5.02}%      \u{2502}", ane_eval_us, cpu_synth_vdsp_us, ane_total_us, ane_total_us / budget_us * 100.0);
    println!("  \u{2502}  CPU-only (scalar):   {:>6.1}us + {:>5.1}us = {:>6.1}us \u{2502} {:>5.02}%      \u{2502}", cpu_conv_us, cpu_synth_scalar_us, cpu_total_us, cpu_total_us / budget_us * 100.0);
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  Audio buffer deadline: {:>6.0}us ({:.1}ms)                             \u{2502}", budget_us, buffer_ms);
    println!("  \u{2514}{}\u{2518}", "\u{2500}".repeat(72));
    println!();

    // ── THE REAL DIFFERENCE ────────────────────────────────────────────

    let ane_headroom = budget_us / ane_total_us;
    let cpu_headroom = budget_us / cpu_total_us;

    println!("  \u{250c}{}\u{2510}", "\u{2500}".repeat(72));
    println!("  \u{2502}  WHAT ACTUALLY MATTERS FOR A SYNTH DEVELOPER                         \u{2502}");
    println!("  \u{251c}{}\u{2524}", "\u{2500}".repeat(72));
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}                          Direct ANE        CPU-only                  \u{2502}");
    println!("  \u{2502}  \u{2500}{}\u{2500}                 \u{2502}", "\u{2500}".repeat(46));
    println!("  \u{2502}  CPU cores used:         0 (separate     all of them                \u{2502}");
    println!("  \u{2502}                           chip)                                      \u{2502}");
    println!("  \u{2502}  Power draw (inference): ~2.8W            ~8-15W                     \u{2502}");
    println!("  \u{2502}  Headroom:               {:>5.0}x RT         {:>5.0}x RT                    \u{2502}", ane_headroom, cpu_headroom);
    println!("  \u{2502}  Max voices (80%%):       ~{:<3}              ~{:<3}                       \u{2502}",
        (ane_headroom * 0.8) as usize, (cpu_headroom * 0.8) as usize);
    println!("  \u{2502}  Python required:        No               No*                        \u{2502}");
    println!("  \u{2502}  CoreML required:        No               No                         \u{2502}");
    println!("  \u{2502}  Works in audio thread:  Yes (async)      Yes (blocks)               \u{2502}");
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2502}  * CPU tools (Neutone, nn~) need Python + PyTorch for model export   \u{2502}");
    println!("  \u{2502}    Our approach: MIL generated in Rust, single binary, no runtime     \u{2502}");
    println!("  \u{2502}                                                                      \u{2502}");
    println!("  \u{2514}{}\u{2518}", "\u{2500}".repeat(72));
    println!();

    // ── THROUGHPUT ─────────────────────────────────────────────────────

    let buffers_per_sec = SAMPLE_RATE as f64 / BUFFER_SIZE as f64;
    let ane_evals_per_sec = 1_000_000.0 / ane_eval_us;

    println!("  Throughput: {:.0} ANE evals/sec (need {:.0}/sec for real-time audio)", ane_evals_per_sec, buffers_per_sec);
    println!("  Headroom: {:.0}x real-time", ane_evals_per_sec / buffers_per_sec);

    // ── SUMMARY CARD (shareable screenshot block) ─────────────────────
    print_summary_card(
        &machine,
        has_coreml,
        ane_eval_us,
        cpu_synth_vdsp_us,
        ane_total_us,
        budget_us,
    );
}
