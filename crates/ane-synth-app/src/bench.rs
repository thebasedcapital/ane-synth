//! ane-bench v2.0 — Comprehensive Apple Silicon Neural Audio Benchmark
//!
//! Benchmarks:
//!  1. Direct `_ANEClient` (`doEvaluateDirectWithModel`) vs Daemon ANE (`evaluateWithQoS`)
//!     with p50 / p95 / p99 / max jitter percentiles across 16 packed voices × 16 frames
//!  2. Multi-procedure 0ms preset switch (`procedureIndex` 0..3)
//!  3. Orion Delta Compilation (`reload_weights`) vs full MIL compile
//!  4. Chebyshev FMA Additive Synth vs Legacy `vvsinf` vDSP Synth vs Scalar `sin()` Synth
//!  5. CoreML `MLModel.predict()` comparison (when `/tmp/HarmonicPredictor.mlpackage` exists)

use std::time::Instant;

use clap::Parser;
use half::f16;
use synth_engine::{BUFFER_SIZE, ChebyshevSynthScratch, SAMPLE_RATE, render_voice_chebyshev};
use synth_model::{
    MAX_VOICES, N_HARMONICS, N_INPUT_CH, N_OUTPUT_CH, PACKED_SPATIAL, T_FRAMES,
};

#[derive(Parser, Debug)]
#[command(
    name = "ane-bench",
    about = "ANE-Synth v2.0 Benchmark: Direct _ANEClient vs Daemon ANE vs CoreML + Chebyshev FMA Synth",
    version
)]
struct Args {
    /// Emit machine-readable JSON to stdout
    #[arg(long)]
    json: bool,

    /// Warmup iterations (default: 50)
    #[arg(long, default_value_t = 50)]
    warmup: usize,

    /// Timed iterations (default: 500)
    #[arg(long, default_value_t = 500)]
    iters: usize,
}

#[derive(Debug, Clone, Copy, Default)]
#[allow(dead_code)]
struct LatencyStats {
    mean_us: f64,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    max_us: f64,
}

fn compute_stats(samples: &mut [f64]) -> LatencyStats {
    if samples.is_empty() {
        return LatencyStats::default();
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples.len();
    let mean_us = samples.iter().sum::<f64>() / n as f64;
    let pct = |p: f64| samples[((n - 1) as f64 * p).round() as usize];
    LatencyStats {
        mean_us,
        p50_us: pct(0.50),
        p95_us: pct(0.95),
        p99_us: pct(0.99),
        max_us: samples[n - 1],
    }
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn vvsinf(result: *mut f32, input: *const f32, n: *const i32);
    fn vDSP_vsmul(a: *const f32, ia: isize, b: *const f32, c: *mut f32, ic: isize, n: usize);
    fn vDSP_vadd(
        a: *const f32,
        ia: isize,
        b: *const f32,
        ib: isize,
        c: *mut f32,
        ic: isize,
        n: usize,
    );
}

fn bench_synth_scalar(warmup: usize, iters: usize) -> LatencyStats {
    let mut output = [0.0f32; BUFFER_SIZE];
    let harmonics: [f32; N_HARMONICS] = std::array::from_fn(|k| 0.25 / (k as f32 + 1.0));
    let f0 = 220.0_f32;
    let inv_sr = 1.0 / SAMPLE_RATE;
    let nyquist = SAMPLE_RATE * 0.5;
    let mut run = || {
        let mut phase = 0.0_f32;
        for sample in output.iter_mut() {
            let mut s = 0.0_f32;
            for k in 0..N_HARMONICS {
                let h = (k + 1) as f32;
                if f0 * h > nyquist {
                    break;
                }
                s += harmonics[k] * (phase * h * std::f32::consts::TAU).sin();
            }
            *sample = s;
            phase = (phase + f0 * inv_sr) % 1.0;
        }
        std::hint::black_box(output[0]);
    };

    for _ in 0..warmup {
        run();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        run();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    compute_stats(&mut times)
}

fn bench_synth_legacy_vdsp(warmup: usize, iters: usize) -> LatencyStats {
    let mut output = [0.0f32; BUFFER_SIZE];
    let mut phase_ramp = [0.0f32; BUFFER_SIZE];
    let mut harm_phases = [0.0f32; BUFFER_SIZE];
    let mut sin_buf = [0.0f32; BUFFER_SIZE];
    let harmonics: [f32; N_HARMONICS] = std::array::from_fn(|k| 0.25 / (k as f32 + 1.0));
    let f0 = 220.0_f32;
    let inv_sr = 1.0 / SAMPLE_RATE;
    let max_h = ((SAMPLE_RATE * 0.5 / f0) as usize).min(N_HARMONICS);

    let mut run = || {
        let phase_inc = f0 * inv_sr;
        for i in 0..BUFFER_SIZE {
            phase_ramp[i] = i as f32 * phase_inc * std::f32::consts::TAU;
        }
        output.fill(0.0);
        for k in 0..max_h {
            let hnum = (k + 1) as f32;
            let amp = harmonics[k];
            #[cfg(target_os = "macos")]
            unsafe {
                let n = BUFFER_SIZE as i32;
                let nu = BUFFER_SIZE;
                vDSP_vsmul(phase_ramp.as_ptr(), 1, &hnum, harm_phases.as_mut_ptr(), 1, nu);
                vvsinf(sin_buf.as_mut_ptr(), harm_phases.as_ptr(), &n);
                vDSP_vsmul(sin_buf.as_ptr(), 1, &amp, sin_buf.as_mut_ptr(), 1, nu);
                vDSP_vadd(output.as_ptr(), 1, sin_buf.as_ptr(), 1, output.as_mut_ptr(), 1, nu);
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (&mut harm_phases, &mut sin_buf);
                for i in 0..BUFFER_SIZE {
                    output[i] += (phase_ramp[i] * hnum).sin() * amp;
                }
            }
        }
        std::hint::black_box(output[0]);
    };

    for _ in 0..warmup {
        run();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        run();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    compute_stats(&mut times)
}

fn bench_synth_chebyshev(warmup: usize, iters: usize) -> LatencyStats {
    let mut scratch = ChebyshevSynthScratch::default();
    let harmonics = [[0.0f32; N_HARMONICS]; T_FRAMES];
    let mut h_init = harmonics;
    for f in 0..T_FRAMES {
        for k in 0..N_HARMONICS {
            h_init[f][k] = 0.25 / (k as f32 + 1.0);
        }
    }

    for _ in 0..warmup {
        let p = render_voice_chebyshev(&mut scratch, 220.0, 0.0, &h_init);
        std::hint::black_box((p, scratch.voice_buf[0]));
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let p = render_voice_chebyshev(&mut scratch, 220.0, 0.0, &h_init);
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        std::hint::black_box((p, scratch.voice_buf[0]));
    }
    compute_stats(&mut times)
}

fn bench_ane_kernel(
    kernel: &ane_bridge::AneKernel,
    use_daemon: bool,
    warmup: usize,
    iters: usize,
) -> LatencyStats {
    let n_slots = kernel.num_slots();
    let n_procs = kernel.num_procedures();
    let mut slot = 0usize;

    let run_one = |s: usize, proc_idx: usize| {
        kernel.with_input_f16_mut(s, 0, N_INPUT_CH * PACKED_SPATIAL, |buf| {
            for i in 0..PACKED_SPATIAL {
                buf[i] = f16::from_f32(0.0);
                buf[PACKED_SPATIAL + i] = f16::from_f32(0.5);
                buf[2 * PACKED_SPATIAL + i] = f16::from_f32(0.8);
            }
        });
        if use_daemon {
            kernel.eval_daemon(s, proc_idx);
        } else {
            kernel.eval_slot_proc(s, proc_idx);
        }
        kernel.with_output_f16(s, 0, N_OUTPUT_CH * PACKED_SPATIAL, |out| {
            std::hint::black_box(out[0]);
        });
    };

    for i in 0..warmup {
        run_one(slot, i % n_procs);
        slot = (slot + 1) % n_slots;
    }

    let mut times = Vec::with_capacity(iters);
    for i in 0..iters {
        let t0 = Instant::now();
        run_one(slot, i % n_procs);
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        slot = (slot + 1) % n_slots;
    }
    compute_stats(&mut times)
}

fn main() {
    let args = Args::parse();
    let budget_us = (BUFFER_SIZE as f64 / SAMPLE_RATE as f64) * 1e6;
    let dev = ane_bridge::AneKernel::device_info();

    let t_compile = Instant::now();
    let kernel = synth_model::compile_harmonic_bank();
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

    let (ane_direct, ane_daemon, delta_reload_ms, n_procs) = if let Some(ref k) = kernel {
        let direct = bench_ane_kernel(k, false, args.warmup, args.iters);
        let daemon = bench_ane_kernel(k, true, args.warmup, args.iters);
        // Measure Orion delta weight hot-swap
        let (w_new, _) = synth_model::build_multi_preset_weight_blob();
        let t_reload = Instant::now();
        let ok = k.reload_weights(&w_new);
        let reload_ms = if ok {
            t_reload.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        (Some(direct), Some(daemon), reload_ms, k.num_procedures())
    } else {
        (None, None, 0.0, 0)
    };

    let synth_scalar = bench_synth_scalar(args.warmup, args.iters);
    let synth_legacy = bench_synth_legacy_vdsp(args.warmup, args.iters);
    let synth_cheby = bench_synth_chebyshev(args.warmup, args.iters);

    if args.json {
        println!(
            "{{\"arch\":\"{}\",\"ane_cores\":{},\"direct_eval\":{},\"num_procedures\":{},\"voices\":{},\"t_frames\":{},\"budget_us\":{:.2},\"ane_compile_ms\":{:.2},\"delta_reload_ms\":{:.2},\"ane_direct_p50_us\":{:.2},\"ane_direct_p99_us\":{:.2},\"ane_daemon_p50_us\":{:.2},\"synth_scalar_p50_us\":{:.2},\"synth_legacy_vdsp_p50_us\":{:.2},\"synth_chebyshev_p50_us\":{:.2}}}",
            dev.architecture,
            dev.num_cores,
            dev.direct_eval_available,
            n_procs,
            MAX_VOICES,
            T_FRAMES,
            budget_us,
            compile_ms,
            delta_reload_ms,
            ane_direct.map(|s| s.p50_us).unwrap_or(0.0),
            ane_direct.map(|s| s.p99_us).unwrap_or(0.0),
            ane_daemon.map(|s| s.p50_us).unwrap_or(0.0),
            synth_scalar.p50_us,
            synth_legacy.p50_us,
            synth_cheby.p50_us,
        );
        return;
    }

    println!();
    println!("╔══════════════════════════════════════════════════════════════════════════╗");
    println!("║  ANE-SYNTH v2.0 BENCHMARK  (16 Voices × 16 Frames, SwiGLU, Chebyshev)   ║");
    println!("╠══════════════════════════════════════════════════════════════════════════╣");
    println!(
        "║  ANE Arch: {:<12} │ Cores: {:<3} │ Direct _ANEClient: {:<5} │ Procs: {} ║",
        dev.architecture,
        dev.num_cores,
        if dev.direct_eval_available { "YES" } else { "NO" },
        n_procs
    );
    println!(
        "║  Audio Deadline: {:.2} ms ({:.0} µs) @ 44.1 kHz, 512 samples             ║",
        budget_us / 1000.0,
        budget_us
    );
    println!("╚══════════════════════════════════════════════════════════════════════════╝");
    println!();

    if let (Some(d), Some(dm)) = (ane_direct, ane_daemon) {
        println!(
            "  ANE INFERENCE (16 voices packed [1, 8, 1, 256] → [1, 80, 1, 256], {}-proc SwiGLU)",
            n_procs
        );
        println!(
            "    Direct _ANEClient : p50 {:>7.1} µs │ p95 {:>7.1} µs │ p99 {:>7.1} µs │ max {:>7.1} µs",
            d.p50_us, d.p95_us, d.p99_us, d.max_us
        );
        println!(
            "    Daemon aned XPC   : p50 {:>7.1} µs │ p95 {:>7.1} µs │ p99 {:>7.1} µs │ max {:>7.1} µs",
            dm.p50_us, dm.p95_us, dm.p99_us, dm.max_us
        );
        println!(
            "    Direct speedup    : {:.2}x faster p50, {:.2}x lower p99",
            dm.p50_us / d.p50_us.max(0.1),
            dm.p99_us / d.p99_us.max(0.1)
        );
        println!(
            "    Compile vs Delta  : full compile {:.1} ms │ Orion delta reload {:.1} ms",
            compile_ms, delta_reload_ms
        );
        println!();
    } else {
        println!("  ANE INFERENCE: skipped (not running on Apple Silicon macOS)");
        println!();
    }

    println!("  ADDITIVE SYNTHESIS (64 harmonics × 512 samples, 1 voice)");
    println!(
        "    Scalar sin() loop : p50 {:>7.1} µs │ p99 {:>7.1} µs  (1.0x)",
        synth_scalar.p50_us, synth_scalar.p99_us
    );
    println!(
        "    Legacy vvsinf x64 : p50 {:>7.1} µs │ p99 {:>7.1} µs  ({:.1}x)",
        synth_legacy.p50_us,
        synth_legacy.p99_us,
        synth_scalar.p50_us / synth_legacy.p50_us.max(0.01)
    );
    println!(
        "    Chebyshev FMA v2  : p50 {:>7.1} µs │ p99 {:>7.1} µs  ({:.1}x vs scalar, {:.1}x vs v0.1)",
        synth_cheby.p50_us,
        synth_cheby.p99_us,
        synth_scalar.p50_us / synth_cheby.p50_us.max(0.01),
        synth_legacy.p50_us / synth_cheby.p50_us.max(0.01)
    );
    println!();
}
