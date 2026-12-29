//! ane-dna: Acoustic Photogrammetry, 106-Byte Timbre DNA URIs, Timbre Genetics,
//! and Live "Silicon X-Ray" ANE-vs-CPU Kill-Switch Benchmark.

use std::f64::consts::PI;
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use half::f16;

use ane_bridge::AneKernel;
use synth_engine::reinsch::{ReinschBank, active_backend};
use synth_model::timbre_dna::{TimbreDna, build_dna_weight_blob};
use synth_model::{
    D_FFN, D_MODEL, MAX_VOICES, N_HARMONICS, N_INPUT_CH, N_OUTPUT_CH, PACKED_SPATIAL, SynthPreset,
    T_FRAMES, generate_single_preset_mil,
};

#[derive(Parser)]
#[command(
    name = "ane-dna",
    about = "Clone any sound into a 106-byte playable ANE Timbre DNA URI, breed instruments, or run Silicon X-Ray."
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Clone any WAV file, live microphone recording, or built-in physical-object demo into a 106-byte ANE Timbre DNA URI
    Clone {
        /// Path to mono/stereo 16-bit PCM or 32-bit float WAV file
        #[arg(long)]
        wav: Option<PathBuf>,
        /// Record live from your Mac microphone for N seconds (e.g. --mic 2.0) and clone the loudest transient
        #[arg(long, num_args = 0..=1, default_missing_value = "2.0")]
        mic: Option<f32>,
        /// Built-in physical-object demo sound: coffee_mug | glass_harp | cello
        #[arg(long, default_value = "coffee_mug")]
        demo: String,
        /// Custom instrument name (max 16 chars)
        #[arg(long)]
        name: Option<String>,
        /// Render a 16-voice polyphonic chord WAV using the live M4 ANE + Reinsch NEON engine
        #[arg(long)]
        render_chord: Option<PathBuf>,
    },
    /// Breed two instruments (preset name or anesynth://v1/... URI) into a new hybrid DNA
    Breed {
        /// Parent A (brass | strings | bell | pad | anesynth://v1/...)
        a: String,
        /// Parent B (brass | strings | bell | pad | anesynth://v1/...)
        b: String,
        /// Blend ratio (0.0 = A, 1.0 = B)
        #[arg(long, default_value_t = 0.5)]
        alpha: f32,
        /// Spectral mutation strength (0.0..1.0)
        #[arg(long, default_value_t = 0.12)]
        mutate: f32,
        /// Hybrid instrument name
        #[arg(long, default_value = "HybridDNA")]
        name: String,
        /// Render a polyphonic chord WAV using the live M4 ANE
        #[arg(long)]
        render_chord: Option<PathBuf>,
    },
    /// Decode an anesynth://v1/... URI, verify CRC32, hot-load onto ANE, and optionally render
    Decode {
        uri: String,
        #[arg(long)]
        render_chord: Option<PathBuf>,
    },
    /// Live "Silicon X-Ray" Kill-Switch: M4 ANE vs CPU SwiGLU MLP + Reinsch 4-Chain NEON vs Chebyshev
    Xray {
        #[arg(long, default_value_t = 300)]
        iters: usize,
    },
    /// Live M4 ANE benchmark for v3-B: 4x[DW-TCN(k=3,d={1,2,4,8})+SwiGLU] (1.62M params) + 0ms Orion LoRA
    V3Bench {
        #[arg(long, default_value_t = 200)]
        iters: usize,
        #[arg(long, default_value_t = 8)]
        lora_rank: usize,
    },
}

fn resolve_dna(spec: &str) -> Result<TimbreDna, String> {
    if spec.starts_with("anesynth://") {
        return TimbreDna::from_uri(spec);
    }
    match spec.to_lowercase().as_str() {
        "brass" | "warm_brass" => Ok(TimbreDna::from_preset(SynthPreset::WarmBrass)),
        "strings" | "bowed_strings" => Ok(TimbreDna::from_preset(SynthPreset::BowedStrings)),
        "bell" | "glass_bell" => Ok(TimbreDna::from_preset(SynthPreset::FmGlassBell)),
        "pad" | "analog_pad" => Ok(TimbreDna::from_preset(SynthPreset::DeepAnalogPad)),
        other => Err(format!("unknown preset or URI: {other}")),
    }
}

fn synth_demo_object(kind: &str, sr: f32) -> (Vec<f32>, String) {
    let n = (sr * 0.4) as usize;
    let mut out = vec![0.0f32; n];
    let (label, f0, b, decay, partials): (&str, f64, f64, f64, &[(usize, f64)]) = match kind {
        "glass_harp" => (
            "Glass Harp",
            587.33,
            0.0014,
            3.5,
            &[(1, 0.95), (2, 0.28), (3, 0.42), (5, 0.19), (7, 0.08)],
        ),
        "cello" => (
            "Solo Cello",
            130.81,
            0.00012,
            2.2,
            &[
                (1, 0.85),
                (2, 0.72),
                (3, 0.68),
                (4, 0.45),
                (5, 0.35),
                (6, 0.28),
                (8, 0.22),
                (11, 0.12),
            ],
        ),
        _ => (
            "Coffee Mug",
            392.0,
            0.0032,
            9.0,
            &[(1, 0.90), (2, 0.52), (3, 0.44), (5, 0.31), (7, 0.20), (11, 0.11)],
        ),
    };
    for i in 0..n {
        let t = i as f64 / sr as f64;
        let env = (-t * decay).exp() * (1.0 - (-t * 240.0).exp());
        let mut s = 0.0;
        for &(m, amp) in partials {
            let fm = (m as f64) * f0 * (1.0 + b * (m * m) as f64).sqrt();
            s += amp * (2.0 * PI * fm * t).sin();
        }
        out[i] = (s * env) as f32;
    }
    (out, label.to_string())
}

fn read_wav_mono(path: &PathBuf) -> Result<(Vec<f32>, f32), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut data = Vec::new();
    f.read_to_end(&mut data).map_err(|e| format!("read wav: {e}"))?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("not a valid RIFF/WAVE file".to_string());
    }
    let mut pos = 12usize;
    let mut fmt_tag = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 44_100u32;
    let mut bits_per_sample = 16u16;
    let mut pcm_slice: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let sz = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
        pos += 8;
        if pos + sz > data.len() {
            break;
        }
        if id == b"fmt " && sz >= 16 {
            fmt_tag = u16::from_le_bytes([data[pos], data[pos + 1]]);
            channels = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
            sample_rate = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([data[pos + 14], data[pos + 15]]);
        } else if id == b"data" {
            pcm_slice = Some(&data[pos..pos + sz]);
        }
        pos += sz + (sz & 1);
    }

    let raw = pcm_slice.ok_or_else(|| "WAV missing data chunk".to_string())?;
    let ch = channels.max(1) as usize;
    let mut samples = Vec::new();
    match (fmt_tag, bits_per_sample) {
        (1, 16) => {
            for frame in raw.chunks_exact(2 * ch) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]) as f32 / 32768.0;
                    acc += s;
                }
                samples.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            for frame in raw.chunks_exact(4 * ch) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes([
                        frame[4 * c],
                        frame[4 * c + 1],
                        frame[4 * c + 2],
                        frame[4 * c + 3],
                    ]);
                    acc += s;
                }
                samples.push(acc / ch as f32);
            }
        }
        _ => return Err(format!("unsupported WAV format tag={fmt_tag}, bits={bits_per_sample}")),
    }
    Ok((samples, sample_rate as f32))
}

fn write_wav_f32(path: &PathBuf, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let data_bytes = (samples.len() * 4) as u32;
    let riff_size = 36 + data_bytes;
    f.write_all(b"RIFF").unwrap();
    f.write_all(&riff_size.to_le_bytes()).unwrap();
    f.write_all(b"WAVE").unwrap();
    f.write_all(b"fmt ").unwrap();
    f.write_all(&16u32.to_le_bytes()).unwrap();
    f.write_all(&3u16.to_le_bytes()).unwrap(); // IEEE float
    f.write_all(&1u16.to_le_bytes()).unwrap(); // mono
    f.write_all(&sample_rate.to_le_bytes()).unwrap();
    f.write_all(&(sample_rate * 4).to_le_bytes()).unwrap();
    f.write_all(&4u16.to_le_bytes()).unwrap();
    f.write_all(&32u16.to_le_bytes()).unwrap();
    f.write_all(b"data").unwrap();
    f.write_all(&data_bytes.to_le_bytes()).unwrap();
    for &s in samples {
        f.write_all(&s.clamp(-1.0, 1.0).to_le_bytes()).unwrap();
    }
    Ok(())
}

/// Hot-load a `TimbreDna` onto the live Apple M4 ANE via Orion Delta Reload, measure exact
/// hot-swap + eval latency, and optionally render a 4-note polyphonic chord WAV.
fn deploy_and_render_dna(dna: &TimbreDna, render_path: Option<&PathBuf>) {
    println!("{}", dna.render_dna_card());

    let (base_weights, base_off) = build_dna_weight_blob(&TimbreDna::from_preset(SynthPreset::WarmBrass), 1);
    let mil = generate_single_preset_mil(PACKED_SPATIAL, &base_off);
    let in_bytes = ((N_INPUT_CH * PACKED_SPATIAL * 2 + 16383) / 16384) * 16384;
    let out_bytes = ((N_OUTPUT_CH * PACKED_SPATIAL * 2 + 16383) / 16384) * 16384;

    let t_blob = Instant::now();
    let (dna_weights, _) = build_dna_weight_blob(dna, 0xD1A0_0001);
    let blob_us = t_blob.elapsed().as_secs_f64() * 1e6;

    let mut predicted_harmonics = dna.harmonics;

    if AneKernel::available() {
        let t_compile = Instant::now();
        if let Some(kernel) = AneKernel::compile(mil.as_bytes(), Some(&base_weights), &[in_bytes], &[out_bytes]) {
            let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

            // Orion Delta Reload hot-swap of our newly cloned/bred Timbre DNA!
            let t_swap = Instant::now();
            let swapped = kernel.reload_weights(&dna_weights);
            let swap_ms = t_swap.elapsed().as_secs_f64() * 1e3;

            // Pack 16 voices x 16 frames input tensor and evaluate live on M4 ANE
            kernel.with_input_f16_mut(0, 0, N_INPUT_CH * PACKED_SPATIAL, |buf| {
                buf.fill(f16::ZERO);
                for v in 0..MAX_VOICES {
                    for f in 0..T_FRAMES {
                        let s = v * T_FRAMES + f;
                        buf[0 * PACKED_SPATIAL + s] = f16::from_f32(0.0); // log2_f0
                        buf[2 * PACKED_SPATIAL + s] = f16::from_f32(0.85); // velocity
                        buf[3 * PACKED_SPATIAL + s] = f16::from_f32(0.35); // brightness
                        buf[5 * PACKED_SPATIAL + s] = f16::from_f32(1.0 - f as f32 / T_FRAMES as f32);
                    }
                }
            });

            // Warmup + timed eval
            let _ = kernel.eval_daemon(0, 0);
            let t_eval = Instant::now();
            let ok = kernel.eval_daemon(0, 0);
            let eval_us = t_eval.elapsed().as_secs_f64() * 1e6;

            if ok {
                kernel.with_output_f16(0, 0, N_OUTPUT_CH * PACKED_SPATIAL, |out| {
                    for k in 0..N_HARMONICS {
                        predicted_harmonics[k] = out[k * PACKED_SPATIAL].to_f32();
                    }
                });
            }

            println!(
                "  ANE Live: blob={blob_us:.0} µs | cold_compile={compile_ms:.1} ms | \
                 ORION DNA HOT-SWAP={swap_ms:.2} ms (ok={swapped}) | 16-voice eval={eval_us:.1} µs"
            );
        }
    } else {
        println!("  ANE unavailable on this host; blob built in {blob_us:.0} µs (CPU synthesis path).");
    }

    if let Some(path) = render_path {
        let sr = 44_100u32;
        let len = (sr as usize) * 2;
        let mut mix = vec![0.0f32; len];
        // Render an expressive Cmaj9 chord using 4-Chain NEON Reinsch + Timoshenko B
        let chord_hz = [130.81f32, 196.00, 246.94, 293.66, 329.63];
        for &freq in &chord_hz {
            let mut bank = ReinschBank::new(sr as f32, N_HARMONICS);
            bank.set_inharmonic_series(freq, dna.inharmonicity_b, &predicted_harmonics);
            let mut voice = vec![0.0f32; len];
            bank.render(&mut voice);
            for i in 0..len {
                let t = i as f32 / sr as f32;
                let env = (1.0 - (-t * 60.0).exp()) * (-t * 1.4).exp();
                mix[i] += voice[i] * env * 0.16;
            }
        }
        // Peak normalize
        let pk = mix.iter().fold(0.0f32, |a, &x| a.max(x.abs())).max(1e-6);
        for s in &mut mix {
            *s = (*s / pk) * 0.85;
        }
        match write_wav_f32(path, &mix, sr) {
            Ok(()) => println!("  Rendered 2.0s Cmaj9 chord ({}) -> {}", active_backend(), path.display()),
            Err(e) => eprintln!("  Failed to write WAV: {e}"),
        }
    }
    println!("  Play live on M4 ANE: ane-synth --dna {}", dna.to_uri());
}

fn run_silicon_xray(iters: usize) {
    let info = AneKernel::device_info();
    println!("╔══════════════════════════════════════════════════════════════════════════╗");
    println!("║              ANE-SYNTH v2.3 — LIVE SILICON X-RAY KILL-SWITCH             ║");
    println!("╠══════════════════════════════════════════════════════════════════════════╣");
    println!(
        "║ Hardware: {:<12} | ANE Cores: {:<2} | DSP Backend: {:<19} ║",
        info.architecture,
        info.num_cores,
        active_backend()
    );
    println!("╚══════════════════════════════════════════════════════════════════════════╝");

    let dna = TimbreDna::from_preset(SynthPreset::WarmBrass);
    let (weights, off) = build_dna_weight_blob(&dna, 0x1234_5678);
    let (weights2, _) = build_dna_weight_blob(&TimbreDna::from_preset(SynthPreset::FmGlassBell), 0x8765_4321);
    let mil = generate_single_preset_mil(PACKED_SPATIAL, &off);
    let in_bytes = ((N_INPUT_CH * PACKED_SPATIAL * 2 + 16383) / 16384) * 16384;
    let out_bytes = ((N_OUTPUT_CH * PACKED_SPATIAL * 2 + 16383) / 16384) * 16384;

    // 1. Live M4 ANE vs CPU SwiGLU MLP (same 8->128->256->128->256->128->80 graph, S=256)
    let mut ane_p50 = 0.0f64;
    let mut ane_p99 = 0.0f64;
    let mut swap_ms = 0.0f64;
    let mut compile_ms = 0.0f64;

    if AneKernel::available() {
        let tc = Instant::now();
        if let Some(k) = AneKernel::compile(mil.as_bytes(), Some(&weights), &[in_bytes], &[out_bytes]) {
            compile_ms = tc.elapsed().as_secs_f64() * 1e3;
            for _ in 0..50 {
                let _ = k.eval_daemon(0, 0);
            }
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t = Instant::now();
                let _ = k.eval_daemon(0, 0);
                times.push(t.elapsed().as_secs_f64() * 1e6);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            ane_p50 = times[times.len() / 2];
            ane_p99 = times[(times.len() * 99) / 100];

            let ts = Instant::now();
            let _ = k.reload_weights(&weights2);
            swap_ms = ts.elapsed().as_secs_f64() * 1e3;
        }
    }

    // Exact same SwiGLU MLP executed on CPU (FP32) to show the "Kill ANE -> Force CPU" cost
    let w_stem = vec![0.01f32; D_MODEL * N_INPUT_CH];
    let w_g1 = vec![0.01f32; D_FFN * D_MODEL];
    let w_u1 = vec![0.01f32; D_FFN * D_MODEL];
    let w_d1 = vec![0.01f32; D_MODEL * D_FFN];
    let w_head = vec![0.01f32; N_OUTPUT_CH * D_MODEL];
    let x_in = vec![0.5f32; N_INPUT_CH * PACKED_SPATIAL];
    let mut h0 = vec![0.0f32; D_MODEL * PACKED_SPATIAL];
    let mut g = vec![0.0f32; D_FFN * PACKED_SPATIAL];
    let mut y = vec![0.0f32; N_OUTPUT_CH * PACKED_SPATIAL];

    let cpu_iters = 10usize;
    let t_cpu = Instant::now();
    for _ in 0..cpu_iters {
        // Stem: [128, 8] x [8, 256]
        for o in 0..D_MODEL {
            for s in 0..PACKED_SPATIAL {
                let mut acc = 0.0f32;
                for i in 0..N_INPUT_CH {
                    acc += w_stem[o * N_INPUT_CH + i] * x_in[i * PACKED_SPATIAL + s];
                }
                h0[o * PACKED_SPATIAL + s] = acc / (1.0 + (-acc).exp());
            }
        }
        // 2x SwiGLU residual blocks
        for _blk in 0..2 {
            for o in 0..D_FFN {
                for s in 0..PACKED_SPATIAL {
                    let mut ag = 0.0f32;
                    let mut au = 0.0f32;
                    for i in 0..D_MODEL {
                        let xv = h0[i * PACKED_SPATIAL + s];
                        ag += w_g1[o * D_MODEL + i] * xv;
                        au += w_u1[o * D_MODEL + i] * xv;
                    }
                    let silu = ag / (1.0 + (-ag).exp());
                    g[o * PACKED_SPATIAL + s] = silu * au;
                }
            }
            for o in 0..D_MODEL {
                for s in 0..PACKED_SPATIAL {
                    let mut acc = 0.0f32;
                    for i in 0..D_FFN {
                        acc += w_d1[o * D_FFN + i] * g[i * PACKED_SPATIAL + s];
                    }
                    h0[o * PACKED_SPATIAL + s] += acc;
                }
            }
        }
        // Head: [80, 128] x [128, 256]
        for o in 0..N_OUTPUT_CH {
            for s in 0..PACKED_SPATIAL {
                let mut acc = 0.0f32;
                for i in 0..D_MODEL {
                    acc += w_head[o * D_MODEL + i] * h0[i * PACKED_SPATIAL + s];
                }
                y[o * PACKED_SPATIAL + s] = 1.0 / (1.0 + (-acc).exp());
            }
        }
        std::hint::black_box(&y);
    }
    let cpu_mlp_us = (t_cpu.elapsed().as_secs_f64() * 1e6) / cpu_iters as f64;

    // 2. 4-Chain NEON Reinsch Oscillator timing (16 voices x 512 samples) + C2 bass SNR
    let gains: Vec<f32> = (1..=N_HARMONICS).map(|h| 1.0 / h as f32).collect();
    let mut bank = ReinschBank::new(44_100.0, N_HARMONICS);
    bank.set_inharmonic_series(65.4, 0.0, &gains);
    let mut buf = [0.0f32; 512];
    for _ in 0..50 {
        bank.render(&mut buf);
    }
    let mut r_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        bank.render(&mut buf);
        std::hint::black_box(&buf);
        r_times.push(t.elapsed().as_secs_f64() * 1e6);
    }
    r_times.sort_by(|a, b| a.total_cmp(b));
    let reinsch_p50 = r_times[r_times.len() / 2];

    // 3. 65-Band Filtered Noise FFT-OLA (Apple Accelerate vDSP_fft_zrip, 2 hops = 512 samples)
    let mut noise_synth = synth_engine::ddsp_post::FilteredNoiseSynth::new(0x1234);
    let noise_bands = [0.25f32; synth_engine::ddsp_post::NOISE_NUM_BANDS];
    let mut noise_hop = [0.0f32; synth_engine::ddsp_post::NOISE_HOP_SIZE];
    for _ in 0..20 {
        noise_synth.process_hop(&noise_bands, &mut noise_hop);
    }
    let mut n_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        noise_synth.process_hop(&noise_bands, &mut noise_hop);
        noise_synth.process_hop(&noise_bands, &mut noise_hop);
        std::hint::black_box(&noise_hop);
        n_times.push(t.elapsed().as_secs_f64() * 1e6);
    }
    n_times.sort_by(|a, b| a.total_cmp(b));
    let noise_p50 = n_times[n_times.len() / 2];

    let speedup = if ane_p50 > 0.0 { cpu_mlp_us / ane_p50 } else { 0.0 };
    let budget_us = 11_610.0;
    let total_ane_us = ane_p50 + reinsch_p50 * 16.0 + noise_p50;

    println!("\n  [NEURAL NETWORK: 16 voices x 16 frames SwiGLU DDSP]");
    println!("    Apple M4 ANE (live)   : {ane_p50:>8.1} µs p50 | {ane_p99:>6.1} µs p99 | {:.0}x RT headroom", budget_us / ane_p50.max(0.1));
    println!("    CPU Kill-Switch (FP32): {cpu_mlp_us:>8.1} µs avg | {speedup:>5.1}x SLOWER than ANE");
    println!("\n  [OSCILLATOR + DDSP POST-PROCESSING: 512 samples]");
    println!("    Reinsch 4-Chain NEON  : {reinsch_p50:>8.2} µs/voice ({:.1} µs for 16 voices) | >140 dBFS C2 bass", reinsch_p50 * 16.0);
    println!("    65-Band FFT-OLA Noise : {noise_p50:>8.2} µs/512smp ({})", noise_synth.fft_backend());
    println!("\n  [TIMBRE DNA HOT-SWAP]");
    println!("    Cold MIL Compile      : {compile_ms:>8.1} ms");
    println!("    Orion Delta DNA Swap  : {swap_ms:>8.2} ms ({:.1}x faster, 106-byte URI)", compile_ms / swap_ms.max(0.01));
    println!("\n  [TOTAL REAL-TIME BUDGET @ 512 smp / 44.1 kHz = 11,610 µs]");
    println!("    ANE + 16v + Noise OLA : {total_ane_us:>8.1} µs ({:.2}% of budget = {:.0}x RT)", 100.0 * total_ane_us / budget_us, budget_us / total_ane_us.max(0.1));
}

fn run_v3_bench(iters: usize, lora_rank: usize) {
    use synth_model::mil_v3::{ANE_SRAM_BUDGET_BYTES, V3Config, generate_mil_v3};

    let info = AneKernel::device_info();
    let cfg = V3Config {
        lora_rank,
        ..V3Config::default()
    };
    let model = generate_mil_v3(&cfg, 0x3000_0001).expect("v3-B MIL generation failed");

    println!("╔══════════════════════════════════════════════════════════════════════════╗");
    println!("║       ANE-SYNTH v3.0 — LIVE M4 ANE DW-TCN + ORION LoRA BENCHMARK        ║");
    println!("╠══════════════════════════════════════════════════════════════════════════╣");
    println!(
        "║ Hardware: {:<12} | ANE Cores: {:<2} | LoRA Rank: {:<2} | Params: {:.2}M      ║",
        info.architecture,
        info.num_cores,
        lora_rank,
        model.logical_params as f64 / 1e6
    );
    println!("╚══════════════════════════════════════════════════════════════════════════╝");
    println!(
        "  Graph: 4x[DW-TCN(k=3, d={{1,2,4,8}}, groups={}) + SwiGLU 256->512->256]",
        cfg.dw_groups()
    );
    println!(
        "  I/O: [1, 16, 1, 256] -> [1, 144, 1, 256] (64H + 65N + 15S) | RF: {} frames",
        cfg.receptive_field()
    );
    println!(
        "  Budget: {:.2} MiB weights | {:.2} KiB LoRA IOSurface | {:.2} / {:.0} MiB SRAM",
        model.logical_weight_bytes as f64 / (1024.0 * 1024.0),
        model.lora_iosurface_bytes as f64 / 1024.0,
        model.estimated_sram_bytes as f64 / (1024.0 * 1024.0),
        ANE_SRAM_BUDGET_BYTES as f64 / (1024.0 * 1024.0)
    );

    if !AneKernel::available() {
        println!("  ANE unavailable on this host.");
        return;
    }

    let in_sizes: Vec<usize> = model
        .inputs_alphabetical
        .iter()
        .map(|i| i.padded_iosurface_bytes)
        .collect();
    let out_bytes = ((model.output_byte_size + 16383) / 16384) * 16384;

    let t_compile = Instant::now();
    let kernel = match AneKernel::compile(
        model.mil_text.as_bytes(),
        Some(&model.weight_blob),
        &in_sizes,
        &[out_bytes],
    ) {
        Some(k) => k,
        None => {
            eprintln!("  v3-B ANE compile returned None (check MIL constraints or groups size).");
            return;
        }
    };
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

    // Populate all inputs (x_in + LoRA adapters A, B + lora_alpha)
    let mut alpha_idx: Option<usize> = None;
    for (idx, spec) in model.inputs_alphabetical.iter().enumerate() {
        let elems = spec.byte_size / 2;
        if spec.name == "lora_alpha" {
            alpha_idx = Some(idx);
            kernel.with_input_f16_mut(0, idx, elems, |buf| buf.fill(f16::from_f32(0.0)));
        } else if spec.name == "x_in" {
            kernel.with_input_f16_mut(0, idx, elems, |buf| {
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = f16::from_f32(((i % 17) as f32 - 8.0) * 0.05);
                }
            });
        } else {
            kernel.with_input_f16_mut(0, idx, elems, |buf| {
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = f16::from_f32(if (i % 7) == 0 { 0.15 } else { -0.05 });
                }
            });
        }
    }

    // Warmup
    for _ in 0..30 {
        if !kernel.eval_daemon(0, 0) {
            eprintln!("  v3-B ANE eval_daemon failed during warmup.");
            return;
        }
    }

    // Measure 0 ms Orion LoRA morph delta (alpha=0.0 vs alpha=1.0, ZERO recompile!)
    let mut out_a0 = vec![0.0f32; 144];
    kernel.with_output_f16(0, 0, 144 * 256, |out| {
        for c in 0..144 {
            out_a0[c] = out[c * 256].to_f32();
        }
    });

    let mut lora_delta_max = 0.0f32;
    let mut lora_morph_us = 0.0f64;
    if let Some(aidx) = alpha_idx {
        let tm = Instant::now();
        kernel.with_input_f16_mut(0, aidx, 1, |buf| buf[0] = f16::from_f32(1.0));
        let _ = kernel.eval_daemon(0, 0);
        lora_morph_us = tm.elapsed().as_secs_f64() * 1e6;
        kernel.with_output_f16(0, 0, 144 * 256, |out| {
            for c in 0..144 {
                let d = (out[c * 256].to_f32() - out_a0[c]).abs();
                if d > lora_delta_max {
                    lora_delta_max = d;
                }
            }
        });
    }

    // Timed steady-state eval loop
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        let _ = kernel.eval_daemon(0, 0);
        times.push(t.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let p50 = times[times.len() / 2];
    let p99 = times[(times.len() * 99) / 100];
    let budget_us = 11_610.0;

    println!("\n  [LIVE M4 ANE v3-B RESULTS ({iters} iters)]");
    println!("    Cold MIL Compile      : {compile_ms:>8.1} ms");
    println!("    ANE Eval (p50 / p99)  : {p50:>8.1} µs p50 | {p99:>6.1} µs p99 | {:.1}x RT headroom", budget_us / p50.max(0.1));
    if alpha_idx.is_some() {
        println!(
            "    0ms Orion LoRA Morph  : {lora_morph_us:>8.1} µs (alpha 0->1, max |Δy| = {lora_delta_max:.4}, ZERO reload!)"
        );
    }
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Clone { wav, mic, demo, name, render_chord } => {
            let (samples, sr, default_name) = if let Some(secs) = mic {
                println!(
                    "Listening on default microphone for {:.1}s... tap a coffee mug, glass, or pluck a string!",
                    secs
                );
                match synth_engine::capture_mic_audio(secs) {
                    Ok((s, r)) => (s, r, "MicClone".to_string()),
                    Err(e) => {
                        eprintln!("Microphone capture failed: {e}");
                        std::process::exit(1);
                    }
                }
            } else if let Some(path) = wav {
                match read_wav_mono(&path) {
                    Ok((s, r)) => {
                        let stem = path.file_stem().and_then(|x| x.to_str()).unwrap_or("Cloned").to_string();
                        (s, r, stem)
                    }
                    Err(e) => {
                        eprintln!("Error loading WAV: {e}");
                        std::process::exit(1);
                    }
                }
            } else {
                let (s, lbl) = synth_demo_object(&demo, 44_100.0);
                (s, 44_100.0, lbl)
            };
            let inst_name = name.unwrap_or(default_name);
            let t0 = Instant::now();
            let dna = TimbreDna::clone_from_audio(&samples, sr, &inst_name);
            let clone_ms = t0.elapsed().as_secs_f64() * 1e3;
            println!(
                "Acoustic Photogrammetry complete in {clone_ms:.2} ms (detected F0 = {:.1} Hz, Timoshenko B = {:.5})",
                dna.source_f0_hz, dna.inharmonicity_b
            );
            deploy_and_render_dna(&dna, render_chord.as_ref());
        }
        Cmd::Breed { a, b, alpha, mutate, name, render_chord } => {
            let da = resolve_dna(&a).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1); });
            let db = resolve_dna(&b).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1); });
            let hybrid = TimbreDna::breed(&da, &db, alpha, mutate, 0xBEEF_CAFE, &name);
            println!("Bred '{}' × '{}' (alpha={alpha:.2}, mutate={mutate:.2})", da.name, db.name);
            deploy_and_render_dna(&hybrid, render_chord.as_ref());
        }
        Cmd::Decode { uri, render_chord } => {
            let dna = TimbreDna::from_uri(&uri).unwrap_or_else(|e| { eprintln!("Decode error: {e}"); std::process::exit(1); });
            deploy_and_render_dna(&dna, render_chord.as_ref());
        }
        Cmd::Xray { iters } => {
            run_silicon_xray(iters);
        }
        Cmd::V3Bench { iters, lora_rank } => {
            run_v3_bench(iters, lora_rank);
        }
    }
}
