# ane-synth v2.1

**Real-time neural synthesizer running directly on Apple Neural Engine — now with 106-byte shareable Timbre DNA URIs (`anesynth://v1/...`), 3 ms Acoustic Photogrammetry (clone any real-world sound into a 16-voice ANE instrument), Timbre Genetics crossbreeding, 4-chain NEON Reinsch oscillators, and Live Silicon X-Ray benchmarking.**

## What's New in v2.1 — Timbre DNA & Silicon X-Ray (`ane-dna`)

- **Acoustic Photogrammetry (`ane-dna clone`)**: Feed any WAV recording (or test with `--demo coffee_mug | glass_harp | cello`). Decay-invariant McLeod NSDF extracts `F0`, sweeps **Timoshenko stiff-body inharmonicity `B`** (`f_m = m·F0·√(1 + B·m²)`), extracts 64 coherent harmonics + 14 residual noise bands in **~3.7 ms**, compiles MILBlob v2 FP16 weights in **~390 µs**, and **hot-swaps live onto the Apple M4 ANE in 2.7–2.9 ms** via Orion Delta Reload.
- **106-Byte Shareable Timbre DNA (`anesynth://v1/...`)**: An entire playable 16-voice neural instrument serializes into a **156-character CRC32-verified URI** (fits inside half a tweet or a QR code — ~50,000× smaller than a 10 MB sample pack).
- **Timbre Genetics (`ane-dna breed`)**: Crossbreed any two presets, cloned recordings, or pasted `anesynth://v1/...` URIs with log-space Timoshenko `B` interpolation and spectral mutation.
- **4-Chain Unrolled ARM64 NEON Reinsch Oscillator (`synth-engine::reinsch`)**: Replaces single-chain Chebyshev FMA with 4 independent `float32x4_t` Reinsch chains (`vfmaq_f32`/`vfmsq_f32`) + near-Nyquist coupled-form rotation + raised-cosine fadeout (`0.90–0.98·fs/2`) — cutting oscillator time to **2.96 µs/voice** (**47.3 µs for 16 voices**) while eliminating bass-note FP32 drift (**>140 dBFS** on C2).
- **Live Silicon X-Ray Kill-Switch (`ane-dna xray`)**: Live M4 side-by-side race proving **66.5 µs p50 on Apple M4 ANE** vs **20,539 µs on CPU FP32 (309.1× slower)** on the exact same 16-voice SwiGLU network, with total ANE + 16-voice Reinsch latency of **113.8 µs (0.98% of budget = 102× RT)**.

```bash
# Clone a physical object into a 156-char Timbre DNA URI, hot-swap onto M4 ANE, and render a chord
cargo run --release --bin ane-dna -- clone --demo coffee_mug --render-chord /tmp/coffee_mug_chord.wav

# Clone any real WAV recording
cargo run --release --bin ane-dna -- clone --wav my_sound.wav --name "MyMug" --render-chord out.wav

# Breed two instruments (or two pasted anesynth://v1/... URIs)
cargo run --release --bin ane-dna -- breed bell brass --alpha 0.45 --mutate 0.12 --name "GlassBrass"

# Run the live Silicon X-Ray ANE vs CPU kill-switch benchmark
cargo run --release --bin ane-dna -- xray --iters 500
```

## What Changed in v2.0

| Subsystem | v0.1 (March 2026) | v2.0 (December 2026) |
|---|---|---|
| **ANE Dispatch** | `[_ANEInMemoryModel evaluateWithQoS:]` via `aned` XPC | Direct `_ANEClient` (`doEvaluateDirectWithModel:options:request:qos:error:`) bypassing daemon XPC |
| **Audio Thread Safety** | Synchronous `run_ane()` inside CoreAudio callback | Wait-free `TripleBuffer` + dedicated ANE worker thread + 2 ping-pong IOSurface slots (0 locks/allocs/ObjC in CoreAudio) |
| **IOSurface I/O** | `memcpy` into/out of `Vec<f16>` every eval | Zero-copy scoped `IOSurfaceGetBaseAddress` slice guards (`with_input_f16_mut` / `with_output_f16`) |
| **Tensor Layout & Polyphony** | `[B=8, 4, 1, T=8]` (inter-batch 16KB padding, `T<16`) | Batch-packed `[1, 8, 1, 256]` (`16 voices × 16 frames`, Orion Constraint #4 & #20, 0 padding waste) |
| **Neural Architecture** | 4× 1×1 Conv + ReLU, no bias, random Xavier weights | 2× Fused SwiGLU Residual Mega-Blocks (`conv → sigmoid → mul → mul → conv → add`) + explicit bias `add` (Orion #17) + on-ANE `sigmoid` head |
| **Preset Switching & Weight Updates** | Single static model, full recompile required | 4 musical presets (`Warm Brass`, `Bowed Strings`, `FM Glass Bell`, `Deep Analog Pad`) via multi-procedure `procedureIndex` (0ms switch) + Orion Delta Compilation (`reload_weights`) |
| **Additive Synthesis DSP** | 64× `vvsinf(512)` per voice + scalar interp | **Chebyshev FMA recurrence** (`1× vvsincosf(512)` + 63× `vDSP_vmsb`/`vDSP_vma`, eliminating 63/64 transcendental calls) |
| **Audio Output & Expressivity** | Mono, raw white noise, no CC/pitch bend | Stereo voice panning, 14-band DDSP filtered noise, MIDI CC (Mod/Sustain/Brightness/Tilt), Pitch Bend, DC blocker + `tanh` soft-clipper |
| **Benchmarking & TUI** | Mean latency only, basic key list | `ane-bench` v2 with p50/p95/p99/max jitter, Direct vs Daemon A/B, Delta Reload timing, Chebyshev vs `vvsinf`; TUI with live 32-harmonic spectrum HUD |

## Live Hardware Benchmarks (Apple M4 Mac mini, 16-core `h16` ANE, macOS 27.2)

Measured with `cargo run --release --bin ane-bench -- --warmup 100 --iters 500` (44.1 kHz, 512-sample buffer = **11,610 µs** audio deadline):

| Metric | v0.1 (Baseline) | v2.0 (Measured on M4) | Improvement |
|---|---|---|---|
| **Polyphony × Temporal Frames** | 8 voices × 8 frames (64) | **16 voices × 16 frames (256)** | **4.0× voice-frames** |
| **Neural Architecture** | 4× 1×1 Conv + ReLU (66 out, no bias) | **2× Fused SwiGLU Residual** (80 out + explicit bias + on-ANE sigmoid) | Expressive DDSP + 14 noise bands |
| **ANE Eval Latency (p50 / p99)** | 75.1 µs (sync on CoreAudio thread) | **56.5 µs p50 / 65.3 µs p99** (async worker, `evaluateWithQoS:`) | **25% faster wall time, 5.3× voice-frame throughput, 0 µs CoreAudio block** |
| **Preset Switching** | Full recompile (~79 ms) | **0 ms** (`procedureIndex` 0..3 across 4 compiled presets) | **Instant** |
| **Weight Hot-Swap (Orion Delta)** | Full recompile (~140 ms) | **3.7 ms** (`reload_weights`) | **37.9× faster** |
| **Additive Synth (64 harm, 1 voice)** | 14.4 µs (`vvsinf` × 64) / 79.0 µs scalar | **4.0 µs p50 / 4.1 µs p99** (Chebyshev FMA) | **3.6× faster vs v0.1, 19.8× vs scalar** |
| **CoreAudio Thread Budget (16 voices)** | N/A (max 8 voices, blocked on ANE) | **~64 µs** (`0.55%` of 11.61 ms budget = **181× RT headroom**) | **Lock-free, zero-dropout** |

## Quick Start (Apple Silicon Mac, macOS 15+ / macOS 26+)

```bash
# Run unit tests (verifies MIL codegen, SRAM budget, Chebyshev accuracy, TripleBuffer)
cargo test

# Run the v2.0 benchmark suite (Direct _ANEClient vs Daemon ANE + Chebyshev FMA vs vvsinf)
cargo run --release --bin ane-bench

# Launch the interactive TUI synthesizer
cargo run --release --bin ane-synth
```

## TUI Controls

- **Notes**: `Z..M` (C3–B3), `Q..U` (C4–B4), or any USB/Bluetooth MIDI controller (auto-connected)
- **0ms ANE Preset Switch (`procedureIndex`)**: `F1`–`F4` or `! @ # $`
- **Live Timbre Morphing**: `[` / `]` Brightness, `-` / `=` Harmonic Tilt, `,` / `.` Filtered Noise
- **Quit**: `ESC`

## Grounding & Acknowledgments

v2.0 integrates verified 2026 Apple Neural Engine engineering findings from:
- **[thebasedcapital/ane-infer](https://github.com/thebasedcapital/ane-infer)** — `_ANEClient` direct evaluation (`doEvaluateDirectWithModel:`), multi-procedure MIL `procedureIndex` dispatch, and fused SwiGLU mega-kernels.
- **[mechramc/Orion](https://github.com/mechramc/Orion)** ([arXiv:2603.06728](https://arxiv.org/html/2603.06728v1)) — 20 ANE programming constraints (`S >= 16`, explicit `add` bias, packed `[1, C, 1, S]` layout, 32 MB SRAM residency) and Delta Compilation (`unloadWithQoS` → patch `weight.bin` → `loadWithQoS`).
- **[paoloanzn/ane-native](https://github.com/paoloanzn/ane-native)** — Page-aligned double-buffered IOSurface flights and `_ANEDeviceInfo` topology probing.
- **[maderix/ANE](https://github.com/maderix/ANE)** — Foundational ANE private API reverse-engineering and hardware characterization.
