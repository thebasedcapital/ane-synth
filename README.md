# ane-synth v3.2

**Real-time neural synthesizer running directly on Apple Neural Engine — featuring a live M4-verified 1.62M-parameter `v3-B` `4×[DW-TCN(k=3, d={1,2,4,8}) + SwiGLU]` temporal graph with 0 ms Orion LoRA Adapter-as-Input continuous timbre morphing (`289.9 µs p50` = `40× RT`), macOS Real-Time Audio Workgroup scheduling (`THREAD_TIME_CONSTRAINT_POLICY` → `os_workgroup_join` + `SYNC_POLICY_FIXED_PRIORITY` Mach semaphore), MIDI 2.0 / MPE + Scala `.scl` microtonal LUT + `0xF8` Clock PLL, CLAP/VST3/AUv2/AUv3 DAW plugin wrapper (`plugins/ane-synth-plugin`), MLX FP32→FP16 QAT training + MILBlob v2 `.anesynth` bundle pipeline (`train/` + `schema/`), 120 Hz raw `CAMetalLayer` 64-harmonic 3D waterfall + zero-lag XY morph pad GUI (`gui/`), Split CI (`macos-15` + bare-metal M4 ANE canary), live microphone Acoustic Photogrammetry (`--mic`), 106-byte shareable Timbre DNA URIs (`anesynth://v1/...`), 4-chain NEON Reinsch oscillators, 65-band Apple `vDSP` FFT-OLA noise + Type-III IDCT transients, a live Silicon X-Ray ANE-vs-CPU Kill-Switch (`K`), and deterministic offline Audio QA (`ane-render` + RTSan).**

## What's New in v3.2 — macOS RT Workgroups, MIDI 2.0 / MPE & CLAP/VST3/AUv2/AUv3 DAW Plugin

- **Real-Time Audio Workgroup Scheduler (`synth_engine::rt_scheduler`)**:
  - Enforces strict **`THREAD_TIME_CONSTRAINT_POLICY` → `os_workgroup_join`** (`kAudioDevicePropertyIOThreadOSWorkgroup`) ordering at compile time via an unforgeable `RtTimeConstraintApplied` proof token.
  - **`SYNC_POLICY_FIXED_PRIORITY` Mach Semaphore** (`MachSemaphore` / `RtSignal`) for zero-lock, zero-alloc CoreAudio RT-to-ANE wakeups.
  - **Dynamic Host-Buffer Decoupling (`32..=512`)** over a cache-line-padded 4096-frame `SpscStereoRing` handling non-power-of-two AirPods buffers against ANE hops (`H = 256` @ 44.1/48 kHz, `H = 512` @ 96 kHz) with ~450 µs prefetch.
  - **Sample-Accurate MIDI Sub-Buffer Splitting** (zero-alloc) + **Lock-Free 4-Voice 3 ms Raised-Cosine Dying/Fadeout Pool** for click-free voice stealing.
- **MIDI 2.0, MPE, Microtonal Tuning & Clock PLL (`synth_engine::midi2_mpe`)**:
  - Lock-free 1024-slot UMP SPSC ring buffer + MIDI 2.0 `MT=0x4` decoder (16-bit velocity, 32-bit per-note pitch bend, `Pitch 7.9`, `Pitch 7.25`).
  - MPE Lower/Upper Zone state machine (RPN 6 MCM, ±48 st member bend, CC74 slide, Channel Pressure Z, strict NoteOn state reset).
  - Scala `.scl` parser → lock-free 128-entry `AtomicTuningLut` + ODDSound `MtsEspClientHook` (channel `None` in MPE mode) + `0xF8` 24-PPQN MIDI Clock PLL.
  - 16-channel `[1, 16, 1, 256]` FP16 ANE control tensor packer splitting `base_pitch` (`ch 0`) and `bend_offset` (`ch 1`) to preserve sub-cent FP16 precision (`< 0.0001 st` error on 1-cent offsets).
- **CLAP / VST3 / AUv2 (`Ane2`) / AUv3 (`Ane3`) DAW Plugin (`plugins/ane-synth-plugin/`)**:
  - Dual `AneBackend` trait separating unsandboxed Developer ID `PrivateAneBackend` (runtime `dlopen` probe) from sandbox-safe `CoreMlBackend` (`.mlmodelc` + `MLComputeUnitsCPUAndNeuralEngine` + `MLState` for AUv3 / Mac App Store), with distinct `Ane2` / `Ane3` `Info.plist` + entitlements templates and `scripts/package_plugins.sh`.

## What's New in v3.1 — MLX Training & MILBlob v2 Exporter, `.anesynth` Bundle Schema, 120 Hz Metal GUI & Split CI

- **MLX Training & MILBlob v2 Exporter (`train/train_mlx.py`, `train/export_milblob.py`, `schema/anesynth_bundle.schema.json`)**:
  - **MILBlob v2 binary writer/reader** matching our M4-verified `0xDEADBEEF` 64-byte chunk header + 64-byte file header format, with self-testing roundtrip (`python3 train/export_milblob.py --self-test`).
  - **MLX FP32 Multi-Resolution STFT training pipeline** with OrchideaSOL `Needed digital retuning == TRUE` dataset filtering, final-15% STE FP16 clamp (`[-1e4, 1e4]`) QAT, and JSON Schema Draft 2020-12 `.anesynth` bundle export (`python3 train/train_mlx.py --dry-check`).
- **120 Hz Native Metal / SwiftUI GUI (`gui/WaterfallRenderer.metal`, `gui/AneSynthView.swift`)**:
  - **64-Harmonic 3D GPU Ring-Buffer Waterfall** (zero index buffer, Apple Silicon TBDR friendly) + **Zero-Lag XY Timbre Morph Pad** rendered via raw `CAMetalLayer` (`maximumDrawableCount = 2`), 120 Hz `CADisplayLink`, and immediate `NSEvent` draw.
  - **Rootless Apple Silicon ANE Telemetry HUD** streaming live `AppleCLPC` ANE power via `macmon pipe -i 250`.
- **Split CI Workflow (`.github/workflows/ci.yml`)**:
  - Hosted `macos-15` runner executes `cargo test --workspace`, deterministic `ane-render` Audio QA, and Python MLX/MILBlob/schema checks.
  - Optional `self-hosted` bare-metal Apple Silicon M4 job runs the live ANE `v3-bench` canary.

```bash
# Verify MILBlob v2 binary roundtrip & MLX training/bundle dry-check
python3 train/export_milblob.py --self-test
python3 train/train_mlx.py --dry-check
```

## What's New in v3.0 — Voice-Isolated DW-TCN (`mil_v3`) + 0 ms Orion LoRA on Live M4 ANE

- **`synth_model::mil_v3` (`4×[DW-TCN(k=3, dilations={1,2,4,8}) + SwiGLU 256→512→256]`)**:
  - **1.62M logical parameters** (**3.08 MiB** FP16 weights, **4.42 / 32 MiB** peak SRAM) mapping `[1, 16, 1, 256] → [1, 144, 1, 256]` (64 harmonics + 65 noise bands + 15 scalars including Timoshenko `B` and unison detune `Δf`).
  - **Strict Voice Isolation (`groups = 16 × 256 = 4096`)**: Reshapes `[1, C, 1, 256] → [1, 16·C, 1, 16]` with causal left-padding (`[0, 0, 2d, 0]`) so 31-frame dilated temporal convolutions never bleed across polyphonic voices.
  - **0 ms Orion LoRA Adapter-as-Input (`Y = XW + α(XA)B`)**: Passes 5 low-rank `r = 8` adapters (`4× SwiGLU down + head`, **54.25 KiB** total) + `lora_alpha` as alphabetically sorted fp16 IOSurface inputs (Orion Constraint #19) for continuous real-time timbre morphing with **zero recompile and zero weight reload**.

### Live M4 ANE v3.0 Hardware Measurements (`ane-dna v3-bench --iters 200`)

| Configuration | Cold Compile | M4 ANE p50 | M4 ANE p99 | RT Headroom (11,610 µs) | Notes |
|---|---:|---:|---:|---:|---|
| **`v3-B` DW-TCN (`lora_rank = 0`)** | 194.8 ms | **231.7 µs** | **262.6 µs** | **50.1× RT** | 1.62M params, 4.37 MiB SRAM |
| **`v3-B` DW-TCN + Orion LoRA (`r = 8`)** | 219.1 ms | **289.9 µs** | **331.8 µs** | **40.0× RT** | +58.2 µs for 12-IOSurface live LoRA; 0 ms reload (`α: 0→1` in 310.7 µs) |

```bash
# Live-compile & benchmark v3-B (1.62M DW-TCN + 0ms Orion LoRA) on your Apple Silicon ANE
cargo run --release --bin ane-dna -- v3-bench --iters 200 --lora-rank 8
cargo run --release --bin ane-dna -- v3-bench --iters 200 --lora-rank 0
```

## What's New in v2.3 — Studio DDSP Post-Processing, Live Stiff-Body Reinsch & ANE Keep-Alive

- **`synth_engine::ddsp_post` (`vDSP_fft_zrip` 65-Band FFT-OLA Noise + FP32 `exp_sigmoid` + IDCT Transients)**:
  - **65-Band Filtered Noise (512-pt FFT-OLA)** via Apple Accelerate `vDSP_fft_zrip` (`realp[0]=DC`, `imagp[0]=Nyquist`, `1/(2N)` scaling) runs in **2.17 µs per 512 samples** on M4 (measured live).
  - **CPU FP32 `exp_sigmoid`** from raw IEEE 754 binary16 (`u16`) ANE logits eliminates the `6.1e-5` FP16 underflow buzz floor.
  - **Velocity-Conditioned 24 ms Type-III IDCT Note-On Transient Burst** pre-allocated per voice (0 audio-thread allocations) for crisp physical attacks.
- **Live Stiff-Body Timoshenko `B` Reinsch Routing in `SynthEngine`**: When a cloned `TimbreDna` (`B > 0`) is hot-swapped onto the ANE, active voices automatically route through per-voice **4-Chain ARM64 NEON Reinsch** oscillators (`f_m = m·F0·√(1 + B·m²)`), keeping full **ANE + 16-voice Reinsch + 65-Band FFT-OLA** at **117.2 µs (1.01% of budget = 99× RT)**.
- **Sub-Second ANE Idle Keep-Alive Pulse**: Fires a 66 µs keep-alive pulse every 400 ms of silence so macOS never drops the M4 ANE into `ANE_POWER_STATE_ALL_OFF` (~260 ms cold re-wake stall between phrases).

## What's New in v2.2 — Live Mic Cloning, Interactive Silicon X-Ray & Audio QA

- **Live Microphone Cloning (`ane-dna clone --mic 2.0` / `ane-synth --mic` / `/` in TUI)**: Record any physical object (tap a coffee mug, flick a wine glass, pluck a string) from your Mac's microphone → auto-snaps to the loudest acoustic transient → runs McLeod NSDF + Timoshenko `B` Acoustic Photogrammetry → serializes a **106-byte / 156-char `anesynth://v1/...` URI** → **hot-swaps live onto the M4 ANE in ~2.6 ms** via Orion Delta Reload!
- **Interactive Silicon X-Ray Kill-Switch (`K` key in `ane-synth`)**: While holding a chord, press `K` to kill the ANE and force the exact same 16-voice SwiGLU neural graph onto the CPU — watch the live color-coded telemetry jump from **~67 µs (green, 172× RT)** to **~20,600 µs (red, XRUNs)** and back in real time.
- **Deterministic Offline Renderer & Audio QA (`crates/ane-render` + `scripts/run_rtsan.sh`)**: Renders Standard MIDI Files (SMF 0/1) or JSON note sequences (with optional `--dna <URI|preset>`) to 32-bit IEEE float WAV + JSON telemetry (Blackman-Harris THD/SNR, DC offset, max click delta, voice steals, NaN/Inf/denormal guards, and byte-verified SHA-256), plus an LLVM ≥ 20 RealtimeSanitizer runner (`scripts/run_rtsan.sh`).

```bash
# 1. Tap a coffee mug into your Mac mic -> instant playable 16-voice ANE instrument!
cargo run --release --bin ane-synth -- --mic 2.0

# 2. Or clone from mic / WAV / demo into a 106-byte shareable URI
cargo run --release --bin ane-dna -- clone --mic 2.0 --name "MyMug" --render-chord /tmp/my_mug.wav
cargo run --release --bin ane-dna -- clone --demo coffee_mug --render-chord /tmp/coffee_mug_chord.wav

# 3. Boot the live TUI directly into any pasted 106-byte Timbre DNA URI
cargo run --release --bin ane-synth -- --dna "anesynth://v1/..."

# 4. Breed two instruments (or two pasted anesynth://v1/... URIs)
cargo run --release --bin ane-dna -- breed bell brass --alpha 0.45 --mutate 0.12 --name "GlassBrass"

# 5. Run the live Silicon X-Ray ANE vs CPU kill-switch benchmark
cargo run --release --bin ane-dna -- xray --iters 500

# 6. Deterministic offline render + Audio QA telemetry (MIDI or JSON + optional Timbre DNA)
cargo run --release --bin ane-render -- -i sequence.mid -o out.wav --dna bell
```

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
- **Silicon X-Ray Kill-Switch**: `K` (live toggle between Apple M4 ANE and CPU FP32 SwiGLU)
- **Live Mic Clone**: `/` or `Shift+R` (records 1.5s from mic → clones 106-byte DNA → Orion hot-swap)
- **Live Timbre Morphing**: `[` / `]` Brightness, `-` / `=` Harmonic Tilt, `,` / `.` Filtered Noise
- **Quit**: `ESC`

## Grounding & Acknowledgments

v2.0 integrates verified 2026 Apple Neural Engine engineering findings from:
- **[thebasedcapital/ane-infer](https://github.com/thebasedcapital/ane-infer)** — `_ANEClient` direct evaluation (`doEvaluateDirectWithModel:`), multi-procedure MIL `procedureIndex` dispatch, and fused SwiGLU mega-kernels.
- **[mechramc/Orion](https://github.com/mechramc/Orion)** ([arXiv:2603.06728](https://arxiv.org/html/2603.06728v1)) — 20 ANE programming constraints (`S >= 16`, explicit `add` bias, packed `[1, C, 1, S]` layout, 32 MB SRAM residency) and Delta Compilation (`unloadWithQoS` → patch `weight.bin` → `loadWithQoS`).
- **[paoloanzn/ane-native](https://github.com/paoloanzn/ane-native)** — Page-aligned double-buffered IOSurface flights and `_ANEDeviceInfo` topology probing.
- **[maderix/ANE](https://github.com/maderix/ANE)** — Foundational ANE private API reverse-engineering and hardware characterization.
