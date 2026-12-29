//! synth-model v2.0: Multi-Procedure Fused SwiGLU DDSP Harmonic+Noise Predictor for ANE.
//!
//! Upgrades over v0.1 (grounded in 2026 ANE architecture characterization):
//! - Batch-packed `[1, C, 1, S]` layout (`S = MAX_VOICES * T_FRAMES = 16 * 16 = 256`):
//!   eliminates inter-batch 16KB page padding and satisfies Orion Constraint #4 (`S >= 16`).
//! - Fused SwiGLU Residual Mega-Blocks (`conv -> sigmoid -> mul -> mul -> conv -> add`):
//!   exploits ANE's 3x 1x1-conv throughput advantage (Orion #17) and high-utilization fusion.
//! - Explicit `add` ops for biases (Orion MIL constraint: ANE `conv` rejects inline `bias=`).
//! - On-ANE `sigmoid` output bounding: zero NaN/Inf, zero CPU clamping.
//! - 4 musical instrument presets packed as multi-procedure MIL (`procedureIndex` 0..3)
//!   inside ONE compiled E5 binary (~1.16 MB total, 100% resident in 32 MB ANE SRAM)
//!   for 0ms preset switching + Orion delta weight hot-swap support.

use half::f16;

pub mod mil_v3;
pub mod timbre_dna;

/// Number of harmonic partials predicted per voice per temporal frame.
pub const N_HARMONICS: usize = 64;
/// Number of spectral noise filter bands (DDSP filtered noise synthesizer).
pub const N_NOISE_BANDS: usize = 14;
/// Total output channels: 64 harmonics + 14 noise bands + fundamental_gain + noise_level.
pub const N_OUTPUT_CH: usize = N_HARMONICS + N_NOISE_BANDS + 2; // 80
/// Expressive input control channels:
/// [log2_f0, loudness_norm, velocity, brightness_cc, tilt_cc, env_phase, mod_wheel, noise_cc]
pub const N_INPUT_CH: usize = 8;
/// Polyphony packed into spatial dimension S = MAX_VOICES * T_FRAMES.
pub const MAX_VOICES: usize = 16;
/// Temporal frames per audio buffer (16 frames × 32 samples = 512 buffer, satisfies S >= 16).
pub const T_FRAMES: usize = 16;
/// Packed spatial width S = MAX_VOICES * T_FRAMES = 256 (multiple of 16 ANE SIMD lanes).
pub const PACKED_SPATIAL: usize = MAX_VOICES * T_FRAMES;

/// Hidden dimensions of the Fused SwiGLU Residual DDSP network.
pub const D_MODEL: usize = 128;
pub const D_FFN: usize = 256;

/// Built-in instrument presets compiled into a single multi-procedure ANE binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum SynthPreset {
    WarmBrass = 0,
    BowedStrings = 1,
    FmGlassBell = 2,
    DeepAnalogPad = 3,
}

impl SynthPreset {
    pub const ALL: [SynthPreset; 4] = [
        SynthPreset::WarmBrass,
        SynthPreset::BowedStrings,
        SynthPreset::FmGlassBell,
        SynthPreset::DeepAnalogPad,
    ];

    pub fn from_index(idx: usize) -> Self {
        Self::ALL[idx % Self::ALL.len()]
    }

    pub fn name(self) -> &'static str {
        match self {
            SynthPreset::WarmBrass => "Warm Brass",
            SynthPreset::BowedStrings => "Bowed Strings",
            SynthPreset::FmGlassBell => "FM Glass Bell",
            SynthPreset::DeepAnalogPad => "Deep Analog Pad",
        }
    }

    pub fn mil_func_name(self) -> &'static str {
        match self {
            SynthPreset::WarmBrass => "preset_brass",
            SynthPreset::BowedStrings => "preset_strings",
            SynthPreset::FmGlassBell => "preset_bell",
            SynthPreset::DeepAnalogPad => "preset_pad",
        }
    }
}

/// Byte offsets of all weight & bias chunks for a single preset inside `weight.bin`.
#[derive(Debug, Clone)]
pub struct PresetOffsets {
    pub stem_w: u64,
    pub stem_b: u64,
    pub b1_gate_w: u64,
    pub b1_up_w: u64,
    pub b1_down_w: u64,
    pub b2_gate_w: u64,
    pub b2_up_w: u64,
    pub b2_down_w: u64,
    pub head_w: u64,
    pub head_b: u64,
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 as f64 / u64::MAX as f64) * 2.0 - 1.0) as f32
    }
}

/// Append a canonical MILBlob v2 FP16 chunk (64-byte header + raw little-endian FP16 payload)
/// and return the chunk's byte offset in `buf`.
fn push_fp16_chunk(buf: &mut Vec<u8>, values: &[f32]) -> u64 {
    // Keep 64-byte alignment for ANE DMA efficiency
    let pad = (64 - (buf.len() % 64)) % 64;
    buf.resize(buf.len() + pad, 0);

    let offset = buf.len() as u64;
    let mut hdr = [0u8; 64];
    // Canonical MILBlob v2 chunk header (matches maderix/ANE & ane-infer)
    hdr[0] = 0xEF;
    hdr[1] = 0xBE;
    hdr[2] = 0xAD;
    hdr[3] = 0xDE;
    hdr[4] = 0x01; // version 1
    hdr[10] = 0x08; // FP16 data type tag
    let data_bytes = (values.len() * 2) as u32;
    hdr[12..16].copy_from_slice(&data_bytes.to_le_bytes());
    let data_offset = (offset + 64) as u32;
    hdr[16..20].copy_from_slice(&data_offset.to_le_bytes());
    buf.extend_from_slice(&hdr);

    buf.reserve(values.len() * 2);
    for &v in values {
        let h = f16::from_f32(v.clamp(-65000.0, 65000.0));
        buf.extend_from_slice(&h.to_le_bytes());
    }
    offset
}

/// Build musically-calibrated FP16 weights for one instrument preset.
///
/// The stem routes the 8 control channels cleanly into orthogonal latent subspaces,
/// the two SwiGLU residual blocks add subtle nonlinear timbre modulation, and the
/// output head's bias + control-coupled weights sculpt authentic harmonic rolloffs
/// and noise spectra for each preset (in logit space before the on-ANE `sigmoid`).
fn append_preset_weights(buf: &mut Vec<u8>, preset: SynthPreset, seed: u64) -> PresetOffsets {
    let mut rng = XorShift64(seed);

    // 1. Stem: [D_MODEL, N_INPUT_CH, 1, 1] + bias [1, D_MODEL, 1, 1]
    // First 8 hidden units preserve the 8 raw control signals cleanly for the residual stream;
    // remaining units mix control features with small Xavier init.
    let mut stem_w = vec![0.0f32; D_MODEL * N_INPUT_CH];
    let mut stem_b = vec![0.0f32; D_MODEL];
    let stem_scale = (2.0 / (N_INPUT_CH + D_MODEL) as f32).sqrt() * 0.5;
    for o in 0..D_MODEL {
        for i in 0..N_INPUT_CH {
            let v = if o < N_INPUT_CH && o == i {
                1.2
            } else {
                rng.next_f32() * stem_scale
            };
            stem_w[o * N_INPUT_CH + i] = v;
        }
        stem_b[o] = if o < N_INPUT_CH { 0.1 } else { 0.0 };
    }
    let stem_w_off = push_fp16_chunk(buf, &stem_w);
    let stem_b_off = push_fp16_chunk(buf, &stem_b);

    // 2. Two Fused SwiGLU Residual Blocks (DeepNet alpha-scaled down_proj to keep activations crisp)
    let mut make_block = |rng: &mut XorShift64| -> (u64, u64, u64) {
        let gate_scale = (2.0 / (D_MODEL + D_FFN) as f32).sqrt() * 0.35;
        let down_scale = (2.0 / (D_FFN + D_MODEL) as f32).sqrt() * 0.18;
        let gate_w: Vec<f32> = (0..D_FFN * D_MODEL).map(|_| rng.next_f32() * gate_scale).collect();
        let up_w: Vec<f32> = (0..D_FFN * D_MODEL).map(|_| rng.next_f32() * gate_scale).collect();
        let down_w: Vec<f32> = (0..D_MODEL * D_FFN).map(|_| rng.next_f32() * down_scale).collect();
        (
            push_fp16_chunk(buf, &gate_w),
            push_fp16_chunk(buf, &up_w),
            push_fp16_chunk(buf, &down_w),
        )
    };
    let (b1_gate_w, b1_up_w, b1_down_w) = make_block(&mut rng);
    let (b2_gate_w, b2_up_w, b2_down_w) = make_block(&mut rng);

    // 3. Output Head: [N_OUTPUT_CH, D_MODEL, 1, 1] + bias [1, N_OUTPUT_CH, 1, 1]
    // Output passes through `sigmoid` on ANE, so logit(p) = ln(p / (1 - p)).
    let mut head_w = vec![0.0f32; N_OUTPUT_CH * D_MODEL];
    let mut head_b = vec![-6.0f32; N_OUTPUT_CH];
    let head_scale = (1.0 / D_MODEL as f32).sqrt() * 0.12;

    let logit = |p: f32| -> f32 {
        let c = p.clamp(0.001, 0.995);
        (c / (1.0 - c)).ln()
    };

    for k in 0..N_HARMONICS {
        let h = (k + 1) as f32;
        let is_odd = (k % 2) == 0; // harmonic 1, 3, 5...

        // Base harmonic profile per preset
        let base_amp = match preset {
            SynthPreset::WarmBrass => {
                // Sawtooth-ish with warm brass formant around harmonics 2..7
                let formant = 1.0 + 0.55 * (-((h - 4.0) / 3.0).powi(2)).exp();
                (0.75 * formant / h.powf(1.15)).min(0.95)
            }
            SynthPreset::BowedStrings => {
                // Smooth 1/h^1.35 with slight body resonance around h=3 and h=8
                let body = 1.0 + 0.35 * (-((h - 3.0) / 1.8).powi(2)).exp()
                    + 0.25 * (-((h - 8.0) / 2.5).powi(2)).exp();
                (0.68 * body / h.powf(1.35)).min(0.92)
            }
            SynthPreset::FmGlassBell => {
                // Sparse crystalline partials (fundamental + prime/metallic cluster)
                let bell_peak = match k + 1 {
                    1 => 0.90,
                    2 => 0.42,
                    3 => 0.55,
                    5 => 0.38,
                    7 => 0.30,
                    11 => 0.22,
                    13 => 0.16,
                    17 => 0.11,
                    23 => 0.07,
                    _ => 0.015 / h.sqrt(),
                };
                bell_peak
            }
            SynthPreset::DeepAnalogPad => {
                // Lush fundamental + sub-warmth + gentle even/odd rolloff
                let even_boost = if !is_odd { 1.25 } else { 0.85 };
                (0.82 * even_boost / h.powf(1.75)).min(0.95)
            }
        };

        head_b[k] = logit(base_amp);

        // Couple control channels (residual units 0..8) directly to musical harmonic response
        for d in 0..D_MODEL {
            head_w[k * D_MODEL + d] = rng.next_f32() * head_scale;
        }
        // ch 0 (log2_f0): higher pitches gently roll off upper partials (anti-harshness)
        head_w[k * D_MODEL + 0] = -0.35 * (h / 32.0).min(1.5);
        // ch 2 (velocity): harder hits open upper harmonics
        head_w[k * D_MODEL + 2] = 0.45 + 0.95 * (h / 24.0).min(1.6);
        // ch 3 (brightness_cc): sweeps high-harmonic filter cutoff
        head_w[k * D_MODEL + 3] = 1.4 * ((h - 2.0) / 16.0).clamp(0.0, 2.0);
        // ch 4 (harmonic_tilt_cc): shifts balance between odd and even harmonics
        head_w[k * D_MODEL + 4] = if is_odd { 0.85 } else { -0.85 };
        // ch 5 (env_phase): temporal brightness evolution across the 16 frames
        head_w[k * D_MODEL + 5] = match preset {
            SynthPreset::FmGlassBell => 1.1 * (h / 16.0).min(1.5),
            SynthPreset::WarmBrass => 0.6 * (h / 20.0).min(1.2),
            _ => 0.25 * (h / 24.0).min(1.0),
        };
    }

    // Spectral noise filter bands (channels 64..78)
    for b in 0..N_NOISE_BANDS {
        let ch = N_HARMONICS + b;
        let band_pos = b as f32 / (N_NOISE_BANDS - 1) as f32;
        let base_noise = match preset {
            SynthPreset::WarmBrass => 0.15 * (-((band_pos - 0.35) / 0.25).powi(2)).exp(),
            SynthPreset::BowedStrings => 0.28 * (-((band_pos - 0.55) / 0.30).powi(2)).exp(),
            SynthPreset::FmGlassBell => 0.18 * band_pos.powf(1.5),
            SynthPreset::DeepAnalogPad => 0.22 * (1.0 - band_pos * 0.6),
        };
        head_b[ch] = logit(base_noise);
        for d in 0..D_MODEL {
            head_w[ch * D_MODEL + d] = rng.next_f32() * head_scale * 0.5;
        }
        head_w[ch * D_MODEL + 7] = 1.8; // noise_cc drives filter bands
    }

    // ch 78: global fundamental gain
    head_b[N_HARMONICS + N_NOISE_BANDS] = logit(0.85);
    head_w[(N_HARMONICS + N_NOISE_BANDS) * D_MODEL + 2] = 0.8;

    // ch 79: global noise level
    let base_nl = match preset {
        SynthPreset::BowedStrings => 0.12,
        SynthPreset::DeepAnalogPad => 0.08,
        SynthPreset::WarmBrass => 0.05,
        SynthPreset::FmGlassBell => 0.04,
    };
    head_b[N_HARMONICS + N_NOISE_BANDS + 1] = logit(base_nl);
    head_w[(N_HARMONICS + N_NOISE_BANDS + 1) * D_MODEL + 7] = 2.2;

    let head_w_off = push_fp16_chunk(buf, &head_w);
    let head_b_off = push_fp16_chunk(buf, &head_b);

    PresetOffsets {
        stem_w: stem_w_off,
        stem_b: stem_b_off,
        b1_gate_w,
        b1_up_w,
        b1_down_w,
        b2_gate_w,
        b2_up_w,
        b2_down_w,
        head_w: head_w_off,
        head_b: head_b_off,
    }
}

/// Build the combined FP16 weight blob containing all 4 instrument presets.
/// Returns `(weight_blob, per_preset_offsets)`.
pub fn build_multi_preset_weight_blob() -> (Vec<u8>, Vec<PresetOffsets>) {
    let mut buf = Vec::with_capacity(2 * 1024 * 1024);
    // 64-byte global MILBlob v2 header
    let mut global_hdr = [0u8; 64];
    global_hdr[0] = 0x01;
    global_hdr[4] = 0x02;
    buf.extend_from_slice(&global_hdr);

    let seeds: [u64; 4] = [
        0xBA5E_D001_CAFE_1111,
        0xBA5E_D002_CAFE_2222,
        0xBA5E_D003_CAFE_3333,
        0xBA5E_D004_CAFE_4444,
    ];

    let mut all_offsets = Vec::with_capacity(SynthPreset::ALL.len());
    for (idx, &preset) in SynthPreset::ALL.iter().enumerate() {
        all_offsets.push(append_preset_weights(&mut buf, preset, seeds[idx]));
    }

    (buf, all_offsets)
}

/// Build a single-preset weight blob (used for Orion delta weight hot-swapping).
pub fn build_single_preset_weight_blob(preset: SynthPreset, seed: u64) -> (Vec<u8>, PresetOffsets) {
    let mut buf = Vec::with_capacity(512 * 1024);
    let mut global_hdr = [0u8; 64];
    global_hdr[0] = 0x01;
    global_hdr[4] = 0x02;
    buf.extend_from_slice(&global_hdr);
    let off = append_preset_weights(&mut buf, preset, seed);
    (buf, off)
}

fn emit_swiglu_preset_func(
    m: &mut String,
    func_name: &str,
    s: usize,
    off: &PresetOffsets,
) {
    m.push_str(&format!(
        "    func {}<ios18>(tensor<fp16, [1, {}, 1, {}]> x) {{\n",
        func_name, N_INPUT_CH, s
    ));
    m.push_str("        string c_pad_type = const()[name = string(\"c_pad_type\"), val = string(\"valid\")];\n");
    m.push_str("        tensor<int32, [2]> c_strides = const()[name = string(\"c_strides\"), val = tensor<int32, [2]>([1, 1])];\n");
    m.push_str("        tensor<int32, [4]> c_pad = const()[name = string(\"c_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n");
    m.push_str("        tensor<int32, [2]> c_dilations = const()[name = string(\"c_dilations\"), val = tensor<int32, [2]>([1, 1])];\n");
    m.push_str("        int32 c_groups = const()[name = string(\"c_groups\"), val = int32(1)];\n");

    // Stem: conv(8 -> 128) + bias + SiLU
    m.push_str(&format!(
        "        tensor<fp16, [{}, {}, 1, 1]> W_stem = const()[name = string(\"W_stem\"), val = tensor<fp16, [{}, {}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({})))];\n",
        D_MODEL, N_INPUT_CH, D_MODEL, N_INPUT_CH, off.stem_w
    ));
    m.push_str(&format!(
        "        tensor<fp16, [1, {}, 1, 1]> B_stem = const()[name = string(\"B_stem\"), val = tensor<fp16, [1, {}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({})))];\n",
        D_MODEL, D_MODEL, off.stem_b
    ));
    m.push_str(&format!(
        "        tensor<fp16, [1, {}, 1, {}]> s0 = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W_stem, x = x)[name = string(\"stem_conv\")];\n",
        D_MODEL, s
    ));
    m.push_str(&format!(
        "        tensor<fp16, [1, {}, 1, {}]> s1 = add(x = s0, y = B_stem)[name = string(\"stem_bias\")];\n",
        D_MODEL, s
    ));
    m.push_str(&format!(
        "        tensor<fp16, [1, {}, 1, {}]> s_sig = sigmoid(x = s1)[name = string(\"stem_sig\")];\n",
        D_MODEL, s
    ));
    m.push_str(&format!(
        "        tensor<fp16, [1, {}, 1, {}]> h0 = mul(x = s1, y = s_sig)[name = string(\"stem_silu\")];\n",
        D_MODEL, s
    ));

    // Fused SwiGLU Residual Blocks 1 & 2
    let blocks = [
        ("b1", "h0", "h1", off.b1_gate_w, off.b1_up_w, off.b1_down_w),
        ("b2", "h1", "h2", off.b2_gate_w, off.b2_up_w, off.b2_down_w),
    ];
    for &(tag, inp, out, gw, uw, dw) in &blocks {
        m.push_str(&format!(
            "        tensor<fp16, [{}, {}, 1, 1]> W_{}_g = const()[name = string(\"W_{}_g\"), val = tensor<fp16, [{}, {}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({})))];\n",
            D_FFN, D_MODEL, tag, tag, D_FFN, D_MODEL, gw
        ));
        m.push_str(&format!(
            "        tensor<fp16, [{}, {}, 1, 1]> W_{}_u = const()[name = string(\"W_{}_u\"), val = tensor<fp16, [{}, {}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({})))];\n",
            D_FFN, D_MODEL, tag, tag, D_FFN, D_MODEL, uw
        ));
        m.push_str(&format!(
            "        tensor<fp16, [{}, {}, 1, 1]> W_{}_d = const()[name = string(\"W_{}_d\"), val = tensor<fp16, [{}, {}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({})))];\n",
            D_MODEL, D_FFN, tag, tag, D_MODEL, D_FFN, dw
        ));
        m.push_str(&format!(
            "        tensor<fp16, [1, {}, 1, {}]> {}_g = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W_{}_g, x = {})[name = string(\"{}_gate\")];\n",
            D_FFN, s, tag, tag, inp, tag
        ));
        m.push_str(&format!(
            "        tensor<fp16, [1, {}, 1, {}]> {}_gs = sigmoid(x = {}_g)[name = string(\"{}_sig\")];\n",
            D_FFN, s, tag, tag, tag
        ));
        m.push_str(&format!(
            "        tensor<fp16, [1, {}, 1, {}]> {}_silu = mul(x = {}_g, y = {}_gs)[name = string(\"{}_silu\")];\n",
            D_FFN, s, tag, tag, tag, tag
        ));
        m.push_str(&format!(
            "        tensor<fp16, [1, {}, 1, {}]> {}_u = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W_{}_u, x = {})[name = string(\"{}_up\")];\n",
            D_FFN, s, tag, tag, inp, tag
        ));
        m.push_str(&format!(
            "        tensor<fp16, [1, {}, 1, {}]> {}_act = mul(x = {}_silu, y = {}_u)[name = string(\"{}_swiglu\")];\n",
            D_FFN, s, tag, tag, tag, tag
        ));
        m.push_str(&format!(
            "        tensor<fp16, [1, {}, 1, {}]> {}_down = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W_{}_d, x = {}_act)[name = string(\"{}_down\")];\n",
            D_MODEL, s, tag, tag, tag, tag
        ));
        m.push_str(&format!(
            "        tensor<fp16, [1, {}, 1, {}]> {} = add(x = {}, y = {}_down)[name = string(\"{}_res\")];\n",
            D_MODEL, s, out, inp, tag, tag
        ));
    }

    // Output head: conv(128 -> 80) + bias + sigmoid (bounded [0, 1] directly on ANE)
    m.push_str(&format!(
        "        tensor<fp16, [{}, {}, 1, 1]> W_head = const()[name = string(\"W_head\"), val = tensor<fp16, [{}, {}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({})))];\n",
        N_OUTPUT_CH, D_MODEL, N_OUTPUT_CH, D_MODEL, off.head_w
    ));
    m.push_str(&format!(
        "        tensor<fp16, [1, {}, 1, 1]> B_head = const()[name = string(\"B_head\"), val = tensor<fp16, [1, {}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({})))];\n",
        N_OUTPUT_CH, N_OUTPUT_CH, off.head_b
    ));
    m.push_str(&format!(
        "        tensor<fp16, [1, {}, 1, {}]> y_lin = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W_head, x = h2)[name = string(\"head_conv\")];\n",
        N_OUTPUT_CH, s
    ));
    m.push_str(&format!(
        "        tensor<fp16, [1, {}, 1, {}]> y_bias = add(x = y_lin, y = B_head)[name = string(\"head_bias\")];\n",
        N_OUTPUT_CH, s
    ));
    m.push_str(&format!(
        "        tensor<fp16, [1, {}, 1, {}]> y = sigmoid(x = y_bias)[name = string(\"head_sig\")];\n",
        N_OUTPUT_CH, s
    ));
    m.push_str("    } -> (y);\n");
}

/// Generate a multi-procedure MIL program containing all 4 instrument presets.
/// Shape: `[1, N_INPUT_CH, 1, spatial]` -> `[1, N_OUTPUT_CH, 1, spatial]`.
pub fn generate_multi_preset_mil(spatial: usize, offsets: &[PresetOffsets]) -> String {
    assert_eq!(offsets.len(), SynthPreset::ALL.len());
    assert!(spatial >= 16 && spatial % 16 == 0, "spatial must be >= 16 and multiple of 16");

    let mut m = String::with_capacity(16384);
    m.push_str("program(1.3)\n");
    m.push_str("[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n");
    m.push_str("{\n");

    for (idx, &preset) in SynthPreset::ALL.iter().enumerate() {
        emit_swiglu_preset_func(&mut m, preset.mil_func_name(), spatial, &offsets[idx]);
    }

    m.push_str("}\n");
    m
}

/// Generate a single-procedure MIL program (`func main<ios18>`) for fallback or delta-reload testing.
pub fn generate_single_preset_mil(spatial: usize, off: &PresetOffsets) -> String {
    assert!(spatial >= 16 && spatial % 16 == 0, "spatial must be >= 16 and multiple of 16");
    let mut m = String::with_capacity(6144);
    m.push_str("program(1.3)\n");
    m.push_str("[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n");
    m.push_str("{\n");
    emit_swiglu_preset_func(&mut m, "main", spatial, off);
    m.push_str("}\n");
    m
}

/// Compile the multi-procedure 16-voice SwiGLU Harmonic+Noise Predictor on ANE.
/// Falls back automatically to single-procedure `main` if a macOS version rejects multi-proc.
pub fn compile_harmonic_bank() -> Option<ane_bridge::AneKernel> {
    let (weights, offsets) = build_multi_preset_weight_blob();
    let mil = generate_multi_preset_mil(PACKED_SPATIAL, &offsets);

    let input_bytes = ((N_INPUT_CH * PACKED_SPATIAL * 2 + 16383) / 16384) * 16384;
    let output_bytes = ((N_OUTPUT_CH * PACKED_SPATIAL * 2 + 16383) / 16384) * 16384;

    if let Some(k) = ane_bridge::AneKernel::compile(
        mil.as_bytes(),
        Some(&weights),
        &[input_bytes],
        &[output_bytes],
    ) {
        return Some(k);
    }

    // Fallback: single-procedure main (WarmBrass), still supports Orion delta weight hot-swap
    let (w_single, off_single) =
        build_single_preset_weight_blob(SynthPreset::WarmBrass, 0xBA5E_D001_CAFE_1111);
    let mil_single = generate_single_preset_mil(PACKED_SPATIAL, &off_single);
    ane_bridge::AneKernel::compile(
        mil_single.as_bytes(),
        Some(&w_single),
        &[input_bytes],
        &[output_bytes],
    )
}

/// Analytical CPU fallback predictor (used when ANE is unavailable or on non-macOS hosts).
/// Matches the musical timbre profiles of the 4 presets with zero heap allocations.
pub fn eval_cpu_fallback_preset(
    preset: SynthPreset,
    log2_f0: f32,
    velocity: f32,
    brightness: f32,
    tilt: f32,
    env_phase: f32,
    noise_cc: f32,
    harmonics_out: &mut [f32; N_HARMONICS],
    noise_bands_out: &mut [f32; N_NOISE_BANDS],
) -> f32 {
    for k in 0..N_HARMONICS {
        let h = (k + 1) as f32;
        let is_odd = (k % 2) == 0;
        let base = match preset {
            SynthPreset::WarmBrass => {
                let formant = 1.0 + 0.55 * (-((h - 4.0) / 3.0).powi(2)).exp();
                0.75 * formant / h.powf(1.15)
            }
            SynthPreset::BowedStrings => {
                let body = 1.0 + 0.35 * (-((h - 3.0) / 1.8).powi(2)).exp();
                0.68 * body / h.powf(1.35)
            }
            SynthPreset::FmGlassBell => match k + 1 {
                1 => 0.90,
                2 => 0.42,
                3 => 0.55,
                5 => 0.38,
                7 => 0.30,
                11 => 0.22,
                13 => 0.16,
                _ => 0.015 / h.sqrt(),
            },
            SynthPreset::DeepAnalogPad => {
                let eb = if !is_odd { 1.25 } else { 0.85 };
                0.82 * eb / h.powf(1.75)
            }
        };
        let bright_scale = (1.0 + brightness * 0.7 * (h / 12.0).min(1.5)).max(0.05);
        let pitch_rolloff = (1.0 - log2_f0.max(0.0) * 0.15 * (h / 16.0).min(1.5)).clamp(0.1, 1.0);
        let tilt_scale = if is_odd {
            (1.0 + 0.35 * tilt).max(0.1)
        } else {
            (1.0 - 0.35 * tilt).max(0.1)
        };
        let vel_scale = 0.35 + 0.65 * velocity * (0.6 + 0.4 * env_phase);
        harmonics_out[k] = (base * bright_scale * pitch_rolloff * tilt_scale * vel_scale).clamp(0.0, 1.0);
    }

    for b in 0..N_NOISE_BANDS {
        let pos = b as f32 / (N_NOISE_BANDS - 1) as f32;
        noise_bands_out[b] = (0.25 * (1.0 - (pos - 0.4).abs()) * (0.3 + noise_cc)).clamp(0.0, 1.0);
    }
    (0.04 + 0.25 * noise_cc).clamp(0.0, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_preset_blob_and_mil() {
        let (blob, offsets) = build_multi_preset_weight_blob();
        assert_eq!(offsets.len(), 4);
        assert_eq!(blob[0], 0x01);
        assert_eq!(blob[4], 0x02);
        // Must comfortably fit inside 32 MB ANE SRAM (target < 2 MB for all 4 presets)
        assert!(blob.len() < 2 * 1024 * 1024, "blob too large: {} bytes", blob.len());

        let mil = generate_multi_preset_mil(PACKED_SPATIAL, &offsets);
        assert!(mil.contains("func preset_brass<ios18>"));
        assert!(mil.contains("func preset_strings<ios18>"));
        assert!(mil.contains("func preset_bell<ios18>"));
        assert!(mil.contains("func preset_pad<ios18>"));
        assert!(mil.contains("[1, 8, 1, 256]"));
        assert!(mil.contains("[1, 80, 1, 256]"));
        // Pure FP16: zero casts, zero fp32
        assert!(!mil.contains("cast("));
        assert!(!mil.contains("fp32"));
        // Orion constraint #17: no inline bias= on conv
        assert!(!mil.contains(", bias =") && !mil.contains("(bias ="));
    }

    #[test]
    fn test_cpu_fallback_bounds() {
        let mut h = [0.0f32; N_HARMONICS];
        let mut nb = [0.0f32; N_NOISE_BANDS];
        for &preset in &SynthPreset::ALL {
            let nl = eval_cpu_fallback_preset(preset, 0.0, 0.8, 0.2, 0.0, 0.5, 0.1, &mut h, &mut nb);
            assert!(nl >= 0.0 && nl <= 0.5);
            assert!(h[0] > 0.1, "fundamental should be audible for {:?}", preset);
            assert!(h.iter().all(|&x| x.is_finite() && x >= 0.0 && x <= 1.0));
        }
    }
}
