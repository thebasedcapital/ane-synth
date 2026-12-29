//! MIL v3-B graph & MILBlob v2 weight generator for `ane-synth` v3.0 on Apple Neural Engine.
//!
//! Architecture (`v3-B`, ~1.62M logical params, ~3.08 MiB FP16 weights, ~4.42 MiB peak SRAM < 32 MiB):
//! - Input:  `[1, 16, 1, 256]` (fp16, 16 voices x 16 frames packed as S=256)
//! - Stem:   `conv1x1(16 -> 256)`
//! - Body:   `4x [DW-TCN(k=3, dilations={1,2,4,8}, voice-isolated groups=16*256=4096) + SwiGLU 1x1(256 -> 512 -> 256)]`
//! - Head:   `conv1x1(256 -> 144)` (64 harmonics + 65 noise bands + 15 scalars incl. Timoshenko `B` & unison `delta_f`)
//! - Output: `[1, 144, 1, 256]` (fp16)
//! - Orion LoRA Adapter-as-Input (`lora_rank = 8`):
//!   `Y = conv1x1(X, W) + lora_alpha * (B @ (A @ X))` passed via alphabetically sorted IOSurface inputs
//!   for **0 ms continuous timbre morphing** with zero recompile and zero weight reload.

use std::fmt::Write;
use half::f16;

pub const MIN_IOSURFACE_BYTES: usize = 49_152; // ~48 KiB ANE minimum allocation
pub const ANE_SRAM_BUDGET_BYTES: usize = 32 * 1024 * 1024; // 32 MiB on-chip SRAM
pub const BLOB_HEADER_BYTES: usize = 64;

#[derive(Debug, Clone)]
pub struct V3Config {
    pub n_voices: usize,
    pub frames_per_voice: usize,
    pub in_channels: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub kernel_size: usize,
    pub dilations: Vec<usize>,
    pub n_harmonics: usize,
    pub n_noise_bands: usize,
    pub n_scalars: usize,
    pub lora_rank: usize,
    pub use_bias: bool,
    pub use_rmsnorm: bool,
    pub voice_grouped_dense: bool,
}

impl Default for V3Config {
    fn default() -> Self {
        Self {
            n_voices: 16,
            frames_per_voice: 16,
            in_channels: 16,
            d_model: 256,
            d_ff: 512,
            n_layers: 4,
            kernel_size: 3,
            dilations: vec![1, 2, 4, 8],
            n_harmonics: 64,
            n_noise_bands: 65,
            n_scalars: 15,
            lora_rank: 8,
            use_bias: false,
            use_rmsnorm: false,
            voice_grouped_dense: false,
        }
    }
}

impl V3Config {
    #[inline]
    pub fn seq_len(&self) -> usize {
        self.n_voices * self.frames_per_voice
    }

    #[inline]
    pub fn out_channels(&self) -> usize {
        self.n_harmonics + self.n_noise_bands + self.n_scalars
    }

    #[inline]
    pub fn dw_groups(&self) -> usize {
        if self.voice_grouped_dense {
            self.n_voices
        } else {
            self.n_voices * self.d_model
        }
    }

    #[inline]
    pub fn receptive_field(&self) -> usize {
        1 + (self.kernel_size - 1) * self.dilations.iter().sum::<usize>()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.dilations.len() != self.n_layers {
            return Err(format!(
                "dilations.len() ({}) != n_layers ({})",
                self.dilations.len(),
                self.n_layers
            ));
        }
        if self.n_voices == 0 || self.frames_per_voice == 0 {
            return Err("n_voices and frames_per_voice must be positive".to_string());
        }
        if self.out_channels() != 144 {
            return Err(format!("expected out_channels=144, got {}", self.out_channels()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: &'static str,
    pub byte_size: usize,
    pub padded_iosurface_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset_bytes: u64,
    pub n_elements: usize,
    pub byte_size: usize,
    pub logical_elements: usize,
}

#[derive(Debug, Clone)]
pub struct GeneratedMil {
    pub mil_text: String,
    pub weight_blob: Vec<u8>,
    pub inputs_alphabetical: Vec<InputSpec>,
    pub weights: Vec<WeightSpec>,
    pub output_shape: [usize; 4],
    pub output_byte_size: usize,
    pub logical_params: usize,
    pub blob_params: usize,
    pub logical_weight_bytes: usize,
    pub blob_weight_bytes: usize,
    pub lora_iosurface_bytes: usize,
    pub peak_activation_bytes: usize,
    pub estimated_sram_bytes: usize,
}

fn fp16_bytes(shape: &[usize]) -> usize {
    shape.iter().copied().product::<usize>() * 2
}

fn align_16k(bytes: usize) -> usize {
    ((bytes + 16383) / 16384) * 16384
}

fn fmt_shape(shape: &[usize]) -> String {
    let inner = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{inner}]")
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
/// into the single packed `weight.bin` buffer and return the chunk's byte offset.
fn push_milblob_chunk(buf: &mut Vec<u8>, values: &[f32]) -> u64 {
    let pad = (64 - (buf.len() % 64)) % 64;
    buf.resize(buf.len() + pad, 0);
    let offset = buf.len() as u64;
    let mut hdr = [0u8; 64];
    hdr[0] = 0xEF;
    hdr[1] = 0xBE;
    hdr[2] = 0xAD;
    hdr[3] = 0xDE;
    hdr[4] = 0x01; // version 1
    hdr[10] = 0x08; // FP16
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

/// Returns all IOSurface inputs sorted strictly alphabetically by MIL parameter name (Orion #19).
pub fn build_input_specs(cfg: &V3Config) -> Vec<InputSpec> {
    let s = cfg.seq_len();
    let mut raw: Vec<(String, Vec<usize>, &'static str)> = vec![(
        "x_in".to_string(),
        vec![1, cfg.in_channels, 1, s],
        "fp16",
    )];

    if cfg.lora_rank > 0 {
        raw.push(("lora_alpha".to_string(), vec![1, 1, 1], "fp16"));
        for l in 0..cfg.n_layers {
            raw.push((format!("lora_l{l}_down_a"), vec![1, cfg.lora_rank, cfg.d_ff], "fp16"));
            raw.push((format!("lora_l{l}_down_b"), vec![1, cfg.d_model, cfg.lora_rank], "fp16"));
        }
        raw.push(("lora_head_a".to_string(), vec![1, cfg.lora_rank, cfg.d_model], "fp16"));
        raw.push(("lora_head_b".to_string(), vec![1, cfg.out_channels(), cfg.lora_rank], "fp16"));
    }

    raw.sort_by(|a, b| a.0.cmp(&b.0));

    raw.into_iter()
        .map(|(name, shape, dtype)| {
            let byte_size = fp16_bytes(&shape);
            InputSpec {
                name,
                shape,
                dtype,
                byte_size,
                padded_iosurface_bytes: align_16k(byte_size.max(MIN_IOSURFACE_BYTES)),
            }
        })
        .collect()
}

/// Generate the complete `ane-synth` v3-B MIL program AND its single packed MILBlob v2
/// `weight.bin` buffer ready for direct `AneKernel::compile(...)` on Apple Silicon.
pub fn generate_mil_v3(cfg: &V3Config, seed: u64) -> Result<GeneratedMil, String> {
    cfg.validate()?;

    let inputs = build_input_specs(cfg);
    let mut rng = XorShift64(if seed == 0 { 0xA3E3_0001 } else { seed });
    // Canonical 64-byte MILBlob v2 file header
    let mut blob = vec![0u8; 64];
    blob[0] = 0x01;
    blob[4] = 0x02;

    let mut weights: Vec<WeightSpec> = Vec::new();
    let mut add_weight = |name: String, shape: Vec<usize>, scale: f32, tile_voices: Option<usize>| {
        let n_elements: usize = shape.iter().copied().product();
        let (vals, logical_elements) = if let Some(nv) = tile_voices {
            let base_n = n_elements / nv;
            let base: Vec<f32> = (0..base_n).map(|_| rng.next_f32() * scale).collect();
            let mut tiled = Vec::with_capacity(n_elements);
            for _ in 0..nv {
                tiled.extend_from_slice(&base);
            }
            (tiled, base_n)
        } else {
            let v: Vec<f32> = (0..n_elements).map(|_| rng.next_f32() * scale).collect();
            (v, n_elements)
        };
        let offset_bytes = push_milblob_chunk(&mut blob, &vals);
        weights.push(WeightSpec {
            name,
            shape,
            offset_bytes,
            n_elements,
            byte_size: n_elements * 2,
            logical_elements,
        });
    };

    // Build all weights with stable Xavier/DeepNet scaling
    add_weight(
        "w_stem".to_string(),
        vec![cfg.d_model, cfg.in_channels, 1, 1],
        (2.0 / (cfg.in_channels + cfg.d_model) as f32).sqrt() * 0.4,
        None,
    );
    if cfg.use_bias {
        add_weight("b_stem".to_string(), vec![1, cfg.d_model, 1, 1], 0.01, None);
    }

    for l in 0..cfg.n_layers {
        let dw_shape = if cfg.voice_grouped_dense {
            vec![cfg.n_voices * cfg.d_model, cfg.d_model, 1, cfg.kernel_size]
        } else {
            vec![cfg.n_voices * cfg.d_model, 1, 1, cfg.kernel_size]
        };
        add_weight(format!("w_l{l}_dw"), dw_shape, 0.15, Some(cfg.n_voices));
        if cfg.use_bias {
            add_weight(format!("b_l{l}_dw"), vec![1, cfg.d_model, 1, 1], 0.01, None);
        }
        if cfg.use_rmsnorm {
            add_weight(format!("g_l{l}_norm1"), vec![1, cfg.d_model, 1, 1], 0.05, None);
            add_weight(format!("g_l{l}_norm2"), vec![1, cfg.d_model, 1, 1], 0.05, None);
        }
        let g_scale = (2.0 / (cfg.d_model + cfg.d_ff) as f32).sqrt() * 0.30;
        let d_scale = (2.0 / (cfg.d_ff + cfg.d_model) as f32).sqrt() * 0.15;
        add_weight(format!("w_l{l}_gate"), vec![cfg.d_ff, cfg.d_model, 1, 1], g_scale, None);
        add_weight(format!("w_l{l}_up"), vec![cfg.d_ff, cfg.d_model, 1, 1], g_scale, None);
        add_weight(format!("w_l{l}_down"), vec![cfg.d_model, cfg.d_ff, 1, 1], d_scale, None);
        if cfg.use_bias {
            add_weight(format!("b_l{l}_down"), vec![1, cfg.d_model, 1, 1], 0.01, None);
        }
    }

    add_weight(
        "w_head".to_string(),
        vec![cfg.out_channels(), cfg.d_model, 1, 1],
        (1.0 / cfg.d_model as f32).sqrt() * 0.15,
        None,
    );
    if cfg.use_bias {
        add_weight("b_head".to_string(), vec![1, cfg.out_channels(), 1, 1], 0.01, None);
    }

    let find_w = |name: &str| -> &WeightSpec {
        weights.iter().find(|w| w.name == name).expect("weight must exist")
    };

    let s = cfg.seq_len();
    let v = cfg.n_voices;
    let t = cfg.frames_per_voice;
    let d = cfg.d_model;
    let d_ff = cfg.d_ff;
    let out_c = cfg.out_channels();
    let vc = v * d;

    let mut mil = String::with_capacity(20 * 1024);
    writeln!(mil, "program(1.3)").unwrap();
    writeln!(
        mil,
        "[buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3520.4.1\"}}, {{\"coremlc-version\", \"3520.5.1\"}}, {{\"coremltools-component-milinternal\", \"\"}}, {{\"coremltools-version\", \"8.2\"}}}})]"
    ).unwrap();
    writeln!(mil, "{{").unwrap();

    let sig = inputs
        .iter()
        .map(|i| format!("tensor<{}, {}> {}", i.dtype, fmt_shape(&i.shape), i.name))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(mil, "    func main<ios18>({sig}) {{").unwrap();

    writeln!(mil, "        string c_pad_valid = const()[name = string(\"c_pad_valid\"), val = string(\"valid\")];").unwrap();
    writeln!(mil, "        string c_pad_custom = const()[name = string(\"c_pad_custom\"), val = string(\"custom\")];").unwrap();
    writeln!(mil, "        tensor<int32, [2]> c_strides_1 = const()[name = string(\"c_strides_1\"), val = tensor<int32, [2]>([1, 1])];").unwrap();
    writeln!(mil, "        tensor<int32, [4]> c_pad_0 = const()[name = string(\"c_pad_0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];").unwrap();
    writeln!(mil, "        tensor<int32, [2]> c_dil_1 = const()[name = string(\"c_dil_1\"), val = tensor<int32, [2]>([1, 1])];").unwrap();
    writeln!(mil, "        int32 c_grp_1 = const()[name = string(\"c_grp_1\"), val = int32(1)];").unwrap();
    writeln!(mil, "        int32 c_grp_dw = const()[name = string(\"c_grp_dw\"), val = int32({})];", cfg.dw_groups()).unwrap();
    writeln!(mil, "        bool c_false = const()[name = string(\"c_false\"), val = bool(false)];").unwrap();
    writeln!(mil, "        tensor<int32, [4]> c_perm_vct = const()[name = string(\"c_perm_vct\"), val = tensor<int32, [4]>([0, 2, 1, 3])];").unwrap();
    writeln!(mil, "        tensor<int32, [4]> c_shape_cvt = const()[name = string(\"c_shape_cvt\"), val = tensor<int32, [4]>([1, {d}, {v}, {t}])];").unwrap();
    writeln!(mil, "        tensor<int32, [4]> c_shape_vct_flat = const()[name = string(\"c_shape_vct_flat\"), val = tensor<int32, [4]>([1, {vc}, 1, {t}])];").unwrap();
    writeln!(mil, "        tensor<int32, [4]> c_shape_vct_4d = const()[name = string(\"c_shape_vct_4d\"), val = tensor<int32, [4]>([1, {v}, {d}, {t}])];").unwrap();
    writeln!(mil, "        tensor<int32, [4]> c_shape_flat = const()[name = string(\"c_shape_flat\"), val = tensor<int32, [4]>([1, {d}, 1, {s}])];").unwrap();

    if cfg.lora_rank > 0 {
        writeln!(mil, "        tensor<int32, [3]> c_shape_d_3d = const()[name = string(\"c_shape_d_3d\"), val = tensor<int32, [3]>([1, {d}, {s}])];").unwrap();
        writeln!(mil, "        tensor<int32, [3]> c_shape_ff_3d = const()[name = string(\"c_shape_ff_3d\"), val = tensor<int32, [3]>([1, {d_ff}, {s}])];").unwrap();
        writeln!(mil, "        tensor<int32, [4]> c_shape_out_4d = const()[name = string(\"c_shape_out_4d\"), val = tensor<int32, [4]>([1, {out_c}, 1, {s}])];").unwrap();
    }

    let emit_blob = |buf: &mut String, name: &str| {
        let w = find_w(name);
        let sh = fmt_shape(&w.shape);
        writeln!(
            buf,
            "        tensor<fp16, {sh}> {n} = const()[name = string(\"{n}\"), val = tensor<fp16, {sh}>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({o})))];",
            n = w.name, o = w.offset_bytes
        ).unwrap();
    };

    emit_blob(&mut mil, "w_stem");
    writeln!(
        mil,
        "        tensor<fp16, [1, {d}, 1, {s}]> h_stem = conv(dilations = c_dil_1, groups = c_grp_1, pad = c_pad_0, pad_type = c_pad_valid, strides = c_strides_1, weight = w_stem, x = x_in);"
    ).unwrap();
    let mut cur = "h_stem".to_string();
    if cfg.use_bias {
        emit_blob(&mut mil, "b_stem");
        writeln!(mil, "        tensor<fp16, [1, {d}, 1, {s}]> h_stem_b = add(x = h_stem, y = b_stem);").unwrap();
        cur = "h_stem_b".to_string();
    }

    for l in 0..cfg.n_layers {
        let dil = cfg.dilations[l];
        let left_pad = (cfg.kernel_size - 1) * dil;
        writeln!(mil, "        tensor<int32, [2]> c_dil_l{l} = const()[name = string(\"c_dil_l{l}\"), val = tensor<int32, [2]>([1, {dil}])];").unwrap();
        writeln!(mil, "        tensor<int32, [4]> c_pad_l{l} = const()[name = string(\"c_pad_l{l}\"), val = tensor<int32, [4]>([0, 0, {left_pad}, 0])];").unwrap();

        writeln!(mil, "        tensor<fp16, [1, {d}, {v}, {t}]> l{l}_cvt = reshape(shape = c_shape_cvt, x = {cur});").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {v}, {d}, {t}]> l{l}_vct = transpose(perm = c_perm_vct, x = l{l}_cvt);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {vc}, 1, {t}]> l{l}_vct_flat = reshape(shape = c_shape_vct_flat, x = l{l}_vct);").unwrap();

        emit_blob(&mut mil, &format!("w_l{l}_dw"));
        writeln!(
            mil,
            "        tensor<fp16, [1, {vc}, 1, {t}]> l{l}_dw_out = conv(dilations = c_dil_l{l}, groups = c_grp_dw, pad = c_pad_l{l}, pad_type = c_pad_custom, strides = c_strides_1, weight = w_l{l}_dw, x = l{l}_vct_flat);"
        ).unwrap();

        writeln!(mil, "        tensor<fp16, [1, {v}, {d}, {t}]> l{l}_dw_4d = reshape(shape = c_shape_vct_4d, x = l{l}_dw_out);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {d}, {v}, {t}]> l{l}_dw_cvt = transpose(perm = c_perm_vct, x = l{l}_dw_4d);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {d}, 1, {s}]> l{l}_dw_flat = reshape(shape = c_shape_flat, x = l{l}_dw_cvt);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {d}, 1, {s}]> l{l}_h1 = add(x = {cur}, y = l{l}_dw_flat);").unwrap();

        emit_blob(&mut mil, &format!("w_l{l}_gate"));
        emit_blob(&mut mil, &format!("w_l{l}_up"));
        emit_blob(&mut mil, &format!("w_l{l}_down"));

        writeln!(mil, "        tensor<fp16, [1, {d_ff}, 1, {s}]> l{l}_gate = conv(dilations = c_dil_1, groups = c_grp_1, pad = c_pad_0, pad_type = c_pad_valid, strides = c_strides_1, weight = w_l{l}_gate, x = l{l}_h1);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {d_ff}, 1, {s}]> l{l}_gate_sig = sigmoid(x = l{l}_gate);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {d_ff}, 1, {s}]> l{l}_silu = mul(x = l{l}_gate, y = l{l}_gate_sig);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {d_ff}, 1, {s}]> l{l}_up = conv(dilations = c_dil_1, groups = c_grp_1, pad = c_pad_0, pad_type = c_pad_valid, strides = c_strides_1, weight = w_l{l}_up, x = l{l}_h1);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {d_ff}, 1, {s}]> l{l}_act = mul(x = l{l}_silu, y = l{l}_up);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {d}, 1, {s}]> l{l}_down_base = conv(dilations = c_dil_1, groups = c_grp_1, pad = c_pad_0, pad_type = c_pad_valid, strides = c_strides_1, weight = w_l{l}_down, x = l{l}_act);").unwrap();

        let mut down_var = format!("l{l}_down_base");
        if cfg.lora_rank > 0 {
            let r = cfg.lora_rank;
            writeln!(mil, "        tensor<fp16, [1, {d_ff}, {s}]> l{l}_act_3d = reshape(shape = c_shape_ff_3d, x = l{l}_act);").unwrap();
            writeln!(mil, "        tensor<fp16, [1, {r}, {s}]> l{l}_la = matmul(transpose_x = c_false, transpose_y = c_false, x = lora_l{l}_down_a, y = l{l}_act_3d);").unwrap();
            writeln!(mil, "        tensor<fp16, [1, {d}, {s}]> l{l}_lb = matmul(transpose_x = c_false, transpose_y = c_false, x = lora_l{l}_down_b, y = l{l}_la);").unwrap();
            writeln!(mil, "        tensor<fp16, [1, {d}, {s}]> l{l}_lsc = mul(x = l{l}_lb, y = lora_alpha);").unwrap();
            writeln!(mil, "        tensor<fp16, [1, {d}, 1, {s}]> l{l}_l4d = reshape(shape = c_shape_flat, x = l{l}_lsc);").unwrap();
            writeln!(mil, "        tensor<fp16, [1, {d}, 1, {s}]> l{l}_down = add(x = l{l}_down_base, y = l{l}_l4d);").unwrap();
            down_var = format!("l{l}_down");
        }
        writeln!(mil, "        tensor<fp16, [1, {d}, 1, {s}]> l{l}_out = add(x = l{l}_h1, y = {down_var});").unwrap();
        cur = format!("l{l}_out");
    }

    emit_blob(&mut mil, "w_head");
    writeln!(
        mil,
        "        tensor<fp16, [1, {out_c}, 1, {s}]> y_head_base = conv(dilations = c_dil_1, groups = c_grp_1, pad = c_pad_0, pad_type = c_pad_valid, strides = c_strides_1, weight = w_head, x = {cur});"
    ).unwrap();

    let mut out_var = "y_head_base".to_string();
    if cfg.lora_rank > 0 {
        let r = cfg.lora_rank;
        writeln!(mil, "        tensor<fp16, [1, {d}, {s}]> y_head_in_3d = reshape(shape = c_shape_d_3d, x = {cur});").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {r}, {s}]> y_head_la = matmul(transpose_x = c_false, transpose_y = c_false, x = lora_head_a, y = y_head_in_3d);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {out_c}, {s}]> y_head_lb = matmul(transpose_x = c_false, transpose_y = c_false, x = lora_head_b, y = y_head_la);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {out_c}, {s}]> y_head_lsc = mul(x = y_head_lb, y = lora_alpha);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {out_c}, 1, {s}]> y_head_l4d = reshape(shape = c_shape_out_4d, x = y_head_lsc);").unwrap();
        writeln!(mil, "        tensor<fp16, [1, {out_c}, 1, {s}]> y_head = add(x = y_head_base, y = y_head_l4d);").unwrap();
        out_var = "y_head".to_string();
    }

    writeln!(mil, "    }} -> ({out_var});").unwrap();
    writeln!(mil, "}}").unwrap();

    let logical_params: usize = weights.iter().map(|w| w.logical_elements).sum();
    let blob_params: usize = weights.iter().map(|w| w.n_elements).sum();
    let logical_weight_bytes = logical_params * 2;
    let blob_weight_bytes: usize = weights.iter().map(|w| w.byte_size).sum();
    let lora_iosurface_bytes: usize = inputs
        .iter()
        .filter(|i| i.name.starts_with("lora_"))
        .map(|i| i.byte_size)
        .sum();
    let output_shape = [1, out_c, 1, s];
    let output_byte_size = fp16_bytes(&output_shape);

    let act_residual = fp16_bytes(&[1, d, 1, s]);
    let act_vct = fp16_bytes(&[1, vc, 1, t]);
    let act_swiglu_live = 3 * fp16_bytes(&[1, d_ff, 1, s]);
    let peak_activation_bytes = 2 * act_residual + act_vct + act_swiglu_live;
    let estimated_sram_bytes =
        blob_weight_bytes + lora_iosurface_bytes + peak_activation_bytes + output_byte_size;

    Ok(GeneratedMil {
        mil_text: mil,
        weight_blob: blob,
        inputs_alphabetical: inputs,
        weights,
        output_shape,
        output_byte_size,
        logical_params,
        blob_params,
        logical_weight_bytes,
        blob_weight_bytes,
        lora_iosurface_bytes,
        peak_activation_bytes,
        estimated_sram_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v3b_budget_and_constraints() {
        let cfg = V3Config::default();
        let out = generate_mil_v3(&cfg, 42).expect("v3-B MIL generation should succeed");
        assert_eq!(out.logical_params, 1_616_896);
        assert_eq!(out.logical_weight_bytes, 3_233_792);
        assert_eq!(out.blob_params, 1_662_976);
        assert_eq!(out.output_shape, [1, 144, 1, 256]);
        assert_eq!(out.output_byte_size, 73_728);
        assert!(out.estimated_sram_bytes < ANE_SRAM_BUDGET_BYTES);
        assert_eq!(cfg.receptive_field(), 31);

        let names: Vec<&str> = out.inputs_alphabetical.iter().map(|i| i.name.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);
        assert!(out.mil_text.starts_with("program(1.3)"));
        assert!(!out.mil_text.contains("concat("));
        assert!(!out.mil_text.contains("rsqrt("));
        assert!(!out.mil_text.contains("bias ="));
    }
}
