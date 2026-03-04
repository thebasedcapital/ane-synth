//! synth-model: DDSP HarmonicPredictor as MIL program for ANE.
//!
//! Generates MIL text + weight blobs for a 4-layer conv network:
//!   Input:  [B, 4, 1, T]  — batched voices × (f0_hz, loudness_db, velocity, timbre_z)
//!   Output: [B, 66, 1, T] — batched voices × (64 harmonic amplitudes + fundamental_amp + noise_level)
//!
//! Pure FP16 throughout — no FP32 casts.

use half::f16;

/// Number of harmonics the model predicts.
pub const N_HARMONICS: usize = 64;
/// Total output channels: N_HARMONICS + fundamental_amp + noise_level.
pub const N_OUTPUT_CH: usize = N_HARMONICS + 2;
/// Input channels: f0, loudness, velocity, timbre.
pub const N_INPUT_CH: usize = 4;
/// Max batch size (voices).
pub const MAX_BATCH: usize = 8;

/// Layer dimensions for the HarmonicPredictor conv stack.
const LAYERS: &[(usize, usize)] = &[
    (N_INPUT_CH, 64),  // conv0: 4 → 64
    (64, 128),         // conv1: 64 → 128
    (128, 64),         // conv2: 128 → 64
    (64, N_OUTPUT_CH), // conv3: 64 → 66 (output, no activation)
];

/// Build the FP16 weight blob for all conv layers.
/// Weights are initialized with Xavier uniform.
/// Returns (weight_blob, per-layer chunk offsets within the blob).
pub fn build_weight_blob() -> (Vec<u8>, Vec<u64>) {
    let mut rng_state: u64 = 0xDEAD_BEEF_CAFE_1234;

    let mut rng = move || -> f32 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        // Fix: use f64 intermediate to avoid overflow
        (rng_state as f64 / u64::MAX as f64) as f32
    };

    // Calculate total size: global header + (chunk header + data) per layer
    let mut total_weight_bytes: usize = 0;
    for &(in_ch, out_ch) in LAYERS {
        total_weight_bytes += 64 + in_ch * out_ch * 2;
    }
    let total = 64 + total_weight_bytes;

    let mut buf = vec![0u8; total];
    // Global header
    buf[0] = 0x01;
    buf[4] = 0x02;

    let mut offset = 64usize;
    let mut offsets = Vec::new();

    for &(in_ch, out_ch) in LAYERS {
        offsets.push(offset as u64);
        let wsize = in_ch * out_ch * 2;

        // Chunk header — match inmem_peak.m format
        buf[offset] = 0xEF;
        buf[offset + 1] = 0xBE;
        buf[offset + 2] = 0xAD;
        buf[offset + 3] = 0xDE;
        buf[offset + 4] = 0x01;
        buf[offset + 10] = 0x08;

        // Xavier init weights as FP16
        let scale = (6.0 / (in_ch + out_ch) as f32).sqrt();
        let data_start = offset + 64;
        for i in 0..(in_ch * out_ch) {
            let val = (rng() * 2.0 - 1.0) * scale;
            let fp16 = f16::from_f32(val);
            let idx = data_start + i * 2;
            buf[idx..idx + 2].copy_from_slice(&fp16.to_le_bytes());
        }

        offset += 64 + wsize;
    }

    (buf, offsets)
}

/// Generate MIL program text for the batched, pure-FP16 HarmonicPredictor.
/// `batch` is B — number of voices batched.
/// `temporal_frames` is T — how many time frames per buffer.
pub fn generate_mil(batch: usize, temporal_frames: usize) -> String {
    let (_, offsets) = build_weight_blob();
    let b = batch;
    let t = temporal_frames;

    let mut m = String::with_capacity(4096);

    // Header — double-brace dict format required on macOS 26+
    m.push_str("program(1.3)\n");
    m.push_str("[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n");
    m.push_str("{\n");
    // Pure FP16 input — no cast needed
    m.push_str(&format!("    func main<ios18>(tensor<fp16, [{}, {}, 1, {}]> x) {{\n", b, N_INPUT_CH, t));

    // Shared constants
    m.push_str("        string c_pad_type = const()[name = string(\"c_pad_type\"), val = string(\"valid\")];\n");
    m.push_str("        tensor<int32, [2]> c_strides = const()[name = string(\"c_strides\"), val = tensor<int32, [2]>([1, 1])];\n");
    m.push_str("        tensor<int32, [4]> c_pad = const()[name = string(\"c_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n");
    m.push_str("        tensor<int32, [2]> c_dilations = const()[name = string(\"c_dilations\"), val = tensor<int32, [2]>([1, 1])];\n");
    m.push_str("        int32 c_groups = const()[name = string(\"c_groups\"), val = int32(1)];\n");

    // Conv layers 0-2 with ReLU
    let relu_layers = [
        (N_INPUT_CH, LAYERS[0].1, offsets[0], "0"),
        (LAYERS[0].1, LAYERS[1].1, offsets[1], "1"),
        (LAYERS[1].1, LAYERS[2].1, offsets[2], "2"),
    ];

    let mut prev = String::from("x");
    for (in_c, out_c, off, idx) in &relu_layers {
        m.push_str(&format!(
            "        tensor<fp16, [{}, {}, 1, 1]> W{} = const()[name = string(\"W{}\"), val = tensor<fp16, [{}, {}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({})))];\n",
            out_c, in_c, idx, idx, out_c, in_c, off
        ));
        m.push_str(&format!(
            "        tensor<fp16, [{}, {}, 1, {}]> c{} = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W{}, x = {})[name = string(\"conv{}\")];\n",
            b, out_c, t, idx, idx, prev, idx
        ));
        m.push_str(&format!(
            "        tensor<fp16, [{}, {}, 1, {}]> a{} = relu(x = c{})[name = string(\"act{}\")];\n",
            b, out_c, t, idx, idx, idx
        ));
        prev = format!("a{}", idx);
    }

    // Final conv (no activation) — output directly as FP16
    let out_c = N_OUTPUT_CH;
    let in_c = LAYERS[2].1;
    let off = offsets[3];
    m.push_str(&format!(
        "        tensor<fp16, [{}, {}, 1, 1]> W3 = const()[name = string(\"W3\"), val = tensor<fp16, [{}, {}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({})))];\n",
        out_c, in_c, out_c, in_c, off
    ));
    m.push_str(&format!(
        "        tensor<fp16, [{}, {}, 1, {}]> y = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W3, x = {})[name = string(\"conv3\")];\n",
        b, out_c, t, prev
    ));

    m.push_str("    } -> (y);\n");
    m.push_str("}\n");

    m
}

/// Compile the batched HarmonicPredictor on ANE.
/// Pure FP16 I/O, batched for MAX_BATCH voices.
pub fn compile_harmonic_predictor(temporal_frames: usize) -> Option<ane_bridge::AneKernel> {
    let mil = generate_mil(MAX_BATCH, temporal_frames);
    let (weights, _) = build_weight_blob();

    // ANE IOSurfaces need very generous sizing for batched tensors.
    // Each batch element may be padded to its own 16KB-aligned row internally.
    // Safe approach: allocate per-batch-element pages.
    let bytes_per_batch_in = ((N_INPUT_CH * temporal_frames * 2 + 16383) / 16384) * 16384;
    let bytes_per_batch_out = ((N_OUTPUT_CH * temporal_frames * 2 + 16383) / 16384) * 16384;
    let input_bytes = bytes_per_batch_in * MAX_BATCH;
    let output_bytes = bytes_per_batch_out * MAX_BATCH;

    ane_bridge::AneKernel::compile(
        mil.as_bytes(),
        Some(&weights),
        &[input_bytes],
        &[output_bytes],
    )
}

/// Legacy single-voice compile for backward compatibility with tests.
pub fn compile_harmonic_predictor_single(temporal_frames: usize) -> Option<ane_bridge::AneKernel> {
    let mil = generate_mil(1, temporal_frames);
    let (weights, _) = build_weight_blob();

    let input_elems = N_INPUT_CH * temporal_frames;
    let output_elems = N_OUTPUT_CH * temporal_frames;
    let input_bytes = ((input_elems * 2 + 16383) / 16384) * 16384;
    let output_bytes = ((output_elems * 2 + 16383) / 16384) * 16384;

    ane_bridge::AneKernel::compile(
        mil.as_bytes(),
        Some(&weights),
        &[input_bytes],
        &[output_bytes],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_weight_blob_size() {
        let (blob, offsets) = build_weight_blob();
        assert!(blob.len() > 0);
        assert_eq!(offsets.len(), LAYERS.len());
        assert_eq!(&blob[0..1], &[0x01]);
        println!("Weight blob: {} bytes, {} layers", blob.len(), offsets.len());
    }

    #[test]
    fn test_mil_generation_batched() {
        let mil = generate_mil(MAX_BATCH, 8);
        assert!(mil.contains("func main<ios18>"));
        assert!(mil.contains(&format!("[{}, {}, 1, 8]", MAX_BATCH, N_INPUT_CH)));
        assert!(mil.contains("conv0"));
        assert!(mil.contains("conv3"));
        // No FP32 casts
        assert!(!mil.contains("cast"));
        assert!(!mil.contains("fp32"));
        std::fs::write("/tmp/ane_synth_debug.mil", &mil).unwrap();
        println!("MIL (batched FP16): {} chars", mil.len());
    }

    #[test]
    fn test_compile_and_eval_single() {
        let t = 8;
        let kernel = compile_harmonic_predictor_single(t)
            .expect("Failed to compile HarmonicPredictor on ANE");

        // FP16 input
        let mut input_f16 = vec![f16::ZERO; N_INPUT_CH * t];
        for frame in 0..t {
            input_f16[0 * t + frame] = f16::from_f32(440.0);
            input_f16[1 * t + frame] = f16::from_f32(-20.0);
            input_f16[2 * t + frame] = f16::from_f32(0.8);
            input_f16[3 * t + frame] = f16::from_f32(0.0);
        }
        kernel.write_input_f16(0, &input_f16);
        assert!(kernel.eval(), "ANE eval failed");

        let mut output_f16 = vec![f16::ZERO; N_OUTPUT_CH * t];
        kernel.read_output_f16(0, &mut output_f16);
        let sum: f32 = output_f16.iter().map(|x| x.to_f32().abs()).sum();
        assert!(sum > 0.0, "Output is all zeros — ANE eval may have failed");
        println!("Output sum (FP16): {:.4}, first 5: {:?}",
            sum, output_f16[..5].iter().map(|x| x.to_f32()).collect::<Vec<_>>());
    }

    #[test]
    fn test_compile_and_eval_batched() {
        let t = 8;
        let kernel = compile_harmonic_predictor(t)
            .expect("Failed to compile batched HarmonicPredictor on ANE");

        // Fill all 8 voice slots with different f0 values
        let mut input = vec![f16::ZERO; MAX_BATCH * N_INPUT_CH * t];
        for voice in 0..MAX_BATCH {
            let f0 = 220.0 * (voice as f32 + 1.0); // 220, 440, 660, ...
            for frame in 0..t {
                let base = voice * N_INPUT_CH * t;
                input[base + 0 * t + frame] = f16::from_f32(f0);
                input[base + 1 * t + frame] = f16::from_f32(-10.0);
                input[base + 2 * t + frame] = f16::from_f32(0.8);
                input[base + 3 * t + frame] = f16::from_f32(0.0);
            }
        }

        kernel.write_input_f16(0, &input);
        assert!(kernel.eval(), "ANE batched eval failed");

        let mut output = vec![f16::ZERO; MAX_BATCH * N_OUTPUT_CH * t];
        kernel.read_output_f16(0, &mut output);

        // Verify each voice produced output
        for voice in 0..MAX_BATCH {
            let base = voice * N_OUTPUT_CH * t;
            let sum: f32 = output[base..base + N_OUTPUT_CH * t].iter()
                .map(|x| x.to_f32().abs()).sum();
            assert!(sum > 0.0, "Voice {} output is all zeros", voice);
        }
        println!("Batched eval: all {} voices produced output", MAX_BATCH);
    }
}
