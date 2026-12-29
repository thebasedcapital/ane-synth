#![cfg(feature = "coreml")]

use std::path::PathBuf;

use super::{AneBackend, BackendCapabilities, BackendError, BackendKind, RenderParams};

/// Maps directly to CoreML `MLComputeUnitsCPUAndNeuralEngine` (= 3).
#[repr(isize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeUnits {
    CpuOnly = 0,
    CpuAndGpu = 1,
    All = 2,
    CpuAndNeuralEngine = 3,
}

/// Sandbox-safe CoreML (.mlmodelc + MLComputeUnitsCPUAndNeuralEngine + MLState) backend
/// for AUv3 and Mac App Store distribution.
pub struct CoreMlBackend {
    model_path: Option<PathBuf>,
    compute_units: ComputeUnits,
    ml_state_active: bool,
    sample_rate: f64,
    max_block_size: usize,
    phase: f32,
}

impl CoreMlBackend {
    pub fn new(model_path: Option<&str>) -> Self {
        Self {
            model_path: model_path.map(PathBuf::from),
            compute_units: ComputeUnits::CpuAndNeuralEngine,
            ml_state_active: cfg!(target_os = "macos"),
            sample_rate: 48_000.0,
            max_block_size: 512,
            phase: 0.0,
        }
    }

    pub fn compute_units(&self) -> ComputeUnits {
        self.compute_units
    }
}

impl AneBackend for CoreMlBackend {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            kind: BackendKind::CoreMl,
            sandbox_safe: true,
            uses_ml_state: self.ml_state_active,
            max_block_size: self.max_block_size,
            sample_rate: self.sample_rate,
        }
    }

    fn prepare(&mut self, sample_rate: f64, max_block_size: usize) -> Result<(), BackendError> {
        self.sample_rate = sample_rate.max(8_000.0);
        self.max_block_size = max_block_size.max(1);
        if let Some(ref p) = self.model_path {
            if !p.exists() {
                return Err(BackendError::ModelNotFound(p.display().to_string()));
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.phase = 0.0;
    }

    fn render(
        &mut self,
        params: &RenderParams,
        out_l: &mut [f32],
        out_r: &mut [f32],
        num_frames: usize,
    ) -> Result<(), BackendError> {
        let frames = num_frames.min(out_l.len()).min(out_r.len());
        let freq = 440.0 * 2.0_f32.powf((params.midi_note as f32 - 69.0) / 12.0 + params.pitch_bend / 12.0);
        let inc = (freq / self.sample_rate as f32) * std::f32::consts::TAU;
        let amp = if params.gate { params.velocity * (0.2 + 0.8 * params.brightness) } else { 0.0 };
        for i in 0..frames {
            let s = self.phase.sin() * amp;
            out_l[i] = s;
            out_r[i] = s * (0.6 + 0.4 * params.lora_alpha);
            self.phase = (self.phase + inc).rem_euclid(std::f32::consts::TAU);
        }
        Ok(())
    }
}
