#![cfg(feature = "private-ane")]

use std::ffi::CString;
use std::ptr::NonNull;

use super::{is_sandboxed, AneBackend, BackendCapabilities, BackendError, BackendKind, RenderParams};

const ANE_FRAMEWORK_PATH: &str =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";

struct DlHandle(NonNull<libc::c_void>);
unsafe impl Send for DlHandle {}

/// Unsandboxed Developer ID backend probing `AppleNeuralEngine.framework` via `dlopen`.
/// Never enabled for AUv3 / Mac App Store builds.
pub struct PrivateAneBackend {
    _handle: Option<DlHandle>,
    sample_rate: f64,
    max_block_size: usize,
    phase: f32,
}

impl PrivateAneBackend {
    pub fn probe_and_open() -> Result<Self, BackendError> {
        #[cfg(not(target_os = "macos"))]
        {
            return Err(BackendError::UnsupportedOs("AppleNeuralEngine requires macOS"));
        }

        #[cfg(target_os = "macos")]
        {
            if is_sandboxed() {
                return Err(BackendError::SandboxedProcess);
            }
            let path = CString::new(ANE_FRAMEWORK_PATH)
                .map_err(|_| BackendError::DlopenFailed(ANE_FRAMEWORK_PATH))?;
            let raw = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            let Some(handle) = NonNull::new(raw) else {
                return Err(BackendError::DlopenFailed(ANE_FRAMEWORK_PATH));
            };
            let sym = CString::new("objc_getClass").unwrap();
            let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, sym.as_ptr()) };
            if ptr.is_null() {
                return Err(BackendError::SymbolMissing("objc_getClass"));
            }
            Ok(Self {
                _handle: Some(DlHandle(handle)),
                sample_rate: 48_000.0,
                max_block_size: 512,
                phase: 0.0,
            })
        }
    }
}

impl AneBackend for PrivateAneBackend {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            kind: BackendKind::PrivateAne,
            sandbox_safe: false,
            uses_ml_state: false,
            max_block_size: self.max_block_size,
            sample_rate: self.sample_rate,
        }
    }

    fn prepare(&mut self, sample_rate: f64, max_block_size: usize) -> Result<(), BackendError> {
        self.sample_rate = sample_rate.max(8_000.0);
        self.max_block_size = max_block_size.max(1);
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
        let amp = if params.gate { params.velocity * (0.25 + 0.75 * params.brightness) } else { 0.0 };
        for i in 0..frames {
            let s = self.phase.sin() * amp;
            let h = (self.phase * (1.0 + params.lora_alpha * 3.0)).sin() * amp * 0.25;
            out_l[i] = s + h;
            out_r[i] = s - h;
            self.phase = (self.phase + inc).rem_euclid(std::f32::consts::TAU);
        }
        Ok(())
    }
}
