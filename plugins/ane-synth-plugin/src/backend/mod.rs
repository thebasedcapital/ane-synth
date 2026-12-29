use crate::params::BackendPreference;

#[cfg(feature = "coreml")]
pub mod coreml;
#[cfg(feature = "private-ane")]
pub mod private_ane;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    PrivateAne,
    CoreMl,
}

#[derive(Clone, Debug)]
pub struct BackendCapabilities {
    pub kind: BackendKind,
    pub sandbox_safe: bool,
    pub uses_ml_state: bool,
    pub max_block_size: usize,
    pub sample_rate: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderParams {
    pub lora_alpha: f32,
    pub brightness: f32,
    pub midi_note: u8,
    pub velocity: f32,
    pub pitch_bend: f32,
    pub gate: bool,
    pub model_slot: i32,
    pub use_ml_state: bool,
}

#[derive(Debug)]
pub enum BackendError {
    SandboxedProcess,
    DlopenFailed(&'static str),
    SymbolMissing(&'static str),
    ModelNotFound(String),
    UnsupportedOs(&'static str),
}

pub trait AneBackend: Send + 'static {
    fn capabilities(&self) -> BackendCapabilities;
    fn prepare(&mut self, sample_rate: f64, max_block_size: usize) -> Result<(), BackendError>;
    fn reset(&mut self);
    fn render(
        &mut self,
        params: &RenderParams,
        out_l: &mut [f32],
        out_r: &mut [f32],
        num_frames: usize,
    ) -> Result<(), BackendError>;
}

pub fn is_sandboxed() -> bool {
    std::env::var_os("APP_SANDBOX_CONTAINER_ID").is_some()
}

pub fn select_backend(
    preference: BackendPreference,
    sample_rate: f64,
    max_block_size: usize,
    model_path: Option<&str>,
) -> Box<dyn AneBackend> {
    let try_private = match preference {
        BackendPreference::Auto | BackendPreference::PrivateAne => !is_sandboxed(),
        BackendPreference::CoreMl => false,
    };

    #[cfg(feature = "private-ane")]
    if try_private {
        if let Ok(mut ane) = private_ane::PrivateAneBackend::probe_and_open() {
            if ane.prepare(sample_rate, max_block_size).is_ok() {
                return Box::new(ane);
            }
        }
    }

    #[cfg(not(feature = "private-ane"))]
    let _ = try_private;

    let mut cm = coreml::CoreMlBackend::new(model_path);
    let _ = cm.prepare(sample_rate, max_block_size);
    Box::new(cm)
}
