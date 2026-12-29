use truce::prelude::*;

#[derive(ParamEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BackendPreference {
    #[default]
    #[name = "Auto (ANE -> CoreML)"]
    Auto,
    #[name = "CoreML"]
    CoreMl,
    #[name = "Private ANE"]
    PrivateAne,
}

#[derive(Params)]
pub struct AneSynthParams {
    #[param(name = "Backend", chunk = false)]
    pub backend: EnumParam<BackendPreference>,
    #[param(name = "Model Slot", range = "discrete(0, 7)", chunk = false)]
    pub model_slot: IntParam,
    #[param(name = "Use MLState", chunk = false)]
    pub use_ml_state: BoolParam,
    #[param(name = "LoRA Alpha", range = "linear(0.0, 1.0)", smooth = "exp(10)")]
    pub lora_alpha: FloatParam,
    #[param(name = "Brightness", range = "linear(0.0, 1.0)", smooth = "exp(10)")]
    pub brightness: FloatParam,
    #[param(name = "Output Gain", range = "linear(-60.0, 6.0)", unit = "dB", smooth = "exp(5)")]
    pub output_gain_db: FloatParam,
    #[param(name = "Bypass")]
    pub bypass: BoolParam,
    pub meter_l: MeterSlot,
    pub meter_r: MeterSlot,
}

impl AneSynthParams {
    pub fn apply_defaults(&self) {
        self.output_gain_db.set_default(0.0);
        self.lora_alpha.set_default(0.0);
        self.brightness.set_default(0.65);
        self.use_ml_state.set_default(true);
    }
}
