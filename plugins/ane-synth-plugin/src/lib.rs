use std::sync::Arc;
use truce::prelude::*;

pub mod backend;
pub mod params;

use backend::{select_backend, AneBackend, RenderParams};
use params::{AneSynthParams, AneSynthParamsParamId as P};

const DEFAULT_MODEL_RESOURCE: &str = "ane_synth_v3.mlmodelc";

pub struct AneSynth;

pub struct AneSynthDsp {
    backend: Box<dyn AneBackend>,
    sample_rate: f64,
    active_note: u8,
    velocity: f32,
    gate: bool,
    last_backend_pref: params::BackendPreference,
    scratch_l: Vec<f32>,
    scratch_r: Vec<f32>,
}

impl PluginLogic for AneSynth {
    type Params = AneSynthParams;
    type DspState = AneSynthDsp;

    fn bus_layouts() -> Vec<BusLayout> {
        vec![BusLayout::new().with_output("Main", ChannelConfig::Stereo)]
    }

    fn init(params: &Self::Params) -> Self::DspState {
        params.apply_defaults();
        let pref = params.backend.get();
        let backend = select_backend(pref, 48_000.0, 512, Some(DEFAULT_MODEL_RESOURCE));
        AneSynthDsp {
            backend,
            sample_rate: 48_000.0,
            active_note: 60,
            velocity: 0.0,
            gate: false,
            last_backend_pref: pref,
            scratch_l: vec![0.0; 512],
            scratch_r: vec![0.0; 512],
        }
    }

    fn reset(state: &mut Self::DspState, params: &Self::Params, config: &AudioConfig) {
        state.sample_rate = config.sample_rate;
        let max_block = config.max_block_size.max(1);
        state.scratch_l.resize(max_block, 0.0);
        state.scratch_r.resize(max_block, 0.0);
        let pref = params.backend.get();
        if pref != state.last_backend_pref {
            state.backend = select_backend(pref, state.sample_rate, max_block, Some(DEFAULT_MODEL_RESOURCE));
            state.last_backend_pref = pref;
        } else {
            let _ = state.backend.prepare(state.sample_rate, max_block);
            state.backend.reset();
        }
    }

    fn process(
        state: &mut Self::DspState,
        params: &Self::Params,
        buffer: &mut AudioBuffer,
        events: &EventList,
        context: &mut ProcessContext,
    ) -> ProcessStatus {
        let num_samples = buffer.num_samples();
        if num_samples == 0 {
            return ProcessStatus::Normal;
        }
        for event in events.iter() {
            match &event.body {
                EventBody::NoteOn { note, velocity, .. } => {
                    state.active_note = *note;
                    state.velocity = *velocity;
                    state.gate = *velocity > 0.0;
                }
                EventBody::NoteOff { note, .. } => {
                    if *note == state.active_note {
                        state.gate = false;
                    }
                }
                _ => {}
            }
        }
        if params.bypass.get() {
            for ch in 0..buffer.num_output_channels() {
                buffer.output(ch).fill(0.0);
            }
            context.set_meter(P::MeterL, 0.0);
            context.set_meter(P::MeterR, 0.0);
            return ProcessStatus::Tail(0);
        }
        let frames = num_samples.min(state.scratch_l.len()).min(state.scratch_r.len());
        let rp = RenderParams {
            lora_alpha: params.lora_alpha.read(),
            brightness: params.brightness.read(),
            midi_note: state.active_note,
            velocity: state.velocity,
            pitch_bend: 0.0,
            gate: state.gate,
            model_slot: params.model_slot.get(),
            use_ml_state: params.use_ml_state.get(),
        };
        let _ = state.backend.render(&rp, &mut state.scratch_l[..frames], &mut state.scratch_r[..frames], frames);
        let gain = db_to_linear(params.output_gain_db.read());
        let (mut peak_l, mut peak_r) = (0.0f32, 0.0f32);
        if buffer.num_output_channels() >= 2 {
            for i in 0..frames {
                let l = state.scratch_l[i] * gain;
                let r = state.scratch_r[i] * gain;
                buffer.output(0)[i] = l;
                buffer.output(1)[i] = r;
                peak_l = peak_l.max(l.abs());
                peak_r = peak_r.max(r.abs());
            }
        }
        context.set_meter(P::MeterL, peak_l);
        context.set_meter(P::MeterR, peak_r);
        if state.gate { ProcessStatus::Normal } else { ProcessStatus::Tail(0) }
    }

    fn editor(params: Arc<Self::Params>) -> Box<dyn Editor> {
        GridLayout::build(vec![
            widgets(vec![
                dropdown(P::Backend, "Backend"),
                knob(P::ModelSlot, "Model"),
                toggle(P::UseMlState, "MLState"),
                toggle(P::Bypass, "Bypass"),
            ]),
            widgets(vec![
                knob(P::LoraAlpha, "LoRA Alpha"),
                knob(P::Brightness, "Bright"),
                knob(P::OutputGainDb, "Gain"),
                meter(&[P::MeterL, P::MeterR], "Out"),
            ]),
        ])
        .into_editor(&params)
    }
}

truce::plugin! {
    logic: AneSynth,
    params: AneSynthParams,
}
