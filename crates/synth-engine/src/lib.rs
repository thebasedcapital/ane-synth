//! synth-engine: MIDI → ANE → Additive Synthesis → Audio output.
//!
//! Optimized pipeline:
//! - Batched inference: all voices in ONE ANE eval [B,4,1,T] → [B,66,1,T]
//! - Pure FP16 I/O: no FP32 casts on ANE
//! - All temporal frames used: harmonic parameters interpolated across buffer
//! - Accelerate/vDSP vectorized additive synthesis

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use half::f16;
use ringbuf::{HeapRb, traits::{Consumer, Producer, Split}};

use synth_model::{N_HARMONICS, N_INPUT_CH, N_OUTPUT_CH, MAX_BATCH};

// ── Accelerate FFI ──────────────────────────────────────────────────────
unsafe extern "C" {
    /// vvsinf: vectorized sin(x) for n floats
    fn vvsinf(result: *mut f32, input: *const f32, n: *const i32);
    /// vDSP_vsmul: vector × scalar → result
    fn vDSP_vsmul(a: *const f32, ia: i32, b: *const f32, c: *mut f32, ic: i32, n: u32);
    /// vDSP_vmul: element-wise multiply
    fn vDSP_vmul(a: *const f32, ia: i32, b: *const f32, ib: i32, c: *mut f32, ic: i32, n: u32);
    /// vDSP_vadd: element-wise add
    fn vDSP_vadd(a: *const f32, ia: i32, b: *const f32, ib: i32, c: *mut f32, ic: i32, n: u32);
}

// ── Constants ──────────────────────────────────────────────────────────

pub const SAMPLE_RATE: f32 = 44100.0;
pub const BUFFER_SIZE: usize = 512;
const HOP_SIZE: usize = 64;
const T_FRAMES: usize = BUFFER_SIZE / HOP_SIZE; // 8
const MAX_VOICES: usize = MAX_BATCH; // Must match MIL batch dim

// ── MIDI Event ─────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
pub enum MidiEvent {
    NoteOn { note: u8, velocity: u8 },
    NoteOff { note: u8 },
    CC { controller: u8, value: u8 },
}

// ── Voice ──────────────────────────────────────────────────────────────

#[derive(Clone)]
struct Voice {
    active: bool,
    note: u8,
    velocity: f32,
    f0: f32,
    phase: f32,
    /// Per-temporal-frame harmonic amplitudes from ANE [T_FRAMES][N_HARMONICS]
    harmonics: [[f32; N_HARMONICS]; T_FRAMES],
    /// Per-frame noise level
    noise_levels: [f32; T_FRAMES],
    env: f32,
    releasing: bool,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            active: false, note: 0, velocity: 0.0, f0: 440.0, phase: 0.0,
            harmonics: [[0.0; N_HARMONICS]; T_FRAMES],
            noise_levels: [0.01; T_FRAMES],
            env: 0.0, releasing: false,
        }
    }
}

// ── Synth State (owned by audio callback) ──────────────────────────────

struct SynthState {
    voices: [Voice; MAX_VOICES],
    kernel: Option<ane_bridge::AneKernel>,
    /// FP16 scratch buffers for batched ANE I/O
    ane_input: Vec<f16>,
    ane_output: Vec<f16>,
    noise_state: u32,
    /// Scratch buffers for vectorized synthesis (reused each render call)
    phase_ramp: [f32; BUFFER_SIZE],   // phase values for each sample
    harm_phases: [f32; BUFFER_SIZE],  // phase × harmonic_num × TAU
    sin_buf: [f32; BUFFER_SIZE],      // sin(harm_phases)
    amp_buf: [f32; BUFFER_SIZE],      // interpolated amplitudes per sample
    voice_buf: [f32; BUFFER_SIZE],    // accumulated output for one voice
    env_buf: [f32; BUFFER_SIZE],      // envelope values per sample
}

impl SynthState {
    fn new(kernel: Option<ane_bridge::AneKernel>) -> Self {
        Self {
            voices: std::array::from_fn(|_| Voice::default()),
            kernel,
            ane_input: vec![f16::ZERO; MAX_VOICES * N_INPUT_CH * T_FRAMES],
            ane_output: vec![f16::ZERO; MAX_VOICES * N_OUTPUT_CH * T_FRAMES],
            noise_state: 0x12345678,
            phase_ramp: [0.0; BUFFER_SIZE],
            harm_phases: [0.0; BUFFER_SIZE],
            sin_buf: [0.0; BUFFER_SIZE],
            amp_buf: [0.0; BUFFER_SIZE],
            voice_buf: [0.0; BUFFER_SIZE],
            env_buf: [0.0; BUFFER_SIZE],
        }
    }

    fn noise(&mut self) -> f32 {
        self.noise_state ^= self.noise_state << 13;
        self.noise_state ^= self.noise_state >> 17;
        self.noise_state ^= self.noise_state << 5;
        (self.noise_state as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn note_on(&mut self, note: u8, velocity: u8) {
        let idx = self.voices.iter().position(|v| !v.active)
            .unwrap_or_else(|| {
                self.voices.iter().enumerate()
                    .min_by(|(_, a), (_, b)| a.env.partial_cmp(&b.env).unwrap())
                    .map(|(i, _)| i).unwrap_or(0)
            });

        let v = &mut self.voices[idx];
        v.active = true;
        v.note = note;
        v.velocity = velocity as f32 / 127.0;
        v.f0 = 440.0 * 2.0_f32.powf((note as f32 - 69.0) / 12.0);
        v.phase = 0.0;
        v.env = 0.0;
        v.releasing = false;
        // Default harmonics until ANE runs
        for frame in 0..T_FRAMES {
            for k in 0..N_HARMONICS {
                v.harmonics[frame][k] = 0.2 * v.velocity / (k as f32 + 1.0).sqrt();
            }
            v.noise_levels[frame] = 0.005;
        }
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note && !v.releasing {
                v.releasing = true;
            }
        }
    }

    /// Run ONE batched ANE eval for ALL active voices.
    fn run_ane(&mut self) {
        let kernel = match &self.kernel {
            Some(k) => k,
            None => return,
        };

        let t = T_FRAMES;

        // Fill batched FP16 input: [B, 4, 1, T] layout
        // B dimension is outermost, then channel, then spatial (1), then temporal
        for (vi, v) in self.voices.iter().enumerate() {
            let base = vi * N_INPUT_CH * t;
            if !v.active {
                // Zero out inactive voice slots
                for i in 0..N_INPUT_CH * t {
                    self.ane_input[base + i] = f16::ZERO;
                }
                continue;
            }
            for frame in 0..t {
                self.ane_input[base + 0 * t + frame] = f16::from_f32(v.f0);
                self.ane_input[base + 1 * t + frame] = f16::from_f32(-20.0 + v.velocity * 40.0);
                self.ane_input[base + 2 * t + frame] = f16::from_f32(v.velocity);
                self.ane_input[base + 3 * t + frame] = f16::from_f32(0.0);
            }
        }

        // Single batched eval
        kernel.write_input_f16(0, &self.ane_input);
        if !kernel.eval() { return; }
        kernel.read_output_f16(0, &mut self.ane_output);

        // Parse batched output: [B, 66, 1, T]
        for (vi, v) in self.voices.iter_mut().enumerate() {
            if !v.active { continue; }
            let base = vi * N_OUTPUT_CH * t;
            for frame in 0..t {
                for k in 0..N_HARMONICS {
                    v.harmonics[frame][k] = self.ane_output[base + k * t + frame].to_f32().abs().min(1.0);
                }
                v.noise_levels[frame] = self.ane_output[base + 65 * t + frame].to_f32().abs().min(0.5);
            }
        }
    }

    /// Render one buffer using vectorized Accelerate/vDSP additive synthesis.
    ///
    /// Strategy: for each voice, build a phase ramp for the whole buffer,
    /// then for each harmonic k: vvsinf(phase*k*TAU) * interpolated_amp, accumulated.
    /// This replaces 512×64 scalar sin() with 64 vectorized vvsinf(512) calls.
    fn render(&mut self, output: &mut [f32]) {
        let inv_sr = 1.0 / SAMPLE_RATE;
        let n = BUFFER_SIZE as i32;
        let nu = BUFFER_SIZE as u32;
        output.fill(0.0);

        // Pre-generate noise
        let mut noise_buf = [0.0f32; BUFFER_SIZE];
        for s in &mut noise_buf {
            *s = self.noise();
        }

        for v in &mut self.voices {
            if !v.active { continue; }

            // 1. Build envelope ramp for entire buffer
            let attack_rate = 0.005_f32;
            let release_rate = 0.002_f32;
            let mut active_samples = BUFFER_SIZE;
            for i in 0..BUFFER_SIZE {
                if !v.releasing {
                    v.env = (v.env + attack_rate).min(1.0);
                } else {
                    v.env -= release_rate;
                    if v.env <= 0.0 {
                        v.env = 0.0;
                        v.active = false;
                        active_samples = i;
                        break;
                    }
                }
                self.env_buf[i] = v.env;
            }
            // Zero remainder if voice died mid-buffer
            for i in active_samples..BUFFER_SIZE {
                self.env_buf[i] = 0.0;
            }
            if active_samples == 0 { continue; }

            // 2. Build phase ramp: phase[i] = (v.phase + i * f0/sr) * TAU
            let phase_inc = v.f0 * inv_sr;
            for i in 0..BUFFER_SIZE {
                self.phase_ramp[i] = (v.phase + i as f32 * phase_inc) * std::f32::consts::TAU;
            }

            // Advance voice phase
            v.phase += BUFFER_SIZE as f32 * phase_inc;
            // Wrap to [0, 1) to prevent precision loss over time
            v.phase %= 1.0;
            if v.phase < 0.0 { v.phase += 1.0; }

            // 3. Zero voice accumulator
            self.voice_buf.fill(0.0);

            // Precompute nyquist cutoff
            let nyquist = SAMPLE_RATE * 0.5;
            let max_harmonic = ((nyquist / v.f0) as usize).min(N_HARMONICS);

            // 4. For each harmonic: scale phases, sin, multiply by interpolated amp, accumulate
            for k in 0..max_harmonic {
                let harmonic_num = (k + 1) as f32;

                // harm_phases = phase_ramp * harmonic_num
                unsafe {
                    vDSP_vsmul(
                        self.phase_ramp.as_ptr(), 1,
                        &harmonic_num,
                        self.harm_phases.as_mut_ptr(), 1,
                        nu,
                    );
                }

                // sin_buf = sin(harm_phases)
                unsafe {
                    vvsinf(self.sin_buf.as_mut_ptr(), self.harm_phases.as_ptr(), &n);
                }

                // Build interpolated amplitude buffer for this harmonic
                let samples_per_frame = HOP_SIZE;
                for frame in 0..T_FRAMES {
                    let next_frame = (frame + 1).min(T_FRAMES - 1);
                    let start = frame * samples_per_frame;
                    let end = (start + samples_per_frame).min(BUFFER_SIZE);
                    let amp_a = v.harmonics[frame][k];
                    let amp_b = v.harmonics[next_frame][k];
                    let inv_spf = 1.0 / samples_per_frame as f32;
                    for i in start..end {
                        let frac = (i - start) as f32 * inv_spf;
                        self.amp_buf[i] = amp_a + (amp_b - amp_a) * frac;
                    }
                }

                // voice_buf += sin_buf * amp_buf (vsma: a*scalar+c → but we need element-wise)
                // vmul then vadd
                unsafe {
                    // sin_buf *= amp_buf → harm_phases (reuse as temp)
                    vDSP_vmul(
                        self.sin_buf.as_ptr(), 1,
                        self.amp_buf.as_ptr(), 1,
                        self.harm_phases.as_mut_ptr(), 1,
                        nu,
                    );
                    // voice_buf += harm_phases
                    vDSP_vadd(
                        self.voice_buf.as_ptr(), 1,
                        self.harm_phases.as_ptr(), 1,
                        self.voice_buf.as_mut_ptr(), 1,
                        nu,
                    );
                }
            }

            // 5. Add noise with interpolated noise level
            let samples_per_frame = HOP_SIZE;
            for frame in 0..T_FRAMES {
                let next_frame = (frame + 1).min(T_FRAMES - 1);
                let start = frame * samples_per_frame;
                let end = (start + samples_per_frame).min(BUFFER_SIZE);
                let nl_a = v.noise_levels[frame];
                let nl_b = v.noise_levels[next_frame];
                let inv_spf = 1.0 / samples_per_frame as f32;
                for i in start..end {
                    let frac = (i - start) as f32 * inv_spf;
                    let nl = nl_a + (nl_b - nl_a) * frac;
                    self.voice_buf[i] += noise_buf[i] * nl;
                }
            }

            // 6. Apply envelope and mix gain, accumulate into output
            let gain = 0.15_f32;
            unsafe {
                // voice_buf *= env_buf
                vDSP_vmul(
                    self.voice_buf.as_ptr(), 1,
                    self.env_buf.as_ptr(), 1,
                    self.voice_buf.as_mut_ptr(), 1,
                    nu,
                );
                // voice_buf *= gain
                vDSP_vsmul(
                    self.voice_buf.as_ptr(), 1,
                    &gain,
                    self.voice_buf.as_mut_ptr(), 1,
                    nu,
                );
                // output += voice_buf
                vDSP_vadd(
                    output.as_ptr(), 1,
                    self.voice_buf.as_ptr(), 1,
                    output.as_mut_ptr(), 1,
                    nu,
                );
            }
        }
    }
}

// ── Public Engine API ──────────────────────────────────────────────────

#[derive(Clone)]
pub struct MidiSender {
    tx: Arc<std::sync::Mutex<ringbuf::HeapProd<MidiEvent>>>,
}

impl MidiSender {
    pub fn send(&self, event: MidiEvent) {
        if let Ok(mut tx) = self.tx.lock() {
            let _ = tx.try_push(event);
        }
    }
}

pub struct SynthEngine {
    running: Arc<AtomicBool>,
    midi_sender: MidiSender,
    _stream: cpal::Stream,
    _midi_connection: Option<midir::MidiInputConnection<()>>,
}

impl SynthEngine {
    pub fn start() -> Result<Self, String> {
        eprintln!("[synth] Compiling batched FP16 HarmonicPredictor (B={}, T={})...", MAX_VOICES, T_FRAMES);
        let kernel = synth_model::compile_harmonic_predictor(T_FRAMES);
        if kernel.is_some() {
            eprintln!("[synth] ANE kernel compiled (batched, pure FP16)");
        } else {
            eprintln!("[synth] WARNING: ANE compilation failed, running CPU-only");
        }

        let mut state = SynthState::new(kernel);
        let running = Arc::new(AtomicBool::new(true));
        let running_audio = running.clone();

        let rb = HeapRb::<MidiEvent>::new(512);
        let (midi_tx, mut midi_rx) = rb.split();
        let midi_sender = MidiSender { tx: Arc::new(std::sync::Mutex::new(midi_tx)) };

        let host = cpal::default_host();
        let device = host.default_output_device()
            .ok_or("No audio output device found")?;
        eprintln!("[synth] Audio device: {}", device.name().unwrap_or_default());

        let config = cpal::StreamConfig {
            channels: 1,
            sample_rate: cpal::SampleRate(SAMPLE_RATE as u32),
            buffer_size: cpal::BufferSize::Fixed(BUFFER_SIZE as u32),
        };

        let stream = device.build_output_stream(
            &config,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                if !running_audio.load(Ordering::Relaxed) {
                    data.fill(0.0);
                    return;
                }

                while let Some(event) = midi_rx.try_pop() {
                    match event {
                        MidiEvent::NoteOn { note, velocity } => state.note_on(note, velocity),
                        MidiEvent::NoteOff { note } => state.note_off(note),
                        MidiEvent::CC { .. } => {}
                    }
                }

                // ONE batched ANE eval for all voices
                state.run_ane();
                state.render(data);
            },
            |err| eprintln!("[synth] Audio error: {}", err),
            None,
        ).map_err(|e| format!("Failed to build audio stream: {}", e))?;

        stream.play().map_err(|e| format!("Failed to start audio: {}", e))?;
        eprintln!("[synth] Audio stream started ({}Hz, buffer={}, {} voices batched)", SAMPLE_RATE, BUFFER_SIZE, MAX_VOICES);

        Ok(SynthEngine {
            running,
            midi_sender,
            _stream: stream,
            _midi_connection: None,
        })
    }

    pub fn midi_sender(&self) -> MidiSender {
        self.midi_sender.clone()
    }

    pub fn connect_midi(&mut self, port_idx: usize) -> Result<String, String> {
        let midi_in = midir::MidiInput::new("ane-synth")
            .map_err(|e| format!("MIDI init failed: {}", e))?;

        let ports = midi_in.ports();
        if port_idx >= ports.len() {
            return Err(format!("Port {} out of range ({})", port_idx, ports.len()));
        }

        let port = &ports[port_idx];
        let port_name = midi_in.port_name(port).unwrap_or_default();
        eprintln!("[synth] Connecting MIDI: {}", port_name);

        let sender = self.midi_sender.clone();

        let conn = midi_in.connect(
            port,
            "ane-synth-midi",
            move |_timestamp, data, _| {
                if data.len() < 2 { return; }
                let event = match data[0] & 0xF0 {
                    0x90 if data.len() >= 3 && data[2] > 0 => {
                        Some(MidiEvent::NoteOn { note: data[1], velocity: data[2] })
                    }
                    0x80 | 0x90 => Some(MidiEvent::NoteOff { note: data[1] }),
                    0xB0 if data.len() >= 3 => {
                        Some(MidiEvent::CC { controller: data[1], value: data[2] })
                    }
                    _ => None,
                };
                if let Some(evt) = event {
                    sender.send(evt);
                }
            },
            (),
        ).map_err(|e| format!("MIDI connect failed: {}", e))?;

        let name = port_name.clone();
        self._midi_connection = Some(conn);
        Ok(name)
    }

    pub fn list_midi_ports() -> Vec<String> {
        let midi_in = match midir::MidiInput::new("ane-synth-scan") {
            Ok(m) => m,
            Err(_) => return vec![],
        };
        midi_in.ports().iter()
            .filter_map(|p| midi_in.port_name(p).ok())
            .collect()
    }

    pub fn send_event(&self, event: MidiEvent) {
        self.midi_sender.send(event);
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn stop(&self) {
        self.running.store(false, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engine_start_and_play_note() {
        let engine = SynthEngine::start().expect("Engine should start");
        engine.send_event(MidiEvent::NoteOn { note: 69, velocity: 100 });
        std::thread::sleep(std::time::Duration::from_millis(200));
        engine.send_event(MidiEvent::NoteOff { note: 69 });
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(engine.is_running());
        engine.stop();
    }

    #[test]
    fn test_polyphony() {
        let engine = SynthEngine::start().expect("Engine should start");
        engine.send_event(MidiEvent::NoteOn { note: 60, velocity: 80 });
        engine.send_event(MidiEvent::NoteOn { note: 64, velocity: 80 });
        engine.send_event(MidiEvent::NoteOn { note: 67, velocity: 80 });
        std::thread::sleep(std::time::Duration::from_millis(300));
        engine.send_event(MidiEvent::NoteOff { note: 60 });
        engine.send_event(MidiEvent::NoteOff { note: 64 });
        engine.send_event(MidiEvent::NoteOff { note: 67 });
        std::thread::sleep(std::time::Duration::from_millis(100));
        engine.stop();
    }

    #[test]
    fn test_midi_port_list() {
        let ports = SynthEngine::list_midi_ports();
        println!("Available MIDI ports: {:?}", ports);
    }
}
