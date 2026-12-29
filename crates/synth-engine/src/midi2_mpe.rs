//! `ane-synth` v3.2 — MIDI 2.0 / MPE / Microtonal / Clock PLL / ANE Tensor Packer
//!
//! Subsystems:
//! 1. Lock-free SPSC UMP ring buffer + MIDI 2.0 `MT=0x4` decoder (16-bit velocity,
//!    32-bit per-note pitch bend, `Pitch 7.9`, `Pitch 7.25`, channel bend, pressure, CC, RPN).
//! 2. MPE Lower/Upper Zone state machine (RPN 6 MCM, ±48 st member bend range, CC74 slide,
//!    Channel Pressure Z, and strict per-note state reset on NoteOn).
//! 3. Microtonal tuning: Scala `.scl` parser -> lock-free 128-entry `AtomicTuningLut`,
//!    plus MPE-safe `mts-esp` trait hook (passes `None` for channel in MPE mode).
//! 4. MIDI Clock (`0xF8`) Phase-Locked Loop (24 PPQN) with `f64` phase tracking.
//! 5. 16-channel ANE control tensor packer (`[1, 16, 1, 256]`) splitting `base_pitch` (`ch 0`)
//!    and `bend_offset` (`ch 1`) in IEEE-754 FP16 while keeping oscillator phase in `f64`/`f32`.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use half::f16;

pub const ANE_CHANNELS: usize = 16;
pub const ANE_FRAME_LEN: usize = 256;
pub const ANE_TENSOR_ELEMENTS: usize = ANE_CHANNELS * ANE_FRAME_LEN;

pub const MPE_DEFAULT_MEMBER_BEND_SEMITONES: f64 = 48.0;
pub const MPE_DEFAULT_MASTER_BEND_SEMITONES: f64 = 2.0;
pub const MPE_SLIDE_CC: u8 = 74;

pub const MIDI_CLOCK: u8 = 0xF8;
pub const MIDI_START: u8 = 0xFA;
pub const MIDI_CONTINUE: u8 = 0xFB;
pub const MIDI_STOP: u8 = 0xFC;

pub const UMP_RING_CAPACITY: usize = 1024;

pub mod ch {
    pub const BASE_PITCH: usize = 0;
    pub const BEND_OFFSET: usize = 1;
    pub const VELOCITY: usize = 2;
    pub const SLIDE_CC74: usize = 3;
    pub const PRESSURE_Z: usize = 4;
    pub const GATE: usize = 5;
    pub const TRIGGER: usize = 6;
    pub const VOICE_CHANNEL: usize = 7;
    pub const CLOCK_PHASE: usize = 8;
    pub const CLOCK_BPM_NORM: usize = 9;
    pub const MICROTONAL_OFFSET: usize = 10;
    pub const EXPRESSION: usize = 11;
    pub const AUX_0: usize = 12;
    pub const AUX_1: usize = 13;
    pub const AUX_2: usize = 14;
    pub const AUX_3: usize = 15;
}

// ============================================================================
// 1. Lock-Free SPSC UMP Ring Buffer & MIDI 2.0 Decoder
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UmpPacket {
    pub timestamp_ns: u64,
    pub len: u8,
    pub words: [u32; 4],
}

impl UmpPacket {
    #[inline]
    pub fn from_words(timestamp_ns: u64, slice: &[u32]) -> Self {
        let mut words = [0u32; 4];
        let count = slice.len().min(4);
        words[..count].copy_from_slice(&slice[..count]);
        Self {
            timestamp_ns,
            len: count as u8,
            words,
        }
    }

    #[inline]
    pub fn word_count_for_mt(word0: u32) -> usize {
        match (word0 >> 28) & 0x0F {
            0x0 | 0x1 | 0x2 | 0x6 | 0x7 => 1,
            0x3 | 0x4 | 0x8 | 0x9 | 0xA => 2,
            _ => 4,
        }
    }
}

pub struct SpscRingBuffer<T, const N: usize> {
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
    head: AtomicUsize,
    tail: AtomicUsize,
}

unsafe impl<T: Send, const N: usize> Send for SpscRingBuffer<T, N> {}
unsafe impl<T: Send, const N: usize> Sync for SpscRingBuffer<T, N> {}

impl<T, const N: usize> Default for SpscRingBuffer<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> SpscRingBuffer<T, N> {
    pub fn new() -> Self {
        assert!(N.is_power_of_two() && N > 1);
        let mut vec = Vec::with_capacity(N);
        for _ in 0..N {
            vec.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            buf: vec.into_boxed_slice(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn push(&self, item: T) -> Result<(), T> {
        let head = self.head.load(Ordering::Relaxed);
        let next = (head + 1) & (N - 1);
        if next == self.tail.load(Ordering::Acquire) {
            return Err(item);
        }
        unsafe { (*self.buf[head].get()).write(item) };
        self.head.store(next, Ordering::Release);
        Ok(())
    }

    #[inline]
    pub fn pop(&self) -> Option<T> {
        let tail = self.tail.load(Ordering::Relaxed);
        if tail == self.head.load(Ordering::Acquire) {
            return None;
        }
        let item = unsafe { (*self.buf[tail].get()).assume_init_read() };
        self.tail.store((tail + 1) & (N - 1), Ordering::Release);
        Some(item)
    }
}

impl<T, const N: usize> Drop for SpscRingBuffer<T, N> {
    fn drop(&mut self) {
        while self.pop().is_some() {}
    }
}

pub type UmpRingBuffer = SpscRingBuffer<UmpPacket, UMP_RING_CAPACITY>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MidiEvent {
    NoteOn {
        group: u8,
        channel: u8,
        note: u8,
        velocity_u16: u16,
        pitch_7_9: Option<f64>,
    },
    NoteOff {
        group: u8,
        channel: u8,
        note: u8,
        velocity_u16: u16,
    },
    PerNotePitchBend {
        group: u8,
        channel: u8,
        note: u8,
        value_u32: u32,
    },
    PerNotePitch7_25 {
        group: u8,
        channel: u8,
        note: u8,
        semitones: f64,
    },
    ChannelPitchBend {
        group: u8,
        channel: u8,
        value_u32: u32,
    },
    ChannelPressure {
        group: u8,
        channel: u8,
        value_u32: u32,
    },
    ControlChange {
        group: u8,
        channel: u8,
        controller: u8,
        value_u32: u32,
    },
    RegisteredController {
        group: u8,
        channel: u8,
        bank: u8,
        index: u8,
        value_u32: u32,
    },
    RealTime {
        status: u8,
        timestamp_ns: u64,
    },
}

#[inline]
pub fn decode_pitch_7_9(raw: u16) -> f64 {
    (raw as f64) / 512.0
}

#[inline]
pub fn decode_pitch_7_25(raw: u32) -> f64 {
    (raw as f64) / ((1u64 << 25) as f64)
}

#[inline]
pub fn decode_bipolar_u32(raw: u32) -> f64 {
    const CENTER: f64 = 2_147_483_648.0;
    const MAX_POS: f64 = 2_147_483_647.0;
    let delta = (raw as f64) - CENTER;
    if delta >= 0.0 {
        (delta / MAX_POS).clamp(0.0, 1.0)
    } else {
        (delta / CENTER).clamp(-1.0, 0.0)
    }
}

#[inline]
pub fn decode_unipolar_u32(raw: u32) -> f64 {
    (raw as f64) / (u32::MAX as f64)
}

pub fn decode_ump(packet: &UmpPacket) -> Option<MidiEvent> {
    if packet.len == 0 {
        return None;
    }
    let w0 = packet.words[0];
    let mt = (w0 >> 28) & 0x0F;
    match mt {
        0x1 => {
            let status = ((w0 >> 16) & 0xFF) as u8;
            match status {
                MIDI_CLOCK | MIDI_START | MIDI_CONTINUE | MIDI_STOP => Some(MidiEvent::RealTime {
                    status,
                    timestamp_ns: packet.timestamp_ns,
                }),
                _ => None,
            }
        }
        0x4 if packet.len >= 2 => {
            let w1 = packet.words[1];
            let group = ((w0 >> 24) & 0x0F) as u8;
            let opcode = ((w0 >> 20) & 0x0F) as u8;
            let channel = ((w0 >> 16) & 0x0F) as u8;
            let idx1 = ((w0 >> 8) & 0x7F) as u8;
            let idx2 = (w0 & 0xFF) as u8;
            match opcode {
                0x0 if idx2 == 0x03 => Some(MidiEvent::PerNotePitch7_25 {
                    group,
                    channel,
                    note: idx1,
                    semitones: decode_pitch_7_25(w1),
                }),
                0x2 => Some(MidiEvent::RegisteredController {
                    group,
                    channel,
                    bank: idx1,
                    index: idx2 & 0x7F,
                    value_u32: w1,
                }),
                0x6 => Some(MidiEvent::PerNotePitchBend {
                    group,
                    channel,
                    note: idx1,
                    value_u32: w1,
                }),
                0x8 => Some(MidiEvent::NoteOff {
                    group,
                    channel,
                    note: idx1,
                    velocity_u16: ((w1 >> 16) & 0xFFFF) as u16,
                }),
                0x9 => {
                    let velocity_u16 = ((w1 >> 16) & 0xFFFF) as u16;
                    let pitch_7_9 = if idx2 == 0x03 {
                        Some(decode_pitch_7_9((w1 & 0xFFFF) as u16))
                    } else {
                        None
                    };
                    Some(MidiEvent::NoteOn {
                        group,
                        channel,
                        note: idx1,
                        velocity_u16,
                        pitch_7_9,
                    })
                }
                0xB => Some(MidiEvent::ControlChange {
                    group,
                    channel,
                    controller: idx1,
                    value_u32: w1,
                }),
                0xD => Some(MidiEvent::ChannelPressure {
                    group,
                    channel,
                    value_u32: w1,
                }),
                0xE => Some(MidiEvent::ChannelPitchBend {
                    group,
                    channel,
                    value_u32: w1,
                }),
                _ => None,
            }
        }
        _ => None,
    }
}

// ============================================================================
// 2. MPE Lower / Upper Zone State Machine
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MpeZoneKind {
    Lower,
    Upper,
}

#[derive(Debug, Clone, Copy)]
pub struct MpeZone {
    pub kind: MpeZoneKind,
    pub member_count: u8,
    pub member_bend_range_st: f64,
    pub master_bend_range_st: f64,
}

impl MpeZone {
    pub fn lower(member_count: u8) -> Self {
        Self {
            kind: MpeZoneKind::Lower,
            member_count: member_count.min(15),
            member_bend_range_st: MPE_DEFAULT_MEMBER_BEND_SEMITONES,
            master_bend_range_st: MPE_DEFAULT_MASTER_BEND_SEMITONES,
        }
    }

    pub fn upper(member_count: u8) -> Self {
        Self {
            kind: MpeZoneKind::Upper,
            member_count: member_count.min(15),
            member_bend_range_st: MPE_DEFAULT_MEMBER_BEND_SEMITONES,
            master_bend_range_st: MPE_DEFAULT_MASTER_BEND_SEMITONES,
        }
    }

    #[inline]
    pub fn is_member_channel(&self, channel: u8) -> bool {
        if self.member_count == 0 {
            return false;
        }
        match self.kind {
            MpeZoneKind::Lower => channel >= 1 && channel <= self.member_count,
            MpeZoneKind::Upper => channel <= 14 && channel >= (15 - self.member_count),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ChannelVoiceState {
    pub active: bool,
    pub note: u8,
    pub velocity: f64,
    pub pitch_bend_norm: f64,
    pub per_note_bend_norm: f64,
    pub pitch_override_st: Option<f64>,
    pub slide_cc74: f64,
    pub pressure_z: f64,
    pub expression: f64,
    pub trigger_pending: bool,
    pub phase_f64: f64,
}

impl Default for ChannelVoiceState {
    fn default() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.0,
            pitch_bend_norm: 0.0,
            per_note_bend_norm: 0.0,
            pitch_override_st: None,
            slide_cc74: 0.5,
            pressure_z: 0.0,
            expression: 1.0,
            trigger_pending: false,
            phase_f64: 0.0,
        }
    }
}

impl ChannelVoiceState {
    pub fn reset_for_note_on(&mut self, note: u8, velocity_u16: u16, pitch_7_9: Option<f64>) {
        self.active = velocity_u16 > 0;
        self.note = note & 0x7F;
        self.velocity = (velocity_u16 as f64) / (u16::MAX as f64);
        self.pitch_bend_norm = 0.0;
        self.per_note_bend_norm = 0.0;
        self.pitch_override_st = pitch_7_9;
        self.slide_cc74 = 0.5;
        self.pressure_z = 0.0;
        self.expression = 1.0;
        self.trigger_pending = self.active;
        self.phase_f64 = 0.0;
    }

    #[inline]
    pub fn advance_phase(&mut self, freq_hz: f64, sample_rate: f64, samples: usize) -> f64 {
        let inc = (freq_hz / sample_rate) * (samples as f64);
        self.phase_f64 = (self.phase_f64 + inc).rem_euclid(1.0);
        self.phase_f64
    }

    #[inline]
    pub fn phase_f32(&self) -> f32 {
        self.phase_f64 as f32
    }
}

pub struct MpeStateMachine {
    pub lower_zone: MpeZone,
    pub upper_zone: MpeZone,
    pub voices: [ChannelVoiceState; 16],
    master_lower_bend_norm: f64,
    master_upper_bend_norm: f64,
}

impl Default for MpeStateMachine {
    fn default() -> Self {
        Self::new_lower_default()
    }
}

impl MpeStateMachine {
    pub fn new_lower_default() -> Self {
        Self {
            lower_zone: MpeZone::lower(15),
            upper_zone: MpeZone::upper(0),
            voices: [ChannelVoiceState::default(); 16],
            master_lower_bend_norm: 0.0,
            master_upper_bend_norm: 0.0,
        }
    }

    pub fn apply_rpn6_mcm(&mut self, channel: u8, member_count: u8) {
        let count = member_count.min(15);
        match channel {
            0 => {
                self.lower_zone = MpeZone::lower(count);
                if count > 0 && self.upper_zone.member_count > 14u8.saturating_sub(count) {
                    self.upper_zone.member_count = 14u8.saturating_sub(count);
                }
            }
            15 => {
                self.upper_zone = MpeZone::upper(count);
                if count > 0 && self.lower_zone.member_count > 14u8.saturating_sub(count) {
                    self.lower_zone.member_count = 14u8.saturating_sub(count);
                }
            }
            _ => {}
        }
    }

    pub fn apply_event(&mut self, event: MidiEvent) {
        match event {
            MidiEvent::RegisteredController {
                channel,
                bank: 0,
                index: 6,
                value_u32,
                ..
            } => {
                let member_count = ((value_u32 >> 25) & 0x7F) as u8;
                self.apply_rpn6_mcm(channel, member_count);
            }
            MidiEvent::NoteOn {
                channel,
                note,
                velocity_u16,
                pitch_7_9,
                ..
            } => {
                if let Some(v) = self.voices.get_mut(channel as usize) {
                    v.reset_for_note_on(note, velocity_u16, pitch_7_9);
                }
            }
            MidiEvent::NoteOff { channel, note, .. } => {
                if let Some(v) = self.voices.get_mut(channel as usize) {
                    if v.note == note {
                        v.active = false;
                        v.trigger_pending = false;
                    }
                }
            }
            MidiEvent::PerNotePitchBend {
                channel,
                note,
                value_u32,
                ..
            } => {
                if let Some(v) = self.voices.get_mut(channel as usize) {
                    if v.note == note {
                        v.per_note_bend_norm = decode_bipolar_u32(value_u32);
                    }
                }
            }
            MidiEvent::PerNotePitch7_25 {
                channel,
                note,
                semitones,
                ..
            } => {
                if let Some(v) = self.voices.get_mut(channel as usize) {
                    if v.note == note {
                        v.pitch_override_st = Some(semitones);
                    }
                }
            }
            MidiEvent::ChannelPitchBend {
                channel,
                value_u32,
                ..
            } => {
                let norm = decode_bipolar_u32(value_u32);
                if channel == 0 && self.lower_zone.member_count > 0 {
                    self.master_lower_bend_norm = norm;
                } else if channel == 15 && self.upper_zone.member_count > 0 {
                    self.master_upper_bend_norm = norm;
                } else if let Some(v) = self.voices.get_mut(channel as usize) {
                    v.pitch_bend_norm = norm;
                }
            }
            MidiEvent::ChannelPressure {
                channel,
                value_u32,
                ..
            } => {
                if let Some(v) = self.voices.get_mut(channel as usize) {
                    v.pressure_z = decode_unipolar_u32(value_u32);
                }
            }
            MidiEvent::ControlChange {
                channel,
                controller,
                value_u32,
                ..
            } => {
                if let Some(v) = self.voices.get_mut(channel as usize) {
                    if controller == MPE_SLIDE_CC {
                        v.slide_cc74 = decode_unipolar_u32(value_u32);
                    } else if controller == 11 {
                        v.expression = decode_unipolar_u32(value_u32);
                    }
                }
            }
            _ => {}
        }
    }

    /// Computes `(base_pitch_semitones, bend_offset_semitones)` for `channel`.
    pub fn resolved_pitch_split(&self, channel: u8, tuning: &AtomicTuningLut) -> (f64, f64) {
        let v = &self.voices[channel as usize & 0x0F];
        let base_note = v.note as f64;
        let microtonal_st = tuning.semitone_offset_for_note(v.note);
        let override_offset = v
            .pitch_override_st
            .map(|abs_st| abs_st - base_note)
            .unwrap_or(0.0);

        let (member_range, master_bend) = if self.lower_zone.is_member_channel(channel) {
            (
                self.lower_zone.member_bend_range_st,
                self.master_lower_bend_norm * self.lower_zone.master_bend_range_st,
            )
        } else if self.upper_zone.is_member_channel(channel) {
            (
                self.upper_zone.member_bend_range_st,
                self.master_upper_bend_norm * self.upper_zone.master_bend_range_st,
            )
        } else {
            (MPE_DEFAULT_MASTER_BEND_SEMITONES, 0.0)
        };

        let bend_offset = microtonal_st
            + override_offset
            + (v.pitch_bend_norm + v.per_note_bend_norm) * member_range
            + master_bend;
        (base_note, bend_offset)
    }
}

// ============================================================================
// 3. Microtonal Tuning (Scala `.scl` -> Lock-Free Atomic 128-Entry LUT)
// ============================================================================

/// Lock-free 128-entry microtonal tuning LUT storing `f64` frequencies (Hz) as `AtomicU64` bits.
pub struct AtomicTuningLut {
    freqs_hz_bits: [AtomicU64; 128],
}

impl Default for AtomicTuningLut {
    fn default() -> Self {
        Self::new_12tet()
    }
}

impl AtomicTuningLut {
    pub fn new_12tet() -> Self {
        let lut = Self {
            freqs_hz_bits: std::array::from_fn(|n| {
                let hz = 440.0 * 2.0_f64.powf(((n as f64) - 69.0) / 12.0);
                AtomicU64::new(hz.to_bits())
            }),
        };
        lut
    }

    #[inline]
    pub fn frequency_hz(&self, note: u8) -> f64 {
        f64::from_bits(self.freqs_hz_bits[(note & 0x7F) as usize].load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_frequency_hz(&self, note: u8, hz: f64) {
        self.freqs_hz_bits[(note & 0x7F) as usize].store(hz.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn semitone_offset_for_note(&self, note: u8) -> f64 {
        let hz = self.frequency_hz(note);
        let midi_f64 = 69.0 + 12.0 * (hz / 440.0).log2();
        midi_f64 - (note as f64)
    }

    /// Parses a Scala `.scl` scale text and atomically updates all 128 entries anchored at `ref_note`/`ref_hz`.
    pub fn load_scala_scl(&self, scl_text: &str, ref_note: u8, ref_hz: f64) -> Result<usize, &'static str> {
        let lines: Vec<&str> = scl_text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('!'))
            .collect();
        if lines.len() < 2 {
            return Err("invalid .scl: missing description or note count");
        }
        let count: usize = lines[1].parse().map_err(|_| "invalid .scl note count")?;
        if count == 0 || lines.len() < 2 + count {
            return Err("invalid .scl: truncated pitch list");
        }

        let mut cents = Vec::with_capacity(count + 1);
        cents.push(0.0_f64);
        for line in &lines[2..2 + count] {
            let token = line.split_whitespace().next().ok_or("empty pitch line")?;
            let c = if let Some((num_s, den_s)) = token.split_once('/') {
                let num: f64 = num_s.parse().map_err(|_| "bad ratio numerator")?;
                let den: f64 = den_s.parse().map_err(|_| "bad ratio denominator")?;
                1200.0 * (num / den).log2()
            } else if token.contains('.') {
                token.parse::<f64>().map_err(|_| "bad cents value")?
            } else {
                let num: f64 = token.parse().map_err(|_| "bad integer ratio")?;
                1200.0 * num.log2()
            };
            cents.push(c);
        }

        let period_cents = *cents.last().unwrap_or(&1200.0);
        for n in 0..128usize {
            let rel = (n as isize) - (ref_note as isize);
            let oct = rel.div_euclid(count as isize);
            let deg = rel.rem_euclid(count as isize) as usize;
            let total_cents = (oct as f64) * period_cents + cents[deg];
            let hz = ref_hz * 2.0_f64.powf(total_cents / 1200.0);
            self.set_frequency_hz(n as u8, hz);
        }
        Ok(count)
    }
}

/// Optional ODDSound MTS-ESP adapter trait (MPE mode always passes `channel = None`).
pub trait MtsEspClientHook {
    fn note_to_frequency_mpe(&self, note: u8) -> Option<f64>;
    fn sync_into_lut(&self, lut: &AtomicTuningLut) {
        for n in 0..128u8 {
            if let Some(hz) = self.note_to_frequency_mpe(n) {
                lut.set_frequency_hz(n, hz);
            }
        }
    }
}

// ============================================================================
// 4. MIDI Clock (`0xF8`) Phase-Locked Loop (24 PPQN)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct MidiClockPll {
    pub running: bool,
    pub bpm: f64,
    pub beat_phase: f64,
    last_tick_ns: Option<u64>,
    alpha: f64,
}

impl Default for MidiClockPll {
    fn default() -> Self {
        Self::new(120.0)
    }
}

impl MidiClockPll {
    pub fn new(initial_bpm: f64) -> Self {
        Self {
            running: false,
            bpm: initial_bpm.clamp(20.0, 300.0),
            beat_phase: 0.0,
            last_tick_ns: None,
            alpha: 0.15,
        }
    }

    pub fn on_realtime(&mut self, status: u8, timestamp_ns: u64) {
        match status {
            MIDI_START => {
                self.running = true;
                self.beat_phase = 0.0;
                self.last_tick_ns = None;
            }
            MIDI_CONTINUE => {
                self.running = true;
                self.last_tick_ns = None;
            }
            MIDI_STOP => {
                self.running = false;
                self.last_tick_ns = None;
            }
            MIDI_CLOCK => {
                if let Some(prev) = self.last_tick_ns {
                    let dt_ns = timestamp_ns.saturating_sub(prev);
                    if dt_ns > 1_000_000 && dt_ns < 500_000_000 {
                        // 24 PPQN => 1 quarter note = 24 * dt_ns
                        let inst_bpm = 60e9 / (24.0 * (dt_ns as f64));
                        if (20.0..=300.0).contains(&inst_bpm) {
                            self.bpm += self.alpha * (inst_bpm - self.bpm);
                        }
                    }
                }
                self.last_tick_ns = Some(timestamp_ns);
                if self.running {
                    self.beat_phase = (self.beat_phase + 1.0 / 24.0).rem_euclid(1.0);
                }
            }
            _ => {}
        }
    }
}

// ============================================================================
// 5. 16-Channel ANE Control Tensor Packer (`[1, 16, 1, 256]` FP16)
// ============================================================================

/// Packs 16 voices × 16 temporal frames (`256` spatial lanes) into `[1, 16, 1, 256]` FP16,
/// splitting `base_pitch` (`ch 0`) and `bend_offset` (`ch 1`) to preserve sub-cent FP16 precision.
pub fn pack_ane_control_tensor_f16(
    mpe: &mut MpeStateMachine,
    tuning: &AtomicTuningLut,
    pll: &MidiClockPll,
    out_fp16: &mut [u16; ANE_TENSOR_ELEMENTS],
) {
    out_fp16.fill(0);
    let clock_phase = f16::from_f32(pll.beat_phase as f32).to_bits();
    let clock_bpm = f16::from_f32((pll.bpm / 240.0) as f32).to_bits();

    for voice_idx in 0..16usize {
        let (base_st, bend_st) = mpe.resolved_pitch_split(voice_idx as u8, tuning);
        let micro_st = tuning.semitone_offset_for_note(mpe.voices[voice_idx].note);
        let v = &mut mpe.voices[voice_idx];

        let base_bits = f16::from_f32(base_st as f32).to_bits();
        let bend_bits = f16::from_f32(bend_st as f32).to_bits();
        let vel_bits = f16::from_f32(v.velocity as f32).to_bits();
        let slide_bits = f16::from_f32(v.slide_cc74 as f32).to_bits();
        let press_bits = f16::from_f32(v.pressure_z as f32).to_bits();
        let gate_bits = f16::from_f32(if v.active { 1.0 } else { 0.0 }).to_bits();
        let trig0_bits = f16::from_f32(if v.trigger_pending { 1.0 } else { 0.0 }).to_bits();
        let ch_bits = f16::from_f32((voice_idx as f32) / 15.0).to_bits();
        let micro_bits = f16::from_f32(micro_st as f32).to_bits();
        let expr_bits = f16::from_f32(v.expression as f32).to_bits();
        v.trigger_pending = false;

        let base_s = voice_idx * 16;
        for f in 0..16usize {
            let s = base_s + f;
            out_fp16[ch::BASE_PITCH * ANE_FRAME_LEN + s] = base_bits;
            out_fp16[ch::BEND_OFFSET * ANE_FRAME_LEN + s] = bend_bits;
            out_fp16[ch::VELOCITY * ANE_FRAME_LEN + s] = vel_bits;
            out_fp16[ch::SLIDE_CC74 * ANE_FRAME_LEN + s] = slide_bits;
            out_fp16[ch::PRESSURE_Z * ANE_FRAME_LEN + s] = press_bits;
            out_fp16[ch::GATE * ANE_FRAME_LEN + s] = gate_bits;
            out_fp16[ch::TRIGGER * ANE_FRAME_LEN + s] = if f == 0 { trig0_bits } else { 0 };
            out_fp16[ch::VOICE_CHANNEL * ANE_FRAME_LEN + s] = ch_bits;
            out_fp16[ch::CLOCK_PHASE * ANE_FRAME_LEN + s] = clock_phase;
            out_fp16[ch::CLOCK_BPM_NORM * ANE_FRAME_LEN + s] = clock_bpm;
            out_fp16[ch::MICROTONAL_OFFSET * ANE_FRAME_LEN + s] = micro_bits;
            out_fp16[ch::EXPRESSION * ANE_FRAME_LEN + s] = expr_bits;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ump_ring_and_midi2_decode_pitch_7_9_and_7_25() {
        let ring = UmpRingBuffer::new();
        // MT=0x4, group=0, opcode=0x9 (NoteOn), ch=1, note=60, attr=0x03 (Pitch 7.9)
        // velocity = 0x8000, Pitch 7.9 = 60.25 st => 60.25 * 512 = 30848 (0x7880)
        let w0 = (0x4 << 28) | (0x9 << 20) | (1 << 16) | (60 << 8) | 0x03;
        let w1 = (0x8000u32 << 16) | 0x7880u32;
        assert!(ring.push(UmpPacket::from_words(1000, &[w0, w1])).is_ok());

        let pkt = ring.pop().unwrap();
        match decode_ump(&pkt).unwrap() {
            MidiEvent::NoteOn {
                channel,
                note,
                velocity_u16,
                pitch_7_9,
                ..
            } => {
                assert_eq!(channel, 1);
                assert_eq!(note, 60);
                assert_eq!(velocity_u16, 0x8000);
                assert!((pitch_7_9.unwrap() - 60.25).abs() < 1e-6);
            }
            other => panic!("unexpected event: {other:?}"),
        }

        // Pitch 7.25 = 60.5 st
        let p725_raw = (60u32 << 25) | (1u32 << 24);
        assert!((decode_pitch_7_25(p725_raw) - 60.5).abs() < 1e-9);
    }

    #[test]
    fn test_mpe_zones_rpn6_and_strict_note_on_reset() {
        let mut mpe = MpeStateMachine::new_lower_default();
        // Configure Lower Zone = 7 members, Upper Zone = 7 members via RPN 6
        mpe.apply_rpn6_mcm(0, 7);
        mpe.apply_rpn6_mcm(15, 7);
        assert!(mpe.lower_zone.is_member_channel(7));
        assert!(!mpe.lower_zone.is_member_channel(8));
        assert!(mpe.upper_zone.is_member_channel(8));

        // Trigger note on ch 2 with bend & pressure, then retrigger -> must reset
        mpe.apply_event(MidiEvent::NoteOn {
            group: 0,
            channel: 2,
            note: 60,
            velocity_u16: 65535,
            pitch_7_9: None,
        });
        mpe.apply_event(MidiEvent::ChannelPitchBend {
            group: 0,
            channel: 2,
            value_u32: u32::MAX,
        });
        mpe.apply_event(MidiEvent::ChannelPressure {
            group: 0,
            channel: 2,
            value_u32: u32::MAX,
        });
        assert!(mpe.voices[2].pitch_bend_norm > 0.99);
        assert!(mpe.voices[2].pressure_z > 0.99);

        mpe.apply_event(MidiEvent::NoteOn {
            group: 0,
            channel: 2,
            note: 64,
            velocity_u16: 40000,
            pitch_7_9: None,
        });
        assert_eq!(mpe.voices[2].pitch_bend_norm, 0.0);
        assert_eq!(mpe.voices[2].pressure_z, 0.0);
    }

    #[test]
    fn test_scala_scl_lut_and_ane_fp16_pitch_split_precision() {
        let lut = AtomicTuningLut::new_12tet();
        // 5-limit Just Intonation major scale (7 notes)
        let scl = "! just.scl\n5-limit JI\n 7\n!\n 9/8\n 5/4\n 4/3\n 3/2\n 5/3\n 15/8\n 2/1\n";
        assert_eq!(lut.load_scala_scl(scl, 69, 440.0).unwrap(), 7);
        // 4 steps above A4 = perfect fifth (3/2 * 440 = 660 Hz)
        assert!((lut.frequency_hz(73) - 660.0).abs() < 1e-6);

        let mut mpe = MpeStateMachine::new_lower_default();
        mpe.apply_event(MidiEvent::NoteOn {
            group: 0,
            channel: 1,
            note: 60,
            velocity_u16: 65535,
            pitch_7_9: Some(60.01), // 1 cent above C4
        });
        let mut pll = MidiClockPll::new(120.0);
        pll.on_realtime(MIDI_START, 0);
        for k in 1..=24u64 {
            // 120 BPM => 500 ms/beat => 20_833_333 ns per clock tick
            pll.on_realtime(MIDI_CLOCK, k * 20_833_333);
        }
        assert!((pll.bpm - 120.0).abs() < 0.2);

        let mut tensor = [0u16; ANE_TENSOR_ELEMENTS];
        pack_ane_control_tensor_f16(&mut mpe, &AtomicTuningLut::new_12tet(), &pll, &mut tensor);
        let base = f16::from_bits(tensor[ch::BASE_PITCH * ANE_FRAME_LEN + 16]).to_f32();
        let bend = f16::from_bits(tensor[ch::BEND_OFFSET * ANE_FRAME_LEN + 16]).to_f32();
        assert_eq!(base, 60.0);
        // Split FP16 preserves 0.01 st (1 cent) to < 0.0001 st!
        assert!((bend - 0.01).abs() < 1e-4);
    }
}
