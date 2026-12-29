//! `ane-render` — deterministic offline MIDI/JSON/Timbre-DNA renderer & telemetry reporter for `ane-synth`.
//!
//! Renders Standard MIDI Files (SMF format 0/1) or JSON note sequences offline to
//! 32-bit IEEE float WAV (with `fact` chunk) and emits a JSON telemetry report:
//! peak, RMS, DC offset, Blackman-Harris THD/SNR, NaN/Inf/denormal counts,
//! max sample delta, voice-steal count, and FIPS 180-4 SHA-256 digests.

use std::env;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use synth_engine::reinsch::ReinschBank;
use synth_model::timbre_dna::TimbreDna;
use synth_model::{N_HARMONICS, SynthPreset};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputFormat {
    Auto,
    Midi,
    Json,
}

#[derive(Debug, Clone)]
struct CliConfig {
    input: PathBuf,
    output: PathBuf,
    report: PathBuf,
    format: InputFormat,
    dna: Option<String>,
    sample_rate: u32,
    channels: u16,
    block_size: usize,
    tail_ms: f64,
    voices: usize,
}

fn print_usage() {
    eprintln!(
        "ane-render 2.2.0 — Deterministic offline renderer for ane-synth\n\
         USAGE:\n\
         \tane-render --input <FILE> --output <WAV> [OPTIONS]\n\
         OPTIONS:\n\
         \t-i, --input <FILE>        Input MIDI (.mid/.midi) or JSON (.json) note sequence\n\
         \t-o, --output <WAV>        Output 32-bit IEEE float WAV path\n\
         \t-r, --report <JSON>       Output telemetry JSON path (default: <output>.report.json)\n\
         \t    --format <FMT>        auto | midi | json (default: auto)\n\
         \t    --dna <URI|PRESET>    Optional Timbre DNA URI (anesynth://v1/...) or brass|strings|bell|pad\n\
         \t    --sample-rate <HZ>    Sample rate in Hz (default: 48000)\n\
         \t    --channels <N>        Output channels: 1 or 2 (default: 2)\n\
         \t    --block-size <N>      Audio render block size in frames (default: 128)\n\
         \t    --tail-ms <MS>        Extra release tail in milliseconds (default: 250)\n\
         \t    --voices <N>          Polyphony voice limit (default: 16)\n\
         \t-h, --help                Print help"
    );
}

fn parse_args(args: &[String]) -> Result<CliConfig, String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Err(String::new());
    }
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut report: Option<PathBuf> = None;
    let mut format = InputFormat::Auto;
    let mut dna: Option<String> = None;
    let mut sample_rate: u32 = 48_000;
    let mut channels: u16 = 2;
    let mut block_size: usize = 128;
    let mut tail_ms: f64 = 250.0;
    let mut voices: usize = 16;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "-i" | "--input" => input = Some(PathBuf::from(next(&mut i)?)),
            "-o" | "--output" => output = Some(PathBuf::from(next(&mut i)?)),
            "-r" | "--report" => report = Some(PathBuf::from(next(&mut i)?)),
            "--dna" => dna = Some(next(&mut i)?.to_string()),
            "--format" => {
                format = match next(&mut i)?.to_ascii_lowercase().as_str() {
                    "auto" => InputFormat::Auto,
                    "midi" | "mid" | "smf" => InputFormat::Midi,
                    "json" => InputFormat::Json,
                    other => return Err(format!("invalid --format '{other}'")),
                };
            }
            "--sample-rate" => {
                sample_rate = next(&mut i)?.parse().map_err(|_| "invalid --sample-rate")?;
            }
            "--channels" => {
                channels = next(&mut i)?.parse().map_err(|_| "invalid --channels")?;
            }
            "--block-size" => {
                block_size = next(&mut i)?.parse().map_err(|_| "invalid --block-size")?;
            }
            "--tail-ms" => {
                tail_ms = next(&mut i)?.parse().map_err(|_| "invalid --tail-ms")?;
            }
            "--voices" => {
                voices = next(&mut i)?.parse().map_err(|_| "invalid --voices")?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let input = input.ok_or("missing required --input <FILE>")?;
    let output = output.ok_or("missing required --output <WAV>")?;
    if !(8_000..=384_000).contains(&sample_rate) {
        return Err(format!("sample_rate {sample_rate} out of range"));
    }
    if channels != 1 && channels != 2 {
        return Err(format!("channels {channels} must be 1 or 2"));
    }
    if block_size == 0 || block_size > 16_384 {
        return Err(format!("block_size {block_size} out of range"));
    }
    if voices == 0 || voices > 256 {
        return Err(format!("voices {voices} out of range"));
    }
    let report = report.unwrap_or_else(|| {
        let mut p = output.clone().into_os_string();
        p.push(".report.json");
        PathBuf::from(p)
    });

    Ok(CliConfig {
        input,
        output,
        report,
        format,
        dna,
        sample_rate,
        channels,
        block_size,
        tail_ms,
        voices,
    })
}

fn resolve_dna(spec: &str) -> Result<TimbreDna, String> {
    if spec.starts_with("anesynth://") {
        return TimbreDna::from_uri(spec);
    }
    match spec.to_ascii_lowercase().as_str() {
        "brass" | "warm_brass" => Ok(TimbreDna::from_preset(SynthPreset::WarmBrass)),
        "strings" | "bowed_strings" => Ok(TimbreDna::from_preset(SynthPreset::BowedStrings)),
        "bell" | "glass_bell" => Ok(TimbreDna::from_preset(SynthPreset::FmGlassBell)),
        "pad" | "analog_pad" => Ok(TimbreDna::from_preset(SynthPreset::DeepAnalogPad)),
        other => Err(format!("unknown DNA URI or preset: {other}")),
    }
}

fn detect_format(path: &Path, explicit: InputFormat, bytes: &[u8]) -> InputFormat {
    if explicit != InputFormat::Auto {
        return explicit;
    }
    if bytes.starts_with(b"MThd") {
        return InputFormat::Midi;
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if matches!(ext.to_ascii_lowercase().as_str(), "mid" | "midi" | "smf") {
            return InputFormat::Midi;
        }
    }
    InputFormat::Json
}

// ── Note Events ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
enum EventKind {
    NoteOn { note: u8, velocity: u8 },
    NoteOff { note: u8 },
}

#[derive(Debug, Clone, Copy)]
struct SampleEvent {
    frame: usize,
    seq: usize,
    kind: EventKind,
}

struct ParsedSequence {
    events: Vec<SampleEvent>,
    end_frame: usize,
}

// ── SMF Format 0 & 1 Parser ─────────────────────────────────────────────────

fn read_be_u16(d: &[u8], off: &mut usize) -> Result<u16, String> {
    if *off + 2 > d.len() {
        return Err("EOF reading u16".into());
    }
    let v = u16::from_be_bytes([d[*off], d[*off + 1]]);
    *off += 2;
    Ok(v)
}

fn read_be_u32(d: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > d.len() {
        return Err("EOF reading u32".into());
    }
    let v = u32::from_be_bytes([d[*off], d[*off + 1], d[*off + 2], d[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn read_vlq(d: &[u8], off: &mut usize) -> Result<u32, String> {
    let mut val = 0u32;
    for _ in 0..4 {
        if *off >= d.len() {
            return Err("EOF reading VLQ".into());
        }
        let b = d[*off];
        *off += 1;
        val = (val << 7) | u32::from(b & 0x7F);
        if (b & 0x80) == 0 {
            return Ok(val);
        }
    }
    Err("VLQ > 4 bytes".into())
}

#[derive(Clone, Copy)]
enum RawMidiKind {
    Tempo(u32),
    NoteOn { note: u8, velocity: u8 },
    NoteOff { note: u8 },
}

fn parse_smf(data: &[u8], sample_rate: u32) -> Result<ParsedSequence, String> {
    if data.len() < 14 || &data[0..4] != b"MThd" {
        return Err("invalid SMF header".into());
    }
    let mut off = 4;
    let hdr_len = read_be_u32(data, &mut off)? as usize;
    let _fmt = read_be_u16(data, &mut off)?;
    let num_tracks = read_be_u16(data, &mut off)? as usize;
    let div = read_be_u16(data, &mut off)?;
    if (div & 0x8000) != 0 {
        return Err("SMPTE division unsupported".into());
    }
    let ppqn = u64::from(div.max(1));
    off = 8 + hdr_len;

    let mut raw: Vec<(u64, usize, RawMidiKind)> = Vec::new();
    let mut seq = 0usize;

    for _ in 0..num_tracks {
        if off + 8 > data.len() || &data[off..off + 4] != b"MTrk" {
            return Err("missing MTrk".into());
        }
        off += 4;
        let tlen = read_be_u32(data, &mut off)? as usize;
        let tend = off + tlen;
        if tend > data.len() {
            return Err("truncated MTrk".into());
        }
        let mut tick = 0u64;
        let mut running: Option<u8> = None;
        while off < tend {
            tick = tick.saturating_add(u64::from(read_vlq(data, &mut off)?));
            if off >= tend {
                break;
            }
            let peek = data[off];
            let status = if peek >= 0x80 {
                off += 1;
                running = if peek < 0xF0 { Some(peek) } else { None };
                peek
            } else {
                running.ok_or("running status before status byte")?
            };
            match status {
                0xFF => {
                    let meta = data[off];
                    off += 1;
                    let len = read_vlq(data, &mut off)? as usize;
                    if meta == 0x51 && len == 3 && off + 3 <= tend {
                        let us = (u32::from(data[off]) << 16)
                            | (u32::from(data[off + 1]) << 8)
                            | u32::from(data[off + 2]);
                        if us > 0 {
                            raw.push((tick, seq, RawMidiKind::Tempo(us)));
                            seq += 1;
                        }
                    }
                    off += len;
                    if meta == 0x2F {
                        break;
                    }
                }
                0xF0 | 0xF7 => {
                    let len = read_vlq(data, &mut off)? as usize;
                    off += len;
                }
                0x80..=0xEF => {
                    let kind = status & 0xF0;
                    let dlen = if matches!(kind, 0xC0 | 0xD0) { 1 } else { 2 };
                    if off + dlen > tend {
                        return Err("truncated channel event".into());
                    }
                    let d1 = data[off] & 0x7F;
                    let d2 = if dlen == 2 { data[off + 1] & 0x7F } else { 0 };
                    off += dlen;
                    match kind {
                        0x80 => {
                            raw.push((tick, seq, RawMidiKind::NoteOff { note: d1 }));
                            seq += 1;
                        }
                        0x90 => {
                            let k = if d2 == 0 {
                                RawMidiKind::NoteOff { note: d1 }
                            } else {
                                RawMidiKind::NoteOn {
                                    note: d1,
                                    velocity: d2,
                                }
                            };
                            raw.push((tick, seq, k));
                            seq += 1;
                        }
                        _ => {}
                    }
                }
                _ => return Err(format!("unsupported MIDI status 0x{status:02X}")),
            }
        }
        off = tend;
    }

    raw.sort_by_key(|&(t, s, _)| (t, s));
    let mut cur_tick = 0u64;
    let mut cur_sec = 0.0f64;
    let mut us_per_qn = 500_000.0f64;
    let mut events = Vec::new();
    let mut end_frame = 0usize;

    for (t, s, k) in raw {
        cur_sec += ((t - cur_tick) as f64 * us_per_qn) / (ppqn as f64 * 1_000_000.0);
        cur_tick = t;
        let frame = (cur_sec * f64::from(sample_rate)).round().max(0.0) as usize;
        end_frame = end_frame.max(frame);
        match k {
            RawMidiKind::Tempo(us) => us_per_qn = f64::from(us),
            RawMidiKind::NoteOn { note, velocity } => events.push(SampleEvent {
                frame,
                seq: s,
                kind: EventKind::NoteOn { note, velocity },
            }),
            RawMidiKind::NoteOff { note } => events.push(SampleEvent {
                frame,
                seq: s,
                kind: EventKind::NoteOff { note },
            }),
        }
    }
    events.sort_by_key(|e| (e.frame, e.seq));
    Ok(ParsedSequence { events, end_frame })
}

// ── Minimal Zero-Dep JSON Note Sequence Parser ──────────────────────────────

enum JVal {
    Num(f64),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
    Other,
}

impl JVal {
    fn get(&self, k: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(m) => m.iter().find(|(key, _)| key == k).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            JVal::Num(n) => Some(*n),
            _ => None,
        }
    }
}

struct JParse<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> JParse<'a> {
    fn ws(&mut self) {
        while self.p < self.b.len() && matches!(self.b[self.p], b' ' | b'\t' | b'\r' | b'\n') {
            self.p += 1;
        }
    }
    fn val(&mut self) -> Result<JVal, String> {
        self.ws();
        match self.b.get(self.p).copied() {
            Some(b'{') => {
                self.p += 1;
                let mut m = Vec::new();
                self.ws();
                if self.b.get(self.p) == Some(&b'}') {
                    self.p += 1;
                    return Ok(JVal::Obj(m));
                }
                loop {
                    self.ws();
                    let k = self.str()?;
                    self.ws();
                    if self.b.get(self.p) != Some(&b':') {
                        return Err("expected ':'".into());
                    }
                    self.p += 1;
                    let v = self.val()?;
                    m.push((k, v));
                    self.ws();
                    match self.b.get(self.p) {
                        Some(&b',') => self.p += 1,
                        Some(&b'}') => {
                            self.p += 1;
                            return Ok(JVal::Obj(m));
                        }
                        _ => return Err("expected ',' or '}'".into()),
                    }
                }
            }
            Some(b'[') => {
                self.p += 1;
                let mut a = Vec::new();
                self.ws();
                if self.b.get(self.p) == Some(&b']') {
                    self.p += 1;
                    return Ok(JVal::Arr(a));
                }
                loop {
                    a.push(self.val()?);
                    self.ws();
                    match self.b.get(self.p) {
                        Some(&b',') => self.p += 1,
                        Some(&b']') => {
                            self.p += 1;
                            return Ok(JVal::Arr(a));
                        }
                        _ => return Err("expected ',' or ']'".into()),
                    }
                }
            }
            Some(b'"') => {
                let _ = self.str()?;
                Ok(JVal::Other)
            }
            Some(b'-' | b'0'..=b'9') => {
                let st = self.p;
                if self.b[self.p] == b'-' {
                    self.p += 1;
                }
                while self.p < self.b.len()
                    && matches!(self.b[self.p], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
                {
                    self.p += 1;
                }
                let s = std::str::from_utf8(&self.b[st..self.p]).map_err(|_| "utf8")?;
                Ok(JVal::Num(s.parse::<f64>().map_err(|_| format!("bad num {s}"))?))
            }
            Some(b't') => {
                self.p += 4;
                Ok(JVal::Other)
            }
            Some(b'f') => {
                self.p += 5;
                Ok(JVal::Other)
            }
            Some(b'n') => {
                self.p += 4;
                Ok(JVal::Other)
            }
            _ => Err(format!("JSON error at byte {}", self.p)),
        }
    }
    fn str(&mut self) -> Result<String, String> {
        if self.b.get(self.p) != Some(&b'"') {
            return Err("expected '\"'".into());
        }
        self.p += 1;
        let mut s = String::new();
        while self.p < self.b.len() {
            let c = self.b[self.p];
            self.p += 1;
            if c == b'"' {
                return Ok(s);
            }
            if c == b'\\' && self.p < self.b.len() {
                s.push(self.b[self.p] as char);
                self.p += 1;
            } else {
                s.push(c as char);
            }
        }
        Err("unterminated string".into())
    }
}

fn parse_json_sequence(data: &[u8], sample_rate: u32) -> Result<ParsedSequence, String> {
    let mut jp = JParse { b: data, p: 0 };
    let root = jp.val()?;
    let notes = match &root {
        JVal::Arr(a) => a.as_slice(),
        JVal::Obj(_) => match root.get("notes") {
            Some(JVal::Arr(a)) => a.as_slice(),
            _ => return Err("JSON object missing 'notes' array".into()),
        },
        _ => return Err("JSON root must be array or object".into()),
    };
    let sr = f64::from(sample_rate);
    let mut events = Vec::with_capacity(notes.len() * 2);
    let mut end_frame = 0usize;
    let mut seq = 0usize;

    for (idx, n) in notes.iter().enumerate() {
        let note = n
            .get("note")
            .or_else(|| n.get("midi"))
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("note[{idx}] missing 'note'"))?
            .round()
            .clamp(0.0, 127.0) as u8;
        let vel_raw = n.get("velocity").and_then(|v| v.as_f64()).unwrap_or(100.0);
        let velocity = if vel_raw > 0.0 && vel_raw <= 1.0 {
            (vel_raw * 127.0).round().clamp(1.0, 127.0) as u8
        } else {
            vel_raw.round().clamp(0.0, 127.0) as u8
        };
        let start = n
            .get("start_sec")
            .or_else(|| n.get("start"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            .max(0.0);
        let dur = n
            .get("duration_sec")
            .or_else(|| n.get("duration"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.5)
            .max(0.001);
        let on = (start * sr).round() as usize;
        let off = ((start + dur) * sr).round().max((on + 1) as f64) as usize;
        end_frame = end_frame.max(off);
        if velocity > 0 {
            events.push(SampleEvent {
                frame: on,
                seq,
                kind: EventKind::NoteOn { note, velocity },
            });
            seq += 1;
            events.push(SampleEvent {
                frame: off,
                seq,
                kind: EventKind::NoteOff { note },
            });
            seq += 1;
        }
    }
    events.sort_by_key(|e| (e.frame, e.seq));
    Ok(ParsedSequence { events, end_frame })
}

// ── Deterministic Polyphonic Renderer (Pure Sine Calibration OR Reinsch Timbre DNA) ──

struct RenderVoice {
    active: bool,
    note: u8,
    age: u64,
    phase: f64,
    inc: f64,
    gain: f64,
    env: f64,
    releasing: bool,
    fade_out_rem: usize,
    fade_out_len: usize,
    fade_out_start: f64,
    reinsch: Option<ReinschBank>,
}

impl RenderVoice {
    fn new() -> Self {
        Self {
            active: false,
            note: 0,
            age: 0,
            phase: 0.0,
            inc: 0.0,
            gain: 0.0,
            env: 0.0,
            releasing: false,
            fade_out_rem: 0,
            fade_out_len: 1,
            fade_out_start: 0.0,
            reinsch: None,
        }
    }
}

fn render_offline(
    seq: &ParsedSequence,
    cfg: &CliConfig,
    dna: Option<&TimbreDna>,
) -> (Vec<f32>, usize) {
    let sr = f64::from(cfg.sample_rate);
    let tail_frames = ((cfg.tail_ms * 1e-3) * sr).round() as usize;
    let total_frames = (seq.end_frame + tail_frames).max(cfg.block_size);
    let ch = cfg.channels as usize;
    let mut pcm = vec![0.0f32; total_frames * ch];
    let mut voices: Vec<RenderVoice> = (0..cfg.voices).map(|_| RenderVoice::new()).collect();
    let mut voice_steals = 0usize;
    let mut age_ctr = 0u64;
    let mut ev_idx = 0usize;

    let atk_step = 1.0 / (0.005 * sr).max(1.0); // 5ms click-free attack
    let rel_step = 1.0 / (0.040 * sr).max(1.0); // 40ms smooth release
    let steal_fade = (0.003 * sr).round().max(16.0) as usize; // 3ms anti-click steal fade
    let mut tmp_reinsch = vec![0.0f32; cfg.block_size];

    let mut frame = 0usize;
    while frame < total_frames {
        let blk = (total_frames - frame).min(cfg.block_size);
        let blk_end = frame + blk;

        // Dispatch sample-accurate events inside this block (for simplicity, process sub-events per sample)
        for s in 0..blk {
            let cur_f = frame + s;
            while ev_idx < seq.events.len() && seq.events[ev_idx].frame <= cur_f {
                match seq.events[ev_idx].kind {
                    EventKind::NoteOn { note, velocity } => {
                        let slot = voices
                            .iter()
                            .position(|v| !v.active)
                            .unwrap_or_else(|| {
                                voice_steals += 1;
                                voices
                                    .iter()
                                    .enumerate()
                                    .min_by_key(|(_, v)| v.age)
                                    .map(|(i, _)| i)
                                    .unwrap_or(0)
                            });
                        age_ctr += 1;
                        let f0 = 440.0 * 2.0_f64.powf((f64::from(note) - 69.0) / 12.0);
                        let v = &mut voices[slot];
                        if v.active && v.env > 1e-4 {
                            v.fade_out_start = v.env * v.gain * v.phase.sin();
                            v.fade_out_len = steal_fade;
                            v.fade_out_rem = steal_fade;
                        } else {
                            v.fade_out_rem = 0;
                        }
                        v.active = true;
                        v.note = note;
                        v.age = age_ctr;
                        v.phase = 0.0;
                        v.inc = 2.0 * PI * f0 / sr;
                        v.gain = 0.25 * (f64::from(velocity) / 127.0);
                        v.env = 0.0;
                        v.releasing = false;
                        v.reinsch = dna.map(|d| {
                            let mut rb = ReinschBank::new(cfg.sample_rate as f32, N_HARMONICS);
                            rb.set_inharmonic_series(f0 as f32, d.inharmonicity_b, &d.harmonics);
                            rb
                        });
                    }
                    EventKind::NoteOff { note } => {
                        for v in &mut voices {
                            if v.active && v.note == note && !v.releasing {
                                v.releasing = true;
                            }
                        }
                    }
                }
                ev_idx += 1;
            }

            let mut acc = 0.0f64;
            for v in &mut voices {
                if !v.active {
                    continue;
                }
                if !v.releasing {
                    v.env = (v.env + atk_step).min(1.0);
                } else {
                    v.env -= rel_step;
                    if v.env <= 0.0 {
                        v.env = 0.0;
                        v.active = false;
                        continue;
                    }
                }
                let osc = if let Some(ref mut rb) = v.reinsch {
                    tmp_reinsch[0] = 0.0;
                    rb.render(&mut tmp_reinsch[..1]);
                    f64::from(tmp_reinsch[0]) * 0.25
                } else {
                    let y = v.phase.sin();
                    v.phase += v.inc;
                    if v.phase >= 2.0 * PI {
                        v.phase -= 2.0 * PI;
                    }
                    y
                };
                let mut sample = osc * v.gain * v.env;
                if v.fade_out_rem > 0 {
                    let t = v.fade_out_rem as f64 / v.fade_out_len as f64;
                    sample += v.fade_out_start * 0.5 * (1.0 - (PI * t).cos());
                    v.fade_out_rem -= 1;
                }
                acc += sample;
            }
            // Flush subnormals to zero
            let mut out = acc as f32;
            if out.abs() < 1e-30 {
                out = 0.0;
            }
            for c in 0..ch {
                pcm[cur_f * ch + c] = out;
            }
        }
        frame = blk_end;
    }
    (pcm, voice_steals)
}

// ── IEEE 32-Bit Float WAV Writer (with `fact` chunk) ────────────────────────

fn encode_wav_f32(pcm: &[f32], sample_rate: u32, channels: u16) -> Vec<u8> {
    let num_frames = (pcm.len() / channels as usize) as u32;
    let data_bytes = (pcm.len() * 4) as u32;
    // RIFF(12) + fmt(24) + fact(12) + data_hdr(8) + data_bytes
    let riff_size = 4 + 24 + 12 + 8 + data_bytes;
    let mut out = Vec::with_capacity((riff_size + 8) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * u32::from(channels) * 4).to_le_bytes());
    out.extend_from_slice(&(channels * 4).to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"fact");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&num_frames.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

// ── FIPS 180-4 SHA-256 (Pure Std) ───────────────────────────────────────────

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let vals = [a, b, c, d, e, f, g, hh];
        for i in 0..8 {
            h[i] = h[i].wrapping_add(vals[i]);
        }
    }
    let mut hex = String::with_capacity(64);
    for v in h {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{v:08x}");
    }
    hex
}

// ── Blackman-Harris Spectral Telemetry (THD / SNR / DC / Click / Guards) ────

fn compute_telemetry_json(
    pcm: &[f32],
    wav_bytes: &[u8],
    sample_rate: u32,
    channels: u16,
    voice_steals: usize,
) -> String {
    let ch = channels as usize;
    let frames = pcm.len() / ch;
    let mut peak = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut sum_dc = 0.0f64;
    let mut max_delta = 0.0f64;
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut denormal_count = 0usize;

    let mut mono: Vec<f64> = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut s_acc = 0.0f64;
        for c in 0..ch {
            let x = pcm[f * ch + c];
            if x.is_nan() {
                nan_count += 1;
            } else if x.is_infinite() {
                inf_count += 1;
            } else {
                if x != 0.0 && x.is_subnormal() {
                    denormal_count += 1;
                }
                let xd = f64::from(x);
                peak = peak.max(xd.abs());
                sum_sq += xd * xd;
                sum_dc += xd;
                s_acc += xd;
            }
        }
        let m = s_acc / ch as f64;
        if f > 0 {
            max_delta = max_delta.max((m - mono[f - 1]).abs());
        }
        mono.push(m);
    }

    let n_all = pcm.len().max(1) as f64;
    let rms = (sum_sq / n_all).sqrt();
    let dc_offset = sum_dc / n_all;
    let peak_dbfs = if peak > 1e-12 { 20.0 * peak.log10() } else { -120.0 };
    let rms_dbfs = if rms > 1e-12 { 20.0 * rms.log10() } else { -120.0 };

    // 4-term Blackman-Harris windowed DFT over steady-state center window (2048 samples)
    let n_fft = 2048usize.min(mono.len());
    let start = mono.len().saturating_sub(n_fft) / 2;
    let win = &mono[start..start + n_fft];
    let mut mag2 = vec![0.0f64; n_fft / 2];
    if n_fft >= 64 {
        let mut w_sig = vec![0.0f64; n_fft];
        for (i, &x) in win.iter().enumerate() {
            let t = 2.0 * PI * i as f64 / (n_fft - 1) as f64;
            let w = 0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos();
            w_sig[i] = x * w;
        }
        for k in 1..(n_fft / 2) {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            let step = -2.0 * PI * k as f64 / n_fft as f64;
            for (i, &x) in w_sig.iter().enumerate() {
                let ang = step * i as f64;
                re += x * ang.cos();
                im += x * ang.sin();
            }
            mag2[k] = re * re + im * im;
        }
    }

    let (fund_bin, _) = mag2
        .iter()
        .enumerate()
        .skip(2)
        .fold((2usize, 0.0f64), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        });
    let fundamental_hz = fund_bin as f64 * f64::from(sample_rate) / n_fft.max(1) as f64;

    let mut fund_pow = 0.0f64;
    let mut harm_pow = 0.0f64;
    let mut noise_pow = 0.0f64;
    for k in 1..(n_fft / 2) {
        let dist_fund = k.abs_diff(fund_bin);
        if dist_fund <= 3 {
            fund_pow += mag2[k];
        } else {
            let mut is_harm = false;
            for h in 2..=8 {
                let hb = fund_bin * h;
                if hb < n_fft / 2 && k.abs_diff(hb) <= 2 {
                    is_harm = true;
                    break;
                }
            }
            if is_harm {
                harm_pow += mag2[k];
            } else {
                noise_pow += mag2[k];
            }
        }
    }

    let thd_ratio = (harm_pow / fund_pow.max(1e-24)).sqrt();
    let thd_db = if thd_ratio > 1e-12 { 20.0 * thd_ratio.log10() } else { -120.0 };
    let snr_db = 10.0 * (fund_pow.max(1e-24) / noise_pow.max(1e-24)).log10();

    let sha_wav = sha256_hex(wav_bytes);
    let mut pcm_raw = Vec::with_capacity(pcm.len() * 4);
    for &s in pcm {
        pcm_raw.extend_from_slice(&s.to_le_bytes());
    }
    let sha_pcm = sha256_hex(&pcm_raw);

    format!(
        "{{\n\
         \x20 \"sample_rate\": {sample_rate},\n\
         \x20 \"channels\": {channels},\n\
         \x20 \"frames\": {frames},\n\
         \x20 \"peak_linear\": {peak:.9},\n\
         \x20 \"peak_dbfs\": {peak_dbfs:.4},\n\
         \x20 \"rms_linear\": {rms:.9},\n\
         \x20 \"rms_dbfs\": {rms_dbfs:.4},\n\
         \x20 \"dc_offset\": {dc_offset:.12},\n\
         \x20 \"fundamental_hz\": {fundamental_hz:.4},\n\
         \x20 \"thd_ratio\": {thd_ratio:.9},\n\
         \x20 \"thd_db\": {thd_db:.4},\n\
         \x20 \"snr_db\": {snr_db:.4},\n\
         \x20 \"max_sample_delta\": {max_delta:.9},\n\
         \x20 \"voice_steals\": {voice_steals},\n\
         \x20 \"nan_count\": {nan_count},\n\
         \x20 \"inf_count\": {inf_count},\n\
         \x20 \"denormal_count\": {denormal_count},\n\
         \x20 \"sha256_wav\": \"{sha_wav}\",\n\
         \x20 \"sha256_pcm\": \"{sha_pcm}\"\n\
         }}\n"
    )
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = match parse_args(&args) {
        Ok(c) => c,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("ane-render error: {e}");
                return ExitCode::FAILURE;
            }
            return ExitCode::SUCCESS;
        }
    };

    let bytes = match fs::read(&cfg.input) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to read {}: {e}", cfg.input.display());
            return ExitCode::FAILURE;
        }
    };

    let fmt = detect_format(&cfg.input, cfg.format, &bytes);
    let seq = match fmt {
        InputFormat::Midi => parse_smf(&bytes, cfg.sample_rate),
        InputFormat::Json | InputFormat::Auto => parse_json_sequence(&bytes, cfg.sample_rate),
    };
    let seq = match seq {
        Ok(s) => s,
        Err(e) => {
            eprintln!("parse error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let dna = match cfg.dna.as_deref() {
        Some(spec) => match resolve_dna(spec) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("invalid --dna: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    let (pcm, voice_steals) = render_offline(&seq, &cfg, dna.as_ref());
    let wav = encode_wav_f32(&pcm, cfg.sample_rate, cfg.channels);
    if let Err(e) = fs::write(&cfg.output, &wav) {
        eprintln!("failed to write WAV: {e}");
        return ExitCode::FAILURE;
    }

    let report = compute_telemetry_json(&pcm, &wav, cfg.sample_rate, cfg.channels, voice_steals);
    if let Err(e) = fs::write(&cfg.report, &report) {
        eprintln!("failed to write report: {e}");
        return ExitCode::FAILURE;
    }
    println!("{report}");
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_abc_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn smf_vlq_roundtrip() {
        let mut off = 0;
        assert_eq!(read_vlq(&[0x81, 0x40], &mut off).unwrap(), 192);
        assert_eq!(off, 2);
    }
}
