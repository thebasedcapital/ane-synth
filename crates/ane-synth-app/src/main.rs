//! ane-synth v2.0 — Real-Time Neural Synthesizer on Apple Neural Engine
//!
//! Controls:
//!   Z S X D C V G B H N J M  = C3 to B3
//!   Q 2 W 3 E R 5 T 6 Y 7 U  = C4 to B4
//!   F1..F4 or ! @ # $        = Switch ANE MIL Preset (0ms procedureIndex dispatch)
//!   [ / ]                    = Brightness (- / +)
//!   - / =                    = Harmonic Tilt (Even / Odd)
//!   , / .                    = Filtered Noise Mix (- / +)
//!   ESC                      = Quit

use std::io;
use std::sync::atomic::Ordering;

use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::prelude::*;
use ratatui::widgets::{Block, Borders, Paragraph};

use synth_engine::{MidiEvent, SynthEngine};
use synth_model::{MAX_VOICES, SynthPreset};

fn key_to_note(code: KeyCode) -> Option<u8> {
    match code {
        KeyCode::Char('z') => Some(48),
        KeyCode::Char('s') => Some(49),
        KeyCode::Char('x') => Some(50),
        KeyCode::Char('d') => Some(51),
        KeyCode::Char('c') => Some(52),
        KeyCode::Char('v') => Some(53),
        KeyCode::Char('g') => Some(54),
        KeyCode::Char('b') => Some(55),
        KeyCode::Char('h') => Some(56),
        KeyCode::Char('n') => Some(57),
        KeyCode::Char('j') => Some(58),
        KeyCode::Char('m') => Some(59),
        KeyCode::Char('q') => Some(60),
        KeyCode::Char('2') => Some(61),
        KeyCode::Char('w') => Some(62),
        KeyCode::Char('3') => Some(63),
        KeyCode::Char('e') => Some(64),
        KeyCode::Char('r') => Some(65),
        KeyCode::Char('5') => Some(66),
        KeyCode::Char('t') => Some(67),
        KeyCode::Char('6') => Some(68),
        KeyCode::Char('y') => Some(69),
        KeyCode::Char('7') => Some(70),
        KeyCode::Char('u') => Some(71),
        _ => None,
    }
}

fn note_name(note: u8) -> &'static str {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    NAMES[(note % 12) as usize]
}

fn spark_bar(val: f32) -> &'static str {
    const BARS: [&str; 8] = ["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"];
    let idx = ((val.clamp(0.0, 1.0)) * 7.0).round() as usize;
    BARS[idx.min(7)]
}

fn main() -> io::Result<()> {
    println!("ane-synth v2.0 — Multi-Procedure SwiGLU Neural Synthesizer on ANE");
    println!("Starting lock-free engine + dedicated ANE worker...");

    let mut engine = match SynthEngine::start() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("Failed to start engine: {}", e);
            return Ok(());
        }
    };

    let midi_ports = SynthEngine::list_midi_ports();
    let connected_midi = if !midi_ports.is_empty() {
        engine.connect_midi(0).ok()
    } else {
        None
    };

    terminal::enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let sender = engine.midi_sender();
    let telemetry = engine.telemetry();
    let mut active_notes: Vec<u8> = Vec::new();
    let mut last_note: Option<u8> = None;
    let mut preset = SynthPreset::WarmBrass;
    let mut brightness = 0.0f32;
    let mut tilt = 0.0f32;
    let mut noise = 0.10f32;

    loop {
        let ane_us = telemetry.ane_eval_us.load(Ordering::Relaxed);
        let dsp_us = telemetry.synth_dsp_us.load(Ordering::Relaxed);
        let active_v = telemetry.active_voices.load(Ordering::Relaxed);
        let direct = telemetry.direct_eval_active.load(Ordering::Relaxed);
        let ane_ok = telemetry.ane_available.load(Ordering::Relaxed);

        let mut spectrum = String::with_capacity(64);
        for k in 0..32 {
            let v = f32::from_bits(telemetry.spectrum_32[k].load(Ordering::Relaxed));
            spectrum.push_str(spark_bar(v));
            spectrum.push(' ');
        }

        terminal.draw(|f| {
            let area = f.area();
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Length(4),
                    Constraint::Length(4),
                    Constraint::Min(6),
                    Constraint::Length(3),
                ])
                .split(area);

            let mode_badge = if ane_ok {
                if direct {
                    "ANE DIRECT (_ANEClient)"
                } else {
                    "ANE DAEMON"
                }
            } else {
                "CPU FALLBACK"
            };
            let title = Paragraph::new(format!(
                " ANE-SYNTH v2.0  |  {}  |  Preset: [{}]  |  Voices: {}/{}",
                mode_badge,
                preset.name(),
                active_v,
                MAX_VOICES
            ))
            .block(Block::default().borders(Borders::ALL).title(" ane-synth "));
            f.render_widget(title, chunks[0]);

            let tel_line = format!(
                " ANE Worker: {:>4} µs (async, 0 audio-thread block)  │  Chebyshev FMA DSP: {:>4} µs  │  Bright: {:+.2}  Tilt: {:+.2}  Noise: {:.2}",
                ane_us, dsp_us, brightness, tilt, noise
            );
            let tel = Paragraph::new(tel_line)
                .block(Block::default().borders(Borders::ALL).title(" Telemetry "));
            f.render_widget(tel, chunks[1]);

            let spec = Paragraph::new(format!(" {}", spectrum))
                .block(Block::default().borders(Borders::ALL).title(" Live Harmonics (1..32) "));
            f.render_widget(spec, chunks[2]);

            let notes_str = if active_notes.is_empty() {
                "None".to_string()
            } else {
                active_notes
                    .iter()
                    .map(|&n| format!("{}{}", note_name(n), n / 12 - 1))
                    .collect::<Vec<_>>()
                    .join("  ")
            };
            let kb = Paragraph::new(vec![
                Line::from(format!("  Active Notes: {}", notes_str)),
                Line::from("  Upper:  Q 2 W 3 E R 5 T 6 Y 7 U  =  C4 .. B4"),
                Line::from("  Lower:  Z S X D C V G B H N J M  =  C3 .. B3"),
                Line::from("  Presets (0ms): F1 Brass  │  F2 Strings  │  F3 Bell  │  F4 Pad  (or ! @ # $)"),
                Line::from("  Timbre: [ / ] Brightness  │  - / = Tilt  │  , / . Noise"),
                Line::from(format!(
                    "  Last note: {}",
                    last_note
                        .map(|n| format!("{}{} (MIDI {})", note_name(n), n / 12 - 1, n))
                        .unwrap_or_default()
                )),
            ])
            .block(Block::default().borders(Borders::ALL).title(" Keyboard & Controls "));
            f.render_widget(kb, chunks[3]);

            let midi_str = match &connected_midi {
                Some(name) => format!("MIDI: {}  │  ", name),
                None => "No MIDI  │  ".to_string(),
            };
            let status = Paragraph::new(format!(" {}ESC to quit", midi_str))
                .block(Block::default().borders(Borders::ALL));
            f.render_widget(status, chunks[4]);
        })?;

        if event::poll(std::time::Duration::from_millis(16))? {
            if let Event::Key(key) = event::read()? {
                if key.code == KeyCode::Esc {
                    break;
                }
                if key.kind == KeyEventKind::Press {
                    match key.code {
                        KeyCode::F(1) | KeyCode::Char('!') => {
                            preset = SynthPreset::WarmBrass;
                            sender.send(MidiEvent::SetPreset(preset));
                        }
                        KeyCode::F(2) | KeyCode::Char('@') => {
                            preset = SynthPreset::BowedStrings;
                            sender.send(MidiEvent::SetPreset(preset));
                        }
                        KeyCode::F(3) | KeyCode::Char('#') => {
                            preset = SynthPreset::FmGlassBell;
                            sender.send(MidiEvent::SetPreset(preset));
                        }
                        KeyCode::F(4) | KeyCode::Char('$') => {
                            preset = SynthPreset::DeepAnalogPad;
                            sender.send(MidiEvent::SetPreset(preset));
                        }
                        KeyCode::Char('[') => {
                            brightness = (brightness - 0.1).clamp(-1.0, 1.0);
                            sender.send(MidiEvent::SetBrightness(brightness));
                        }
                        KeyCode::Char(']') => {
                            brightness = (brightness + 0.1).clamp(-1.0, 1.0);
                            sender.send(MidiEvent::SetBrightness(brightness));
                        }
                        KeyCode::Char('-') => {
                            tilt = (tilt - 0.1).clamp(-1.0, 1.0);
                            sender.send(MidiEvent::SetHarmonicTilt(tilt));
                        }
                        KeyCode::Char('=') => {
                            tilt = (tilt + 0.1).clamp(-1.0, 1.0);
                            sender.send(MidiEvent::SetHarmonicTilt(tilt));
                        }
                        KeyCode::Char(',') => {
                            noise = (noise - 0.05).clamp(0.0, 1.0);
                            sender.send(MidiEvent::SetNoiseMix(noise));
                        }
                        KeyCode::Char('.') => {
                            noise = (noise + 0.05).clamp(0.0, 1.0);
                            sender.send(MidiEvent::SetNoiseMix(noise));
                        }
                        _ => {}
                    }
                }

                if let Some(note) = key_to_note(key.code) {
                    match key.kind {
                        KeyEventKind::Press => {
                            if !active_notes.contains(&note) {
                                sender.send(MidiEvent::NoteOn {
                                    note,
                                    velocity: 100,
                                });
                                active_notes.push(note);
                                last_note = Some(note);
                            }
                        }
                        KeyEventKind::Release => {
                            sender.send(MidiEvent::NoteOff { note });
                            active_notes.retain(|&n| n != note);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    engine.stop();
    terminal::disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    println!("Goodbye!");
    Ok(())
}
