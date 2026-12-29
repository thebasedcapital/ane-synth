//! ane-synth v2.2 — Real-Time Neural Synthesizer on Apple Neural Engine
//!
//! Controls:
//!   Z S X D C V G B H N J M  = C3 to B3
//!   Q 2 W 3 E R 5 T 6 Y 7 U  = C4 to B4
//!   F1..F4 or ! @ # $        = Switch ANE MIL Preset (0ms procedureIndex dispatch)
//!   K                        = Silicon X-Ray Kill-Switch (Live ANE vs CPU FP32 SwiGLU)
//!   Shift+R (or /)           = Live 1.5s Mic Clone -> 106-byte Timbre DNA -> Orion Hot-Swap
//!   [ / ]                    = Brightness (- / +)
//!   - / =                    = Harmonic Tilt (Even / Odd)
//!   , / .                    = Filtered Noise Mix (- / +)
//!   ESC                      = Quit

use std::io;
use std::sync::atomic::Ordering;
use std::sync::mpsc;

use clap::Parser;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::prelude::*;
use ratatui::widgets::{Block, Borders, Paragraph};

use synth_engine::{MidiEvent, SynthEngine};
use synth_model::timbre_dna::TimbreDna;
use synth_model::{MAX_VOICES, SynthPreset};

#[derive(Parser)]
#[command(
    name = "ane-synth",
    about = "Real-Time Neural Synthesizer on Apple Neural Engine with Live Silicon X-Ray & Timbre DNA"
)]
struct Cli {
    /// Boot directly into a 106-byte Timbre DNA URI (anesynth://v1/...) or preset name
    #[arg(long)]
    dna: Option<String>,
    /// Capture live audio from your Mac microphone for N seconds on startup and clone it into a playable ANE instrument
    #[arg(long, num_args = 0..=1, default_missing_value = "2.0")]
    mic: Option<f32>,
}

fn resolve_cli_dna(spec: &str) -> Result<TimbreDna, String> {
    if spec.starts_with("anesynth://") {
        return TimbreDna::from_uri(spec);
    }
    match spec.to_lowercase().as_str() {
        "brass" | "warm_brass" => Ok(TimbreDna::from_preset(SynthPreset::WarmBrass)),
        "strings" | "bowed_strings" => Ok(TimbreDna::from_preset(SynthPreset::BowedStrings)),
        "bell" | "glass_bell" => Ok(TimbreDna::from_preset(SynthPreset::FmGlassBell)),
        "pad" | "analog_pad" => Ok(TimbreDna::from_preset(SynthPreset::DeepAnalogPad)),
        other => Err(format!("unknown DNA URI or preset: {other}")),
    }
}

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
    let cli = Cli::parse();
    println!("ane-synth v2.3 — Neural Synthesizer on Apple Neural Engine (Silicon X-Ray + Timbre DNA)");

    let initial_dna: Option<TimbreDna> = if let Some(secs) = cli.mic {
        println!(
            "Listening on microphone for {:.1}s... tap a mug, glass, or pluck a string!",
            secs
        );
        match synth_engine::capture_mic_audio(secs) {
            Ok((samples, sr)) => {
                let dna = TimbreDna::clone_from_audio(&samples, sr, "MicClone");
                println!(
                    "Cloned '{}' (F0={:.1} Hz, B={:.5}) -> {}",
                    dna.name,
                    dna.source_f0_hz,
                    dna.inharmonicity_b,
                    dna.to_uri()
                );
                Some(dna)
            }
            Err(e) => {
                eprintln!("Mic capture failed ({e}); starting with default presets.");
                None
            }
        }
    } else if let Some(ref spec) = cli.dna {
        match resolve_cli_dna(spec) {
            Ok(dna) => {
                println!("Loaded Timbre DNA '{}' ({})", dna.name, dna.to_uri());
                Some(dna)
            }
            Err(e) => {
                eprintln!("Invalid --dna argument: {e}");
                return Ok(());
            }
        }
    } else {
        None
    };

    let mut active_dna_info: Option<(String, String)> = initial_dna
        .as_ref()
        .map(|d| (d.name.clone(), d.to_uri()));

    println!("Starting lock-free engine + dedicated ANE worker...");
    let mut engine = match SynthEngine::start_with_dna(initial_dna) {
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
    let mut kill_switch_cpu = false;
    let mut mic_status: Option<String> = None;
    let mut mic_rx: Option<mpsc::Receiver<Result<TimbreDna, String>>> = None;

    loop {
        if let Some(ref rx) = mic_rx {
            if let Ok(res) = rx.try_recv() {
                match res {
                    Ok(dna) => {
                        let uri = dna.to_uri();
                        let label = dna.name.clone();
                        let f0 = dna.source_f0_hz;
                        let b = dna.inharmonicity_b;
                        engine.hot_swap_dna(dna);
                        active_dna_info = Some((label.clone(), uri));
                        mic_status = Some(format!(
                            "Cloned '{}' (F0={:.1}Hz, B={:.5}) -> Orion ANE hot-swapped!",
                            label, f0, b
                        ));
                    }
                    Err(e) => {
                        mic_status = Some(format!("Mic clone error: {e}"));
                    }
                }
                mic_rx = None;
            }
        }

        let ane_us = telemetry.ane_eval_us.load(Ordering::Relaxed);
        let dsp_us = telemetry.synth_dsp_us.load(Ordering::Relaxed);
        let active_v = telemetry.active_voices.load(Ordering::Relaxed);
        let direct = telemetry.direct_eval_active.load(Ordering::Relaxed);
        let ane_ok = telemetry.ane_available.load(Ordering::Relaxed);
        let xruns = telemetry.xrun_count.load(Ordering::Relaxed);
        let dna_on = telemetry.dna_active.load(Ordering::Relaxed);
        let swap_us = telemetry.dna_swap_us.load(Ordering::Relaxed);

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
                    Constraint::Min(8),
                    Constraint::Length(3),
                ])
                .split(area);

            let (mode_badge, badge_style) = if kill_switch_cpu {
                (
                    "SILICON X-RAY: CPU KILL-SWITCH (FP32 SwiGLU)",
                    Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                )
            } else if ane_ok {
                let s = if direct {
                    "APPLE M4 ANE (LIVE)"
                } else {
                    "ANE DAEMON (LIVE)"
                };
                (
                    s,
                    Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
                )
            } else {
                ("CPU FALLBACK", Style::default().fg(Color::Yellow))
            };

            let inst_label = if dna_on {
                active_dna_info
                    .as_ref()
                    .map(|(n, _)| format!("DNA:{n}"))
                    .unwrap_or_else(|| "Custom DNA".to_string())
            } else {
                preset.name().to_string()
            };

            let title = Paragraph::new(format!(
                " ANE-SYNTH v2.3  |  {}  |  Instrument: [{}]  |  Voices: {}/{}",
                mode_badge, inst_label, active_v, MAX_VOICES
            ))
            .style(badge_style)
            .block(Block::default().borders(Borders::ALL).title(" ane-synth "));
            f.render_widget(title, chunks[0]);

            let rt_x = if ane_us > 0 {
                11_610.0 / ane_us as f64
            } else {
                0.0
            };
            let tel_line = format!(
                " Neural Eval: {:>6} µs ({:.1}x RT, XRUNs: {})  │  DSP: {:>4} µs  │  Orion Swap: {:.2} ms  │  Bright: {:+.2}  Tilt: {:+.2}  Noise: {:.2}",
                ane_us,
                rt_x,
                xruns,
                dsp_us,
                swap_us as f64 / 1000.0,
                brightness,
                tilt,
                noise
            );
            let tel_style = if kill_switch_cpu || ane_us > 11_610 {
                Style::default().fg(Color::Red)
            } else {
                Style::default().fg(Color::Cyan)
            };
            let tel = Paragraph::new(tel_line)
                .style(tel_style)
                .block(Block::default().borders(Borders::ALL).title(" Silicon X-Ray Telemetry (Budget: 11,610 µs) "));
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

            let dna_line = if let Some((ref name, ref uri)) = active_dna_info {
                format!("  Active DNA ({name}): {uri}")
            } else {
                "  Active DNA: None (press '/' to live-clone from mic into a 106-byte URI)".to_string()
            };

            let kb = Paragraph::new(vec![
                Line::from(format!("  Active Notes: {}", notes_str)),
                Line::from("  Upper:  Q 2 W 3 E R 5 T 6 Y 7 U  =  C4 .. B4"),
                Line::from("  Lower:  Z S X D C V G B H N J M  =  C3 .. B3"),
                Line::from("  Presets (0ms): F1 Brass  │  F2 Strings  │  F3 Bell  │  F4 Pad  (or ! @ # $)"),
                Line::from("  Silicon X-Ray: [K] Toggle ANE <-> CPU Kill-Switch  │  [/] Live 1.5s Mic Clone -> Orion Hot-Swap"),
                Line::from("  Timbre: [ / ] Brightness  │  - / = Tilt  │  , / . Noise"),
                Line::from(dna_line),
                Line::from(format!(
                    "  Status: {}",
                    mic_status.as_deref().unwrap_or_else(|| {
                        if last_note.is_some() {
                            "Playing live"
                        } else {
                            "Ready — hold a chord and hit [K] to watch ANE vs CPU!"
                        }
                    })
                )),
            ])
            .block(Block::default().borders(Borders::ALL).title(" Keyboard, DNA & Silicon X-Ray Controls "));
            f.render_widget(kb, chunks[3]);

            let midi_str = match &connected_midi {
                Some(name) => format!("MIDI: {}  │  ", name),
                None => "No MIDI  │  ".to_string(),
            };
            let status = Paragraph::new(format!(
                " {}[K] Kill-Switch  │  [/] Mic Clone  │  ESC to quit",
                midi_str
            ))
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
                            engine.clear_dna();
                            sender.send(MidiEvent::SetPreset(preset));
                        }
                        KeyCode::F(2) | KeyCode::Char('@') => {
                            preset = SynthPreset::BowedStrings;
                            engine.clear_dna();
                            sender.send(MidiEvent::SetPreset(preset));
                        }
                        KeyCode::F(3) | KeyCode::Char('#') => {
                            preset = SynthPreset::FmGlassBell;
                            engine.clear_dna();
                            sender.send(MidiEvent::SetPreset(preset));
                        }
                        KeyCode::F(4) | KeyCode::Char('$') => {
                            preset = SynthPreset::DeepAnalogPad;
                            engine.clear_dna();
                            sender.send(MidiEvent::SetPreset(preset));
                        }
                        KeyCode::Char('k') | KeyCode::Char('K') => {
                            kill_switch_cpu = !kill_switch_cpu;
                            engine.set_kill_switch_cpu(kill_switch_cpu);
                            mic_status = Some(if kill_switch_cpu {
                                "SILICON X-RAY: ANE KILLED -> Running SwiGLU MLP on CPU!".to_string()
                            } else {
                                "SILICON X-RAY: Apple M4 ANE RESTORED (~66 µs, 175x RT)".to_string()
                            });
                        }
                        KeyCode::Char('/') | KeyCode::Char('R') => {
                            if mic_rx.is_none() {
                                mic_status = Some("RECORDING 1.5s from mic... tap an object now!".to_string());
                                let (tx, rx) = mpsc::channel();
                                mic_rx = Some(rx);
                                std::thread::spawn(move || {
                                    let res = synth_engine::capture_mic_audio(1.5).map(|(s, sr)| {
                                        TimbreDna::clone_from_audio(&s, sr, "LiveMic")
                                    });
                                    let _ = tx.send(res);
                                });
                            }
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
