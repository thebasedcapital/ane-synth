//! ane-synth — Neural Hardware Synthesizer on Apple Neural Engine
//!
//! Keyboard mapping (computer keyboard → MIDI notes):
//!   Z S X D C V G B H N J M  = C3 to B3 (chromatic)
//!   Q 2 W 3 E R 5 T 6 Y 7 U  = C4 to B4

use std::io;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::execute;
use ratatui::prelude::*;
use ratatui::widgets::{Block, Borders, Paragraph};

use synth_engine::{MidiEvent, SynthEngine};

fn key_to_note(code: KeyCode) -> Option<u8> {
    match code {
        // Lower row: C3-B3
        KeyCode::Char('z') => Some(48), // C3
        KeyCode::Char('s') => Some(49), // C#3
        KeyCode::Char('x') => Some(50), // D3
        KeyCode::Char('d') => Some(51), // D#3
        KeyCode::Char('c') => Some(52), // E3
        KeyCode::Char('v') => Some(53), // F3
        KeyCode::Char('g') => Some(54), // F#3
        KeyCode::Char('b') => Some(55), // G3
        KeyCode::Char('h') => Some(56), // G#3
        KeyCode::Char('n') => Some(57), // A3
        KeyCode::Char('j') => Some(58), // A#3
        KeyCode::Char('m') => Some(59), // B3
        // Upper row: C4-B4
        KeyCode::Char('q') => Some(60), // C4
        KeyCode::Char('2') => Some(61), // C#4
        KeyCode::Char('w') => Some(62), // D4
        KeyCode::Char('3') => Some(63), // D#4
        KeyCode::Char('e') => Some(64), // E4
        KeyCode::Char('r') => Some(65), // F4
        KeyCode::Char('5') => Some(66), // F#4
        KeyCode::Char('t') => Some(67), // G4
        KeyCode::Char('6') => Some(68), // G#4
        KeyCode::Char('y') => Some(69), // A4 (440Hz)
        KeyCode::Char('7') => Some(70), // A#4
        KeyCode::Char('u') => Some(71), // B4
        _ => None,
    }
}

fn note_name(note: u8) -> &'static str {
    const NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    NAMES[(note % 12) as usize]
}

fn main() -> io::Result<()> {
    println!("ane-synth — Neural Hardware Synthesizer");
    println!("Starting engine...");

    let engine = match SynthEngine::start() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("Failed to start engine: {}", e);
            return Ok(());
        }
    };

    // Try to connect MIDI
    let midi_ports = SynthEngine::list_midi_ports();
    if !midi_ports.is_empty() {
        eprintln!("[app] Available MIDI ports:");
        for (i, name) in midi_ports.iter().enumerate() {
            eprintln!("  [{}] {}", i, name);
        }
    }

    // Enter TUI
    terminal::enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let sender = engine.midi_sender();
    let mut active_notes: Vec<u8> = Vec::new();
    let mut last_note: Option<u8> = None;

    loop {
        terminal.draw(|f| {
            let area = f.area();

            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Length(5),
                    Constraint::Min(3),
                    Constraint::Length(3),
                ])
                .split(area);

            // Title
            let title = Paragraph::new("ANE-SYNTH  |  Neural Hardware Synthesizer on Apple Neural Engine")
                .block(Block::default().borders(Borders::ALL).title(" ane-synth "));
            f.render_widget(title, chunks[0]);

            // Active notes
            let notes_str = if active_notes.is_empty() {
                "No active notes".to_string()
            } else {
                active_notes.iter()
                    .map(|&n| format!("{}{}", note_name(n), n / 12 - 1))
                    .collect::<Vec<_>>()
                    .join("  ")
            };
            let notes = Paragraph::new(notes_str)
                .block(Block::default().borders(Borders::ALL).title(" Active Notes "));
            f.render_widget(notes, chunks[1]);

            // Keyboard layout
            let kb = Paragraph::new(vec![
                Line::from("  Upper:  Q 2 W 3 E R 5 T 6 Y 7 U  =  C4 .. B4"),
                Line::from("  Lower:  Z S X D C V G B H N J M  =  C3 .. B3"),
                Line::from(""),
                Line::from(format!("  Last note: {}", last_note.map(|n| format!("{}{} (MIDI {})", note_name(n), n/12-1, n)).unwrap_or_default())),
            ])
            .block(Block::default().borders(Borders::ALL).title(" Keyboard "));
            f.render_widget(kb, chunks[2]);

            // Status bar
            let midi_str = if midi_ports.is_empty() {
                "No MIDI  |  ".to_string()
            } else {
                format!("MIDI: {}  |  ", midi_ports[0])
            };
            let status = Paragraph::new(format!("{}ESC to quit", midi_str))
                .block(Block::default().borders(Borders::ALL));
            f.render_widget(status, chunks[3]);
        })?;

        // Poll events (16ms = ~60fps)
        if event::poll(std::time::Duration::from_millis(16))? {
            if let Event::Key(key) = event::read()? {
                if key.code == KeyCode::Esc {
                    break;
                }

                if let Some(note) = key_to_note(key.code) {
                    match key.kind {
                        KeyEventKind::Press => {
                            if !active_notes.contains(&note) {
                                sender.send(MidiEvent::NoteOn { note, velocity: 100 });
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

    // Cleanup
    engine.stop();
    terminal::disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    println!("Goodbye!");

    Ok(())
}
