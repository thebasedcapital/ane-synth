//! Integration Audio QA regression suite for `ane-render`.
//! Verifies SHA-256 determinism, SMF MIDI parsing, steady-state THD/SNR/DC bounds,
//! voice-steal discontinuity bounds, NaN/Inf/denormal guards, and 106-byte Timbre DNA rendering.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_ane-render")
}

fn tmp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ane_qa_{}_{}", std::process::id(), name))
}

fn extract_num(json: &str, key: &str) -> f64 {
    let needle = format!("\"{key}\":");
    let pos = json.find(&needle).unwrap_or_else(|| panic!("missing key {key} in {json}"));
    let rest = json[pos + needle.len()..].trim_start();
    let end = rest
        .find(|c: char| c == ',' || c == '\n' || c == '}')
        .unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().unwrap()
}

fn extract_str(json: &str, key: &str) -> String {
    let needle = format!("\"{key}\":");
    let pos = json.find(&needle).unwrap();
    let rest = json[pos + needle.len()..].trim_start();
    let q1 = rest.find('"').unwrap() + 1;
    let q2 = rest[q1..].find('"').unwrap();
    rest[q1..q1 + q2].to_string()
}

fn make_smf_format0() -> Vec<u8> {
    let mut track = Vec::new();
    // Tempo 120 BPM = 500000 us/qn
    track.extend_from_slice(&[0x00, 0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20]);
    // C4, E4, G4 chord on at tick 0, off at tick 480
    track.extend_from_slice(&[0x00, 0x90, 60, 100]);
    track.extend_from_slice(&[0x00, 0x90, 64, 96]);
    track.extend_from_slice(&[0x00, 0x90, 67, 92]);
    track.extend_from_slice(&[0x83, 0x60, 0x80, 60, 0]); // delta 480
    track.extend_from_slice(&[0x00, 0x80, 64, 0]);
    track.extend_from_slice(&[0x00, 0x80, 67, 0]);
    track.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]); // End of track

    let mut smf = Vec::new();
    smf.extend_from_slice(b"MThd");
    smf.extend_from_slice(&6u32.to_be_bytes());
    smf.extend_from_slice(&0u16.to_be_bytes()); // format 0
    smf.extend_from_slice(&1u16.to_be_bytes()); // 1 track
    smf.extend_from_slice(&480u16.to_be_bytes()); // 480 PPQN
    smf.extend_from_slice(b"MTrk");
    smf.extend_from_slice(&(track.len() as u32).to_be_bytes());
    smf.extend_from_slice(&track);
    smf
}

#[test]
fn qa_determinism_sha256_identical_renders() {
    let input = tmp_path("det.json");
    let w1 = tmp_path("det1.wav");
    let r1 = tmp_path("det1.json");
    let w2 = tmp_path("det2.wav");
    let r2 = tmp_path("det2.json");
    fs::write(
        &input,
        r#"{"notes":[{"note":69,"velocity":110,"start_sec":0.0,"duration_sec":0.25}]}"#,
    )
    .unwrap();

    for (w, r) in [(&w1, &r1), (&w2, &r2)] {
        let st = Command::new(bin())
            .args(["-i", input.to_str().unwrap(), "-o", w.to_str().unwrap(), "-r", r.to_str().unwrap()])
            .status()
            .unwrap();
        assert!(st.success());
    }
    assert_eq!(fs::read(&w1).unwrap(), fs::read(&w2).unwrap());
    let j1 = fs::read_to_string(&r1).unwrap();
    let j2 = fs::read_to_string(&r2).unwrap();
    assert_eq!(extract_str(&j1, "sha256_wav"), extract_str(&j2, "sha256_wav"));
}

#[test]
fn qa_steady_state_thd_snr_dc_and_guards() {
    let input = tmp_path("a4.json");
    let wav = tmp_path("a4.wav");
    let rep = tmp_path("a4.report.json");
    fs::write(
        &input,
        r#"{"notes":[{"note":69,"velocity":110,"start_sec":0.0,"duration_sec":0.6}]}"#,
    )
    .unwrap();

    let st = Command::new(bin())
        .args([
            "-i", input.to_str().unwrap(),
            "-o", wav.to_str().unwrap(),
            "-r", rep.to_str().unwrap(),
            "--sample-rate", "48000",
            "--channels", "1",
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let wav_bytes = fs::read(&wav).unwrap();
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    assert_eq!(u16::from_le_bytes([wav_bytes[20], wav_bytes[21]]), 3); // IEEE float

    let json = fs::read_to_string(&rep).unwrap();
    assert_eq!(extract_num(&json, "nan_count"), 0.0);
    assert_eq!(extract_num(&json, "inf_count"), 0.0);
    assert_eq!(extract_num(&json, "denormal_count"), 0.0);
    assert!(extract_num(&json, "dc_offset").abs() < 1e-3);
    assert!(extract_num(&json, "thd_db") < -60.0);
    assert!(extract_num(&json, "snr_db") > 60.0);
}

#[test]
fn qa_midi_smf_render_and_guards() {
    let mid = tmp_path("chord.mid");
    let wav = tmp_path("chord.wav");
    let rep = tmp_path("chord.report.json");
    fs::write(&mid, make_smf_format0()).unwrap();

    let st = Command::new(bin())
        .args(["-i", mid.to_str().unwrap(), "-o", wav.to_str().unwrap(), "-r", rep.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success());

    let json = fs::read_to_string(&rep).unwrap();
    assert_eq!(extract_num(&json, "nan_count"), 0.0);
    assert_eq!(extract_num(&json, "inf_count"), 0.0);
    assert!(extract_num(&json, "peak_linear") > 0.05);
    assert!(extract_num(&json, "dc_offset").abs() < 1e-3);
    assert!(extract_num(&json, "max_sample_delta") < 0.25);
}

#[test]
fn qa_voice_steal_and_note_on_discontinuity_bounds() {
    let input = tmp_path("steal.json");
    let wav = tmp_path("steal.wav");
    let rep = tmp_path("steal.report.json");
    let mut notes = Vec::new();
    for i in 0..12 {
        notes.push(format!(
            r#"{{"note":{},"velocity":110,"start_sec":{:.3},"duration_sec":0.5}}"#,
            60 + i,
            i as f64 * 0.025
        ));
    }
    fs::write(&input, format!(r#"{{"notes":[{}]}}"#, notes.join(","))).unwrap();

    let st = Command::new(bin())
        .args([
            "-i", input.to_str().unwrap(),
            "-o", wav.to_str().unwrap(),
            "-r", rep.to_str().unwrap(),
            "--voices", "4",
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let json = fs::read_to_string(&rep).unwrap();
    assert!(extract_num(&json, "voice_steals") >= 8.0);
    assert_eq!(extract_num(&json, "nan_count"), 0.0);
    assert!(extract_num(&json, "max_sample_delta") < 0.20);
}

#[test]
fn qa_timbre_dna_reinsch_render_and_guards() {
    let input = tmp_path("dna.json");
    let wav = tmp_path("dna.wav");
    let rep = tmp_path("dna.report.json");
    fs::write(
        &input,
        r#"{"notes":[{"note":60,"velocity":110,"start_sec":0.0,"duration_sec":0.3},{"note":67,"velocity":100,"start_sec":0.05,"duration_sec":0.3}]}"#,
    )
    .unwrap();

    let st = Command::new(bin())
        .args([
            "-i", input.to_str().unwrap(),
            "-o", wav.to_str().unwrap(),
            "-r", rep.to_str().unwrap(),
            "--dna", "bell",
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let json = fs::read_to_string(&rep).unwrap();
    assert_eq!(extract_num(&json, "nan_count"), 0.0);
    assert_eq!(extract_num(&json, "inf_count"), 0.0);
    assert_eq!(extract_num(&json, "denormal_count"), 0.0);
    assert!(extract_num(&json, "peak_linear") > 0.01);
}
