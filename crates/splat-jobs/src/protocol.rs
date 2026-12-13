//! JSONL / filesystem protocol between Rust supervisor and Python gsplat worker.
//!
//! Messages are newline-delimited JSON on the worker's stdout (and optionally
//! mirrored to `progress.json` in the job directory). Stderr is free-form logs.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Protocol version — bump when breaking JSON shapes.
pub const PROTOCOL_VERSION: u32 = 1;

/// Envelope for every JSONL line from the worker.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerEvent {
    Hello(WorkerHello),
    Progress(WorkerProgress),
    Preview(WorkerPreview),
    /// Mid-train SH-0 PLY snapshot ready under the job directory.
    PreviewReady(WorkerPreviewReady),
    Log(WorkerLog),
    Done(WorkerDone),
    Error(WorkerError),
    /// Forward-compatible fallback when `type` is missing or unrecognized.
    #[serde(rename = "unknown")]
    Unknown(WorkerUnknown),
}

/// Raw payload for an unrecognized (or typeless) worker event.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkerUnknown {
    /// Original `type` string when present; empty if the field was missing.
    #[serde(default)]
    pub type_name: String,
    /// Full JSON object as received (includes `type` when present).
    pub raw: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerHello {
    pub protocol_version: u32,
    pub worker: String,
    pub pid: Option<u32>,
}

/// Training / pipeline progress for the UI.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkerProgress {
    /// 0.0–1.0 when known; omit or null if unknown.
    #[serde(default)]
    pub fraction: Option<f32>,
    #[serde(default)]
    pub iter: Option<u64>,
    #[serde(default)]
    pub max_iter: Option<u64>,
    #[serde(default)]
    pub loss: Option<f64>,
    /// Eval PSNR from the trainer when known (dB).
    #[serde(default)]
    pub psnr: Option<f64>,
    #[serde(default)]
    pub eta_secs: Option<f64>,
    #[serde(default)]
    pub message: Option<String>,
}

/// Path to a preview image written under the job directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerPreview {
    pub path: PathBuf,
    #[serde(default)]
    pub iter: Option<u64>,
}

/// Path to an atomic mid-train `live_preview.ply` (SH-0 / DC only).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerPreviewReady {
    pub path: PathBuf,
    #[serde(default)]
    pub iter: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerLog {
    pub level: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerDone {
    pub success: bool,
    #[serde(default)]
    pub outputs: Vec<PathBuf>,
    #[serde(default)]
    pub message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerError {
    pub message: String,
    #[serde(default)]
    pub retriable: bool,
}

/// Control messages the supervisor may write to worker stdin (future).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SupervisorCommand {
    Cancel,
    /// Request a preview snapshot if the worker supports it.
    SnapshotPreview,
}

/// Outcome of parsing one stdout line.
#[derive(Debug, Clone)]
pub enum ParsedLine {
    /// Blank / whitespace-only line — skip.
    Blank,
    /// A decoded worker event (including [`WorkerEvent::Unknown`]).
    Event(WorkerEvent),
}

/// Parse one JSONL line into a [`ParsedLine`].
///
/// Blank lines return [`ParsedLine::Blank`] (not an error). Unknown `type`
/// values return [`WorkerEvent::Unknown`] instead of failing deserialization.
pub fn parse_event_line(line: &str) -> Result<ParsedLine, serde_json::Error> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(ParsedLine::Blank);
    }
    let value: serde_json::Value = serde_json::from_str(trimmed)?;
    Ok(ParsedLine::Event(event_from_value(value)?))
}

fn event_from_value(value: serde_json::Value) -> Result<WorkerEvent, serde_json::Error> {
    let type_name = value
        .get("type")
        .and_then(|t| t.as_str())
        .unwrap_or_default();

    match type_name {
        "hello" => Ok(WorkerEvent::Hello(serde_json::from_value(value)?)),
        "progress" => Ok(WorkerEvent::Progress(serde_json::from_value(value)?)),
        "preview" => Ok(WorkerEvent::Preview(serde_json::from_value(value)?)),
        "preview_ready" => Ok(WorkerEvent::PreviewReady(serde_json::from_value(value)?)),
        "log" => Ok(WorkerEvent::Log(serde_json::from_value(value)?)),
        "done" => Ok(WorkerEvent::Done(serde_json::from_value(value)?)),
        "error" => Ok(WorkerEvent::Error(serde_json::from_value(value)?)),
        other => Ok(WorkerEvent::Unknown(WorkerUnknown {
            type_name: other.to_string(),
            raw: value,
        })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_progress() {
        let ev = WorkerEvent::Progress(WorkerProgress {
            fraction: Some(0.25),
            iter: Some(1000),
            max_iter: Some(30_000),
            loss: Some(0.042),
            psnr: None,
            eta_secs: Some(120.0),
            message: Some("mcmc".into()),
        });
        let line = serde_json::to_string(&ev).unwrap();
        match parse_event_line(&line).unwrap() {
            ParsedLine::Event(WorkerEvent::Progress(p)) => {
                assert_eq!(p.iter, Some(1000));
                assert!((p.fraction.unwrap() - 0.25).abs() < 1e-6);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn hello_has_protocol_version() {
        let line = r#"{"type":"hello","protocol_version":1,"worker":"gsplat","pid":1234}"#;
        match parse_event_line(line).unwrap() {
            ParsedLine::Event(WorkerEvent::Hello(h)) => {
                assert_eq!(h.protocol_version, PROTOCOL_VERSION);
                assert_eq!(h.worker, "gsplat");
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn unknown_event_type_is_fallback() {
        let line = r#"{"type":"heartbeat","seq":7}"#;
        match parse_event_line(line).unwrap() {
            ParsedLine::Event(WorkerEvent::Unknown(u)) => {
                assert_eq!(u.type_name, "heartbeat");
                assert_eq!(u.raw["seq"], 7);
            }
            other => panic!("expected Unknown, got {other:?}"),
        }
    }

    #[test]
    fn blank_lines_are_skipped() {
        assert!(matches!(parse_event_line("").unwrap(), ParsedLine::Blank));
        assert!(matches!(
            parse_event_line("   \t  ").unwrap(),
            ParsedLine::Blank
        ));
        assert!(matches!(parse_event_line("\n").unwrap(), ParsedLine::Blank));
    }

    #[test]
    fn missing_type_is_unknown_not_error() {
        let line = r#"{"msg":"no type field"}"#;
        match parse_event_line(line).unwrap() {
            ParsedLine::Event(WorkerEvent::Unknown(u)) => {
                assert!(u.type_name.is_empty());
                assert_eq!(u.raw["msg"], "no type field");
            }
            other => panic!("expected Unknown, got {other:?}"),
        }
    }

    #[test]
    fn preview_ready_event_parses() {
        let line = r#"{"type":"preview_ready","path":"live_preview.ply","iter":420}"#;
        match parse_event_line(line).unwrap() {
            ParsedLine::Event(WorkerEvent::PreviewReady(p)) => {
                assert_eq!(p.path, PathBuf::from("live_preview.ply"));
                assert_eq!(p.iter, Some(420));
            }
            other => panic!("expected PreviewReady, got {other:?}"),
        }
    }

    #[test]
    fn preview_ready_roundtrip() {
        let ev = WorkerEvent::PreviewReady(WorkerPreviewReady {
            path: PathBuf::from("jobs/train-1/live_preview.ply"),
            iter: Some(500),
        });
        let line = serde_json::to_string(&ev).unwrap();
        assert!(line.contains("preview_ready"));
        match parse_event_line(&line).unwrap() {
            ParsedLine::Event(WorkerEvent::PreviewReady(p)) => {
                assert_eq!(p.iter, Some(500));
                assert!(p.path.ends_with("live_preview.ply"));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }
}
