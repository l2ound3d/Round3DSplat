//! JSONL / filesystem protocol between Rust supervisor and Python gsplat worker.
//!
//! Messages are newline-delimited JSON on the worker's stdout (and optionally
//! mirrored to `progress.json` in the job directory). Stderr is free-form logs.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Protocol version — bump when breaking JSON shapes.
pub const PROTOCOL_VERSION: u32 = 1;

/// Envelope for every JSONL line from the worker.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerEvent {
    Hello(WorkerHello),
    Progress(WorkerProgress),
    Preview(WorkerPreview),
    Log(WorkerLog),
    Done(WorkerDone),
    Error(WorkerError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerHello {
    pub protocol_version: u32,
    pub worker: String,
    pub pid: Option<u32>,
}

/// Training / pipeline progress for the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// Parse one JSONL line into a [`WorkerEvent`].
pub fn parse_event_line(line: &str) -> Result<WorkerEvent, serde_json::Error> {
    serde_json::from_str(line.trim())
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
            eta_secs: Some(120.0),
            message: Some("mcmc".into()),
        });
        let line = serde_json::to_string(&ev).unwrap();
        let parsed = parse_event_line(&line).unwrap();
        match parsed {
            WorkerEvent::Progress(p) => {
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
            WorkerEvent::Hello(h) => {
                assert_eq!(h.protocol_version, PROTOCOL_VERSION);
                assert_eq!(h.worker, "gsplat");
            }
            other => panic!("unexpected: {other:?}"),
        }
    }
}
