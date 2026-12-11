//! Job queue stubs and JSONL worker protocol types.
//!
//! See `docs/worker-protocol.md` for the full contract between the Rust
//! supervisor and the future Python gsplat worker.

mod protocol;

pub use protocol::*;

use splat_core::TrainerKind;
use std::path::PathBuf;

/// Identifier for a queued or running job.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct JobId(pub String);

/// High-level job kind in the pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    ExtractFrames,
    ColmapSfm,
    Train,
    Export,
}

/// Snapshot of a job the UI can display.
#[derive(Debug, Clone)]
pub struct JobStatus {
    pub id: JobId,
    pub kind: JobKind,
    pub state: JobState,
    pub progress: Option<WorkerProgress>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

/// Placeholder supervisor — spawn/cancel wiring comes later.
#[derive(Debug, Default)]
pub struct JobSupervisor {
    pub jobs: Vec<JobStatus>,
}

impl JobSupervisor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Future: enqueue a train job and spawn the worker subprocess.
    pub fn enqueue_train(&mut self, id: impl Into<String>, trainer: TrainerKind) -> JobId {
        let id = JobId(id.into());
        tracing::info!(job_id = %id.0, ?trainer, "enqueue train (stub)");
        self.jobs.push(JobStatus {
            id: id.clone(),
            kind: JobKind::Train,
            state: JobState::Queued,
            progress: None,
        });
        id
    }

    /// Future: job working directory for artifacts / progress.json.
    pub fn job_dir_hint(root: impl Into<PathBuf>, id: &JobId) -> PathBuf {
        root.into().join("jobs").join(&id.0)
    }
}
