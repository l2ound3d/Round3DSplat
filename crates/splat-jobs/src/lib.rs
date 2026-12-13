//! Job queue, MVP pipeline supervisor, and JSONL worker protocol types.
//!
//! See `docs/worker-protocol.md` for the contract between the Rust supervisor
//! and the Python gsplat worker.

mod pipeline;
mod protocol;

pub use pipeline::*;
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
    /// OS process id of the active worker/child (for process-tree cancel).
    pub child_pid: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

/// Job supervisor — enqueue stubs + MVP pipeline runner.
#[derive(Debug, Default)]
pub struct JobSupervisor {
    pub jobs: Vec<JobStatus>,
    next_job_seq: u64,
}

impl JobSupervisor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate the next monotonic job id (`train-1`, `train-2`, …).
    fn alloc_train_id(&mut self) -> JobId {
        self.next_job_seq = self.next_job_seq.saturating_add(1);
        JobId(format!("train-{}", self.next_job_seq))
    }

    /// Enqueue a train job record (does not spawn a worker by itself).
    pub fn enqueue_train(&mut self, trainer: TrainerKind) -> JobId {
        let id = self.alloc_train_id();
        tracing::info!(job_id = %id.0, ?trainer, "enqueue train");
        self.jobs.push(JobStatus {
            id: id.clone(),
            kind: JobKind::Train,
            state: JobState::Queued,
            progress: None,
            child_pid: None,
        });
        id
    }

    /// Job working directory for artifacts / progress.json.
    pub fn job_dir_hint(root: impl Into<PathBuf>, id: &JobId) -> PathBuf {
        root.into().join("jobs").join(&id.0)
    }

    /// Canonical per-job log path (`jobs/<id>/job.log`).
    pub fn job_log_path(root: impl Into<PathBuf>, id: &JobId) -> PathBuf {
        Self::job_dir_hint(root, id).join("job.log")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_ids_are_monotonic_and_unique() {
        let mut supervisor = JobSupervisor::new();
        let a = supervisor.enqueue_train(TrainerKind::GsplatMcmc);
        let b = supervisor.enqueue_train(TrainerKind::BrushFast);
        let c = supervisor.enqueue_train(TrainerKind::GsplatMcmc);
        assert_eq!(a.0, "train-1");
        assert_eq!(b.0, "train-2");
        assert_eq!(c.0, "train-3");
        assert_ne!(a, b);
        assert_ne!(b, c);
    }
}
