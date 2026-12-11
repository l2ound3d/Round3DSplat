//! MVP pipeline: ingest → COLMAP → gsplat worker → PLY.

use crate::protocol::{
    parse_event_line, ParsedLine, WorkerDone, WorkerEvent, WorkerHello, PROTOCOL_VERSION,
};
use crate::{JobId, JobKind, JobState, JobStatus, JobSupervisor};
use serde::Serialize;
use splat_core::{RuntimePaths, TrainPreset, TrainSettings, TrainerKind};
use splat_media::{ingest_media, FramePolicy};
use splat_sfm::{build_colmap_commands, ColmapPaths, ColmapPlan, MatcherKind};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct PipelineRequest {
    pub project_root: PathBuf,
    pub input: PathBuf,
    pub preset: TrainPreset,
    /// When true, skip real ffmpeg/COLMAP/GPU and emit a dry-run PLY via the worker.
    pub dry_run: bool,
    /// Opt-in real GPU train (also requires `ROUND3DSPLAT_ALLOW_GPU` or this flag).
    pub allow_gpu: bool,
    pub frame_policy: FramePolicy,
    pub colmap_plan: ColmapPlan,
    /// Path to `workers/gsplat` (or env override).
    pub worker_dir: Option<PathBuf>,
}

impl PipelineRequest {
    pub fn gpu_enabled(&self) -> bool {
        self.allow_gpu || RuntimePaths::allow_gpu_from_env()
    }
}

#[derive(Debug, Clone)]
pub struct PipelineResult {
    pub job_id: JobId,
    pub frames: Vec<PathBuf>,
    pub ply: Option<PathBuf>,
    pub dry_run: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error(transparent)]
    Media(#[from] splat_media::MediaError),
    #[error(transparent)]
    Sfm(#[from] splat_sfm::SfmError),
    #[error(transparent)]
    Runtime(#[from] splat_core::RuntimeError),
    #[error(transparent)]
    Core(#[from] splat_core::CoreError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("external command failed: {0}")]
    Command(String),
    #[error("worker failed: {0}")]
    Worker(String),
    #[error("GPU training disabled; pass --allow-gpu and set ROUND3DSPLAT_ALLOW_GPU=1, or use --dry-run")]
    GpuDisabled,
}

/// JSON config written into the job dir for the Python worker.
#[derive(Debug, Serialize)]
pub struct WorkerTrainConfig {
    pub protocol_version: u32,
    pub data_dir: PathBuf,
    pub output_dir: PathBuf,
    pub result_ply: PathBuf,
    pub settings: TrainSettings,
    pub dry_run: bool,
    pub allow_gpu: bool,
}

pub fn run_mvp_pipeline(
    supervisor: &mut JobSupervisor,
    paths: &RuntimePaths,
    req: &PipelineRequest,
) -> Result<PipelineResult, PipelineError> {
    let job_id = supervisor.alloc_pipeline_id();
    supervisor.jobs.push(JobStatus {
        id: job_id.clone(),
        kind: JobKind::Train,
        state: JobState::Running,
        progress: None,
    });

    let root = &req.project_root;
    fs::create_dir_all(root)?;
    let frames_dir = root.join("frames");
    let sfm_dir = root.join("sfm");
    let train_dir = root.join("train");
    let export_dir = root.join("export");
    let job_dir = JobSupervisor::job_dir_hint(root, &job_id);
    fs::create_dir_all(&frames_dir)?;
    fs::create_dir_all(&sfm_dir)?;
    fs::create_dir_all(&train_dir)?;
    fs::create_dir_all(&export_dir)?;
    fs::create_dir_all(&job_dir)?;

    let manifest = splat_core::ProjectManifest::new(
        root.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("project"),
        req.preset,
    );
    manifest.save(&root.join("project.json"))?;

    let settings = req.preset.train_settings();
    // Quality MVP always uses gsplat MCMC worker even if UI Fast defaults to Brush.
    let _trainer = TrainerKind::GsplatMcmc;

    let frames = if req.dry_run {
        // Synthesize a tiny frames dir so downstream paths exist without ffmpeg.
        fs::write(frames_dir.join("frame_000001.jpg"), b"dry-run")?;
        vec![frames_dir.join("frame_000001.jpg")]
    } else {
        let mut plan = req.colmap_plan.clone();
        if splat_media::is_video_path(&req.input) {
            plan.matcher = MatcherKind::Sequential;
        }
        let frames = ingest_media(
            paths.ffmpeg.as_path(),
            &req.input,
            &frames_dir,
            req.frame_policy,
        )?;
        run_colmap(paths, &frames_dir, &sfm_dir, &plan)?;
        frames
    };

    let data_dir = if req.dry_run {
        frames_dir.clone()
    } else {
        let undistorted_images = sfm_dir.join("undistorted").join("images");
        if undistorted_images.is_dir() {
            undistorted_images
        } else {
            frames_dir.clone()
        }
    };

    let result_ply = export_dir.join("point_cloud.ply");
    let config = WorkerTrainConfig {
        protocol_version: PROTOCOL_VERSION,
        data_dir,
        output_dir: train_dir.clone(),
        result_ply: result_ply.clone(),
        settings,
        dry_run: req.dry_run || !req.gpu_enabled(),
        allow_gpu: req.gpu_enabled(),
    };

    if !req.dry_run && !req.gpu_enabled() {
        // Still run the worker in dry-run mode so protocol + PLY plumbing is exercised,
        // but surface that GPU was not enabled when the user expected a real train.
        tracing::warn!(
            "GPU training disabled — worker will dry-run. Set ROUND3DSPLAT_ALLOW_GPU=1 and --allow-gpu for real train."
        );
    }

    let config_path = job_dir.join("config.json");
    fs::write(&config_path, serde_json::to_string_pretty(&config)?)?;

    let worker_dir = resolve_worker_dir(paths, req)?;
    let done = spawn_gsplat_worker(paths, &worker_dir, &job_dir, &config_path, config.dry_run)?;

    if !done.success {
        supervisor.set_state(&job_id, JobState::Failed);
        return Err(PipelineError::Worker(
            done.message
                .unwrap_or_else(|| "worker reported failure".into()),
        ));
    }

    let ply = done
        .outputs
        .first()
        .cloned()
        .filter(|p| p.exists())
        .or_else(|| result_ply.exists().then_some(result_ply));

    supervisor.set_state(&job_id, JobState::Succeeded);
    Ok(PipelineResult {
        job_id,
        frames,
        ply,
        dry_run: config.dry_run,
    })
}

fn resolve_worker_dir(
    paths: &RuntimePaths,
    req: &PipelineRequest,
) -> Result<PathBuf, PipelineError> {
    if let Some(dir) = req
        .worker_dir
        .clone()
        .or_else(|| paths.gsplat_worker_dir.clone())
    {
        return Ok(dir);
    }
    // Walk up from CARGO_MANIFEST_DIR-style guesses: project root /workers/gsplat
    let candidates = [
        PathBuf::from("workers/gsplat"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workers/gsplat"),
    ];
    for c in candidates {
        if c.join("worker.py").is_file() {
            return Ok(c);
        }
    }
    Err(PipelineError::Worker(
        "gsplat worker not found; set ROUND3DSPLAT_GSPLAT_WORKER or pass --worker-dir".into(),
    ))
}

fn run_colmap(
    paths: &RuntimePaths,
    frames_dir: &Path,
    sfm_dir: &Path,
    plan: &ColmapPlan,
) -> Result<(), PipelineError> {
    let colmap_paths = ColmapPaths::for_sfm_dir(sfm_dir);
    fs::create_dir_all(&colmap_paths.sparse)?;
    let cmds = build_colmap_commands(frames_dir, &colmap_paths, plan);
    for cmd in cmds {
        let status = Command::new(&paths.colmap)
            .args(cmd.argv())
            .status()
            .map_err(|e| PipelineError::Command(format!("colmap {}: {e}", cmd.subcommand)))?;
        if !status.success() {
            return Err(PipelineError::Command(format!(
                "colmap {} exited with {status}",
                cmd.subcommand
            )));
        }
    }
    Ok(())
}

fn spawn_gsplat_worker(
    paths: &RuntimePaths,
    worker_dir: &Path,
    job_dir: &Path,
    config_path: &Path,
    dry_run: bool,
) -> Result<WorkerDone, PipelineError> {
    let script = worker_dir.join("worker.py");
    if !script.is_file() {
        return Err(PipelineError::Worker(format!(
            "missing {}",
            script.display()
        )));
    }

    let mut cmd = Command::new(&paths.python);
    cmd.arg(&script)
        .arg("--job-dir")
        .arg(job_dir)
        .arg("--config")
        .arg(config_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if dry_run {
        cmd.arg("--dry-run");
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| PipelineError::Worker(format!("spawn python: {e}")))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| PipelineError::Worker("worker stdout missing".into()))?;
    let mut last_done: Option<WorkerDone> = None;
    let reader = BufReader::new(stdout);
    for line in reader.lines() {
        let line = line?;
        match parse_event_line(&line) {
            Ok(ParsedLine::Blank) => {}
            Ok(ParsedLine::Event(WorkerEvent::Done(d))) => {
                tracing::info!(success = d.success, "worker done");
                last_done = Some(d);
            }
            Ok(ParsedLine::Event(WorkerEvent::Error(e))) => {
                tracing::error!(message = %e.message, "worker error event");
            }
            Ok(ParsedLine::Event(WorkerEvent::Progress(p))) => {
                tracing::debug!(?p.iter, ?p.fraction, "worker progress");
            }
            Ok(ParsedLine::Event(WorkerEvent::Hello(h))) => {
                tracing::info!(worker = %h.worker, v = h.protocol_version, "worker hello");
            }
            Ok(ParsedLine::Event(_)) => {}
            Err(err) => tracing::warn!(%err, %line, "bad worker JSONL"),
        }
    }

    let status = child.wait()?;
    if !status.success() && last_done.as_ref().map(|d| d.success) != Some(true) {
        return Err(PipelineError::Worker(format!("python exited {status}")));
    }
    last_done.ok_or_else(|| PipelineError::Worker("worker produced no done event".into()))
}

impl JobSupervisor {
    pub(crate) fn alloc_pipeline_id(&mut self) -> JobId {
        self.next_job_seq = self.next_job_seq.saturating_add(1);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        JobId(format!("pipe-{}-{}", ts, self.next_job_seq))
    }

    pub(crate) fn set_state(&mut self, id: &JobId, state: JobState) {
        if let Some(job) = self.jobs.iter_mut().find(|j| &j.id == id) {
            job.state = state;
        }
    }
}

/// Write a minimal hello line (used by unit tests / tooling).
pub fn write_hello_line(w: &mut impl Write, worker: &str) -> std::io::Result<()> {
    let hello = WorkerEvent::Hello(WorkerHello {
        protocol_version: PROTOCOL_VERSION,
        worker: worker.into(),
        pid: Some(std::process::id()),
    });
    writeln!(w, "{}", serde_json::to_string(&hello).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use splat_core::RuntimePaths;

    #[test]
    fn dry_run_pipeline_writes_ply_without_gpu() {
        let root = std::env::temp_dir().join(format!("r3d-pipe-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        // Fake tools — dry_run never invokes ffmpeg/colmap; python must exist.
        let python = which_python();
        let paths = RuntimePaths::from_paths("ffmpeg", "colmap", &python);
        let worker_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workers/gsplat");

        let mut supervisor = JobSupervisor::new();
        let req = PipelineRequest {
            project_root: root.clone(),
            input: root.join("dummy.mp4"),
            preset: TrainPreset::Quality,
            dry_run: true,
            allow_gpu: false,
            frame_policy: FramePolicy::FixedFps { fps: 3 },
            colmap_plan: ColmapPlan::default(),
            worker_dir: Some(worker_dir),
        };
        let result = run_mvp_pipeline(&mut supervisor, &paths, &req).expect("dry-run pipeline");
        assert!(result.dry_run);
        let ply = result.ply.expect("ply path");
        assert!(ply.is_file(), "missing {}", ply.display());
        let _ = fs::remove_dir_all(&root);
    }

    fn which_python() -> PathBuf {
        for name in ["python3", "python"] {
            if let Some(p) = splat_core::find_on_path(name) {
                return p;
            }
        }
        PathBuf::from("python3")
    }
}
