//! MVP pipeline: ingest → COLMAP → gsplat worker → PLY.

use crate::protocol::{
    parse_event_line, ParsedLine, WorkerDone, WorkerEvent, WorkerHello, WorkerPreviewReady,
    WorkerProgress, PROTOCOL_VERSION,
};
use crate::{JobId, JobKind, JobState, JobStatus, JobSupervisor};
use serde::Serialize;
use splat_core::{
    preflight_gpu_python, Aabb, Obb, RuntimePaths, TrainPreset, TrainSettings, TrainerKind,
};
use splat_media::{ingest_media, FramePolicy};
use splat_sfm::{
    build_feature_match_commands, build_mapper_command, build_undistorter_command, ColmapPaths,
    ColmapPlan, MapperKind, MatcherKind,
};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct PipelineRequest {
    pub project_root: PathBuf,
    pub input: PathBuf,
    pub preset: TrainPreset,
    /// When true, skip real ffmpeg/COLMAP/GPU and emit a dry-run PLY via the worker.
    pub dry_run: bool,
    /// Opt-in real GPU train (CLI also requires `ROUND3DSPLAT_ALLOW_GPU=1` unless
    /// [`Self::trust_gpu_without_env`] is set — desktop GUI sets that).
    pub allow_gpu: bool,
    /// When true, `allow_gpu` alone enables GPU (desktop app). CLI/tests leave false.
    pub trust_gpu_without_env: bool,
    pub frame_policy: FramePolicy,
    pub colmap_plan: ColmapPlan,
    /// Path to `workers/gsplat` (or env override).
    pub worker_dir: Option<PathBuf>,
    /// Hide child console windows on Windows (GUI launches).
    pub hide_console: bool,
    /// Override preset `data_factor` (must be 1, 2, or 4 when set).
    pub data_factor: Option<u32>,
    /// Stop after SfM (undistorted + points3D); skip gsplat train.
    pub sfm_only: bool,
    /// Reuse an existing `project_root/sfm/undistorted` (skip ingest + COLMAP).
    pub skip_sfm: bool,
    /// Optional AABB passed to the gsplat worker (legacy `--crop-aabb`).
    pub crop_aabb: Option<Aabb>,
    /// Optional oriented box (`--crop-obb`); preferred over [`Self::crop_aabb`].
    pub crop_obb: Option<Obb>,
    /// When set, reuse this id for the job record + `jobs/<id>/` (GUI/MCP unify).
    pub job_id: Option<JobId>,
    /// Mid-train SH-0 `live_preview.ply` snapshots (Inspector toggle; default on).
    pub live_preview: bool,
}

impl PipelineRequest {
    /// Real GPU train: `allow_gpu`, plus env gate unless desktop trusts GPU.
    pub fn gpu_enabled(&self) -> bool {
        if !self.allow_gpu {
            return false;
        }
        if self.trust_gpu_without_env {
            return true;
        }
        RuntimePaths::allow_gpu_from_env()
    }

    /// Effective OBB for the worker (explicit OBB, else AABB→zero-rotation OBB).
    pub fn effective_crop_obb(&self) -> Option<Obb> {
        self.crop_obb.or_else(|| self.crop_aabb.map(Obb::from_aabb))
    }
}

/// Cooperative cancel flag shared with UI / CLI.
#[derive(Debug, Default, Clone)]
pub struct CancelToken {
    inner: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.inner.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.load(Ordering::SeqCst)
    }
}

#[derive(Debug, Clone)]
pub struct PipelineResult {
    pub job_id: JobId,
    pub frames: Vec<PathBuf>,
    pub ply: Option<PathBuf>,
    /// SPZ v3 written beside the PLY when export succeeds.
    pub spz: Option<PathBuf>,
    /// Mapper that produced the sparse model (None on dry-run / skip-sfm).
    pub mapper_used: Option<MapperKind>,
    pub dry_run: bool,
    /// True when the run stopped after SfM (no train).
    pub sfm_only: bool,
    /// Undistorted COLMAP root (`images/` + `sparse/`) when available.
    pub undistorted_dir: Option<PathBuf>,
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
    #[error("COLMAP undistorted data missing at {0}; expected images/ + sparse/ after image_undistorter")]
    MissingUndistorted(PathBuf),
    #[error("--sfm-only and --skip-sfm are mutually exclusive")]
    ConflictingSfmFlags,
    #[error("pipeline cancelled")]
    Cancelled,
}

/// Filename for mid-train SH-0 viewport snapshots under the job directory.
pub const LIVE_PREVIEW_PLY: &str = "live_preview.ply";

/// Absolute path of the live preview PLY for a job directory.
pub fn live_preview_ply_path(job_dir: &Path) -> PathBuf {
    job_dir.join(LIVE_PREVIEW_PLY)
}

/// Delete `live_preview.ply` if present (complete / cancel cleanup).
pub fn cleanup_live_preview_ply(job_dir: &Path) {
    let path = live_preview_ply_path(job_dir);
    match fs::remove_file(&path) {
        Ok(()) => tracing::debug!(path = %path.display(), "removed live_preview.ply"),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => tracing::warn!(path = %path.display(), error = %e, "live_preview cleanup"),
    }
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
    /// Mid-train SH-0 `live_preview.ply` under the job directory.
    pub live_preview: bool,
    /// Optional crop AABB (`min`/`max`) for box-constrained training.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crop_aabb: Option<Aabb>,
    /// Oriented crop box (center/size/rotation_deg); preferred by workers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crop_obb: Option<Obb>,
}

/// Keep an independent previous build. The worker may truncate an existing
/// output, so hard links would not protect the previous version.
fn preserve_build(export: &Path) -> std::io::Result<()> {
    let ply = export.join("point_cloud.ply");
    if !ply.is_file() {
        return Ok(());
    }
    let stamp = fs::metadata(&ply)?
        .modified()?
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let version = export.join("history").join(format!("build-{stamp}"));
    fs::create_dir_all(&version)?;
    for name in [
        "point_cloud.ply",
        "point_cloud.spz",
        "point_cloud.build.json",
    ] {
        let source = export.join(name);
        let dest = version.join(name);
        if source.is_file() && !dest.exists() {
            let tmp = version.join(format!("{name}.partial"));
            fs::copy(source, &tmp)?;
            fs::rename(tmp, dest)?;
        }
    }
    Ok(())
}

pub fn run_mvp_pipeline(
    supervisor: &mut JobSupervisor,
    paths: &RuntimePaths,
    req: &PipelineRequest,
) -> Result<PipelineResult, PipelineError> {
    run_mvp_pipeline_with_hooks(supervisor, paths, req, None, None)
}

pub fn run_mvp_pipeline_with_cancel(
    supervisor: &mut JobSupervisor,
    paths: &RuntimePaths,
    req: &PipelineRequest,
    cancel: Option<&CancelToken>,
) -> Result<PipelineResult, PipelineError> {
    run_mvp_pipeline_with_hooks(supervisor, paths, req, cancel, None)
}

/// Run the MVP pipeline with optional cancel + live progress hook (UI Jobs / HUD).
pub fn run_mvp_pipeline_with_hooks(
    supervisor: &mut JobSupervisor,
    paths: &RuntimePaths,
    req: &PipelineRequest,
    cancel: Option<&CancelToken>,
    on_progress: Option<&dyn Fn(WorkerProgress)>,
) -> Result<PipelineResult, PipelineError> {
    run_mvp_pipeline_with_event_hooks(supervisor, paths, req, cancel, on_progress, None)
}

/// Like [`run_mvp_pipeline_with_hooks`] plus mid-train `preview_ready` callbacks.
pub fn run_mvp_pipeline_with_event_hooks(
    supervisor: &mut JobSupervisor,
    paths: &RuntimePaths,
    req: &PipelineRequest,
    cancel: Option<&CancelToken>,
    on_progress: Option<&dyn Fn(WorkerProgress)>,
    on_preview_ready: Option<&dyn Fn(WorkerPreviewReady)>,
) -> Result<PipelineResult, PipelineError> {
    let job_id = match req.job_id.clone() {
        Some(id) => {
            if let Some(existing) = supervisor.jobs.iter_mut().find(|j| j.id == id) {
                existing.state = JobState::Running;
            } else {
                supervisor.jobs.push(JobStatus {
                    id: id.clone(),
                    kind: JobKind::Train,
                    state: JobState::Running,
                    progress: None,
                    child_pid: None,
                });
            }
            id
        }
        None => {
            let id = supervisor.alloc_pipeline_id();
            supervisor.jobs.push(JobStatus {
                id: id.clone(),
                kind: JobKind::Train,
                state: JobState::Running,
                progress: None,
                child_pid: None,
            });
            id
        }
    };

    let outcome = (|| {
        check_cancelled(cancel)?;

        if req.sfm_only && req.skip_sfm {
            return Err(PipelineError::ConflictingSfmFlags);
        }

        // SfM-only needs COLMAP, not a GPU trainer.
        let needs_train = !req.sfm_only;
        if needs_train && !req.dry_run && !req.gpu_enabled() {
            return Err(PipelineError::GpuDisabled);
        }

        let root = &req.project_root;
        fs::create_dir_all(root)?;
        let frames_dir = root.join("frames");
        let sfm_dir = root.join("sfm");
        let train_dir = root.join("train");
        let export_dir = root.join("export");
        let job_dir = JobSupervisor::job_dir_hint(root, &job_id);
        fs::create_dir_all(&frames_dir)?;
        fs::create_dir_all(&sfm_dir)?;
        if needs_train {
            clear_dir_contents(&train_dir)?;
            fs::create_dir_all(&train_dir)?;
        }
        fs::create_dir_all(&export_dir)?;
        fs::create_dir_all(&job_dir)?;

        let manifest = splat_core::ProjectManifest::new(
            root.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("project"),
            req.preset,
        );
        manifest.save(&root.join("project.json"))?;

        let mut settings = req.preset.train_settings();
        if let Some(factor) = req.data_factor {
            settings.data_factor = TrainSettings::parse_data_factor(factor).ok_or_else(|| {
                PipelineError::Command(format!(
                    "invalid data_factor {factor}; expected one of {:?}",
                    splat_core::DATA_FACTORS
                ))
            })?;
        }
        let _trainer = TrainerKind::GsplatMcmc;

        let worker_dir = resolve_worker_dir(paths, req)?;
        if needs_train && !req.dry_run && req.gpu_enabled() {
            emit_stage_progress(
                on_progress,
                supervisor,
                &job_id,
                "Checking GPU runtime…",
                None,
            );
            preflight_gpu_python(&paths.python)?;
            splat_core::preflight_gsplat_trainer(&paths.python, Some(worker_dir.as_path()))?;
        }
        check_cancelled(cancel)?;

        let mut mapper_used = None;
        let frames = if req.skip_sfm {
            // Reuse existing undistorted SfM; do not wipe sparse/.
            emit_stage_progress(on_progress, supervisor, &job_id, "Staging", None);
            Vec::new()
        } else if req.dry_run {
            emit_stage_progress(on_progress, supervisor, &job_id, "Preparing media", None);
            fs::write(frames_dir.join("frame_000001.jpg"), b"dry-run")?;
            if req.sfm_only {
                emit_stage_progress(on_progress, supervisor, &job_id, "SfM", None);
                write_dry_run_sfm_preview(&sfm_dir)?;
            }
            vec![frames_dir.join("frame_000001.jpg")]
        } else {
            let mut plan = req.colmap_plan.clone();
            if splat_media::is_video_path(&req.input) {
                plan.matcher = MatcherKind::Sequential;
            }
            emit_stage_progress(on_progress, supervisor, &job_id, "Preparing media", None);
            let frames = ingest_media_cancellable(
                paths.ffmpeg.as_path(),
                &req.input,
                &frames_dir,
                req.frame_policy,
                req.hide_console,
                cancel,
                supervisor,
                &job_id,
            )?;
            check_cancelled(cancel)?;
            emit_stage_progress(on_progress, supervisor, &job_id, "SfM", None);
            mapper_used = Some(run_colmap(
                paths,
                &frames_dir,
                &sfm_dir,
                &plan,
                req.hide_console,
                cancel,
                supervisor,
                &job_id,
            )?);
            frames
        };

        check_cancelled(cancel)?;

        let undistorted = sfm_dir.join("undistorted");
        let has_undistorted =
            undistorted.join("images").is_dir() && undistorted.join("sparse").is_dir();
        // Ordinary dry-run train uses frames/ as a stub data_dir (no COLMAP).
        let undistorted_dir = if req.dry_run && !req.skip_sfm && !req.sfm_only {
            None
        } else if has_undistorted {
            Some(undistorted.clone())
        } else if req.skip_sfm || !req.dry_run {
            return Err(PipelineError::MissingUndistorted(undistorted));
        } else {
            // dry-run sfm-only should have written a preview; tolerate missing tree.
            Some(undistorted)
        };

        if req.sfm_only {
            return Ok(PipelineResult {
                job_id: job_id.clone(),
                frames,
                ply: None,
                spz: None,
                mapper_used,
                dry_run: req.dry_run,
                sfm_only: true,
                undistorted_dir,
            });
        }

        let data_dir = if req.dry_run && undistorted_dir.is_none() {
            frames_dir.clone()
        } else {
            undistorted_dir
                .clone()
                .ok_or_else(|| PipelineError::MissingUndistorted(sfm_dir.join("undistorted")))?
        };

        let result_ply = export_dir.join("point_cloud.ply");
        let crop_obb = req.effective_crop_obb();
        let crop_aabb = req
            .crop_aabb
            .or_else(|| crop_obb.as_ref().and_then(|o| o.as_aabb_aligned()));
        let config = WorkerTrainConfig {
            protocol_version: PROTOCOL_VERSION,
            data_dir,
            output_dir: train_dir.clone(),
            result_ply: result_ply.clone(),
            settings,
            dry_run: req.dry_run,
            allow_gpu: req.gpu_enabled(),
            live_preview: req.live_preview,
            crop_aabb,
            crop_obb,
        };

        let config_path = job_dir.join("config.json");
        fs::write(&config_path, serde_json::to_string_pretty(&config)?)?;

        if crop_obb.is_some() || crop_aabb.is_some() {
            emit_stage_progress(
                on_progress,
                supervisor,
                &job_id,
                "Preparing cropped dataset…",
                None,
            );
        }
        emit_stage_progress(
            on_progress,
            supervisor,
            &job_id,
            "Starting 3DGS trainer…",
            None,
        );

        preserve_build(&export_dir)?;
        let done = spawn_gsplat_worker(
            supervisor,
            &job_id,
            paths,
            &worker_dir,
            &job_dir,
            &config_path,
            config.dry_run,
            req.hide_console,
            cancel,
            on_progress,
            on_preview_ready,
        );

        // Always drop mid-train preview after the worker exits (success, fail, cancel).
        cleanup_live_preview_ply(&job_dir);

        let done = done?;

        if !done.success {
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

        let spz = ply
            .as_ref()
            .and_then(|p| match splat_export::export_spz_beside_ply(p) {
                Ok(path) => Some(path),
                Err(err) => {
                    tracing::warn!(error = %err, ply = %p.display(), "SPZ v3 export failed");
                    None
                }
            });

        Ok(PipelineResult {
            job_id: job_id.clone(),
            frames,
            ply,
            spz,
            mapper_used,
            dry_run: config.dry_run,
            sfm_only: false,
            undistorted_dir,
        })
    })();

    match &outcome {
        Ok(_) => supervisor.set_state(&job_id, JobState::Succeeded),
        Err(PipelineError::Cancelled) => supervisor.set_state(&job_id, JobState::Cancelled),
        Err(_) => supervisor.set_state(&job_id, JobState::Failed),
    }
    supervisor.clear_child_pid(&job_id);
    outcome
}

fn clear_dir_contents(dir: &Path) -> Result<(), PipelineError> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            fs::remove_dir_all(&path)?;
        } else {
            fs::remove_file(&path)?;
        }
    }
    Ok(())
}

/// Minimal undistorted sparse cloud for dry-run `--sfm-only` preview tests.
fn write_dry_run_sfm_preview(sfm_dir: &Path) -> Result<(), PipelineError> {
    let sparse0 = sfm_dir.join("undistorted").join("sparse").join("0");
    let images = sfm_dir.join("undistorted").join("images");
    fs::create_dir_all(&sparse0)?;
    fs::create_dir_all(&images)?;
    fs::write(images.join("frame_000001.jpg"), b"dry-run")?;
    let points = "\
# Dry-run SfM preview points3D.txt
1 0.0 0.0 0.0 220 220 220 0.1
2 0.5 0.0 0.0 200 80 80 0.1
3 0.0 0.5 0.0 80 200 80 0.1
4 0.0 0.0 0.5 80 80 200 0.1
5 -0.4 -0.2 0.1 180 180 100 0.1
6 0.3 0.2 -0.2 100 180 180 0.1
";
    fs::write(sparse0.join("points3D.txt"), points)?;
    fs::write(
        sparse0.join("cameras.txt"),
        "# Camera list\n1 PINHOLE 100 100 50 50 50 50\n",
    )?;
    fs::write(
        sparse0.join("images.txt"),
        "# Image list\n1 1 0 0 0 0 0 0 1 frame_000001.jpg\n\n",
    )?;
    Ok(())
}

/// Remove `database.db` plus SQLite WAL/SHM sidecars so feature extraction starts clean.
fn clear_colmap_db(database: &Path) -> Result<(), PipelineError> {
    for path in [
        database.to_path_buf(),
        PathBuf::from(format!("{}-wal", database.display())),
        PathBuf::from(format!("{}-shm", database.display())),
    ] {
        if path.is_file() {
            fs::remove_file(&path)?;
        }
    }
    Ok(())
}

fn emit_stage_progress(
    on_progress: Option<&dyn Fn(WorkerProgress)>,
    supervisor: &mut JobSupervisor,
    job_id: &JobId,
    message: &str,
    fraction: Option<f32>,
) {
    let p = WorkerProgress {
        fraction,
        message: Some(message.to_string()),
        ..Default::default()
    };
    supervisor.set_progress(job_id, p.clone());
    if let Some(cb) = on_progress {
        cb(p);
    }
}

fn check_cancelled(cancel: Option<&CancelToken>) -> Result<(), PipelineError> {
    if cancel.map(CancelToken::is_cancelled).unwrap_or(false) {
        Err(PipelineError::Cancelled)
    } else {
        Ok(())
    }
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

#[allow(clippy::too_many_arguments)]
fn ingest_media_cancellable(
    ffmpeg: &Path,
    input: &Path,
    frames_dir: &Path,
    policy: FramePolicy,
    hide_console: bool,
    cancel: Option<&CancelToken>,
    supervisor: &mut JobSupervisor,
    job_id: &JobId,
) -> Result<Vec<PathBuf>, PipelineError> {
    check_cancelled(cancel)?;
    if input.is_dir() || splat_media::is_image_path(input) {
        return Ok(ingest_media(ffmpeg, input, frames_dir, policy)?);
    }
    if !splat_media::is_video_path(input) {
        return Err(PipelineError::Media(splat_media::MediaError::Unsupported(
            input.to_path_buf(),
        )));
    }
    fs::create_dir_all(frames_dir)?;
    // Clear prior frames via media helper path by running extract with cancelable child.
    for entry in fs::read_dir(frames_dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if splat_media::is_image_path(&path) {
            let _ = fs::remove_file(&path);
        }
    }
    let args = splat_media::build_extract_args(input, frames_dir, policy);
    let mut command = Command::new(ffmpeg);
    command.args(&args);
    apply_hide_console(&mut command, hide_console);
    let mut child = command.spawn().map_err(|e| {
        PipelineError::Media(splat_media::MediaError::Ffmpeg(format!("spawn: {e}")))
    })?;
    supervisor.set_child_pid(job_id, Some(child.id()));
    let status = wait_child_cancellable(&mut child, cancel)?;
    supervisor.clear_child_pid(job_id);
    if !status.success() {
        return Err(PipelineError::Media(splat_media::MediaError::Ffmpeg(
            format!("exit {status}"),
        )));
    }
    Ok(splat_media::list_frames(frames_dir)?)
}

#[allow(clippy::too_many_arguments)]
fn run_colmap_cmd(
    paths: &RuntimePaths,
    cmd: &splat_sfm::ColmapCommand,
    hide_console: bool,
    cancel: Option<&CancelToken>,
    supervisor: &mut JobSupervisor,
    job_id: &JobId,
) -> Result<(), PipelineError> {
    check_cancelled(cancel)?;
    let mut command = Command::new(&paths.colmap);
    command.args(cmd.argv());
    apply_hide_console(&mut command, hide_console);
    let mut child = command
        .spawn()
        .map_err(|e| PipelineError::Command(format!("colmap {}: {e}", cmd.subcommand)))?;
    supervisor.set_child_pid(job_id, Some(child.id()));
    let status = wait_child_cancellable(&mut child, cancel)?;
    supervisor.clear_child_pid(job_id);
    if !status.success() {
        return Err(PipelineError::Command(format!(
            "colmap {} exited with {status}",
            cmd.subcommand
        )));
    }
    Ok(())
}

fn sparse0_ready(sparse_dir: &Path) -> bool {
    let sparse0 = sparse_dir.join("0");
    sparse0.is_dir()
        && (sparse0.join("cameras.bin").is_file()
            || sparse0.join("cameras.txt").is_file()
            || sparse0.join("images.bin").is_file()
            || sparse0.join("images.txt").is_file())
}

/// Run a mapper and treat exit-0-without-`sparse/0` as failure (common for empty global runs).
#[allow(clippy::too_many_arguments)]
fn run_mapper_step(
    paths: &RuntimePaths,
    frames_dir: &Path,
    colmap_paths: &ColmapPaths,
    mapper: MapperKind,
    hide_console: bool,
    cancel: Option<&CancelToken>,
    supervisor: &mut JobSupervisor,
    job_id: &JobId,
) -> Result<(), PipelineError> {
    let cmd = build_mapper_command(frames_dir, colmap_paths, mapper);
    run_colmap_cmd(paths, &cmd, hide_console, cancel, supervisor, job_id)?;
    if !sparse0_ready(&colmap_paths.sparse) {
        return Err(PipelineError::Command(format!(
            "colmap {} exited 0 but produced no usable sparse/0 model",
            mapper.colmap_subcommand()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_colmap(
    paths: &RuntimePaths,
    frames_dir: &Path,
    sfm_dir: &Path,
    plan: &ColmapPlan,
    hide_console: bool,
    cancel: Option<&CancelToken>,
    supervisor: &mut JobSupervisor,
    job_id: &JobId,
) -> Result<MapperKind, PipelineError> {
    let colmap_paths = ColmapPaths::for_sfm_dir(sfm_dir);
    // Drop stale reconstruction artifacts before a fresh SfM pass.
    clear_colmap_db(&colmap_paths.database)?;
    clear_dir_contents(&colmap_paths.sparse)?;
    clear_dir_contents(&colmap_paths.undistorted)?;
    fs::create_dir_all(&colmap_paths.sparse)?;

    for cmd in build_feature_match_commands(frames_dir, &colmap_paths, plan) {
        run_colmap_cmd(paths, &cmd, hide_console, cancel, supervisor, job_id)?;
    }

    let primary = plan.mapper;
    let mapper_used = match run_mapper_step(
        paths,
        frames_dir,
        &colmap_paths,
        primary,
        hide_console,
        cancel,
        supervisor,
        job_id,
    ) {
        Ok(()) => primary,
        Err(err)
            if primary == MapperKind::Global
                && plan.fallback_to_incremental
                && !matches!(err, PipelineError::Cancelled) =>
        {
            tracing::warn!(
                error = %err,
                "global_mapper failed or produced no sparse/0; clearing sparse and falling back to incremental mapper"
            );
            clear_dir_contents(&colmap_paths.sparse)?;
            fs::create_dir_all(&colmap_paths.sparse)?;
            run_mapper_step(
                paths,
                frames_dir,
                &colmap_paths,
                MapperKind::Incremental,
                hide_console,
                cancel,
                supervisor,
                job_id,
            )?;
            MapperKind::Incremental
        }
        Err(err) => return Err(err),
    };

    let undistorter = build_undistorter_command(frames_dir, &colmap_paths);
    run_colmap_cmd(
        paths,
        &undistorter,
        hide_console,
        cancel,
        supervisor,
        job_id,
    )?;
    // COLMAP 4 undistorter often drops model files in sparse/ (not sparse/0) as .bin.
    // Normalize to sparse/0 TXT so SfM preview + legacy gsplat SceneManager both work.
    normalize_undistorted_sparse(paths, &colmap_paths.undistorted, hide_console)?;
    Ok(mapper_used)
}

/// Ensure `undistorted/sparse/0/{cameras,images,points3D}.txt` exist.
fn normalize_undistorted_sparse(
    paths: &RuntimePaths,
    undistorted: &Path,
    hide_console: bool,
) -> Result<(), PipelineError> {
    let sparse = undistorted.join("sparse");
    if !sparse.is_dir() {
        return Ok(());
    }
    let sparse0 = sparse.join("0");
    if !sparse0.is_dir() {
        fs::create_dir_all(&sparse0)?;
        for name in [
            "cameras.bin",
            "images.bin",
            "points3D.bin",
            "cameras.txt",
            "images.txt",
            "points3D.txt",
            "frames.bin",
            "rigs.bin",
            "frames.txt",
            "rigs.txt",
        ] {
            let src = sparse.join(name);
            if src.is_file() {
                fs::rename(&src, sparse0.join(name))?;
            }
        }
    }
    let txt_ok = ["cameras.txt", "images.txt", "points3D.txt"]
        .iter()
        .all(|n| sparse0.join(n).is_file());
    if !txt_ok {
        let mut cmd = Command::new(&paths.colmap);
        cmd.args([
            "model_converter",
            "--input_path",
            sparse0.to_str().unwrap_or("."),
            "--output_path",
            sparse0.to_str().unwrap_or("."),
            "--output_type",
            "TXT",
        ]);
        #[cfg(windows)]
        if hide_console {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let status = cmd.status()?;
        if !status.success() {
            return Err(PipelineError::Command(format!(
                "colmap model_converter TXT failed with {status}"
            )));
        }
    }
    let _ = hide_console;
    Ok(())
}

fn wait_child_cancellable(
    child: &mut Child,
    cancel: Option<&CancelToken>,
) -> Result<std::process::ExitStatus, PipelineError> {
    loop {
        if cancel.map(CancelToken::is_cancelled).unwrap_or(false) {
            kill_process_tree(child, true);
            let _ = child.wait();
            return Err(PipelineError::Cancelled);
        }
        match child.try_wait()? {
            Some(status) => return Ok(status),
            None => thread::sleep(std::time::Duration::from_millis(50)),
        }
    }
}

fn apply_hide_console(cmd: &mut Command, hide_console: bool) {
    #[cfg(windows)]
    if hide_console {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = hide_console;
    let _ = cmd;
}

#[allow(clippy::too_many_arguments)]
fn spawn_gsplat_worker(
    supervisor: &mut JobSupervisor,
    job_id: &JobId,
    paths: &RuntimePaths,
    worker_dir: &Path,
    job_dir: &Path,
    config_path: &Path,
    dry_run: bool,
    hide_console: bool,
    cancel: Option<&CancelToken>,
    on_progress: Option<&dyn Fn(WorkerProgress)>,
    on_preview_ready: Option<&dyn Fn(WorkerPreviewReady)>,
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
    } else {
        cmd.arg("--allow-gpu");
    }
    apply_hide_console(&mut cmd, hide_console);

    let mut child = cmd
        .spawn()
        .map_err(|e| PipelineError::Worker(format!("spawn python: {e}")))?;
    supervisor.set_child_pid(job_id, Some(child.id()));

    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| PipelineError::Worker("worker stderr missing".into()))?;
    // Dual-write worker.log (legacy) + job.log (M11 live-status / MCP contract).
    let log_path = job_dir.join("worker.log");
    let job_log_path = job_dir.join("job.log");
    let log_path_thread = log_path.clone();
    let job_log_path_thread = job_log_path.clone();
    let stderr_thread = thread::spawn(move || {
        let mut log = fs::File::create(log_path_thread).ok();
        let mut job_log = fs::File::create(job_log_path_thread).ok();
        let reader = BufReader::new(stderr);
        for line in reader.lines() {
            let Ok(line) = line else { break };
            if let Some(file) = log.as_mut() {
                let _ = writeln!(file, "{line}");
            }
            if let Some(file) = job_log.as_mut() {
                let _ = writeln!(file, "{line}");
            }
        }
    });

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| PipelineError::Worker("worker stdout missing".into()))?;
    let mut last_done: Option<WorkerDone> = None;
    // BufReader::lines blocks on stdout; a watcher kills the process tree when cancel
    // flips so the reader unblocks without waiting for the next JSONL line.
    let cancel_flag = cancel.cloned();
    let killer_pid = child.id();
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let cancel_watch = thread::spawn(move || {
        let Some(token) = cancel_flag else {
            let _ = stop_rx.recv();
            return;
        };
        loop {
            if stop_rx.try_recv().is_ok() {
                return;
            }
            if token.is_cancelled() {
                kill_pid_tree(killer_pid, true);
                return;
            }
            thread::sleep(std::time::Duration::from_millis(50));
        }
    });

    let reader = BufReader::new(stdout);
    let mut worker_error = None;
    for line in reader.lines() {
        if cancel.map(CancelToken::is_cancelled).unwrap_or(false) {
            kill_process_tree(&mut child, true);
            let _ = child.wait();
            let _ = stderr_thread.join();
            let _ = stop_tx.send(());
            let _ = cancel_watch.join();
            return Err(PipelineError::Cancelled);
        }
        let line = match line {
            Ok(l) => l,
            Err(_) if cancel.map(CancelToken::is_cancelled).unwrap_or(false) => {
                let _ = child.wait();
                let _ = stderr_thread.join();
                let _ = stop_tx.send(());
                let _ = cancel_watch.join();
                return Err(PipelineError::Cancelled);
            }
            Err(e) => {
                let _ = stop_tx.send(());
                let _ = cancel_watch.join();
                return Err(PipelineError::Io(e));
            }
        };
        match parse_event_line(&line) {
            Ok(ParsedLine::Blank) => {}
            Ok(ParsedLine::Event(WorkerEvent::Done(d))) => {
                tracing::info!(success = d.success, "worker done");
                last_done = Some(d);
            }
            Ok(ParsedLine::Event(WorkerEvent::Error(e))) => {
                tracing::error!(message = %e.message, "worker error event");
                worker_error = Some(e.message);
            }
            Ok(ParsedLine::Event(WorkerEvent::Progress(p))) => {
                tracing::debug!(?p.iter, ?p.fraction, "worker progress");
                if let Some(cb) = on_progress {
                    cb(p.clone());
                }
                supervisor.set_progress(job_id, p);
            }
            Ok(ParsedLine::Event(WorkerEvent::PreviewReady(p))) => {
                let absolute = if p.path.is_absolute() {
                    p.path.clone()
                } else {
                    job_dir.join(&p.path)
                };
                tracing::debug!(path = %absolute.display(), ?p.iter, "preview_ready");
                if let Some(cb) = on_preview_ready {
                    cb(WorkerPreviewReady {
                        path: absolute,
                        iter: p.iter,
                    });
                }
            }
            Ok(ParsedLine::Event(WorkerEvent::Hello(h))) => {
                tracing::info!(worker = %h.worker, v = h.protocol_version, "worker hello");
            }
            Ok(ParsedLine::Event(_)) => {}
            Err(err) => tracing::warn!(%err, %line, "bad worker JSONL"),
        }
    }

    let status = child.wait()?;
    let _ = stderr_thread.join();
    let _ = stop_tx.send(());
    let _ = cancel_watch.join();
    if cancel.map(CancelToken::is_cancelled).unwrap_or(false) && last_done.is_none() {
        return Err(PipelineError::Cancelled);
    }
    if !status.success() && last_done.as_ref().map(|d| d.success) != Some(true) {
        let reason = worker_error
            .or_else(|| last_done.and_then(|done| done.message))
            .unwrap_or_else(|| {
                format!(
                    "Python exited {status}. See {}",
                    job_dir.join("worker.log").display()
                )
            });
        return Err(PipelineError::Worker(reason));
    }
    last_done.ok_or_else(|| PipelineError::Worker("worker produced no done event".into()))
}

fn kill_process_tree(child: &mut Child, hide_console: bool) {
    kill_pid_tree(child.id(), hide_console);
    let _ = child.kill();
}

fn kill_pid_tree(pid: u32, hide_console: bool) {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("taskkill");
        cmd.args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        apply_hide_console(&mut cmd, hide_console);
        let _ = cmd.status();
    }
    #[cfg(not(windows))]
    {
        let _ = hide_console;
        let _ = Command::new("kill")
            .args(["-TERM", &format!("-{pid}")])
            .status();
        let _ = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status();
    }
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

    pub(crate) fn set_progress(&mut self, id: &JobId, progress: WorkerProgress) {
        if let Some(job) = self.jobs.iter_mut().find(|j| &j.id == id) {
            job.progress = Some(progress);
        }
    }

    pub(crate) fn set_child_pid(&mut self, id: &JobId, pid: Option<u32>) {
        if let Some(job) = self.jobs.iter_mut().find(|j| &j.id == id) {
            job.child_pid = pid;
        }
    }

    pub(crate) fn clear_child_pid(&mut self, id: &JobId) {
        self.set_child_pid(id, None);
    }

    /// Cancel a running job by killing its process tree (Windows: `taskkill /T`).
    pub fn cancel_job(&mut self, id: &JobId) -> bool {
        let pid = self
            .jobs
            .iter()
            .find(|j| &j.id == id)
            .and_then(|j| j.child_pid);
        if let Some(pid) = pid {
            kill_pid_tree(pid, true);
            self.set_state(id, JobState::Cancelled);
            self.clear_child_pid(id);
            true
        } else {
            if let Some(job) = self.jobs.iter_mut().find(|j| &j.id == id) {
                if matches!(job.state, JobState::Running | JobState::Queued) {
                    job.state = JobState::Cancelled;
                    return true;
                }
            }
            false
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
    use splat_core::{resolve_python, RuntimePaths};

    fn test_tmp_root() -> PathBuf {
        // Prefer ROUND3DSPLAT_TEST_TMP → CARGO_TARGET_DIR/test-tmp → D:\_CursorProjects\tmp.
        // Never C:\ (Windows agents / profile temps).
        if let Ok(raw) = std::env::var("ROUND3DSPLAT_TEST_TMP") {
            let p = PathBuf::from(raw.trim());
            if !p.as_os_str().is_empty() {
                #[cfg(windows)]
                {
                    let s = p.to_string_lossy();
                    if !(s.starts_with("C:") || s.starts_with("c:")) {
                        return p;
                    }
                }
                #[cfg(not(windows))]
                {
                    return p;
                }
            }
        }
        if let Ok(cargo) = std::env::var("CARGO_TARGET_DIR") {
            let p = PathBuf::from(cargo).join("test-tmp");
            #[cfg(windows)]
            {
                let s = p.to_string_lossy();
                if !(s.starts_with("C:") || s.starts_with("c:")) {
                    return p;
                }
            }
            #[cfg(not(windows))]
            {
                return p;
            }
        }
        #[cfg(windows)]
        {
            PathBuf::from(r"D:\_CursorProjects\tmp").join("test-tmp")
        }
        #[cfg(not(windows))]
        {
            PathBuf::from("/tmp").join("r3d-test-tmp")
        }
    }

    #[test]
    fn previous_build_survives_overwrite_and_retry() {
        let dir = test_tmp_root().join(format!(
            "history-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let ply = dir.join("point_cloud.ply");
        fs::write(&ply, b"old").unwrap();
        preserve_build(&dir).unwrap();
        preserve_build(&dir).unwrap();
        fs::write(ply, b"new").unwrap();
        let versions: Vec<_> = fs::read_dir(dir.join("history")).unwrap().collect();
        assert_eq!(versions.len(), 1);
        assert_eq!(
            fs::read(versions[0].as_ref().unwrap().path().join("point_cloud.ply")).unwrap(),
            b"old"
        );
    }

    #[test]
    fn dry_run_pipeline_writes_ply_without_gpu() {
        let root = test_tmp_root().join(format!("r3d-pipe-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let python = resolve_python(None).unwrap_or_else(|_| which_python());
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
            hide_console: true,
            data_factor: None,
            sfm_only: false,
            skip_sfm: false,
            crop_aabb: None,
            crop_obb: None,
            job_id: None,
            trust_gpu_without_env: false,
            live_preview: true,
        };
        let result = run_mvp_pipeline(&mut supervisor, &paths, &req).expect("dry-run pipeline");
        assert!(result.dry_run);
        assert!(!result.sfm_only);
        let ply = result.ply.expect("ply path");
        assert!(ply.is_file(), "missing {}", ply.display());
        let spz = result.spz.expect("spz path");
        assert!(spz.is_file(), "missing {}", spz.display());
        assert_eq!(spz.extension().and_then(|e| e.to_str()), Some("spz"));
        assert!(result.mapper_used.is_none());
        let job = supervisor
            .jobs
            .iter()
            .find(|j| j.id == result.job_id)
            .unwrap();
        assert_eq!(job.state, JobState::Succeeded);
        assert!(job.progress.is_some(), "expected worker progress on job");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn shared_job_id_uses_same_jobs_folder_and_job_log() {
        let root = test_tmp_root().join(format!("r3d-shared-id-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let python = resolve_python(None).unwrap_or_else(|_| which_python());
        let paths = RuntimePaths::from_paths("ffmpeg", "colmap", &python);
        let worker_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workers/gsplat");

        let mut gui = JobSupervisor::new();
        let id = gui.enqueue_train(TrainerKind::GsplatMcmc);
        let mut pipeline_supervisor = JobSupervisor::new();
        let req = PipelineRequest {
            project_root: root.clone(),
            input: root.join("dummy.mp4"),
            preset: TrainPreset::Quality,
            dry_run: true,
            allow_gpu: false,
            frame_policy: FramePolicy::FixedFps { fps: 3 },
            colmap_plan: ColmapPlan::default(),
            worker_dir: Some(worker_dir),
            hide_console: true,
            data_factor: None,
            sfm_only: false,
            skip_sfm: false,
            crop_aabb: None,
            crop_obb: None,
            job_id: Some(id.clone()),
            trust_gpu_without_env: false,
            live_preview: true,
        };
        let result =
            run_mvp_pipeline(&mut pipeline_supervisor, &paths, &req).expect("shared-id dry-run");
        assert_eq!(result.job_id, id);
        assert_eq!(result.job_id.0, "train-1");
        let job_dir = JobSupervisor::job_dir_hint(&root, &id);
        let job_log = JobSupervisor::job_log_path(&root, &id);
        assert!(job_dir.is_dir(), "missing {}", job_dir.display());
        assert!(
            job_log.is_file() || job_dir.join("worker.log").is_file(),
            "expected job.log or worker.log under {}",
            job_dir.display()
        );
        assert!(
            pipeline_supervisor.jobs.iter().any(|j| j.id == id),
            "pipeline supervisor missing shared id"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dry_run_sfm_only_writes_preview_points_without_gpu() {
        let root = test_tmp_root().join(format!("r3d-sfm-only-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let python = resolve_python(None).unwrap_or_else(|_| which_python());
        let paths = RuntimePaths::from_paths("ffmpeg", "colmap", &python);
        let mut supervisor = JobSupervisor::new();
        let req = PipelineRequest {
            project_root: root.clone(),
            input: root.join("dummy.mp4"),
            preset: TrainPreset::Quality,
            dry_run: true,
            allow_gpu: false,
            frame_policy: FramePolicy::FixedFps { fps: 3 },
            colmap_plan: ColmapPlan::default(),
            worker_dir: None,
            hide_console: true,
            data_factor: None,
            sfm_only: true,
            skip_sfm: false,
            crop_aabb: None,
            crop_obb: None,
            job_id: None,
            trust_gpu_without_env: false,
            live_preview: true,
        };
        let result = run_mvp_pipeline(&mut supervisor, &paths, &req).expect("sfm-only");
        assert!(result.sfm_only);
        assert!(result.ply.is_none());
        let pts = root.join("sfm/undistorted/sparse/0/points3D.txt");
        assert!(pts.is_file(), "missing {}", pts.display());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn skip_sfm_missing_undistorted_errors() {
        let root = test_tmp_root().join(format!("r3d-skip-sfm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let python = resolve_python(None).unwrap_or_else(|_| which_python());
        let paths = RuntimePaths::from_paths("ffmpeg", "colmap", &python);
        let mut supervisor = JobSupervisor::new();
        let req = PipelineRequest {
            project_root: root.clone(),
            input: root.join("dummy.mp4"),
            preset: TrainPreset::Quality,
            dry_run: true,
            allow_gpu: false,
            frame_policy: FramePolicy::FixedFps { fps: 3 },
            colmap_plan: ColmapPlan::default(),
            worker_dir: None,
            hide_console: true,
            data_factor: None,
            sfm_only: false,
            skip_sfm: true,
            crop_aabb: None,
            crop_obb: None,
            job_id: None,
            trust_gpu_without_env: false,
            live_preview: true,
        };
        let err = run_mvp_pipeline(&mut supervisor, &paths, &req).unwrap_err();
        assert!(matches!(err, PipelineError::MissingUndistorted(_)));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn crop_aabb_serialized_into_worker_config() {
        let root = test_tmp_root().join(format!("r3d-crop-cfg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let python = resolve_python(None).unwrap_or_else(|_| which_python());
        let paths = RuntimePaths::from_paths("ffmpeg", "colmap", &python);
        let worker_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workers/gsplat");
        let aabb = Aabb::new([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0]);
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
            hide_console: true,
            data_factor: None,
            sfm_only: false,
            skip_sfm: false,
            crop_aabb: Some(aabb),
            crop_obb: None,
            job_id: None,
            trust_gpu_without_env: false,
            live_preview: true,
        };
        let result = run_mvp_pipeline(&mut supervisor, &paths, &req).expect("crop dry-run");
        let cfg_path = JobSupervisor::job_dir_hint(&root, &result.job_id).join("config.json");
        let raw = fs::read_to_string(&cfg_path).unwrap();
        assert!(raw.contains("crop_aabb"), "config missing crop_aabb: {raw}");
        assert!(raw.contains("crop_obb"), "config missing crop_obb: {raw}");
        assert!(raw.contains("-1.0") || raw.contains("-1"), "{raw}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn crop_obb_serialized_into_worker_config() {
        let root = test_tmp_root().join(format!("r3d-obb-cfg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let python = resolve_python(None).unwrap_or_else(|_| which_python());
        let paths = RuntimePaths::from_paths("ffmpeg", "colmap", &python);
        let worker_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workers/gsplat");
        let obb = Obb::new([0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [15.0, -10.0, 5.0]);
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
            hide_console: true,
            data_factor: None,
            sfm_only: false,
            skip_sfm: false,
            crop_aabb: None,
            crop_obb: Some(obb),
            job_id: None,
            trust_gpu_without_env: false,
            live_preview: true,
        };
        let result = run_mvp_pipeline(&mut supervisor, &paths, &req).expect("obb dry-run");
        let cfg_path = JobSupervisor::job_dir_hint(&root, &result.job_id).join("config.json");
        let raw = fs::read_to_string(&cfg_path).unwrap();
        assert!(raw.contains("crop_obb"), "config missing crop_obb: {raw}");
        assert!(raw.contains("rotation_deg"), "{raw}");
        assert!(
            !raw.contains("crop_aabb"),
            "rotated OBB must not emit AABB: {raw}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn non_dry_run_without_gpu_fails_upfront() {
        let root = test_tmp_root().join(format!("r3d-gpu-off-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let paths = RuntimePaths::from_paths("ffmpeg", "colmap", "python");
        let mut supervisor = JobSupervisor::new();
        let req = PipelineRequest {
            project_root: root.clone(),
            input: root.join("dummy.mp4"),
            preset: TrainPreset::Quality,
            dry_run: false,
            allow_gpu: false,
            frame_policy: FramePolicy::FixedFps { fps: 3 },
            colmap_plan: ColmapPlan::default(),
            worker_dir: None,
            hide_console: false,
            data_factor: None,
            sfm_only: false,
            skip_sfm: false,
            crop_aabb: None,
            crop_obb: None,
            job_id: None,
            trust_gpu_without_env: false,
            live_preview: true,
        };
        let err = run_mvp_pipeline(&mut supervisor, &paths, &req).unwrap_err();
        assert!(matches!(err, PipelineError::GpuDisabled));
        assert_eq!(supervisor.jobs[0].state, JobState::Failed);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sfm_only_bypasses_gpu_gate() {
        let root = test_tmp_root().join(format!("r3d-sfm-gpu-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let paths = RuntimePaths::from_paths("ffmpeg", "colmap", "python");
        let mut supervisor = JobSupervisor::new();
        let req = PipelineRequest {
            project_root: root.clone(),
            input: root.join("dummy.mp4"),
            preset: TrainPreset::Quality,
            dry_run: true,
            allow_gpu: false,
            frame_policy: FramePolicy::FixedFps { fps: 3 },
            colmap_plan: ColmapPlan::default(),
            worker_dir: None,
            hide_console: true,
            data_factor: None,
            sfm_only: true,
            skip_sfm: false,
            crop_aabb: None,
            crop_obb: None,
            job_id: None,
            trust_gpu_without_env: false,
            live_preview: true,
        };
        let result = run_mvp_pipeline(&mut supervisor, &paths, &req).expect("sfm-only no gpu");
        assert!(result.sfm_only);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn clear_colmap_db_removes_sqlite_sidecars() {
        let dir = test_tmp_root().join(format!("r3d-colmap-db-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let db = dir.join("database.db");
        let wal = PathBuf::from(format!("{}-wal", db.display()));
        let shm = PathBuf::from(format!("{}-shm", db.display()));
        fs::write(&db, b"db").unwrap();
        fs::write(&wal, b"wal").unwrap();
        fs::write(&shm, b"shm").unwrap();
        clear_colmap_db(&db).unwrap();
        assert!(!db.exists());
        assert!(!wal.exists());
        assert!(!shm.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_enabled_requires_flag_and_env() {
        let mut req = PipelineRequest {
            project_root: PathBuf::from("/tmp"),
            input: PathBuf::from("/tmp/x.mp4"),
            preset: TrainPreset::Quality,
            dry_run: false,
            allow_gpu: true,
            frame_policy: FramePolicy::FixedFps { fps: 3 },
            colmap_plan: ColmapPlan::default(),
            worker_dir: None,
            hide_console: false,
            data_factor: None,
            sfm_only: false,
            skip_sfm: false,
            crop_aabb: None,
            crop_obb: None,
            job_id: None,
            trust_gpu_without_env: false,
            live_preview: true,
        };
        std::env::remove_var(splat_core::env_keys::ALLOW_GPU);
        assert!(!req.gpu_enabled());
        std::env::set_var(splat_core::env_keys::ALLOW_GPU, "1");
        assert!(req.gpu_enabled());
        req.allow_gpu = false;
        assert!(!req.gpu_enabled());
        std::env::remove_var(splat_core::env_keys::ALLOW_GPU);
        req.allow_gpu = true;
        req.trust_gpu_without_env = true;
        assert!(req.gpu_enabled(), "desktop trust bypasses env gate");
    }

    #[test]
    fn live_preview_cleanup_removes_ply() {
        let root = test_tmp_root().join(format!("r3d-live-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        #[cfg(windows)]
        {
            let s = root.to_string_lossy();
            assert!(
                !(s.starts_with("C:") || s.starts_with("c:")),
                "test temp must not use C:\\: {}",
                root.display()
            );
        }
        let ply = live_preview_ply_path(&root);
        fs::write(&ply, b"ply\n").unwrap();
        assert!(ply.is_file());
        cleanup_live_preview_ply(&root);
        assert!(!ply.exists());
        // Idempotent when missing.
        cleanup_live_preview_ply(&root);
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
