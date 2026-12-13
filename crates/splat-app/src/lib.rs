//! Shared Round3DSplat app helpers (GUI + CLI).

mod progress;
pub mod recent;
pub mod status;

pub use progress::{ProgressPanel, RunStage};
pub use recent::{
    clear_scene_session, runtime_state_recent_files_path, RecentFiles, RECENT_FILES_MAX,
};
pub use status::{
    spawn_status_http, stamp_now, write_live_status_json, CropObbStatus, LiveStatusSnapshot,
    StatusHub, DEFAULT_STATUS_PORT, STATUS_PORT_ENV,
};

use anyhow::Context;
use splat_core::{discover_gsplat_worker_dir, resolve_python, Aabb, Obb, RuntimePaths};
use splat_jobs::{
    run_mvp_pipeline_with_cancel, CancelToken, JobSupervisor, PipelineRequest, PipelineResult,
    WorkerPreviewReady, WorkerProgress,
};
use splat_media::FramePolicy;
use splat_sfm::{ColmapPlan, MapperMode};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

#[derive(Debug, Clone)]
pub struct PipelineCliArgs {
    pub input: PathBuf,
    pub project_root: PathBuf,
    pub preset: splat_core::TrainPreset,
    pub dry_run: bool,
    pub allow_gpu: bool,
    /// Desktop GUI: trust `--allow-gpu` without `ROUND3DSPLAT_ALLOW_GPU=1`.
    pub trust_gpu_without_env: bool,
    pub worker_dir: Option<PathBuf>,
    pub python: Option<PathBuf>,
    pub fps: u32,
    pub hide_console: bool,
    /// SfM mapper selection (Auto = global with incremental fallback).
    pub mapper: MapperMode,
    /// Override preset `data_factor` (1 / 2 / 4).
    pub data_factor: Option<u32>,
    pub sfm_only: bool,
    pub skip_sfm: bool,
    pub crop_aabb: Option<Aabb>,
    pub crop_obb: Option<Obb>,
    /// Shared with GUI `JobSupervisor` so status / job.log use the same folder.
    pub job_id: Option<splat_jobs::JobId>,
    /// Mid-train live viewport preview (default on).
    pub live_preview: bool,
}

impl PipelineCliArgs {
    fn to_request(&self) -> PipelineRequest {
        PipelineRequest {
            project_root: self.project_root.clone(),
            input: self.input.clone(),
            preset: self.preset,
            dry_run: self.dry_run,
            allow_gpu: self.allow_gpu || cfg!(feature = "gpu-train"),
            trust_gpu_without_env: self.trust_gpu_without_env,
            frame_policy: FramePolicy::FixedFps { fps: self.fps },
            colmap_plan: ColmapPlan::from_mode(self.mapper),
            worker_dir: self.worker_dir.clone(),
            hide_console: self.hide_console,
            data_factor: self.data_factor,
            sfm_only: self.sfm_only,
            skip_sfm: self.skip_sfm,
            crop_aabb: self.crop_aabb,
            crop_obb: self.crop_obb,
            job_id: self.job_id.clone(),
            live_preview: self.live_preview,
        }
    }
}

/// Resolve runtime tools. Python never comes from bare PATH (avoids Hermes / Store stubs).
pub fn resolve_runtime_paths(dry_run: bool, python: Option<&Path>) -> anyhow::Result<RuntimePaths> {
    let python = resolve_python(python).context(
        "python not found — set ROUND3DSPLAT_PYTHON, pass --python, create .venv, or use uv",
    )?;
    if dry_run {
        let mut p = RuntimePaths::from_paths("ffmpeg", "colmap", python);
        p.gsplat_worker_dir = discover_gsplat_worker_dir();
        Ok(p)
    } else {
        RuntimePaths::discover_with_python(Some(python.as_path())).context("runtime path discovery")
    }
}

pub fn run_pipeline(
    args: &PipelineCliArgs,
    supervisor: &mut JobSupervisor,
    cancel: Option<&CancelToken>,
) -> anyhow::Result<PipelineResult> {
    let paths = resolve_runtime_paths(args.dry_run, args.python.as_deref())?;
    let req = args.to_request();
    run_mvp_pipeline_with_cancel(supervisor, &paths, &req, cancel).map_err(Into::into)
}

/// Progress / completion messages from a background pipeline thread.
#[derive(Debug, Clone)]
pub enum UiPipelineMsg {
    Status(String),
    Progress(WorkerProgress),
    /// Mid-train SH-0 PLY ready for camera-preserving hot-swap.
    PreviewReady(WorkerPreviewReady),
    Finished(Result<PipelineUiResult, String>),
}

#[derive(Debug, Clone)]
pub struct PipelineUiResult {
    pub summary: String,
    pub job_id: String,
    pub sfm_only: bool,
    pub undistorted_dir: Option<PathBuf>,
    pub ply: Option<PathBuf>,
}

pub fn spawn_pipeline_thread(
    args: PipelineCliArgs,
    cancel: CancelToken,
) -> mpsc::Receiver<UiPipelineMsg> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let label = if args.sfm_only {
            "SfM preview"
        } else if args.skip_sfm {
            "Train in box"
        } else {
            "Pipeline"
        };
        let _ = tx.send(UiPipelineMsg::Status(format!("{label} running…")));
        let mut supervisor = JobSupervisor::new();
        let progress_tx = tx.clone();
        let on_progress = move |p: WorkerProgress| {
            let _ = progress_tx.send(UiPipelineMsg::Progress(p));
        };
        let preview_tx = tx.clone();
        let on_preview_ready = move |p: WorkerPreviewReady| {
            let _ = preview_tx.send(UiPipelineMsg::PreviewReady(p));
        };
        let result = run_mvp_pipeline_with_cancel_and_progress(
            &mut supervisor,
            &args,
            Some(&cancel),
            Some(&on_progress),
            Some(&on_preview_ready),
        );
        let msg = match result {
            Ok(r) => {
                let progress = supervisor
                    .jobs
                    .iter()
                    .find(|j| j.id == r.job_id)
                    .and_then(|j| j.progress.as_ref())
                    .map(|p| {
                        format!(
                            " progress={:?}/{:?}",
                            p.iter.unwrap_or(0),
                            p.max_iter.unwrap_or(0)
                        )
                    })
                    .unwrap_or_default();
                // Verbose details go to job.log; toast stays short.
                let verbose = format!(
                    "{label} {} — frames={} ply={:?} spz={:?} mapper={:?} dry_run={} sfm_only={}{progress}\n",
                    r.job_id.0,
                    r.frames.len(),
                    r.ply,
                    r.spz,
                    r.mapper_used,
                    r.dry_run,
                    r.sfm_only
                );
                let job_dir = JobSupervisor::job_dir_hint(&args.project_root, &r.job_id);
                let _ = std::fs::create_dir_all(&job_dir);
                let _ = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(job_dir.join("job.log"))
                    .and_then(|mut f| {
                        use std::io::Write;
                        f.write_all(verbose.as_bytes())
                    });
                let summary = if r.sfm_only {
                    "SfM preview ready".to_string()
                } else if args.skip_sfm {
                    "Train in box complete".to_string()
                } else if r.dry_run {
                    "Dry-run complete".to_string()
                } else {
                    "Pipeline complete".to_string()
                };
                Ok(PipelineUiResult {
                    summary,
                    job_id: r.job_id.0,
                    sfm_only: r.sfm_only,
                    undistorted_dir: r.undistorted_dir,
                    ply: r.ply,
                })
            }
            Err(e) => {
                let detail = e.to_string();
                let job_dir = args
                    .job_id
                    .as_ref()
                    .map(|id| JobSupervisor::job_dir_hint(&args.project_root, id))
                    .or_else(|| {
                        supervisor
                            .jobs
                            .last()
                            .map(|j| JobSupervisor::job_dir_hint(&args.project_root, &j.id))
                    });
                if let Some(job_dir) = job_dir {
                    let _ = std::fs::create_dir_all(&job_dir);
                    let _ = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(job_dir.join("job.log"))
                        .and_then(|mut f| {
                            use std::io::Write;
                            writeln!(f, "{label} error: {detail}")
                        });
                }
                // Keep e.to_string() in the UI banner / status.
                if detail.to_ascii_lowercase().contains("cancel") {
                    Err(format!("{label} cancelled: {detail}"))
                } else {
                    Err(format!("{label} failed: {detail}"))
                }
            }
        };
        let _ = tx.send(UiPipelineMsg::Finished(msg));
    });
    rx
}

fn run_mvp_pipeline_with_cancel_and_progress(
    supervisor: &mut JobSupervisor,
    args: &PipelineCliArgs,
    cancel: Option<&CancelToken>,
    on_progress: Option<&dyn Fn(WorkerProgress)>,
    on_preview_ready: Option<&dyn Fn(WorkerPreviewReady)>,
) -> anyhow::Result<PipelineResult> {
    let paths = resolve_runtime_paths(args.dry_run, args.python.as_deref())?;
    let req = args.to_request();
    splat_jobs::run_mvp_pipeline_with_event_hooks(
        supervisor,
        &paths,
        &req,
        cancel,
        on_progress,
        on_preview_ready,
    )
    .map_err(Into::into)
}

/// Parse `--crop-aabb minx,miny,minz,maxx,maxy,maxz`.
pub fn parse_crop_aabb_arg(s: &str) -> Result<Aabb, String> {
    let parts: Vec<&str> = s
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() != 6 {
        return Err(format!(
            "expected 6 comma-separated floats (min_x,min_y,min_z,max_x,max_y,max_z), got {}",
            parts.len()
        ));
    }
    let mut vals = [0.0f32; 6];
    for (i, p) in parts.iter().enumerate() {
        vals[i] = p
            .parse()
            .map_err(|_| format!("invalid crop-aabb float '{p}'"))?;
    }
    Ok(Aabb::from_flat6(vals))
}

/// Parse `--crop-obb cx,cy,cz,sx,sy,sz,yaw,pitch,roll`.
pub fn parse_crop_obb_arg(s: &str) -> Result<Obb, String> {
    let parts: Vec<&str> = s
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() != 9 {
        return Err(format!(
            "expected 9 comma-separated floats (cx,cy,cz,sx,sy,sz,yaw,pitch,roll), got {}",
            parts.len()
        ));
    }
    let mut vals = [0.0f32; 9];
    for (i, p) in parts.iter().enumerate() {
        vals[i] = p
            .parse()
            .map_err(|_| format!("invalid crop-obb float '{p}'"))?;
    }
    Ok(Obb::from_flat9(vals))
}
