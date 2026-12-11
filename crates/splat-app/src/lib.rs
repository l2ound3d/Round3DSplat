//! Shared Round3DSplat app helpers (GUI + CLI).

use anyhow::Context;
use splat_core::{resolve_python, RuntimePaths};
use splat_jobs::{
    run_mvp_pipeline_with_cancel, CancelToken, JobSupervisor, PipelineRequest, PipelineResult,
    WorkerProgress,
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
    pub worker_dir: Option<PathBuf>,
    pub python: Option<PathBuf>,
    pub fps: u32,
    pub hide_console: bool,
    /// SfM mapper selection (Auto = global with incremental fallback).
    pub mapper: MapperMode,
}

/// Resolve runtime tools. Python never comes from bare PATH (avoids Hermes / Store stubs).
pub fn resolve_runtime_paths(dry_run: bool, python: Option<&Path>) -> anyhow::Result<RuntimePaths> {
    let python = resolve_python(python).context(
        "python not found — set ROUND3DSPLAT_PYTHON, pass --python, create .venv, or use uv",
    )?;
    if dry_run {
        let mut p = RuntimePaths::from_paths("ffmpeg", "colmap", python);
        if let Ok(v) = std::env::var(splat_core::env_keys::WORKER_DIR) {
            p.gsplat_worker_dir = Some(PathBuf::from(v));
        }
        Ok(p)
    } else {
        let mut paths = RuntimePaths::discover_with_python(Some(python.as_path()))
            .context("runtime path discovery")?;
        if paths.gsplat_worker_dir.is_none() {
            if let Ok(v) = std::env::var(splat_core::env_keys::WORKER_DIR) {
                paths.gsplat_worker_dir = Some(PathBuf::from(v));
            }
        }
        Ok(paths)
    }
}

pub fn run_pipeline(
    args: &PipelineCliArgs,
    supervisor: &mut JobSupervisor,
    cancel: Option<&CancelToken>,
) -> anyhow::Result<PipelineResult> {
    let paths = resolve_runtime_paths(args.dry_run, args.python.as_deref())?;
    let req = PipelineRequest {
        project_root: args.project_root.clone(),
        input: args.input.clone(),
        preset: args.preset,
        dry_run: args.dry_run,
        allow_gpu: args.allow_gpu || cfg!(feature = "gpu-train"),
        frame_policy: FramePolicy::FixedFps { fps: args.fps },
        colmap_plan: ColmapPlan::from_mode(args.mapper),
        worker_dir: args.worker_dir.clone(),
        hide_console: args.hide_console,
    };
    run_mvp_pipeline_with_cancel(supervisor, &paths, &req, cancel).map_err(Into::into)
}

/// Progress / completion messages from a background pipeline thread.
#[derive(Debug, Clone)]
pub enum UiPipelineMsg {
    Status(String),
    Progress(WorkerProgress),
    Finished(Result<String, String>),
}

pub fn spawn_pipeline_thread(
    args: PipelineCliArgs,
    cancel: CancelToken,
) -> mpsc::Receiver<UiPipelineMsg> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(UiPipelineMsg::Status("Pipeline running…".into()));
        let mut supervisor = JobSupervisor::new();
        let progress_tx = tx.clone();
        let on_progress = move |p: WorkerProgress| {
            let _ = progress_tx.send(UiPipelineMsg::Progress(p));
        };
        let result = run_mvp_pipeline_with_cancel_and_progress(
            &mut supervisor,
            &args,
            Some(&cancel),
            Some(&on_progress),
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
                Ok(format!(
                    "Pipeline {} — frames={} ply={:?} spz={:?} mapper={:?} dry_run={}{progress}",
                    r.job_id.0,
                    r.frames.len(),
                    r.ply,
                    r.spz,
                    r.mapper_used,
                    r.dry_run
                ))
            }
            Err(e) => {
                let msg = e.to_string();
                if msg.to_ascii_lowercase().contains("cancel") {
                    Err(format!("Pipeline cancelled: {msg}"))
                } else {
                    Err(format!("Pipeline failed: {msg}"))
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
) -> anyhow::Result<PipelineResult> {
    let paths = resolve_runtime_paths(args.dry_run, args.python.as_deref())?;
    let req = PipelineRequest {
        project_root: args.project_root.clone(),
        input: args.input.clone(),
        preset: args.preset,
        dry_run: args.dry_run,
        allow_gpu: args.allow_gpu || cfg!(feature = "gpu-train"),
        frame_policy: FramePolicy::FixedFps { fps: args.fps },
        colmap_plan: ColmapPlan::from_mode(args.mapper),
        worker_dir: args.worker_dir.clone(),
        hide_console: args.hide_console,
    };
    splat_jobs::run_mvp_pipeline_with_hooks(supervisor, &paths, &req, cancel, on_progress)
        .map_err(Into::into)
}
