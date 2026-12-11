//! Round3DSplat — egui-native desktop shell + MVP pipeline CLI.
//!
//! Note: we keep a console subsystem so `pipeline` CLI logs are visible on Windows.
//! (GUI-only `windows_subsystem` can return later behind a feature.)

use clap::{Parser, Subcommand, ValueEnum};
use eframe::egui;
use splat_core::{ProjectManifest, RuntimePaths, TrainPreset};
use splat_export::ExportFormat;
use splat_jobs::{run_mvp_pipeline, JobSupervisor, PipelineRequest};
use splat_media::FramePolicy;
use splat_sfm::ColmapPlan;
use splat_viewer::OrbitCamera;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "splat-app",
    about = "Round3DSplat — object-scale Gaussian splat creator"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the MVP pipeline: ingest → COLMAP → gsplat → PLY.
    Pipeline {
        /// Video file, image, or directory of stills.
        #[arg(long)]
        input: PathBuf,
        /// Project working directory (frames/sfm/train/export/jobs).
        #[arg(long)]
        project_root: PathBuf,
        #[arg(long, value_enum, default_value_t = PresetArg::Quality)]
        preset: PresetArg,
        /// Skip ffmpeg/COLMAP/GPU; drive the Python worker in dry-run mode.
        #[arg(long)]
        dry_run: bool,
        /// Allow real GPU training (also set ROUND3DSPLAT_ALLOW_GPU=1).
        #[arg(long)]
        allow_gpu: bool,
        /// Override workers/gsplat directory.
        #[arg(long)]
        worker_dir: Option<PathBuf>,
        /// Fixed extract fps when input is video (ignored for stills).
        #[arg(long, default_value_t = 3)]
        fps: u32,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PresetArg {
    Quality,
    Fast,
}

impl From<PresetArg> for TrainPreset {
    fn from(value: PresetArg) -> Self {
        match value {
            PresetArg::Quality => TrainPreset::Quality,
            PresetArg::Fast => TrainPreset::Fast,
        }
    }
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    if let Some(Commands::Pipeline {
        input,
        project_root,
        preset,
        dry_run,
        allow_gpu,
        worker_dir,
        fps,
    }) = cli.command
    {
        return run_pipeline_cli(
            input,
            project_root,
            preset.into(),
            dry_run,
            allow_gpu,
            worker_dir,
            fps,
        );
    }

    run_gui()?;
    Ok(())
}

fn run_pipeline_cli(
    input: PathBuf,
    project_root: PathBuf,
    preset: TrainPreset,
    dry_run: bool,
    allow_gpu: bool,
    worker_dir: Option<PathBuf>,
    fps: u32,
) -> anyhow::Result<()> {
    let paths = if dry_run {
        // Discover python; stub the rest so missing COLMAP/ffmpeg does not block dry-run.
        let python = splat_core::find_on_path("python3")
            .or_else(|| splat_core::find_on_path("python"))
            .ok_or_else(|| anyhow::anyhow!("python not found on PATH"))?;
        let mut p = RuntimePaths::from_paths("ffmpeg", "colmap", python);
        if let Ok(v) = std::env::var(splat_core::env_keys::WORKER_DIR) {
            p.gsplat_worker_dir = Some(PathBuf::from(v));
        }
        p
    } else {
        RuntimePaths::discover()?
    };

    let mut supervisor = JobSupervisor::new();
    let req = PipelineRequest {
        project_root: project_root.clone(),
        input,
        preset,
        dry_run,
        allow_gpu: allow_gpu || cfg!(feature = "gpu-train"),
        frame_policy: FramePolicy::FixedFps { fps },
        colmap_plan: ColmapPlan::default(),
        worker_dir,
    };

    let result = run_mvp_pipeline(&mut supervisor, &paths, &req)?;
    println!("job {}", result.job_id.0);
    println!("frames {}", result.frames.len());
    if let Some(ply) = result.ply {
        println!("ply {}", ply.display());
    }
    if result.dry_run {
        println!("mode dry-run");
    }
    let settings = preset.train_settings();
    println!("preset_notes {}", settings.documentation());
    Ok(())
}

fn run_gui() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([960.0, 640.0])
            .with_min_inner_size([640.0, 480.0])
            .with_title("Round3DSplat"),
        ..Default::default()
    };

    eframe::run_native(
        "Round3DSplat",
        options,
        Box::new(|_cc| Ok(Box::new(Round3DSplatApp::default()))),
    )
}

struct Round3DSplatApp {
    project: ProjectManifest,
    jobs: JobSupervisor,
    camera: OrbitCamera,
    frame_policy: FramePolicy,
    export_format: ExportFormat,
    status: String,
    input_path: String,
    project_root: String,
    dry_run: bool,
}

impl Default for Round3DSplatApp {
    fn default() -> Self {
        Self {
            project: ProjectManifest::new("untitled", TrainPreset::Quality),
            jobs: JobSupervisor::new(),
            camera: OrbitCamera::default(),
            frame_policy: FramePolicy::default(),
            export_format: ExportFormat::Ply,
            status: "MVP pipeline ready — use CLI `pipeline` or dry-run below.".into(),
            input_path: String::new(),
            project_root: String::new(),
            dry_run: true,
        }
    }
}

impl eframe::App for Round3DSplatApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if std::env::var_os("ROUND3DSPLAT_SMOKE").is_some() {
            tracing::info!("smoke exit after first frame");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }

        egui::TopBottomPanel::top("menu").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Round3DSplat");
                ui.separator();
                ui.label(egui::RichText::new("object-scale Gaussian splat creator").weak());
            });
        });

        egui::SidePanel::left("sidebar")
            .default_width(260.0)
            .show(ctx, |ui| {
                ui.heading("Project");
                ui.label(format!("Name: {}", self.project.name));
                ui.label(format!("Preset: {:?}", self.project.preset));
                ui.label(format!("Trainer: {:?}", self.project.trainer));
                ui.add_space(8.0);

                ui.heading("Preset");
                if ui
                    .selectable_label(self.project.preset == TrainPreset::Quality, "Quality")
                    .clicked()
                {
                    self.project.preset = TrainPreset::Quality;
                    self.project.trainer = self.project.preset.default_trainer();
                }
                if ui
                    .selectable_label(self.project.preset == TrainPreset::Fast, "Fast")
                    .clicked()
                {
                    self.project.preset = TrainPreset::Fast;
                    self.project.trainer = self.project.preset.default_trainer();
                }
                ui.label(
                    egui::RichText::new(self.project.preset.train_settings().documentation())
                        .small()
                        .weak(),
                );

                ui.add_space(12.0);
                ui.heading("MVP pipeline");
                ui.label("Input (video / image / dir)");
                ui.text_edit_singleline(&mut self.input_path);
                ui.label("Project root");
                ui.text_edit_singleline(&mut self.project_root);
                ui.checkbox(&mut self.dry_run, "Dry-run (no GPU)");
                if ui.button("Run pipeline").clicked() {
                    self.run_pipeline_from_ui();
                }

                ui.add_space(12.0);
                ui.heading("Jobs");
                ui.label(format!("Queued / tracked: {}", self.jobs.jobs.len()));
                if ui.button("Enqueue train (record only)").clicked() {
                    let id = self.jobs.enqueue_train(self.project.trainer);
                    self.status = format!("Enqueued job {} ({:?}).", id.0, self.project.trainer);
                }
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(48.0);
                ui.heading("Round3DSplat");
                ui.label("egui shell · Rust jobs · gsplat worker");
                ui.add_space(16.0);
                ui.label(&self.status);
                ui.add_space(24.0);
                ui.label(format!(
                    "Viewer stub · orbit d={:.1} · frames {:?} · export {:?}",
                    self.camera.distance, self.frame_policy, self.export_format
                ));
                ui.label(
                    egui::RichText::new(
                        "CLI: cargo run -p splat-app -- pipeline --input … --project-root … --dry-run",
                    )
                    .small()
                    .weak(),
                );
            });
        });
    }
}

impl Round3DSplatApp {
    fn run_pipeline_from_ui(&mut self) {
        if self.input_path.trim().is_empty() || self.project_root.trim().is_empty() {
            self.status = "Set input and project root first.".into();
            return;
        }
        let python = match splat_core::find_on_path("python3")
            .or_else(|| splat_core::find_on_path("python"))
        {
            Some(p) => p,
            None => {
                self.status = "python not found on PATH".into();
                return;
            }
        };
        let paths = if self.dry_run {
            RuntimePaths::from_paths("ffmpeg", "colmap", python)
        } else {
            match RuntimePaths::discover() {
                Ok(p) => p,
                Err(e) => {
                    self.status = format!("runtime paths: {e}");
                    return;
                }
            }
        };
        let req = PipelineRequest {
            project_root: PathBuf::from(self.project_root.trim()),
            input: PathBuf::from(self.input_path.trim()),
            preset: self.project.preset,
            dry_run: self.dry_run,
            allow_gpu: false,
            frame_policy: self.frame_policy,
            colmap_plan: ColmapPlan::default(),
            worker_dir: None,
        };
        match run_mvp_pipeline(&mut self.jobs, &paths, &req) {
            Ok(result) => {
                self.status = format!(
                    "Pipeline {} — frames={} ply={:?} dry_run={}",
                    result.job_id.0,
                    result.frames.len(),
                    result.ply,
                    result.dry_run
                );
            }
            Err(e) => self.status = format!("Pipeline failed: {e}"),
        }
    }
}
