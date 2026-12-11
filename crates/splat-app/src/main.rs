//! Round3DSplat egui desktop shell (GUI).
//!
//! CLI lives in the `splat-cli` binary so this target can use the Windows GUI
//! subsystem without losing a console for `pipeline` commands.

#![cfg_attr(windows, windows_subsystem = "windows")]

use eframe::egui;
use splat_app::{spawn_pipeline_thread, PipelineCliArgs, UiPipelineMsg};
use splat_core::{ProjectManifest, TrainPreset};
use splat_export::ExportFormat;
use splat_jobs::{CancelToken, JobSupervisor};
use splat_media::FramePolicy;
use splat_viewer::OrbitCamera;
use std::path::PathBuf;
use std::sync::mpsc;

fn main() -> eframe::Result<()> {
    // Best-effort tracing to debugger / file; no console on Windows GUI builds.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();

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
    python_path: String,
    dry_run: bool,
    pipeline_rx: Option<mpsc::Receiver<UiPipelineMsg>>,
    cancel: Option<CancelToken>,
}

impl Default for Round3DSplatApp {
    fn default() -> Self {
        Self {
            project: ProjectManifest::new("untitled", TrainPreset::Quality),
            jobs: JobSupervisor::new(),
            camera: OrbitCamera::default(),
            frame_policy: FramePolicy::default(),
            export_format: ExportFormat::Ply,
            status: "MVP pipeline ready — dry-run below or use splat-cli.".into(),
            input_path: String::new(),
            project_root: String::new(),
            python_path: String::new(),
            dry_run: true,
            pipeline_rx: None,
            cancel: None,
        }
    }
}

impl eframe::App for Round3DSplatApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if std::env::var_os("ROUND3DSPLAT_SMOKE").is_some() {
            tracing::info!("smoke exit after first frame");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }

        self.poll_pipeline(ctx);

        egui::TopBottomPanel::top("menu").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Round3DSplat");
                ui.separator();
                ui.label(egui::RichText::new("object-scale Gaussian splat creator").weak());
            });
        });

        egui::SidePanel::left("sidebar")
            .default_width(280.0)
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
                ui.label("Python (optional — or ROUND3DSPLAT_PYTHON / .venv)");
                ui.text_edit_singleline(&mut self.python_path);
                ui.checkbox(&mut self.dry_run, "Dry-run (no GPU)");
                ui.horizontal(|ui| {
                    let busy = self.pipeline_rx.is_some();
                    if ui
                        .add_enabled(!busy, egui::Button::new("Run pipeline"))
                        .clicked()
                    {
                        self.start_pipeline_from_ui();
                    }
                    if busy && ui.button("Cancel").clicked() {
                        if let Some(token) = &self.cancel {
                            token.cancel();
                        }
                        self.status = "Cancel requested…".into();
                    }
                });

                ui.add_space(12.0);
                ui.heading("Jobs");
                ui.label(format!("Queued / tracked: {}", self.jobs.jobs.len()));
                for job in &self.jobs.jobs {
                    let prog = job
                        .progress
                        .as_ref()
                        .map(|p| format!(" {:.0}%", p.fraction.unwrap_or(0.0) * 100.0))
                        .unwrap_or_default();
                    ui.label(format!("{} {:?}{prog}", job.id.0, job.state));
                }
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
                        "CLI: cargo run -p splat-app --bin splat-cli -- pipeline --input … --project-root … --dry-run",
                    )
                    .small()
                    .weak(),
                );
            });
        });
    }
}

impl Round3DSplatApp {
    fn poll_pipeline(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.pipeline_rx.as_ref() else {
            return;
        };
        let mut done = false;
        while let Ok(msg) = rx.try_recv() {
            match msg {
                UiPipelineMsg::Status(s) => self.status = s,
                UiPipelineMsg::Finished(result) => {
                    self.status = match result {
                        Ok(s) | Err(s) => s,
                    };
                    done = true;
                }
            }
            ctx.request_repaint();
        }
        if done {
            self.pipeline_rx = None;
            self.cancel = None;
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    fn start_pipeline_from_ui(&mut self) {
        if self.input_path.trim().is_empty() || self.project_root.trim().is_empty() {
            self.status = "Set input and project root first.".into();
            return;
        }
        let python = {
            let trimmed = self.python_path.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        };
        let args = PipelineCliArgs {
            project_root: PathBuf::from(self.project_root.trim()),
            input: PathBuf::from(self.input_path.trim()),
            preset: self.project.preset,
            dry_run: self.dry_run,
            allow_gpu: false,
            worker_dir: None,
            python,
            fps: match self.frame_policy {
                FramePolicy::FixedFps { fps } => fps,
                FramePolicy::SceneDetect { max_fps } => max_fps,
            },
            hide_console: true,
        };
        let token = CancelToken::new();
        self.cancel = Some(token.clone());
        self.status = "Starting pipeline…".into();
        self.pipeline_rx = Some(spawn_pipeline_thread(args, token));
    }
}
