//! Round3DSplat — egui-native desktop shell.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use splat_core::{ProjectManifest, TrainPreset};
use splat_export::ExportFormat;
use splat_jobs::JobSupervisor;
use splat_media::FramePolicy;
use splat_viewer::OrbitCamera;

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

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
}

impl Default for Round3DSplatApp {
    fn default() -> Self {
        Self {
            project: ProjectManifest::new("untitled", TrainPreset::Quality),
            jobs: JobSupervisor::new(),
            camera: OrbitCamera::default(),
            frame_policy: FramePolicy::default(),
            export_format: ExportFormat::Ply,
            status: "Scaffold ready — pipeline not wired yet.".into(),
        }
    }
}

impl eframe::App for Round3DSplatApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // `ROUND3DSPLAT_SMOKE=1 cargo run -p splat-app` opens one frame then exits (CI / headless check).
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
            .default_width(220.0)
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

                ui.add_space(12.0);
                ui.heading("Jobs");
                ui.label(format!("Queued / tracked: {}", self.jobs.jobs.len()));
                if ui.button("Enqueue train (stub)").clicked() {
                    let id = self.jobs.enqueue_train(self.project.trainer);
                    self.status = format!(
                        "Enqueued stub train job {} with {:?}.",
                        id.0, self.project.trainer
                    );
                }
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(48.0);
                ui.heading("Round3DSplat");
                ui.label("egui shell · Rust jobs/viewer · gsplat worker (later)");
                ui.add_space(16.0);
                ui.label(&self.status);
                ui.add_space(24.0);
                ui.label(format!(
                    "Viewer stub · orbit d={:.1} · frames {:?} · export {:?}",
                    self.camera.distance, self.frame_policy, self.export_format
                ));
                ui.label(
                    egui::RichText::new(
                        "Media extract, viewer, and export are stubs in this scaffold.",
                    )
                    .small()
                    .weak(),
                );
            });
        });
    }
}
