//! Round3DSplat egui desktop shell (GUI).
//!
//! CLI lives in the `splat-cli` binary so this target can use the Windows GUI
//! subsystem without losing a console for `pipeline` commands.

#![cfg_attr(windows, windows_subsystem = "windows")]

use eframe::egui;
use splat_app::{spawn_pipeline_thread, PipelineCliArgs, ProgressPanel, RunStage, UiPipelineMsg};
use splat_core::{
    angle_delta_rad, closest_ray_axis_params, ray_plane_intersect, ring_angle_rad,
    rotation_deg_after_world_axis_drag, CropFilter, ProjectManifest, TrainPreset, FACE_MIN_SIZE,
};
use splat_export::{export_cropped, export_ply_and_spz, export_splat, ExportFormat};
use splat_jobs::{CancelToken, JobSupervisor};
use splat_media::FramePolicy;
use splat_sfm::{load_points3d, resolve_points3d_path, MapperMode};
use splat_viewer::{
    drawn_splat_count, estimate_psnr_from_loss, init_viewport_gpu, load_splat, paint_viewport,
    OrbitCamera, SplatScene, TrainHud, ViewQuality, ViewportGpu,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GizmoMode {
    Resize,
    Rotate,
}

#[derive(Debug, Clone)]
enum GizmoDrag {
    None,
    Face {
        face: usize,
        last_t: f32,
    },
    Ring {
        axis: usize,
        start_angle: f32,
        start_rotation: [f32; 3],
        /// Frozen world axis at drag start (local ring axis in world).
        start_axis_world: [f32; 3],
    },
}

fn main() -> eframe::Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 560.0])
            .with_title("Round3DSplat")
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "Round3DSplat",
        options,
        Box::new(|cc| Ok(Box::new(Round3DSplatApp::new(cc)))),
    )
}

enum PlyLoadMsg {
    Done(Result<(PathBuf, SplatScene), String>),
}

enum ExportMsg {
    Done(Result<PathBuf, String>),
}

struct Round3DSplatApp {
    project: ProjectManifest,
    jobs: JobSupervisor,
    camera: OrbitCamera,
    frame_policy: FramePolicy,
    export_format: ExportFormat,
    mapper_mode: MapperMode,
    status: String,
    input_path: String,
    project_root: String,
    python_path: String,
    ply_path: String,
    /// Advanced / CLI dry-run; desktop GPU train leaves this false.
    dry_run: bool,
    /// gsplat image downsample (1 / 2 / 4); Advanced only (Step 3 forces 1).
    data_factor: u32,
    view_quality: ViewQuality,
    scene: Option<SplatScene>,
    viewport: Option<Arc<ViewportGpu>>,
    hud: TrainHud,
    pipeline_rx: Option<mpsc::Receiver<UiPipelineMsg>>,
    cancel: Option<CancelToken>,
    ply_rx: Option<mpsc::Receiver<PlyLoadMsg>>,
    ply_loading: bool,
    export_rx: Option<mpsc::Receiver<ExportMsg>>,
    export_busy: bool,
    /// Last successful export path (for Open folder).
    last_export_path: Option<PathBuf>,
    fps: f32,
    last_frame: Instant,
    smoke_screenshot: Option<PathBuf>,
    smoke_frames: u32,
    smoke_shot_requested: bool,
    smoke_exit: bool,
    crop: CropFilter,
    gizmo_mode: GizmoMode,
    gizmo_drag: GizmoDrag,
    gizmo_hover_face: Option<usize>,
    gizmo_hover_ring: Option<usize>,
    progress: ProgressPanel,
}

impl Round3DSplatApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        // Dark pro-tool chrome.
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = egui::Color32::from_rgb(18, 20, 24);
        visuals.panel_fill = egui::Color32::from_rgb(22, 24, 28);
        visuals.extreme_bg_color = egui::Color32::from_rgb(12, 13, 16);
        visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(28, 30, 36);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(36, 40, 48);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(48, 54, 64);
        visuals.widgets.active.bg_fill = egui::Color32::from_rgb(58, 66, 78);
        visuals.selection.bg_fill = egui::Color32::from_rgb(70, 110, 160);
        cc.egui_ctx.set_visuals(visuals);

        let viewport = init_viewport_gpu(cc).map(|(gpu, _)| gpu);

        let smoke_exit = std::env::var_os("ROUND3DSPLAT_SMOKE").is_some();
        let smoke_screenshot = std::env::var_os("ROUND3DSPLAT_SMOKE_SCREENSHOT")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty());
        let load_ply = std::env::var_os("ROUND3DSPLAT_LOAD_PLY")
            .map(PathBuf::from)
            .filter(|p| p.is_file());
        let load_points = std::env::var_os("ROUND3DSPLAT_LOAD_POINTS")
            .map(PathBuf::from)
            .filter(|p| p.is_file() || p.is_dir());

        let mut app = Self {
            project: ProjectManifest::new("untitled", TrainPreset::Quality),
            jobs: JobSupervisor::new(),
            camera: OrbitCamera::default(),
            frame_policy: FramePolicy::default(),
            export_format: ExportFormat::Ply,
            mapper_mode: MapperMode::Auto,
            status: "Drop media or a .ply — LMB orbit, MMB/RMB pan, scroll zoom.".into(),
            input_path: String::new(),
            project_root: String::new(),
            python_path: String::new(),
            ply_path: String::new(),
            dry_run: false,
            data_factor: TrainPreset::Quality.train_settings().data_factor,
            view_quality: ViewQuality::Quality,
            scene: None,
            viewport,
            hud: TrainHud::default(),
            pipeline_rx: None,
            cancel: None,
            ply_rx: None,
            ply_loading: false,
            export_rx: None,
            export_busy: false,
            last_export_path: None,
            fps: 0.0,
            last_frame: Instant::now(),
            smoke_screenshot,
            smoke_frames: 0,
            smoke_shot_requested: false,
            smoke_exit,
            crop: CropFilter::default(),
            gizmo_mode: GizmoMode::Resize,
            gizmo_drag: GizmoDrag::None,
            gizmo_hover_face: None,
            gizmo_hover_ring: None,
            progress: ProgressPanel::default(),
        };
        if let Some(path) = load_ply {
            app.load_ply_path(&path);
        } else if let Some(path) = load_points {
            if let Err(err) = app.load_sfm_preview_path(&path) {
                app.status = format!("SfM preview load failed: {err}");
                app.progress
                    .set_error(format!("SfM preview load failed: {err}"));
            }
        }
        // Optional smoke OBB rotation: ROUND3DSPLAT_SMOKE_OBB_YPR=yaw,pitch,roll
        if let Ok(raw) = std::env::var("ROUND3DSPLAT_SMOKE_OBB_YPR") {
            let parts: Vec<f32> = raw
                .split(',')
                .filter_map(|p| p.trim().parse().ok())
                .collect();
            if parts.len() == 3 {
                app.crop.crop_enabled = true;
                app.crop.show_wireframe = true;
                app.crop.obb.rotation_deg = [parts[0], parts[1], parts[2]];
            }
        }
        if std::env::var_os("ROUND3DSPLAT_SMOKE_GIZMO_ROTATE").is_some() {
            app.crop.show_wireframe = true;
            app.gizmo_mode = GizmoMode::Rotate;
        }
        // Seed a visible Training progress strip for smoke screenshots.
        if std::env::var_os("ROUND3DSPLAT_SMOKE_PROGRESS").is_some() {
            app.progress.begin(RunStage::Training);
            app.progress
                .apply_worker_progress(&splat_jobs::WorkerProgress {
                    fraction: Some(0.42),
                    iter: Some(12_600),
                    max_iter: Some(30_000),
                    loss: Some(0.0185),
                    psnr: Some(27.4),
                    eta_secs: None,
                    message: Some("mcmc".into()),
                });
        }
        app
    }

    /// Load COLMAP sparse points into the viewport (tiny Gaussians) and auto-fit crop.
    fn load_sfm_preview_path(&mut self, path: &Path) -> Result<(), String> {
        let points_path = if path.is_dir() {
            let sparse = if path.join("sparse").is_dir() {
                path.join("sparse")
            } else if path.file_name().and_then(|n| n.to_str()) == Some("sparse") {
                path.to_path_buf()
            } else {
                path.join("undistorted").join("sparse")
            };
            resolve_points3d_path(&sparse)
                .ok_or_else(|| format!("no points3D.txt/.bin under {}", sparse.display()))?
        } else {
            path.to_path_buf()
        };
        let pts = load_points3d(&points_path).map_err(|e| e.to_string())?;
        if pts.is_empty() {
            return Err(format!("empty sparse cloud: {}", points_path.display()));
        }
        let pairs: Vec<([f32; 3], [f32; 3])> = pts.iter().map(|p| (p.position, p.color)).collect();
        // Scale relative to extent so points stay visible without looking like a dense splat.
        let scene = SplatScene::from_preview_points(points_path.clone(), &pairs, 0.01);
        let scale = (scene.radius * 0.008).clamp(0.002, 0.05);
        let scene = SplatScene::from_preview_points(points_path.clone(), &pairs, scale);
        self.crop.show_wireframe = true;
        // SfM preview is where the user authors the crop — auto-fit once here.
        self.apply_loaded_scene(points_path, scene, /*fit_crop=*/ true);
        self.status = format!(
            "SfM preview: {} points (crop auto-fit + wireframe on)",
            pairs.len()
        );
        Ok(())
    }

    fn load_ply_path(&mut self, path: &Path) {
        let path = path.to_path_buf();
        self.ply_path = path.display().to_string();
        self.ply_loading = true;
        self.status = format!(
            "Loading {}…",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("ply")
        );
        let (tx, rx) = mpsc::channel();
        self.ply_rx = Some(rx);
        std::thread::spawn(move || {
            let result = load_splat(&path)
                .map(|scene| (path.clone(), scene))
                .map_err(|e| e.to_string());
            let _ = tx.send(PlyLoadMsg::Done(result));
        });
    }

    /// Apply a loaded scene. ``fit_crop`` is true only for SfM preview (Step 1).
    /// Step 2 PLY reload must preserve the user crop box (no auto-fit overwrite).
    fn apply_loaded_scene(&mut self, path: PathBuf, scene: SplatScene, fit_crop: bool) {
        self.camera.frame_bounds(scene.center, scene.radius);
        self.ply_path = path.display().to_string();
        self.status = format!(
            "Loaded {} Gaussians from {}",
            scene.len(),
            path.file_name().and_then(|s| s.to_str()).unwrap_or("ply")
        );
        if fit_crop {
            self.auto_fit_crop_from_scene(&scene);
        }
        if let Some(gpu) = &self.viewport {
            gpu.upload_scene(&scene, self.view_quality);
        }
        self.scene = Some(scene);
        self.ply_loading = false;
    }

    fn auto_fit_crop_from_scene(&mut self, scene: &SplatScene) {
        let positions: Vec<[f32; 3]> = scene
            .gaussians
            .iter()
            .map(|g| g.position.to_array())
            .collect();
        let opacities: Vec<f32> = scene.gaussians.iter().map(|g| g.opacity).collect();
        self.crop.auto_fit(&positions, &opacities, 0.10, 0.90);
    }

    fn crop_kept_total(&self) -> (usize, usize) {
        let Some(scene) = &self.scene else {
            return (0, 0);
        };
        let positions: Vec<[f32; 3]> = scene
            .gaussians
            .iter()
            .map(|g| g.position.to_array())
            .collect();
        let scales: Vec<[f32; 3]> = scene.gaussians.iter().map(|g| g.scale.to_array()).collect();
        self.crop.count_kept(&positions, &scales)
    }

    fn ingest_dropped_path(&mut self, path: PathBuf) {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "ply" {
            self.load_ply_path(&path);
            return;
        }
        // Dropping a project folder (or any dir with export/point_cloud.ply) auto-loads.
        if path.is_dir() {
            let project_ply = path.join("export").join("point_cloud.ply");
            if project_ply.is_file() {
                self.project_root = path.display().to_string();
                self.load_ply_path(&project_ply);
                self.status = format!("Opened project {}", path.display());
                return;
            }
        }
        if splat_media::is_skipped_output_dir(&path) {
            self.status = format!(
                "Skipped output folder {} — pick the source media instead.",
                path.display()
            );
            return;
        }
        if splat_media::is_video_path(&path) || splat_media::is_image_path(&path) || path.is_dir() {
            self.set_input_path(path);
            return;
        }
        self.status = format!("Ignored drop: {}", path.display());
    }

    fn set_input_path(&mut self, path: PathBuf) {
        self.input_path = path.display().to_string();
        let root = splat_core::default_project_root_for_input(&path);
        self.project_root = root.display().to_string();
        let existing = root.join("export").join("point_cloud.ply");
        if existing.is_file() {
            self.load_ply_path(&existing);
        }
        self.status = format!("Input {} → output {}", path.display(), root.display());
    }

    fn browse_input_folder(&mut self) {
        if let Some(path) = rfd::FileDialog::new().pick_folder() {
            if splat_media::is_skipped_output_dir(&path) {
                self.status =
                    "That folder is a Round3DSplat output — pick the source folder.".into();
                return;
            }
            self.set_input_path(path);
        }
    }

    fn browse_input_video(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
            .pick_file()
        {
            self.set_input_path(path);
        }
    }

    fn refresh_view_quality(&mut self) {
        if let (Some(scene), Some(gpu)) = (&self.scene, &self.viewport) {
            gpu.upload_scene(scene, self.view_quality);
        }
    }

    fn reset_camera(&mut self) {
        if let Some(scene) = &self.scene {
            self.camera.reset_view(scene.center, scene.radius);
            self.status = "Camera reset.".into();
        } else {
            self.status = "Load a PLY before resetting the camera.".into();
        }
    }

    fn try_autoload_project_ply(&mut self) {
        let root = PathBuf::from(self.project_root.trim());
        if root.as_os_str().is_empty() {
            return;
        }
        let ply = root.join("export").join("point_cloud.ply");
        if ply.is_file() && !self.ply_loading {
            let already = self
                .scene
                .as_ref()
                .map(|s| s.source == ply)
                .unwrap_or(false);
            if !already {
                self.load_ply_path(&ply);
            }
        }
    }

    fn open_export_folder(&mut self) {
        let path = self
            .last_export_path
            .clone()
            .or_else(|| {
                let ply = PathBuf::from(self.ply_path.trim());
                ply.is_file().then_some(ply)
            })
            .or_else(|| self.scene.as_ref().map(|s| s.source.clone()))
            .or_else(|| {
                let root = PathBuf::from(self.project_root.trim());
                if root.as_os_str().is_empty() {
                    None
                } else {
                    let export = root.join("export");
                    export.is_dir().then_some(export)
                }
            });
        let Some(path) = path else {
            self.status = "Nothing to open — export or load a PLY first.".into();
            return;
        };
        match reveal_in_explorer(&path) {
            Ok(()) => self.status = format!("Opened {}", path.display()),
            Err(err) => self.status = format!("Open folder failed: {err}"),
        }
    }

    fn start_export_background(&mut self) {
        if self.export_busy {
            return;
        }
        let source = {
            let from_field = PathBuf::from(self.ply_path.trim());
            if from_field.is_file() {
                from_field
            } else if let Some(scene) = &self.scene {
                scene.source.clone()
            } else {
                let project_ply = PathBuf::from(self.project_root.trim())
                    .join("export")
                    .join("point_cloud.ply");
                if project_ply.is_file() {
                    project_ply
                } else {
                    let msg = "No PLY to export — load one or finish a pipeline run.".to_string();
                    self.status = msg.clone();
                    self.progress.set_error(msg);
                    return;
                }
            }
        };

        let dest_dir = {
            let root = PathBuf::from(self.project_root.trim());
            if !root.as_os_str().is_empty() {
                root.join("export")
            } else if let Some(parent) = source.parent() {
                parent.to_path_buf()
            } else {
                PathBuf::from(".")
            }
        };
        let format = self.export_format;
        let filter = self.crop.clone();
        let use_crop = filter.culling_active();
        let (tx, rx) = mpsc::channel();
        self.export_rx = Some(rx);
        self.export_busy = true;
        self.progress.begin(RunStage::Exporting);
        self.status = if use_crop {
            format!("Exporting cropped {format:?} in background…")
        } else {
            format!("Exporting {format:?} in background…")
        };
        std::thread::spawn(move || {
            let result = (|| -> Result<PathBuf, String> {
                std::fs::create_dir_all(&dest_dir).map_err(|e| e.to_string())?;
                if use_crop {
                    let ply_dest = dest_dir.join(
                        source
                            .file_name()
                            .unwrap_or_else(|| std::ffi::OsStr::new("point_cloud.ply")),
                    );
                    let write_spz = matches!(format, ExportFormat::SpzV3 | ExportFormat::Ply);
                    let (ply, spz) = export_cropped(&source, &ply_dest, &filter, write_spz)
                        .map_err(|e| e.to_string())?;
                    return match format {
                        ExportFormat::Ply => Ok(ply),
                        ExportFormat::SpzV3 => Ok(spz.unwrap_or(ply)),
                        ExportFormat::Sog => Err("SOG export is not implemented yet".into()),
                    };
                }
                match format {
                    ExportFormat::Ply => {
                        let dest = dest_dir.join(
                            source
                                .file_name()
                                .unwrap_or_else(|| std::ffi::OsStr::new("point_cloud.ply")),
                        );
                        export_splat(&source, &dest, ExportFormat::Ply).map_err(|e| e.to_string())
                    }
                    ExportFormat::SpzV3 => {
                        let (ply, spz) = export_ply_and_spz(
                            &source,
                            dest_dir
                                .join(
                                    source
                                        .file_stem()
                                        .unwrap_or_else(|| std::ffi::OsStr::new("point_cloud")),
                                )
                                .with_extension("ply"),
                        )
                        .map_err(|e| e.to_string())?;
                        let _ = ply;
                        Ok(spz)
                    }
                    ExportFormat::Sog => Err("SOG export is not implemented yet".into()),
                }
            })();
            let _ = tx.send(ExportMsg::Done(result));
        });
    }
}

impl eframe::App for Round3DSplatApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = now.saturating_duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 1e-4 {
            let inst = 1.0 / dt;
            self.fps = if self.fps <= 0.0 {
                inst
            } else {
                self.fps * 0.9 + inst * 0.1
            };
        }

        // Consume egui screenshot replies (smoke path).
        let shot_path = self.smoke_screenshot.clone();
        let screenshot_events: Vec<egui::ColorImage> = ctx.input(|i| {
            i.events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::Screenshot { image, .. } => Some((**image).clone()),
                    _ => None,
                })
                .collect()
        });
        if let Some(path) = shot_path {
            for color in screenshot_events {
                if let Err(err) = save_color_image_png(&path, &color) {
                    tracing::error!("smoke screenshot failed: {err}");
                    self.status = format!("Screenshot failed: {err}");
                } else {
                    tracing::info!("smoke screenshot saved to {}", path.display());
                    self.status = format!("Screenshot saved to {}", path.display());
                }
                if self.smoke_exit {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }

        // Drag-drop media / PLY ingest.
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for path in dropped {
            self.ingest_dropped_path(path);
        }

        self.poll_ply_load(ctx);
        self.poll_export(ctx);
        self.poll_pipeline(ctx);

        egui::TopBottomPanel::top("menu")
            .frame(
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(14, 15, 18))
                    .inner_margin(8.0),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.heading(
                        egui::RichText::new("Round3DSplat")
                            .color(egui::Color32::from_rgb(230, 234, 240)),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new("object-scale · pro viewport")
                            .weak()
                            .small(),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("export {:?}", self.export_format))
                                .weak()
                                .small(),
                        );
                    });
                });
            });

        egui::SidePanel::left("sidebar")
            .default_width(300.0)
            .frame(
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(22, 24, 28))
                    .inner_margin(10.0),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    // —— Input ——
                    ui.heading("Input");
                    ui.horizontal(|ui| {
                        if ui.button("Browse folder").clicked() {
                            self.browse_input_folder();
                        }
                        if ui.button("Browse video").clicked() {
                            self.browse_input_video();
                        }
                    });
                    ui.label(
                        egui::RichText::new("Or drop a folder / video here")
                            .small()
                            .weak(),
                    );
                    ui.text_edit_singleline(&mut self.input_path);
                    ui.label("Output");
                    let root_edit = ui.text_edit_singleline(&mut self.project_root);
                    if root_edit.lost_focus() {
                        self.try_autoload_project_ply();
                    }
                    ui.label(
                        egui::RichText::new(
                            "Auto: <dir>\\Round3DSplat or <stem>_Round3DSplat (ingest skips those).",
                        )
                        .small()
                        .weak(),
                    );

                    ui.add_space(10.0);
                    // —— Step 1 ——
                    ui.heading("1. Preview Scene");
                    let busy = self.pipeline_rx.is_some() || self.export_busy;
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(!busy, egui::Button::new("Preview Scene"))
                            .on_hover_text("SfM only → sparse cloud + autofit crop box")
                            .clicked()
                        {
                            self.start_sfm_preview_from_ui();
                        }
                    });

                    ui.add_space(8.0);
                    // —— Step 2: Position / Size / Rotate ——
                    ui.heading("Position / Size / Rotate");
                    ui.checkbox(&mut self.crop.crop_enabled, "Crop");
                    ui.checkbox(&mut self.crop.show_wireframe, "Show wireframe");
                    if self.crop.show_wireframe {
                        ui.horizontal(|ui| {
                            ui.label("Gizmo");
                            if ui
                                .selectable_label(self.gizmo_mode == GizmoMode::Resize, "Resize")
                                .clicked()
                            {
                                self.gizmo_mode = GizmoMode::Resize;
                                self.gizmo_drag = GizmoDrag::None;
                            }
                            if ui
                                .selectable_label(self.gizmo_mode == GizmoMode::Rotate, "Rotate")
                                .clicked()
                            {
                                self.gizmo_mode = GizmoMode::Rotate;
                                self.gizmo_drag = GizmoDrag::None;
                            }
                        });
                    }
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(self.scene.is_some(), egui::Button::new("Autofit"))
                            .on_hover_text("Robust 10–90% AABB (rotation reset to 0)")
                            .clicked()
                        {
                            if let Some(scene) = self.scene.clone() {
                                self.auto_fit_crop_from_scene(&scene);
                                self.status = "Crop autofit (10–90% opaque).".into();
                            }
                        }
                        if ui
                            .button("Reset")
                            .on_hover_text("Restore last autofit / load bounds")
                            .clicked()
                        {
                            self.crop.reset_bounds();
                            self.status = "Crop bounds reset.".into();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Pos");
                        ui.add(egui::DragValue::new(&mut self.crop.obb.center[0]).speed(0.01));
                        ui.add(egui::DragValue::new(&mut self.crop.obb.center[1]).speed(0.01));
                        ui.add(egui::DragValue::new(&mut self.crop.obb.center[2]).speed(0.01));
                    });
                    ui.horizontal(|ui| {
                        ui.label("Size");
                        for i in 0..3 {
                            ui.add(
                                egui::DragValue::new(&mut self.crop.obb.size[i])
                                    .speed(0.01)
                                    .range(FACE_MIN_SIZE..=1.0e6),
                            );
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Yaw");
                        ui.add(
                            egui::DragValue::new(&mut self.crop.obb.rotation_deg[0])
                                .speed(0.5)
                                .suffix("°"),
                        )
                        .on_hover_text("Yaw about +Y (degrees). 0 = AABB.");
                        ui.label("Pitch");
                        ui.add(
                            egui::DragValue::new(&mut self.crop.obb.rotation_deg[1])
                                .speed(0.5)
                                .suffix("°"),
                        )
                        .on_hover_text("Pitch about +X after yaw.");
                        ui.label("Roll");
                        ui.add(
                            egui::DragValue::new(&mut self.crop.obb.rotation_deg[2])
                                .speed(0.5)
                                .suffix("°"),
                        )
                        .on_hover_text("Roll about +Z after yaw+pitch. R=Ry·Rx·Rz.");
                    });
                    let (kept, total) = self.crop_kept_total();
                    ui.label(
                        egui::RichText::new(format!("Kept {kept} / {total}"))
                            .small()
                            .monospace(),
                    );

                    ui.add_space(8.0);
                    // —— Step 3 ——
                    ui.heading("2. Build Highest Quality");
                    if ui
                        .add_enabled(!busy, egui::Button::new("Build Highest Quality"))
                        .on_hover_text(
                            "Quality MCMC · data_factor=1 · 2M cap · crop OBB · reuses SfM",
                        )
                        .clicked()
                    {
                        self.start_quality_in_box_from_ui();
                    }

                    ui.add_space(10.0);
                    // —— Progress (always visible; not Advanced) ——
                    ui.heading("Progress");
                    self.draw_progress_panel(ui);

                    ui.add_space(10.0);
                    ui.heading("Export");
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(self.export_format == ExportFormat::Ply, "PLY")
                            .clicked()
                        {
                            self.export_format = ExportFormat::Ply;
                        }
                        if ui
                            .selectable_label(self.export_format == ExportFormat::SpzV3, "SPZ")
                            .clicked()
                        {
                            self.export_format = ExportFormat::SpzV3;
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(!busy, egui::Button::new("Export"))
                            .clicked()
                        {
                            self.start_export_background();
                        }
                        if ui.button("Open Output Folder").clicked() {
                            self.open_export_folder();
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(self.scene.is_some(), egui::Button::new("Reset Camera"))
                            .clicked()
                        {
                            self.reset_camera();
                        }
                        ui.checkbox(&mut self.camera.flip_up, "Flip Up");
                    });

                    ui.add_space(10.0);
                    egui::CollapsingHeader::new("Advanced")
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.label("SfM mapper");
                            ui.horizontal(|ui| {
                                for (mode, label) in [
                                    (MapperMode::Auto, "Auto"),
                                    (MapperMode::Global, "Global"),
                                    (MapperMode::Incremental, "Incremental"),
                                ] {
                                    if ui
                                        .selectable_label(self.mapper_mode == mode, label)
                                        .on_hover_text(
                                            "Auto prefers COLMAP global_mapper with incremental fallback",
                                        )
                                        .clicked()
                                    {
                                        self.mapper_mode = mode;
                                    }
                                }
                            });
                            ui.label("Viewport quality");
                            ui.horizontal(|ui| {
                                if ui
                                    .selectable_label(
                                        self.view_quality == ViewQuality::Quality,
                                        "Quality",
                                    )
                                    .clicked()
                                {
                                    self.view_quality = ViewQuality::Quality;
                                    self.refresh_view_quality();
                                }
                                if ui
                                    .selectable_label(self.view_quality == ViewQuality::Fast, "Fast")
                                    .clicked()
                                {
                                    self.view_quality = ViewQuality::Fast;
                                    self.refresh_view_quality();
                                }
                            });
                            ui.label("Data factor (full pipeline)");
                            ui.horizontal(|ui| {
                                for factor in splat_core::DATA_FACTORS {
                                    if ui
                                        .selectable_label(
                                            self.data_factor == factor,
                                            factor.to_string(),
                                        )
                                        .on_hover_text(
                                            "gsplat downsample; Step 3 Build forces 1",
                                        )
                                        .clicked()
                                    {
                                        self.data_factor = factor;
                                    }
                                }
                            });
                            ui.checkbox(&mut self.crop.max_scale_enabled, "Max-scale cull")
                                .on_hover_text(
                                    "Cull Gaussians whose linear max(sx,sy,sz) exceeds the slider",
                                );
                            ui.add_enabled_ui(self.crop.max_scale_enabled, |ui| {
                                ui.add(
                                    egui::Slider::new(&mut self.crop.max_scale, 0.01..=10.0)
                                        .logarithmic(true)
                                        .text("max scale"),
                                );
                            });
                            ui.checkbox(&mut self.dry_run, "Dry-run (no GPU)")
                                .on_hover_text(
                                    "CLI/tests keep ROUND3DSPLAT_ALLOW_GPU; desktop GPU is default",
                                );
                            ui.label("Python (optional)");
                            ui.text_edit_singleline(&mut self.python_path);
                            ui.label("PLY path");
                            ui.text_edit_singleline(&mut self.ply_path);
                            if ui
                                .add_enabled(!self.ply_loading, egui::Button::new("Load PLY"))
                                .clicked()
                            {
                                let p = PathBuf::from(self.ply_path.trim());
                                if p.as_os_str().is_empty() {
                                    self.status = "Set a PLY path first.".into();
                                } else {
                                    self.load_ply_path(&p);
                                }
                            }
                            if ui
                                .add_enabled(!busy, egui::Button::new("Run full pipeline"))
                                .on_hover_text("Ingest → SfM → train (uses Advanced data factor)")
                                .clicked()
                            {
                                self.start_pipeline_from_ui();
                            }
                            if !self.jobs.jobs.is_empty() {
                                ui.separator();
                                ui.label("Jobs");
                                for job in &self.jobs.jobs {
                                    let prog = job
                                        .progress
                                        .as_ref()
                                        .map(|p| {
                                            let pct = p.fraction.unwrap_or(0.0) * 100.0;
                                            let iter = p.iter.unwrap_or(0);
                                            let max = p.max_iter.unwrap_or(0);
                                            format!(" {pct:.0}% {iter}/{max}")
                                        })
                                        .unwrap_or_default();
                                    ui.label(format!("{} {:?}{prog}", job.id.0, job.state));
                                }
                            }
                        });

                    ui.add_space(8.0);
                    ui.label(egui::RichText::new(&self.status).small());
                    let _ = &self.frame_policy;
                });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(egui::Color32::from_rgb(10, 11, 14)))
            .show(ctx, |ui| {
                let full = ui.available_rect_before_wrap();
                let (rect, response) =
                    ui.allocate_exact_size(full.size(), egui::Sense::click_and_drag());

                let gizmo_active = self.handle_gizmo_interaction(ui, &response, rect);
                let gizmo_dragging = matches!(
                    self.gizmo_drag,
                    GizmoDrag::Face { .. } | GizmoDrag::Ring { .. }
                );

                // Orbit (LMB) / pan (MMB or RMB) / zoom — suppress pan+zoom during active gizmo drag.
                if !gizmo_active && response.dragged_by(egui::PointerButton::Primary) {
                    let delta = response.drag_delta();
                    self.camera.orbit(delta.x, delta.y);
                }
                if !gizmo_dragging
                    && (response.dragged_by(egui::PointerButton::Middle)
                        || response.dragged_by(egui::PointerButton::Secondary))
                {
                    let delta = response.drag_delta();
                    self.camera.pan(delta.x, delta.y);
                }
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if !gizmo_dragging && response.hovered() && scroll.abs() > 0.0 {
                    self.camera.zoom(scroll * 0.01);
                }

                // Dominant viewport backdrop.
                ui.painter()
                    .rect_filled(rect, 0.0, egui::Color32::from_rgb(8, 9, 12));
                // Subtle grid horizon line for empty state atmosphere.
                let mid_y = rect.center().y;
                ui.painter().line_segment(
                    [
                        egui::pos2(rect.left() + 24.0, mid_y),
                        egui::pos2(rect.right() - 24.0, mid_y),
                    ],
                    egui::Stroke::new(1.0, egui::Color32::from_rgb(32, 36, 44)),
                );

                if let Some(gpu) = &self.viewport {
                    if self.scene.is_some() {
                        paint_viewport(ui, rect, gpu, &self.camera, self.view_quality, &self.crop);
                    }
                }

                if self.crop.show_wireframe {
                    self.paint_gizmo_overlays(ui, rect);
                }

                ui.painter().text(
                    egui::pos2(rect.right() - 12.0, rect.top() + 12.0),
                    egui::Align2::RIGHT_TOP,
                    "anisotropic 3DGS",
                    egui::FontId::proportional(12.0),
                    egui::Color32::from_rgb(140, 150, 165),
                );

                let drawn = self
                    .viewport
                    .as_ref()
                    .map(|g| drawn_splat_count(g))
                    .unwrap_or(0);
                let scene_count = self.scene.as_ref().map(|s| s.len()).unwrap_or(0);

                // Live viewport + training HUD overlay.
                let hud_rect = egui::Rect::from_min_size(
                    rect.min + egui::vec2(12.0, 12.0),
                    egui::vec2(300.0, 118.0),
                );
                ui.painter().rect_filled(
                    hud_rect,
                    4.0,
                    egui::Color32::from_rgba_unmultiplied(12, 14, 18, 200),
                );
                let mut hud_ui = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(hud_rect.shrink(8.0))
                        .layout(egui::Layout::top_down(egui::Align::LEFT)),
                );
                let (kept, _) = self.crop_kept_total();
                hud_ui.label(
                    egui::RichText::new(format!(
                        "{:>5.1} FPS   {} draw / {} kept / {} total",
                        self.fps, drawn, kept, scene_count
                    ))
                    .monospace()
                    .size(12.0),
                );
                let frac = self.hud.fraction.unwrap_or(0.0);
                hud_ui.label(
                    egui::RichText::new(format!(
                        "Train  {:>3.0}%   iter {}/{}",
                        frac * 100.0,
                        self.hud.iter.unwrap_or(0),
                        self.hud.max_iter.unwrap_or(0)
                    ))
                    .monospace()
                    .size(13.0),
                );
                let (psnr_tag, psnr_text) = if let Some(p) = self.hud.psnr {
                    ("PSNR", format!("{p:.2} dB"))
                } else if let Some(est) = self.hud.loss.and_then(estimate_psnr_from_loss) {
                    ("~PSNR", format!("{est:.2} dB"))
                } else {
                    ("PSNR", "—".into())
                };
                hud_ui.label(
                    egui::RichText::new(format!(
                        "{psnr_tag}  {psnr_text}   loss {}",
                        self.hud
                            .loss
                            .map(|l| format!("{l:.5}"))
                            .unwrap_or_else(|| "—".into())
                    ))
                    .monospace()
                    .size(12.0)
                    .weak(),
                );
                if let Some(msg) = &self.hud.message {
                    hud_ui.label(egui::RichText::new(msg).small().weak());
                }

                if self.ply_loading {
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Loading PLY…",
                        egui::FontId::proportional(18.0),
                        egui::Color32::from_rgb(160, 170, 185),
                    );
                } else if self.scene.is_none() {
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Drop a trained .ply  ·  LMB orbit · MMB/RMB pan",
                        egui::FontId::proportional(18.0),
                        egui::Color32::from_rgb(120, 128, 140),
                    );
                }

                if self.progress.is_running() || self.pipeline_rx.is_some() || self.export_busy {
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                } else if response.hovered()
                    || self.ply_loading
                    || self.scene.is_some()
                    || matches!(
                        self.gizmo_drag,
                        GizmoDrag::Face { .. } | GizmoDrag::Ring { .. }
                    )
                {
                    ctx.request_repaint();
                }

                // Smoke: after PLY is on GPU for a few frames, orbit slightly then screenshot.
                self.smoke_frames = self.smoke_frames.saturating_add(1);
                let smoke_min_frames = std::env::var("ROUND3DSPLAT_SMOKE_FRAMES")
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(4);
                if self.scene.is_some() && !self.ply_loading {
                    if self.smoke_frames == 8 {
                        self.camera.orbit(12.0, -4.0);
                        self.camera.pan(6.0, 0.0);
                        self.camera.zoom(0.15);
                    }
                    // Keep orbiting so FPS reflects a moving viewport during longer benches.
                    if self.smoke_exit && self.smoke_frames > 8 && self.smoke_frames % 4 == 0 {
                        self.camera.orbit(2.5, 0.0);
                    }
                    if self.smoke_screenshot.is_some()
                        && !self.smoke_shot_requested
                        && self.smoke_frames >= 16.max(smoke_min_frames)
                    {
                        self.smoke_shot_requested = true;
                        println!(
                            "viewer_fps {:.1} splats {}",
                            self.fps,
                            self.scene.as_ref().map(|s| s.len()).unwrap_or(0)
                        );
                        ctx.send_viewport_cmd(
                            egui::ViewportCommand::Screenshot(Default::default()),
                        );
                    } else if self.smoke_exit
                        && self.smoke_screenshot.is_none()
                        && !self.smoke_shot_requested
                        && self.smoke_frames >= smoke_min_frames
                    {
                        self.smoke_shot_requested = true;
                        println!(
                            "viewer_fps {:.1} splats {}",
                            self.fps,
                            self.scene.as_ref().map(|s| s.len()).unwrap_or(0)
                        );
                        tracing::info!(fps = self.fps, "smoke exit after load frames");
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                } else if self.smoke_exit
                    && self.smoke_screenshot.is_none()
                    && std::env::var_os("ROUND3DSPLAT_LOAD_PLY").is_none()
                    && std::env::var_os("ROUND3DSPLAT_LOAD_POINTS").is_none()
                    && self.smoke_frames >= 2
                {
                    tracing::info!("smoke exit after first frames (no PLY)");
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
    }
}

/// Strip Windows `\\?\` / `\\?\UNC\` prefixes so Explorer `/select` works.
fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(rest) = raw.strip_prefix(r"\\?\") {
        if let Some(unc) = rest.strip_prefix("UNC\\") {
            return PathBuf::from(format!(r"\\{unc}"));
        }
        return PathBuf::from(rest);
    }
    path
}

/// Open the file’s folder in Explorer (Windows) or the parent folder elsewhere.
fn reveal_in_explorer(path: &Path) -> Result<(), String> {
    let path = strip_verbatim_prefix(path.canonicalize().unwrap_or_else(|_| path.to_path_buf()));
    #[cfg(windows)]
    {
        // Explorer mishandles `\\?\` verbatim paths in `/select`.
        Command::new("explorer")
            .arg(format!("/select,{}", path.display()))
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .args(["-R", &path.display().to_string()])
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let parent = path
            .parent()
            .ok_or_else(|| "no parent directory".to_string())?;
        Command::new("xdg-open")
            .arg(parent)
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn save_color_image_png(path: &Path, color: &egui::ColorImage) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut rgba = Vec::with_capacity(color.width() * color.height() * 4);
    for px in &color.pixels {
        rgba.extend_from_slice(&[px.r(), px.g(), px.b(), px.a()]);
    }
    let img = image::RgbaImage::from_raw(color.width() as u32, color.height() as u32, rgba)
        .ok_or_else(|| "invalid ColorImage dimensions".to_string())?;
    img.save(path).map_err(|e| e.to_string())
}

impl Round3DSplatApp {
    fn draw_progress_panel(&mut self, ui: &mut egui::Ui) {
        if let Some(err) = self.progress.error.clone() {
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(90, 28, 28))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(180, 70, 70)))
                .inner_margin(8.0)
                .corner_radius(4.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(egui::Color32::from_rgb(255, 200, 200), "Error");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Dismiss").clicked() {
                                self.progress.dismiss_error();
                            }
                        });
                    });
                    ui.label(
                        egui::RichText::new(err).color(egui::Color32::from_rgb(255, 220, 220)),
                    );
                });
            ui.add_space(6.0);
        }
        if let Some(ok) = self.progress.success.clone() {
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(24, 72, 40))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(70, 160, 90)))
                .inner_margin(8.0)
                .corner_radius(4.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(egui::Color32::from_rgb(200, 255, 210), "Done");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Dismiss").clicked() {
                                self.progress.dismiss_success();
                            }
                        });
                    });
                    ui.label(egui::RichText::new(ok).color(egui::Color32::from_rgb(220, 255, 230)));
                });
            ui.add_space(6.0);
        }

        let running = self.progress.is_running() || self.pipeline_rx.is_some() || self.export_busy;
        ui.horizontal(|ui| {
            if running {
                ui.spinner();
            }
            let stage_text = if self.progress.is_running() {
                self.progress.stage_line()
            } else if self.pipeline_rx.is_some() {
                "Running…".into()
            } else if self.export_busy {
                "Exporting".into()
            } else {
                "Idle".into()
            };
            ui.label(egui::RichText::new(stage_text).strong());
        });

        if running {
            if let Some(frac) = self.progress.bar_fraction() {
                ui.add(egui::ProgressBar::new(frac).show_percentage());
            } else {
                // Indeterminate: animate a moving bar.
                let t = ui.input(|i| i.time) as f32;
                let pulse = 0.15 + 0.35 * (t * 2.0).sin().mul_add(0.5, 0.5);
                ui.add(egui::ProgressBar::new(pulse).animate(true));
            }
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(self.progress.elapsed_mm_ss())
                        .monospace()
                        .small(),
                );
                if self.pipeline_rx.is_some() && ui.button("Cancel").clicked() {
                    if let Some(token) = &self.cancel {
                        token.cancel();
                    }
                    self.status = "Cancel requested…".into();
                }
            });
        } else if self.progress.error.is_none() && self.progress.success.is_none() {
            ui.label(egui::RichText::new("No active job").small().weak());
        }
    }

    fn world_to_screen(&self, rect: egui::Rect, world: [f32; 3]) -> Option<egui::Pos2> {
        let aspect = rect.width() / rect.height().max(1.0);
        let ndc = self.camera.world_to_ndc(world, aspect)?;
        if ndc[2] < -1.0 || ndc[2] > 1.0 {
            return None;
        }
        let x = rect.min.x + (ndc[0] * 0.5 + 0.5) * rect.width();
        let y = rect.min.y + (1.0 - (ndc[1] * 0.5 + 0.5)) * rect.height();
        Some(egui::pos2(x, y))
    }

    fn pointer_ray(&self, rect: egui::Rect, pos: egui::Pos2) -> ([f32; 3], [f32; 3]) {
        self.camera.screen_ray(
            [pos.x, pos.y],
            [rect.min.x, rect.min.y],
            [rect.width(), rect.height()],
        )
    }

    /// Returns true when orbit should be suppressed (gizmo hover-drag).
    fn handle_gizmo_interaction(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        rect: egui::Rect,
    ) -> bool {
        if !self.crop.show_wireframe {
            self.gizmo_drag = GizmoDrag::None;
            self.gizmo_hover_face = None;
            self.gizmo_hover_ring = None;
            return false;
        }

        let pointer = response
            .interact_pointer_pos()
            .or_else(|| ui.input(|i| i.pointer.hover_pos().filter(|p| rect.contains(*p))));

        if response.drag_stopped() || ui.input(|i| i.pointer.any_released()) {
            self.gizmo_drag = GizmoDrag::None;
        }

        // Active drag.
        if let Some(pos) = pointer {
            let (ray_o, ray_d) = self.pointer_ray(rect, pos);
            match self.gizmo_drag.clone() {
                GizmoDrag::Face { face, last_t } => {
                    let axis_o = self.crop.obb.face_center(face);
                    let axis_d = self.crop.obb.face_normal(face);
                    if let Some((_, t_axis)) = closest_ray_axis_params(ray_o, ray_d, axis_o, axis_d)
                    {
                        let delta = t_axis - last_t;
                        // Re-anchor measurement at the face after each step.
                        self.crop.obb.drag_face(face, delta);
                        let new_center = self.crop.obb.face_center(face);
                        let new_n = self.crop.obb.face_normal(face);
                        let new_t = if let Some((_, t)) =
                            closest_ray_axis_params(ray_o, ray_d, new_center, new_n)
                        {
                            t
                        } else {
                            0.0
                        };
                        self.gizmo_drag = GizmoDrag::Face {
                            face,
                            last_t: new_t,
                        };
                    }
                    return true;
                }
                GizmoDrag::Ring {
                    start_angle,
                    start_rotation,
                    start_axis_world,
                    ..
                } => {
                    // Angle about the frozen start axis; R_new = R_axis(dθ)·R_start.
                    if let Some(hit) =
                        ray_plane_intersect(ray_o, ray_d, self.crop.obb.center, start_axis_world)
                    {
                        let ang = ring_angle_rad(self.crop.obb.center, start_axis_world, hit);
                        let dtheta = angle_delta_rad(start_angle, ang);
                        self.crop.obb.rotation_deg = rotation_deg_after_world_axis_drag(
                            start_rotation,
                            start_axis_world,
                            dtheta,
                        );
                    }
                    return true;
                }
                GizmoDrag::None => {}
            }
        }

        // Hover + press to start drag.
        let Some(pos) = pointer else {
            self.gizmo_hover_face = None;
            self.gizmo_hover_ring = None;
            return false;
        };
        let (ray_o, ray_d) = self.pointer_ray(rect, pos);

        match self.gizmo_mode {
            GizmoMode::Resize => {
                self.gizmo_hover_ring = None;
                let mut best: Option<(usize, f32)> = None;
                for face in 0..6 {
                    let c = self.crop.obb.face_center(face);
                    let n = self.crop.obb.face_normal(face);
                    if let Some((t_ray, t_axis)) = closest_ray_axis_params(ray_o, ray_d, c, n) {
                        if t_ray < 0.0 {
                            continue;
                        }
                        let px = self.world_to_screen(rect, c);
                        let Some(screen_c) = px else { continue };
                        let dist = screen_c.distance(pos);
                        // Also accept near face edges.
                        let corners = self.crop.obb.corners();
                        let idxs = splat_core::Obb::face_corner_indices(face);
                        let mut edge_hit = dist < 14.0;
                        if !edge_hit {
                            for e in 0..4 {
                                let a = corners[idxs[e]];
                                let b = corners[idxs[(e + 1) % 4]];
                                if let (Some(sa), Some(sb)) =
                                    (self.world_to_screen(rect, a), self.world_to_screen(rect, b))
                                {
                                    if point_segment_dist(pos, sa, sb) < 10.0 {
                                        edge_hit = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if edge_hit
                            || (t_axis.abs() < self.crop.obb.size[face / 2] * 0.15 && dist < 22.0)
                        {
                            let score = dist;
                            if best.map(|(_, s)| score < s).unwrap_or(true) {
                                best = Some((face, score));
                            }
                        }
                    }
                }
                self.gizmo_hover_face = best.map(|(f, _)| f);
                if response.drag_started_by(egui::PointerButton::Primary) {
                    if let Some(face) = self.gizmo_hover_face {
                        let c = self.crop.obb.face_center(face);
                        let n = self.crop.obb.face_normal(face);
                        let last_t = closest_ray_axis_params(ray_o, ray_d, c, n)
                            .map(|(_, t)| t)
                            .unwrap_or(0.0);
                        self.gizmo_drag = GizmoDrag::Face { face, last_t };
                        return true;
                    }
                }
                self.gizmo_hover_face.is_some()
            }
            GizmoMode::Rotate => {
                self.gizmo_hover_face = None;
                let mut best: Option<(usize, f32)> = None;
                for axis in 0..3 {
                    let poly = self.crop.obb.ring_polyline(axis, 48);
                    let mut min_d = f32::MAX;
                    for w in poly.windows(2) {
                        if let (Some(a), Some(b)) = (
                            self.world_to_screen(rect, w[0]),
                            self.world_to_screen(rect, w[1]),
                        ) {
                            min_d = min_d.min(point_segment_dist(pos, a, b));
                        }
                    }
                    if min_d < 12.0 && best.map(|(_, s)| min_d < s).unwrap_or(true) {
                        best = Some((axis, min_d));
                    }
                }
                self.gizmo_hover_ring = best.map(|(a, _)| a);
                if response.drag_started_by(egui::PointerButton::Primary) {
                    if let Some(axis) = self.gizmo_hover_ring {
                        let n = self.crop.obb.ring_axis_world(axis);
                        let start_angle =
                            ray_plane_intersect(ray_o, ray_d, self.crop.obb.center, n)
                                .map(|hit| ring_angle_rad(self.crop.obb.center, n, hit))
                                .unwrap_or(0.0);
                        self.gizmo_drag = GizmoDrag::Ring {
                            axis,
                            start_angle,
                            start_rotation: self.crop.obb.rotation_deg,
                            start_axis_world: n,
                        };
                        return true;
                    }
                }
                self.gizmo_hover_ring.is_some()
            }
        }
    }

    fn paint_gizmo_overlays(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        let painter = ui.painter_at(rect);
        match self.gizmo_mode {
            GizmoMode::Resize => {
                for face in 0..6 {
                    let rgb = splat_core::Obb::face_rgb(face);
                    let color = egui::Color32::from_rgb(
                        (rgb[0] * 255.0) as u8,
                        (rgb[1] * 255.0) as u8,
                        (rgb[2] * 255.0) as u8,
                    );
                    let hover = self.gizmo_hover_face == Some(face)
                        || matches!(self.gizmo_drag, GizmoDrag::Face { face: f, .. } if f == face);
                    if hover {
                        let corners = self.crop.obb.corners();
                        let idxs = splat_core::Obb::face_corner_indices(face);
                        for e in 0..4 {
                            if let (Some(a), Some(b)) = (
                                self.world_to_screen(rect, corners[idxs[e]]),
                                self.world_to_screen(rect, corners[idxs[(e + 1) % 4]]),
                            ) {
                                painter.line_segment(
                                    [a, b],
                                    egui::Stroke::new(2.5, color.gamma_multiply(1.2)),
                                );
                            }
                        }
                    }
                    if let Some(p) = self.world_to_screen(rect, self.crop.obb.face_center(face)) {
                        let r = if hover { 7.0 } else { 5.0 };
                        painter.circle_filled(p, r, color);
                        painter.circle_stroke(
                            p,
                            r,
                            egui::Stroke::new(1.0, egui::Color32::from_rgb(20, 22, 26)),
                        );
                    }
                }
            }
            GizmoMode::Rotate => {
                let colors = [
                    egui::Color32::from_rgb(230, 70, 70),  // Pitch X
                    egui::Color32::from_rgb(70, 200, 90),  // Yaw Y
                    egui::Color32::from_rgb(70, 110, 240), // Roll Z
                ];
                for (axis, color) in colors.iter().enumerate() {
                    let hover = self.gizmo_hover_ring == Some(axis)
                        || matches!(self.gizmo_drag, GizmoDrag::Ring { axis: a, .. } if a == axis);
                    let stroke = egui::Stroke::new(if hover { 3.0 } else { 1.6 }, *color);
                    let poly = self.crop.obb.ring_polyline(axis, 64);
                    for w in poly.windows(2) {
                        if let (Some(a), Some(b)) = (
                            self.world_to_screen(rect, w[0]),
                            self.world_to_screen(rect, w[1]),
                        ) {
                            painter.line_segment([a, b], stroke);
                        }
                    }
                }
            }
        }
    }

    fn poll_ply_load(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.ply_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(PlyLoadMsg::Done(Ok((path, scene)))) => {
                self.ply_rx = None;
                // PLY loads (including Step 2 train result) keep the authored crop.
                self.apply_loaded_scene(path, scene, /*fit_crop=*/ false);
                ctx.request_repaint();
            }
            Ok(PlyLoadMsg::Done(Err(err))) => {
                self.ply_rx = None;
                self.ply_loading = false;
                let msg = format!("PLY load failed: {err}");
                self.status = msg.clone();
                self.progress.set_error(msg);
                ctx.request_repaint();
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.ply_rx = None;
                self.ply_loading = false;
                let msg = "PLY load failed: worker disconnected".to_string();
                self.status = msg.clone();
                self.progress.set_error(msg);
            }
        }
    }

    fn poll_export(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.export_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(ExportMsg::Done(Ok(path))) => {
                self.export_rx = None;
                self.export_busy = false;
                self.last_export_path = Some(path.clone());
                let summary = format!("Exported {} — use Open folder to reveal", path.display());
                self.status = summary.clone();
                self.progress.set_success(summary);
                ctx.request_repaint();
            }
            Ok(ExportMsg::Done(Err(err))) => {
                self.export_rx = None;
                self.export_busy = false;
                let msg = format!("Export failed: {err}");
                self.status = msg.clone();
                self.progress.set_error(msg);
                ctx.request_repaint();
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.export_rx = None;
                self.export_busy = false;
                let msg = "Export failed: worker disconnected".to_string();
                self.status = msg.clone();
                self.progress.set_error(msg);
            }
        }
    }

    fn poll_pipeline(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.pipeline_rx else {
            return;
        };
        let mut messages = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            messages.push(msg);
        }
        if messages.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
            return;
        }

        let mut done = false;
        let mut ply_to_load: Option<PathBuf> = None;
        for msg in messages {
            match msg {
                UiPipelineMsg::Status(s) => {
                    self.status = s.clone();
                    if let Some(stage) = RunStage::from_message(&s) {
                        if !self.progress.is_running() {
                            self.progress.begin(stage);
                        } else {
                            self.progress.stage = stage;
                        }
                    }
                }
                UiPipelineMsg::Progress(p) => {
                    // Sticky: keep last iter/max/psnr when a chunk omits them.
                    if let Some(f) = p.fraction {
                        self.hud.fraction = Some(f);
                    }
                    if let Some(i) = p.iter {
                        self.hud.iter = Some(i);
                    }
                    if let Some(m) = p.max_iter {
                        self.hud.max_iter = Some(m);
                    }
                    if let Some(loss) = p.loss {
                        self.hud.loss = Some(loss);
                    }
                    // Only real eval PSNR lands in hud.psnr; loss→~PSNR is display-only.
                    if let Some(psnr) = p.psnr {
                        self.hud.psnr = Some(psnr);
                    }
                    if let Some(msg) = p.message.clone() {
                        self.hud.message = Some(msg);
                    }
                    self.progress.apply_worker_progress(&p);
                    if let Some(job) = self.jobs.jobs.last_mut() {
                        job.progress = Some(p);
                        job.state = splat_jobs::JobState::Running;
                    }
                }
                UiPipelineMsg::Finished(result) => {
                    match result {
                        Ok(r) => {
                            self.status = r.summary.clone();
                            self.progress.set_success(r.summary.clone());
                            if let Some(job) = self.jobs.jobs.last_mut() {
                                job.state = splat_jobs::JobState::Succeeded;
                            }
                            if r.sfm_only {
                                if let Some(dir) = r.undistorted_dir {
                                    if let Err(err) = self.load_sfm_preview_path(&dir) {
                                        let msg =
                                            format!("{}; preview load failed: {err}", self.status);
                                        self.status = msg.clone();
                                        self.progress.set_error(msg);
                                    }
                                }
                            } else {
                                let export_dir =
                                    PathBuf::from(self.project_root.trim()).join("export");
                                let ply = r
                                    .ply
                                    .filter(|p| p.is_file())
                                    .unwrap_or_else(|| export_dir.join("point_cloud.ply"));
                                if ply.is_file() {
                                    ply_to_load = Some(ply.clone());
                                    let reveal = {
                                        let spz = export_dir.join("point_cloud.spz");
                                        if spz.is_file() {
                                            spz
                                        } else {
                                            ply
                                        }
                                    };
                                    self.last_export_path = Some(reveal);
                                }
                            }
                        }
                        Err(s) => {
                            let cancelled = s.to_ascii_lowercase().contains("cancel")
                                || self
                                    .cancel
                                    .as_ref()
                                    .map(CancelToken::is_cancelled)
                                    .unwrap_or(false);
                            self.status = s.clone();
                            if cancelled {
                                self.progress.set_success(format!("Cancelled: {s}"));
                            } else {
                                self.progress.set_error(s);
                            }
                            if let Some(job) = self.jobs.jobs.last_mut() {
                                job.state = if cancelled {
                                    splat_jobs::JobState::Cancelled
                                } else {
                                    splat_jobs::JobState::Failed
                                };
                            }
                        }
                    }
                    done = true;
                }
            }
            ctx.request_repaint();
        }
        if let Some(ply) = ply_to_load {
            self.load_ply_path(&ply);
        }
        if done {
            self.pipeline_rx = None;
            self.cancel = None;
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    fn start_pipeline_from_ui(&mut self) {
        self.launch_pipeline_from_ui(
            self.project.preset,
            false,
            false,
            None,
            "Starting pipeline…",
            RunStage::PreparingMedia,
        );
    }

    fn start_sfm_preview_from_ui(&mut self) {
        self.launch_pipeline_from_ui(
            self.project.preset,
            true,
            false,
            None,
            "Starting SfM preview…",
            RunStage::PreparingMedia,
        );
    }

    fn start_quality_in_box_from_ui(&mut self) {
        let root = PathBuf::from(self.project_root.trim());
        let undistorted = root.join("sfm").join("undistorted");
        if !(undistorted.join("images").is_dir() && undistorted.join("sparse").is_dir()) {
            let msg = "Build Highest Quality needs sfm/undistorted — run Preview Scene first."
                .to_string();
            self.status = msg.clone();
            self.progress.set_error(msg);
            return;
        }
        self.project.preset = TrainPreset::Quality;
        self.data_factor = 1;
        self.crop.crop_enabled = true;
        self.crop.show_wireframe = true;
        self.launch_pipeline_from_ui(
            TrainPreset::Quality,
            false,
            true,
            Some(self.crop.obb),
            "Starting Quality train in crop OBB…",
            RunStage::Staging,
        );
    }

    fn launch_pipeline_from_ui(
        &mut self,
        preset: TrainPreset,
        sfm_only: bool,
        skip_sfm: bool,
        crop_obb: Option<splat_core::Obb>,
        status: &str,
        stage: RunStage,
    ) {
        if self.project_root.trim().is_empty() {
            let msg = "Set output / project root first.".to_string();
            self.status = msg.clone();
            self.progress.set_error(msg);
            return;
        }
        if !skip_sfm && self.input_path.trim().is_empty() {
            let msg = "Set input and output first.".to_string();
            self.status = msg.clone();
            self.progress.set_error(msg);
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
        let input = if self.input_path.trim().is_empty() {
            PathBuf::from(self.project_root.trim()).join("frames")
        } else {
            PathBuf::from(self.input_path.trim())
        };
        let args = PipelineCliArgs {
            project_root: PathBuf::from(self.project_root.trim()),
            input,
            preset,
            dry_run: self.dry_run,
            // Desktop app: GPU is the default; no ROUND3DSPLAT_ALLOW_GPU gate.
            allow_gpu: !self.dry_run,
            trust_gpu_without_env: !self.dry_run,
            worker_dir: None,
            python,
            fps: match self.frame_policy {
                FramePolicy::FixedFps { fps } => fps,
                FramePolicy::SceneDetect { max_fps } => max_fps,
            },
            hide_console: true,
            mapper: self.mapper_mode,
            data_factor: Some(if skip_sfm { 1 } else { self.data_factor }),
            sfm_only,
            skip_sfm,
            crop_aabb: None,
            crop_obb,
        };
        let _id = self.jobs.enqueue_train(self.project.trainer);
        if let Some(job) = self.jobs.jobs.last_mut() {
            job.state = splat_jobs::JobState::Running;
        }
        self.hud = TrainHud::default();
        let token = CancelToken::new();
        self.cancel = Some(token.clone());
        self.status = status.into();
        self.progress.begin(stage);
        self.pipeline_rx = Some(spawn_pipeline_thread(args, token));
    }
}

fn point_segment_dist(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    p.distance(proj)
}
