//! Round3DSplat egui desktop shell (GUI).
//!
//! CLI lives in the `splat-cli` binary so this target can use the Windows GUI
//! subsystem without losing a console for `pipeline` commands.

#![cfg_attr(windows, windows_subsystem = "windows")]

mod theme;

use eframe::egui;
use splat_app::{
    spawn_pipeline_thread, spawn_status_http, stamp_now, CropObbStatus, LiveStatusSnapshot,
    PipelineCliArgs, ProgressPanel, RunStage, StatusHub, UiPipelineMsg,
};
use splat_core::{
    angle_delta_rad, closest_ray_axis_params, orthonormal_basis, ray_plane_intersect,
    ring_angle_rad, rotation_deg_after_world_axis_drag, CropFilter, ProjectManifest, TrainPreset,
    FACE_MIN_SIZE,
};
use splat_export::{export_cropped, export_ply_and_spz, export_splat, ExportFormat};
use splat_jobs::{CancelToken, JobSupervisor};
use splat_media::FramePolicy;
use splat_sfm::{load_points3d, resolve_points3d_path, MapperMode};
use splat_viewer::{
    drawn_splat_count, init_viewport_gpu, load_splat, paint_viewport, OrbitCamera, SplatScene,
    TrainHud, ViewQuality, ViewportGpu,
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
    Move,
}

impl GizmoMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Resize => "resize",
            Self::Rotate => "rotate",
            Self::Move => "move",
        }
    }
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
    /// Translate OBB center. `axis = None` → free drag on the view plane through center.
    Move {
        axis: Option<usize>,
        last_hit: [f32; 3],
        /// OBB center at drag start — readout shows total delta from this.
        start_center: [f32; 3],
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
    gizmo_hover_move: Option<Option<usize>>,
    /// Live readout shown in the floating cursor pill while dragging.
    gizmo_readout: Option<String>,
    file_popover_open: bool,
    progress: ProgressPanel,
    /// Live status hub (HTTP + `runtime_state/live_status.json`).
    status_hub: StatusHub,
}

impl Round3DSplatApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::apply(&cc.egui_ctx);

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
            gizmo_hover_move: None,
            gizmo_readout: None,
            file_popover_open: false,
            progress: ProgressPanel::default(),
            status_hub: StatusHub::new(),
        };
        let _status_http = spawn_status_http(app.status_hub.clone());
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
            app.crop.crop_enabled = true;
            app.gizmo_mode = GizmoMode::Rotate;
        }
        // Apple UI smoke: ROUND3DSPLAT_SMOKE_GIZMO=resize|rotate|move seeds mid-drag visuals.
        if let Ok(mode) = std::env::var("ROUND3DSPLAT_SMOKE_GIZMO") {
            app.crop.crop_enabled = true;
            app.crop.show_wireframe = true;
            match mode.to_ascii_lowercase().as_str() {
                "rotate" => {
                    app.gizmo_mode = GizmoMode::Rotate;
                    let axis = 1usize;
                    let n = app.crop.obb.ring_axis_world(axis);
                    let start_rotation = app.crop.obb.rotation_deg;
                    app.gizmo_hover_ring = Some(axis);
                    app.gizmo_drag = GizmoDrag::Ring {
                        axis,
                        start_angle: 0.0,
                        start_rotation,
                        start_axis_world: n,
                    };
                    // Apply a visible mid-drag rotation for arc fill + readout.
                    let dtheta = 35.0_f32.to_radians();
                    app.crop.obb.rotation_deg =
                        rotation_deg_after_world_axis_drag(start_rotation, n, dtheta);
                    app.gizmo_readout = Some(format!("Yaw  {:+.1}°", 35.0));
                }
                "move" => {
                    app.gizmo_mode = GizmoMode::Move;
                    app.gizmo_hover_move = Some(Some(0));
                    let start_center = app.crop.obb.center;
                    let dx = app.crop.obb.size[0] * 0.08;
                    app.gizmo_drag = GizmoDrag::Move {
                        axis: Some(0),
                        last_hit: start_center,
                        start_center,
                    };
                    app.crop.obb.center[0] += dx;
                    app.gizmo_readout = Some(format!("X  {dx:+.3}"));
                }
                _ => {
                    app.gizmo_mode = GizmoMode::Resize;
                    app.gizmo_hover_face = Some(0);
                    app.gizmo_drag = GizmoDrag::Face {
                        face: 0,
                        last_t: 0.0,
                    };
                    let before = app.crop.obb.size[0];
                    app.crop.obb.drag_face(0, app.crop.obb.size[0] * 0.12);
                    app.gizmo_readout = Some(format!(
                        "Size X  {:.3} → {:.3}",
                        before, app.crop.obb.size[0]
                    ));
                }
            }
        }
        // Seed a visible progress strip for smoke screenshots.
        // `ROUND3DSPLAT_SMOKE_PROGRESS=startup` → pre-iter staged text + shimmer.
        if let Ok(mode) = std::env::var("ROUND3DSPLAT_SMOKE_PROGRESS") {
            let lower = mode.to_ascii_lowercase();
            if lower == "startup" || lower == "pre" || lower == "preiter" {
                app.progress.begin(RunStage::Staging);
                app.progress
                    .apply_worker_progress(&splat_jobs::WorkerProgress {
                        fraction: None,
                        iter: None,
                        max_iter: None,
                        loss: None,
                        psnr: None,
                        eta_secs: None,
                        message: Some("Preparing cropped dataset…".into()),
                    });
            } else {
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

    fn build_live_status(&self) -> LiveStatusSnapshot {
        let (crop_kept, crop_total) = self.crop_kept_total();
        let stage = if self.progress.stage == RunStage::Idle {
            "idle".to_string()
        } else {
            self.progress.stage.label().to_string()
        };
        let job_id = self.jobs.jobs.last().map(|j| j.id.0.clone());
        let opt_path = |s: &str| {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        };
        LiveStatusSnapshot {
            schema_version: 1,
            updated_at_unix_ms: 0,
            input_path: opt_path(&self.input_path),
            project_root: opt_path(&self.project_root),
            ply_path: opt_path(&self.ply_path),
            job_id,
            stage,
            progress: self.progress.bar_fraction().or(self.progress.fraction),
            iter: self.progress.iter,
            max_iter: self.progress.max_iter,
            psnr: self.progress.psnr,
            loss: self.progress.loss,
            elapsed_secs: self.progress.elapsed().as_secs_f64(),
            running: self.progress.is_running() || self.pipeline_rx.is_some() || self.export_busy,
            last_error: self.progress.error.clone(),
            crop_kept,
            crop_total,
            crop_enabled: self.crop.crop_enabled,
            crop_obb: Some(CropObbStatus {
                center: self.crop.obb.center,
                size: self.crop.obb.size,
                rotation_deg: self.crop.obb.rotation_deg,
            }),
            gizmo_mode: self.gizmo_mode.as_str().to_string(),
            fps: self.fps,
        }
    }

    fn publish_live_status(&self) {
        let snap = stamp_now(self.build_live_status());
        self.status_hub.publish(snap);
        if let Err(e) = self.status_hub.maybe_flush_json(false) {
            tracing::debug!("live_status.json flush: {e}");
        }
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
        self.publish_live_status();

        // Full-bleed studio viewport + floating Apple chrome (no SidePanel).
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::STUDIO_BOTTOM))
            .show(ctx, |ui| {
                let full = ui.available_rect_before_wrap();
                let (rect, response) =
                    ui.allocate_exact_size(full.size(), egui::Sense::click_and_drag());

                let gizmo_active = self.handle_gizmo_interaction(ui, &response, rect);
                let gizmo_dragging = matches!(
                    self.gizmo_drag,
                    GizmoDrag::Face { .. } | GizmoDrag::Ring { .. } | GizmoDrag::Move { .. }
                );
                if !gizmo_dragging && std::env::var_os("ROUND3DSPLAT_SMOKE_GIZMO").is_none() {
                    self.gizmo_readout = None;
                }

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

                theme::paint_studio_backdrop(ui.painter(), rect);
                self.paint_ground_grid_3d(ui, rect);

                if let Some(gpu) = &self.viewport {
                    if self.scene.is_some() {
                        // AA OBB is drawn in egui; suppress GPU hairline wire.
                        let mut filter = self.crop.clone();
                        filter.show_wireframe = false;
                        paint_viewport(ui, rect, gpu, &self.camera, self.view_quality, &filter);
                    }
                }

                if self.crop.show_wireframe || self.crop.crop_enabled {
                    self.paint_aa_obb_wire(ui, rect);
                    self.paint_gizmo_overlays(ui, rect);
                }

                if self.ply_loading {
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Loading PLY…",
                        theme::heading_font(),
                        theme::TEXT_SECONDARY,
                    );
                } else if self.scene.is_none() {
                    self.paint_empty_drop_zone(ui, rect);
                }

                // Floating overlays (screen-space chrome).
                self.draw_file_pill(ui, rect);
                self.draw_camera_chips(ui, rect);
                self.draw_inspector(ui, rect);
                self.draw_mode_toolbar(ui, rect);
                self.draw_progress_pill(ui, rect);
                self.draw_gizmo_readout(ui, rect);

                if self.progress.is_running() || self.pipeline_rx.is_some() || self.export_busy {
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                } else if response.hovered()
                    || self.ply_loading
                    || self.scene.is_some()
                    || matches!(
                        self.gizmo_drag,
                        GizmoDrag::Face { .. } | GizmoDrag::Ring { .. } | GizmoDrag::Move { .. }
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
    fn paint_empty_drop_zone(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        let zone = egui::Rect::from_center_size(rect.center(), egui::vec2(420.0, 180.0));
        ui.painter().rect_stroke(
            zone,
            16.0,
            egui::Stroke::new(
                1.5,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 50),
            ),
            egui::StrokeKind::Outside,
        );
        // Dashed feel via segmented edges.
        let dash = 10.0;
        let gap = 8.0;
        let color = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 70);
        for (a, b) in [
            (zone.left_top(), zone.right_top()),
            (zone.right_top(), zone.right_bottom()),
            (zone.right_bottom(), zone.left_bottom()),
            (zone.left_bottom(), zone.left_top()),
        ] {
            let dir = b - a;
            let len = dir.length();
            if len < 1.0 {
                continue;
            }
            let u = dir / len;
            let mut t = 0.0;
            while t < len {
                let t1 = (t + dash).min(len);
                theme::paint_aa_segment(ui.painter(), a + u * t, a + u * t1, 1.5, color);
                t += dash + gap;
            }
        }
        ui.painter().text(
            zone.center() - egui::vec2(0.0, 12.0),
            egui::Align2::CENTER_CENTER,
            "Drop folder, video, or .ply",
            theme::heading_font(),
            theme::TEXT_PRIMARY,
        );
        ui.painter().text(
            zone.center() + egui::vec2(0.0, 14.0),
            egui::Align2::CENTER_CENTER,
            "LMB orbit · MMB/RMB pan · scroll zoom",
            theme::body_font(),
            theme::TEXT_SECONDARY,
        );
    }

    fn draw_file_pill(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let origin = egui::pos2(rect.left() + 16.0, rect.top() + 16.0);
        egui::Area::new(egui::Id::new("file_pill"))
            .fixed_pos(origin)
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                theme::pill_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let label = if self.input_path.is_empty() {
                            "Round3DSplat".to_string()
                        } else {
                            Path::new(&self.input_path)
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("Input")
                                .to_string()
                        };
                        let btn = ui.add(
                            egui::Button::new(
                                egui::RichText::new(label)
                                    .font(theme::body_font())
                                    .color(theme::TEXT_PRIMARY),
                            )
                            .fill(egui::Color32::TRANSPARENT)
                            .stroke(egui::Stroke::NONE),
                        );
                        let (chev_rect, chev_resp) =
                            ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::click());
                        theme::paint_chevron(
                            ui.painter(),
                            chev_rect.center(),
                            self.file_popover_open,
                        );
                        if btn.clicked() || chev_resp.clicked() {
                            self.file_popover_open = !self.file_popover_open;
                        }
                    });
                });
                if self.file_popover_open {
                    ui.add_space(6.0);
                    theme::glass_frame().show(ui, |ui| {
                        ui.set_width(280.0);
                        theme::section_label(ui, "Input");
                        ui.horizontal(|ui| {
                            if ui.button("Browse folder").clicked() {
                                self.browse_input_folder();
                                self.file_popover_open = false;
                            }
                            if ui.button("Browse video").clicked() {
                                self.browse_input_video();
                                self.file_popover_open = false;
                            }
                        });
                        ui.add(
                            egui::TextEdit::singleline(&mut self.input_path)
                                .font(theme::numeric_font())
                                .desired_width(f32::INFINITY),
                        );
                        ui.add_space(6.0);
                        theme::section_label(ui, "Output");
                        let root_edit = ui.add(
                            egui::TextEdit::singleline(&mut self.project_root)
                                .font(theme::numeric_font())
                                .desired_width(f32::INFINITY),
                        );
                        if root_edit.lost_focus() {
                            self.try_autoload_project_ply();
                        }
                        ui.add_space(6.0);
                        theme::section_label(ui, "PLY");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.ply_path)
                                    .font(theme::numeric_font())
                                    .desired_width(180.0),
                            );
                            if ui
                                .add_enabled(!self.ply_loading, egui::Button::new("Load PLY"))
                                .clicked()
                            {
                                let p = PathBuf::from(self.ply_path.trim());
                                if p.as_os_str().is_empty() {
                                    self.status = "Set a PLY path first.".into();
                                } else {
                                    self.load_ply_path(&p);
                                    self.file_popover_open = false;
                                }
                            }
                        });
                    });
                }
            });
    }

    fn draw_camera_chips(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let origin = egui::pos2(rect.right() - 16.0, rect.top() + 16.0);
        egui::Area::new(egui::Id::new("camera_chips"))
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-16.0, 16.0))
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                let _ = origin;
                ui.horizontal(|ui| {
                    theme::pill_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(self.scene.is_some(), egui::Button::new("Reset"))
                                .clicked()
                            {
                                self.reset_camera();
                            }
                            let flip = ui.selectable_label(self.camera.flip_up, "Flip");
                            if flip.clicked() {
                                self.camera.flip_up = !self.camera.flip_up;
                            }
                        });
                    });
                });
            });
    }

    fn draw_inspector(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let _ = rect;
        let busy = self.pipeline_rx.is_some() || self.export_busy;
        egui::Area::new(egui::Id::new("inspector"))
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-16.0, 16.0 + 52.0))
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                theme::inspector_frame().show(ui, |ui| {
                    ui.set_width(300.0);
                    let max_h = (ui.ctx().screen_rect().height() - 96.0).max(460.0);
                    ui.set_max_height(max_h);
                    egui::ScrollArea::vertical()
                        .max_height(max_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            ui.label(
                                egui::RichText::new("Inspector")
                                    .font(theme::heading_font())
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.add_space(4.0);
                            theme::section_label(ui, "Preview");
                            if ui
                                .add_enabled(!busy, egui::Button::new("Preview Scene"))
                                .on_hover_text("SfM only → sparse cloud + autofit crop box")
                                .clicked()
                            {
                                self.start_sfm_preview_from_ui();
                            }

                            ui.add_space(6.0);
                            theme::section_label(ui, "Crop");
                            let crop_resp =
                                theme::ios_toggle(ui, &mut self.crop.crop_enabled, "Crop");
                            if crop_resp.changed() && self.crop.crop_enabled {
                                self.crop.show_wireframe = true;
                            }
                            theme::ios_toggle(ui, &mut self.crop.show_wireframe, "Show wireframe");

                            ui.add_space(2.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Pos")
                                        .font(theme::section_font())
                                        .color(theme::TEXT_SECONDARY),
                                );
                                for i in 0..3 {
                                    ui.add(
                                        egui::DragValue::new(&mut self.crop.obb.center[i])
                                            .speed(0.01)
                                            .prefix(["X ", "Y ", "Z "][i]),
                                    );
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Size")
                                        .font(theme::section_font())
                                        .color(theme::TEXT_SECONDARY),
                                );
                                for i in 0..3 {
                                    ui.add(
                                        egui::DragValue::new(&mut self.crop.obb.size[i])
                                            .speed(0.01)
                                            .range(FACE_MIN_SIZE..=1.0e6)
                                            .prefix(["X ", "Y ", "Z "][i]),
                                    );
                                }
                            });
                            ui.horizontal(|ui| {
                                for (i, label) in ["Yaw", "Pitch", "Roll"].iter().enumerate() {
                                    ui.add(
                                        egui::DragValue::new(&mut self.crop.obb.rotation_deg[i])
                                            .speed(0.5)
                                            .suffix("°")
                                            .prefix(format!("{label} ")),
                                    );
                                }
                            });

                            ui.horizontal(|ui| {
                                if ui
                                    .add_enabled(self.scene.is_some(), egui::Button::new("Autofit"))
                                    .clicked()
                                {
                                    if let Some(scene) = self.scene.clone() {
                                        self.auto_fit_crop_from_scene(&scene);
                                        self.status = "Crop autofit (10–90% opaque).".into();
                                    }
                                }
                                if ui.button("Reset").clicked() {
                                    self.crop.reset_bounds();
                                    self.status = "Crop bounds reset.".into();
                                }
                            });
                            let (kept, total) = self.crop_kept_total();
                            let pct = if total > 0 {
                                100.0 * kept as f32 / total as f32
                            } else {
                                0.0
                            };
                            ui.label(
                                egui::RichText::new(format!("Kept {pct:.1}%   {kept} / {total}"))
                                    .font(theme::numeric_font())
                                    .color(theme::TEXT_SECONDARY),
                            );

                            ui.add_space(8.0);
                            if ui
                                .add_enabled(!busy, theme::accent_button("Build Highest Quality"))
                                .on_hover_text(
                                    "Quality MCMC · data_factor=1 · 2M cap · crop OBB · reuses SfM",
                                )
                                .clicked()
                            {
                                self.start_quality_in_box_from_ui();
                            }

                            ui.add_space(4.0);
                            theme::section_label(ui, "Export");
                            ui.horizontal(|ui| {
                                if ui
                                    .selectable_label(
                                        self.export_format == ExportFormat::Ply,
                                        "PLY",
                                    )
                                    .clicked()
                                {
                                    self.export_format = ExportFormat::Ply;
                                }
                                if ui
                                    .selectable_label(
                                        self.export_format == ExportFormat::SpzV3,
                                        "SPZ",
                                    )
                                    .clicked()
                                {
                                    self.export_format = ExportFormat::SpzV3;
                                }
                                ui.separator();
                                if ui.add_enabled(!busy, egui::Button::new("Export")).clicked() {
                                    self.start_export_background();
                                }
                                if ui.small_button("Open").clicked() {
                                    self.open_export_folder();
                                }
                            });

                            ui.add_space(4.0);
                            egui::CollapsingHeader::new(
                                egui::RichText::new("Advanced")
                                    .font(theme::section_font())
                                    .color(theme::TEXT_SECONDARY),
                            )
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
                                        .selectable_label(
                                            self.view_quality == ViewQuality::Fast,
                                            "Fast",
                                        )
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
                                            .clicked()
                                        {
                                            self.data_factor = factor;
                                        }
                                    }
                                });
                                ui.checkbox(&mut self.crop.max_scale_enabled, "Max-scale cull");
                                ui.add_enabled_ui(self.crop.max_scale_enabled, |ui| {
                                    ui.add(
                                        egui::Slider::new(&mut self.crop.max_scale, 0.01..=10.0)
                                            .logarithmic(true)
                                            .text("max scale"),
                                    );
                                });
                                ui.checkbox(&mut self.dry_run, "Dry-run (no GPU)");
                                ui.label("Python (optional)");
                                ui.text_edit_singleline(&mut self.python_path);
                                if ui
                                    .add_enabled(!busy, egui::Button::new("Run full pipeline"))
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
                                let drawn = self
                                    .viewport
                                    .as_ref()
                                    .map(|g| drawn_splat_count(g))
                                    .unwrap_or(0);
                                let scene_count = self.scene.as_ref().map(|s| s.len()).unwrap_or(0);
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{:.1} FPS · {drawn} draw · {scene_count} total",
                                        self.fps
                                    ))
                                    .font(theme::numeric_font())
                                    .color(theme::TEXT_SECONDARY),
                                );
                                ui.label(
                                    egui::RichText::new(&self.status)
                                        .font(theme::section_font())
                                        .color(theme::TEXT_SECONDARY),
                                );
                            });
                            let _ = &self.frame_policy;
                        });
                });
            });
    }

    fn draw_mode_toolbar(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let _ = rect;
        egui::Area::new(egui::Id::new("mode_toolbar"))
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -20.0))
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                egui::Frame::new()
                    .fill(theme::GLASS_FILL)
                    .stroke(egui::Stroke::new(1.0, theme::HAIRLINE))
                    .corner_radius(egui::CornerRadius::same(22))
                    .shadow(egui::Shadow {
                        offset: [0, 8],
                        blur: 22,
                        spread: 0,
                        color: egui::Color32::from_black_alpha(110),
                    })
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.set_min_height(44.0);
                        ui.horizontal_centered(|ui| {
                            for (mode, label) in [
                                (GizmoMode::Resize, "Resize"),
                                (GizmoMode::Rotate, "Rotate"),
                                (GizmoMode::Move, "Move"),
                            ] {
                                let selected = self.gizmo_mode == mode;
                                let rich = egui::RichText::new(label).font(theme::body_font());
                                let resp = ui.selectable_label(selected, rich);
                                if resp.clicked() {
                                    self.gizmo_mode = mode;
                                    self.gizmo_drag = GizmoDrag::None;
                                    self.crop.show_wireframe = true;
                                }
                            }
                            ui.separator();
                            if ui
                                .add_enabled(self.scene.is_some(), egui::Button::new("Autofit"))
                                .clicked()
                            {
                                if let Some(scene) = self.scene.clone() {
                                    self.auto_fit_crop_from_scene(&scene);
                                    self.status = "Crop autofit (10–90% opaque).".into();
                                }
                            }
                        });
                    });
            });
    }

    fn draw_progress_pill(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let _ = rect;
        let running = self.progress.is_running() || self.pipeline_rx.is_some() || self.export_busy;
        let has_banner = self.progress.error.is_some() || self.progress.success.is_some();
        if !running && !has_banner {
            return;
        }
        egui::Area::new(egui::Id::new("progress_pill"))
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -78.0))
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                theme::pill_frame().show(ui, |ui| {
                    ui.set_min_width(320.0);
                    if let Some(err) = self.progress.error.clone() {
                        ui.horizontal(|ui| {
                            ui.colored_label(
                                egui::Color32::from_rgb(255, 105, 97),
                                egui::RichText::new("Error").font(theme::section_font()),
                            );
                            ui.label(
                                egui::RichText::new(err)
                                    .font(theme::body_font())
                                    .color(theme::TEXT_PRIMARY),
                            );
                            if ui.small_button("Dismiss").clicked() {
                                self.progress.dismiss_error();
                            }
                        });
                    } else if let Some(ok) = self.progress.success.clone() {
                        ui.horizontal(|ui| {
                            ui.colored_label(
                                theme::AXIS_Y,
                                egui::RichText::new("Done").font(theme::section_font()),
                            );
                            ui.label(
                                egui::RichText::new(ok)
                                    .font(theme::body_font())
                                    .color(theme::TEXT_PRIMARY),
                            );
                            if ui.small_button("Dismiss").clicked() {
                                self.progress.dismiss_success();
                            }
                        });
                    }
                    if running {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            let stage_text = if self.progress.is_running() {
                                self.progress.stage_line()
                            } else if self.export_busy {
                                "Exporting".into()
                            } else {
                                "Running…".into()
                            };
                            ui.label(
                                egui::RichText::new(stage_text)
                                    .font(theme::body_font())
                                    .color(theme::TEXT_PRIMARY),
                            );
                        });
                        if let Some(frac) = self.progress.bar_fraction() {
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .desired_width(280.0)
                                    .show_percentage(),
                            );
                        } else {
                            Self::paint_calm_shimmer(ui, 280.0);
                        }
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(self.progress.elapsed_mm_ss())
                                    .font(theme::numeric_font())
                                    .color(theme::TEXT_SECONDARY),
                            );
                            if self.pipeline_rx.is_some() && ui.button("Cancel").clicked() {
                                if let Some(token) = &self.cancel {
                                    token.cancel();
                                }
                                self.status = "Cancel requested…".into();
                            }
                        });
                    }
                });
            });
    }

    fn draw_gizmo_readout(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        let Some(text) = &self.gizmo_readout else {
            return;
        };
        let pos = ui
            .ctx()
            .pointer_hover_pos()
            .unwrap_or_else(|| rect.center());
        egui::Area::new(egui::Id::new("gizmo_readout"))
            .fixed_pos(pos + egui::vec2(18.0, 18.0))
            .order(egui::Order::Tooltip)
            .show(ui.ctx(), |ui| {
                theme::pill_frame().show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(text)
                            .font(theme::numeric_font())
                            .color(theme::TEXT_PRIMARY),
                    );
                });
            });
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

    fn paint_ground_grid_3d(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        let painter = ui.painter_at(rect);
        let target = self.camera.target;
        // Ground plane sits under the subject along world up (flip_up → +Y is down).
        let below = if self.camera.flip_up { 1.0 } else { -1.0 };
        let ground_y = if let Some(scene) = &self.scene {
            scene.center.y + below * scene.radius * 0.92
        } else {
            target.y + below * self.camera.distance * 0.35
        };
        let cx = target.x;
        let cz = target.z;
        let half = if let Some(scene) = &self.scene {
            (scene.radius * 2.4).max(1.5)
        } else {
            self.camera.distance.max(2.0)
        };
        let step = (half / 8.0).clamp(0.25, 2.5);
        // Fade radius inside the drawn square so alpha hits 0 before the outer edge.
        let fade_r = half * 0.92;
        // Minor lines ~5–8% opacity; axes ~12–14%.
        const MINOR_ALPHA: u8 = 17;
        const AXIS_ALPHA: u8 = 33;

        let mut x = cx - half;
        while x <= cx + half + 1e-4 {
            let a = [x, ground_y, cz - half];
            let b = [x, ground_y, cz + half];
            self.paint_ground_line(
                &painter,
                rect,
                [a, b],
                [cx, cz, fade_r],
                1.15,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, MINOR_ALPHA),
            );
            x += step;
        }
        let mut z = cz - half;
        while z <= cz + half + 1e-4 {
            let a = [cx - half, ground_y, z];
            let b = [cx + half, ground_y, z];
            self.paint_ground_line(
                &painter,
                rect,
                [a, b],
                [cx, cz, fade_r],
                1.15,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, MINOR_ALPHA),
            );
            z += step;
        }
        // Subtle X / Z axes through the grid origin (same radial fade).
        self.paint_ground_line(
            &painter,
            rect,
            [[cx - half, ground_y, cz], [cx + half, ground_y, cz]],
            [cx, cz, fade_r],
            1.6,
            egui::Color32::from_rgba_unmultiplied(
                theme::AXIS_X.r(),
                theme::AXIS_X.g(),
                theme::AXIS_X.b(),
                AXIS_ALPHA,
            ),
        );
        self.paint_ground_line(
            &painter,
            rect,
            [[cx, ground_y, cz - half], [cx, ground_y, cz + half]],
            [cx, cz, fade_r],
            1.6,
            egui::Color32::from_rgba_unmultiplied(
                theme::AXIS_Z.r(),
                theme::AXIS_Z.g(),
                theme::AXIS_Z.b(),
                AXIS_ALPHA,
            ),
        );
    }

    /// Full-width calm shimmer for pre-iter stages (no ping-pong bounce).
    fn paint_calm_shimmer(ui: &mut egui::Ui, width: f32) {
        let height = 6.0;
        let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
        let painter = ui.painter();
        painter.rect_filled(
            rect,
            3.0,
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 20),
        );
        let t = ui.input(|i| i.time) as f32;
        // Primary: full-width opacity breathe (no sliding knob / ping-pong).
        let breath = 0.45 + 0.40 * ((t * 0.90).sin().mul_add(0.5, 0.5));
        let fill = rect.shrink2(egui::vec2(0.0, 1.0));
        painter.rect_filled(
            fill,
            2.5,
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, (breath * 110.0) as u8),
        );
        // Subtle one-way sheen layered on the full bar (wraps; never reverses).
        let phase = (t * 0.22).rem_euclid(1.0);
        let wash_w = rect.width() * 0.70;
        let x = rect.left() + phase * (rect.width() + wash_w) - wash_w;
        let wash =
            egui::Rect::from_min_size(egui::pos2(x, rect.top()), egui::vec2(wash_w, rect.height()))
                .intersect(rect);
        if wash.width() > 1.0 {
            painter.rect_filled(
                wash,
                3.0,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 28),
            );
        }
    }

    /// `origin_fade` = `[cx, cz, fade_r]` in world XZ. Subdivides so radial
    /// smoothstep fade reaches 0 alpha before the outer square edge.
    /// `base` alpha is the center max; RGB are kept as the line color.
    fn paint_ground_line(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        ends: [[f32; 3]; 2],
        origin_fade: [f32; 3],
        width: f32,
        base: egui::Color32,
    ) {
        const SEGS: i32 = 20;
        let a = ends[0];
        let b = ends[1];
        let max_alpha = base.a();
        for i in 0..SEGS {
            let t0 = i as f32 / SEGS as f32;
            let t1 = (i + 1) as f32 / SEGS as f32;
            let p0 = [
                a[0] + (b[0] - a[0]) * t0,
                a[1] + (b[1] - a[1]) * t0,
                a[2] + (b[2] - a[2]) * t0,
            ];
            let p1 = [
                a[0] + (b[0] - a[0]) * t1,
                a[1] + (b[1] - a[1]) * t1,
                a[2] + (b[2] - a[2]) * t1,
            ];
            let mid_x = (p0[0] + p1[0]) * 0.5;
            let mid_z = (p0[2] + p1[2]) * 0.5;
            let dist = ((mid_x - origin_fade[0]).hypot(mid_z - origin_fade[1]) / origin_fade[2])
                .clamp(0.0, 1.0);
            // smoothstep fade → 0 well before outer edge (no hard square cutoff).
            let fade = 1.0 - Self::smoothstep(0.32, 0.78, dist);
            let alpha = (max_alpha as f32 * fade).round() as u8;
            if alpha < 3 {
                continue;
            }
            let Some(sa) = self.world_to_screen(rect, p0) else {
                continue;
            };
            let Some(sb) = self.world_to_screen(rect, p1) else {
                continue;
            };
            let color = egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha);
            theme::paint_aa_segment(painter, sa, sb, width, color);
        }
    }

    #[inline]
    fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
        let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn paint_aa_obb_wire(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        let painter = ui.painter_at(rect);
        let corners = self.crop.obb.corners();
        let eye = self.camera.eye().to_array();
        let dist = |p: [f32; 3]| -> f32 {
            let dx = p[0] - eye[0];
            let dy = p[1] - eye[1];
            let dz = p[2] - eye[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        // Twelve edges as corner-index pairs.
        let edges: [[usize; 2]; 12] = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];
        let mut depths = [0.0f32; 12];
        let mut d_min = f32::MAX;
        let mut d_max = 0.0f32;
        for (i, e) in edges.iter().enumerate() {
            let mid = [
                (corners[e[0]][0] + corners[e[1]][0]) * 0.5,
                (corners[e[0]][1] + corners[e[1]][1]) * 0.5,
                (corners[e[0]][2] + corners[e[1]][2]) * 0.5,
            ];
            depths[i] = dist(mid);
            d_min = d_min.min(depths[i]);
            d_max = d_max.max(depths[i]);
        }
        let span = (d_max - d_min).max(1e-4);
        for (i, e) in edges.iter().enumerate() {
            // Near → 85% alpha, far → 35%.
            let t = ((depths[i] - d_min) / span).clamp(0.0, 1.0);
            let alpha = (0.85 - 0.50 * t) * 255.0;
            let color = egui::Color32::from_rgba_unmultiplied(245, 245, 247, alpha as u8);
            if let (Some(a), Some(b)) = (
                self.world_to_screen(rect, corners[e[0]]),
                self.world_to_screen(rect, corners[e[1]]),
            ) {
                // Thin mid-edge.
                theme::paint_aa_segment(&painter, a, b, 1.4, color);
                // Corner brackets (short caps at each end).
                let dir = b - a;
                let len = dir.length().max(1.0);
                let u = dir / len;
                let br = (len * 0.18).clamp(6.0, 18.0);
                theme::paint_aa_segment(&painter, a, a + u * br, 2.4, color);
                theme::paint_aa_segment(&painter, b, b - u * br, 2.4, color);
            }
        }

        // 8% white face hover fill.
        if let Some(face) = self.gizmo_hover_face {
            let idxs = splat_core::Obb::face_corner_indices(face);
            let mut pts = Vec::with_capacity(4);
            for &i in &idxs {
                if let Some(p) = self.world_to_screen(rect, corners[i]) {
                    pts.push(p);
                }
            }
            if pts.len() == 4 {
                painter.add(egui::Shape::convex_polygon(
                    pts,
                    egui::Color32::from_rgba_unmultiplied(255, 255, 255, 20), // ~8%
                    egui::Stroke::NONE,
                ));
            }
        }
    }

    /// Returns true when orbit should be suppressed (gizmo hover-drag).
    fn handle_gizmo_interaction(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        rect: egui::Rect,
    ) -> bool {
        if !(self.crop.show_wireframe || self.crop.crop_enabled) {
            self.gizmo_drag = GizmoDrag::None;
            self.gizmo_hover_face = None;
            self.gizmo_hover_ring = None;
            self.gizmo_hover_move = None;
            return false;
        }

        let pointer = response
            .interact_pointer_pos()
            .or_else(|| ui.input(|i| i.pointer.hover_pos().filter(|p| rect.contains(*p))));

        if (response.drag_stopped() || ui.input(|i| i.pointer.any_released()))
            && !matches!(self.gizmo_drag, GizmoDrag::None)
            && std::env::var_os("ROUND3DSPLAT_SMOKE_GIZMO").is_none()
        {
            self.gizmo_drag = GizmoDrag::None;
            self.gizmo_readout = None;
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
                        let (ax, _) = splat_core::Obb::face_axis_sign(face);
                        self.gizmo_readout = Some(format!(
                            "Size {}  {:.3}",
                            ["X", "Y", "Z"][ax],
                            self.crop.obb.size[ax]
                        ));
                    }
                    return true;
                }
                GizmoDrag::Ring {
                    axis,
                    start_angle,
                    start_rotation,
                    start_axis_world,
                } => {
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
                        let label = ["Pitch", "Yaw", "Roll"][axis.min(2)];
                        self.gizmo_readout = Some(format!("{label}  {:+.1}°", dtheta.to_degrees()));
                    }
                    return true;
                }
                GizmoDrag::Move {
                    axis,
                    last_hit,
                    start_center,
                } => {
                    let hit = match axis {
                        Some(ax) => {
                            let dir = self.crop.obb.ring_axis_world(ax);
                            closest_ray_axis_params(ray_o, ray_d, self.crop.obb.center, dir).map(
                                |(_, t)| {
                                    [
                                        self.crop.obb.center[0] + dir[0] * t,
                                        self.crop.obb.center[1] + dir[1] * t,
                                        self.crop.obb.center[2] + dir[2] * t,
                                    ]
                                },
                            )
                        }
                        None => {
                            let eye = self.camera.eye().to_array();
                            let view_n = [
                                eye[0] - self.crop.obb.center[0],
                                eye[1] - self.crop.obb.center[1],
                                eye[2] - self.crop.obb.center[2],
                            ];
                            let len = (view_n[0] * view_n[0]
                                + view_n[1] * view_n[1]
                                + view_n[2] * view_n[2])
                                .sqrt()
                                .max(1e-8);
                            let view_n = [view_n[0] / len, view_n[1] / len, view_n[2] / len];
                            ray_plane_intersect(ray_o, ray_d, self.crop.obb.center, view_n)
                        }
                    };
                    if let Some(hit) = hit {
                        let d = [
                            hit[0] - last_hit[0],
                            hit[1] - last_hit[1],
                            hit[2] - last_hit[2],
                        ];
                        self.crop.obb.center[0] += d[0];
                        self.crop.obb.center[1] += d[1];
                        self.crop.obb.center[2] += d[2];
                        self.gizmo_drag = GizmoDrag::Move {
                            axis,
                            last_hit: [last_hit[0] + d[0], last_hit[1] + d[1], last_hit[2] + d[2]],
                            start_center,
                        };
                        let total = [
                            self.crop.obb.center[0] - start_center[0],
                            self.crop.obb.center[1] - start_center[1],
                            self.crop.obb.center[2] - start_center[2],
                        ];
                        self.gizmo_readout = match axis {
                            Some(0) => Some(format!("X  {:+.3}", total[0])),
                            Some(1) => Some(format!("Y  {:+.3}", total[1])),
                            Some(2) => Some(format!("Z  {:+.3}", total[2])),
                            _ => Some(format!(
                                "Δ  {:+.3}, {:+.3}, {:+.3}",
                                total[0], total[1], total[2]
                            )),
                        };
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
            self.gizmo_hover_move = None;
            return false;
        };
        let (ray_o, ray_d) = self.pointer_ray(rect, pos);

        match self.gizmo_mode {
            GizmoMode::Resize => {
                self.gizmo_hover_ring = None;
                self.gizmo_hover_move = None;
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
                        let corners = self.crop.obb.corners();
                        let idxs = splat_core::Obb::face_corner_indices(face);
                        let mut edge_hit = dist < 16.0;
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
                            || (t_axis.abs() < self.crop.obb.size[face / 2] * 0.15 && dist < 24.0)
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
                self.gizmo_hover_move = None;
                let mut best: Option<(usize, f32)> = None;
                for axis in 0..3 {
                    let poly = self.crop.obb.ring_polyline(axis, 96);
                    let mut min_d = f32::MAX;
                    for w in poly.windows(2) {
                        if let (Some(a), Some(b)) = (
                            self.world_to_screen(rect, w[0]),
                            self.world_to_screen(rect, w[1]),
                        ) {
                            min_d = min_d.min(point_segment_dist(pos, a, b));
                        }
                    }
                    if min_d < 14.0 && best.map(|(_, s)| min_d < s).unwrap_or(true) {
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
            GizmoMode::Move => {
                self.gizmo_hover_face = None;
                self.gizmo_hover_ring = None;
                let mut best: Option<(Option<usize>, f32)> = None;
                // Center handle.
                if let Some(c) = self.world_to_screen(rect, self.crop.obb.center) {
                    let d = c.distance(pos);
                    if d < 14.0 {
                        best = Some((None, d));
                    }
                }
                // Axis arrows at 0.55 * half-size along local axes.
                for axis in 0..3 {
                    let tip = self.move_arrow_tip(axis);
                    if let Some(p) = self.world_to_screen(rect, tip) {
                        let d = p.distance(pos);
                        if d < 14.0 && best.map(|(_, s)| d < s).unwrap_or(true) {
                            best = Some((Some(axis), d));
                        }
                    }
                    if let (Some(a), Some(b)) = (
                        self.world_to_screen(rect, self.crop.obb.center),
                        self.world_to_screen(rect, tip),
                    ) {
                        let d = point_segment_dist(pos, a, b);
                        if d < 10.0 && best.map(|(_, s)| d < s).unwrap_or(true) {
                            best = Some((Some(axis), d));
                        }
                    }
                }
                self.gizmo_hover_move = best.map(|(a, _)| a);
                if response.drag_started_by(egui::PointerButton::Primary) {
                    if let Some(axis) = self.gizmo_hover_move {
                        let last_hit = match axis {
                            Some(ax) => {
                                let dir = self.crop.obb.ring_axis_world(ax);
                                closest_ray_axis_params(ray_o, ray_d, self.crop.obb.center, dir)
                                    .map(|(_, t)| {
                                        [
                                            self.crop.obb.center[0] + dir[0] * t,
                                            self.crop.obb.center[1] + dir[1] * t,
                                            self.crop.obb.center[2] + dir[2] * t,
                                        ]
                                    })
                                    .unwrap_or(self.crop.obb.center)
                            }
                            None => {
                                let eye = self.camera.eye().to_array();
                                let view_n = [
                                    eye[0] - self.crop.obb.center[0],
                                    eye[1] - self.crop.obb.center[1],
                                    eye[2] - self.crop.obb.center[2],
                                ];
                                let len = (view_n[0] * view_n[0]
                                    + view_n[1] * view_n[1]
                                    + view_n[2] * view_n[2])
                                    .sqrt()
                                    .max(1e-8);
                                let view_n = [view_n[0] / len, view_n[1] / len, view_n[2] / len];
                                ray_plane_intersect(ray_o, ray_d, self.crop.obb.center, view_n)
                                    .unwrap_or(self.crop.obb.center)
                            }
                        };
                        self.gizmo_drag = GizmoDrag::Move {
                            axis,
                            last_hit,
                            start_center: self.crop.obb.center,
                        };
                        return true;
                    }
                }
                self.gizmo_hover_move.is_some()
            }
        }
    }

    fn move_arrow_tip(&self, axis: usize) -> [f32; 3] {
        let dir = self.crop.obb.ring_axis_world(axis);
        let len = self.crop.obb.size[axis] * 0.55;
        [
            self.crop.obb.center[0] + dir[0] * len,
            self.crop.obb.center[1] + dir[1] * len,
            self.crop.obb.center[2] + dir[2] * len,
        ]
    }

    fn paint_gizmo_overlays(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        let painter = ui.painter_at(rect);
        match self.gizmo_mode {
            GizmoMode::Resize => {
                for face in 0..6 {
                    let color = theme::axis_color(face / 2);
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
                                theme::paint_aa_segment(
                                    &painter,
                                    a,
                                    b,
                                    2.8,
                                    color.gamma_multiply(1.15),
                                );
                            }
                        }
                    }
                    if let Some(p) = self.world_to_screen(rect, self.crop.obb.face_center(face)) {
                        // Capsule / pill handle in screen space.
                        let n = self.crop.obb.face_normal(face);
                        let tangent = [
                            self.crop.obb.center[0] + n[1] * 0.08 - n[2] * 0.05,
                            self.crop.obb.center[1] - n[0] * 0.08,
                            self.crop.obb.center[2] + n[0] * 0.05,
                        ];
                        let q = self
                            .world_to_screen(rect, tangent)
                            .unwrap_or(p + egui::vec2(10.0, 0.0));
                        let dir = (q - p).normalized();
                        let half = if hover { 11.0 } else { 8.0 };
                        let a = p - dir * half;
                        let b = p + dir * half;
                        let thickness = if hover { 7.0 } else { 5.5 };
                        theme::paint_aa_segment(&painter, a, b, thickness, color);
                        painter.circle_filled(a, thickness * 0.55, color);
                        painter.circle_filled(b, thickness * 0.55, color);
                        painter.circle_stroke(
                            p,
                            if hover { 3.5 } else { 2.5 },
                            egui::Stroke::new(1.0, egui::Color32::from_black_alpha(160)),
                        );
                    }
                }
            }
            GizmoMode::Rotate => {
                for axis in 0..3 {
                    let color = theme::axis_color(axis);
                    let hover = self.gizmo_hover_ring == Some(axis)
                        || matches!(self.gizmo_drag, GizmoDrag::Ring { axis: a, .. } if a == axis);
                    let stroke_w = if hover { 3.2 } else { 1.8 };
                    let poly = self.crop.obb.ring_polyline(axis, 96);
                    for w in poly.windows(2) {
                        if let (Some(a), Some(b)) = (
                            self.world_to_screen(rect, w[0]),
                            self.world_to_screen(rect, w[1]),
                        ) {
                            let c = if hover {
                                color
                            } else {
                                color.linear_multiply(0.75)
                            };
                            theme::paint_aa_segment(&painter, a, b, stroke_w, c);
                        }
                    }
                    // Tick marks every 15°.
                    let n = self.crop.obb.ring_axis_world(axis);
                    let (u, v) = orthonormal_basis(n);
                    let radius = self.crop.obb.ring_radius();
                    for k in 0..24 {
                        let t = std::f32::consts::TAU * (k as f32) / 24.0;
                        let (c, s) = (t.cos(), t.sin());
                        let outer = [
                            self.crop.obb.center[0] + radius * (u[0] * c + v[0] * s),
                            self.crop.obb.center[1] + radius * (u[1] * c + v[1] * s),
                            self.crop.obb.center[2] + radius * (u[2] * c + v[2] * s),
                        ];
                        let inner_r = radius * if k % 6 == 0 { 0.90 } else { 0.94 };
                        let inner = [
                            self.crop.obb.center[0] + inner_r * (u[0] * c + v[0] * s),
                            self.crop.obb.center[1] + inner_r * (u[1] * c + v[1] * s),
                            self.crop.obb.center[2] + inner_r * (u[2] * c + v[2] * s),
                        ];
                        if let (Some(a), Some(b)) = (
                            self.world_to_screen(rect, inner),
                            self.world_to_screen(rect, outer),
                        ) {
                            theme::paint_aa_segment(
                                &painter,
                                a,
                                b,
                                1.2,
                                color.linear_multiply(0.85),
                            );
                        }
                    }
                    // Arc fill while dragging this ring.
                    if let GizmoDrag::Ring {
                        axis: a,
                        start_angle,
                        start_axis_world,
                        ..
                    } = &self.gizmo_drag
                    {
                        if *a == axis {
                            let cur = ui
                                .input(|i| i.pointer.hover_pos())
                                .and_then(|pos| {
                                    let (ro, rd) = self.pointer_ray(rect, pos);
                                    ray_plane_intersect(
                                        ro,
                                        rd,
                                        self.crop.obb.center,
                                        *start_axis_world,
                                    )
                                    .map(|hit| {
                                        ring_angle_rad(self.crop.obb.center, *start_axis_world, hit)
                                    })
                                })
                                .unwrap_or_else(|| start_angle + 35.0_f32.to_radians());
                            let delta = angle_delta_rad(*start_angle, cur);
                            let steps = ((delta.abs() / std::f32::consts::TAU) * 96.0)
                                .ceil()
                                .max(2.0) as usize;
                            let mut fill: Vec<egui::Pos2> = Vec::new();
                            if let Some(c) = self.world_to_screen(rect, self.crop.obb.center) {
                                fill.push(c);
                            }
                            for i in 0..=steps {
                                let t = *start_angle + delta * (i as f32 / steps as f32);
                                let (c, s) = (t.cos(), t.sin());
                                let p = [
                                    self.crop.obb.center[0] + radius * (u[0] * c + v[0] * s),
                                    self.crop.obb.center[1] + radius * (u[1] * c + v[1] * s),
                                    self.crop.obb.center[2] + radius * (u[2] * c + v[2] * s),
                                ];
                                if let Some(sp) = self.world_to_screen(rect, p) {
                                    fill.push(sp);
                                }
                            }
                            if fill.len() >= 3 {
                                painter.add(egui::Shape::convex_polygon(
                                    fill,
                                    color.linear_multiply(0.28),
                                    egui::Stroke::NONE,
                                ));
                            }
                        }
                    }
                }
            }
            GizmoMode::Move => {
                if let Some(c) = self.world_to_screen(rect, self.crop.obb.center) {
                    let center_hover = matches!(self.gizmo_hover_move, Some(None))
                        || matches!(self.gizmo_drag, GizmoDrag::Move { axis: None, .. });
                    let r = if center_hover { 8.0 } else { 6.0 };
                    painter.circle_filled(c, r, egui::Color32::from_rgb(245, 245, 247));
                    painter.circle_stroke(
                        c,
                        r,
                        egui::Stroke::new(1.5, egui::Color32::from_black_alpha(140)),
                    );
                }
                for axis in 0..3 {
                    let color = theme::axis_color(axis);
                    let tip = self.move_arrow_tip(axis);
                    let hover = matches!(self.gizmo_hover_move, Some(Some(a)) if a == axis)
                        || matches!(self.gizmo_drag, GizmoDrag::Move { axis: Some(a), .. } if a == axis);
                    if let (Some(a), Some(b)) = (
                        self.world_to_screen(rect, self.crop.obb.center),
                        self.world_to_screen(rect, tip),
                    ) {
                        let w = if hover { 3.4 } else { 2.2 };
                        theme::paint_aa_segment(&painter, a, b, w, color);
                        // Arrow head.
                        let dir = (b - a).normalized();
                        let n = egui::vec2(-dir.y, dir.x);
                        let head = 10.0;
                        let p1 = b - dir * head + n * 5.0;
                        let p2 = b - dir * head - n * 5.0;
                        painter.add(egui::Shape::convex_polygon(
                            vec![b, p1, p2],
                            color,
                            egui::Stroke::NONE,
                        ));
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
                    self.status_hub.push_log(format!("status: {s}"));
                    if let Some(stage) = RunStage::from_message(&s) {
                        if !self.progress.is_running() {
                            self.progress.begin(stage);
                        } else {
                            self.progress.stage = stage;
                        }
                    }
                }
                UiPipelineMsg::Progress(p) => {
                    if let Some(msg) = p.message.as_ref() {
                        self.status_hub.push_log(format!(
                            "progress: {msg} iter={:?}/{:?} psnr={:?}",
                            p.iter, p.max_iter, p.psnr
                        ));
                    }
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
                            self.status_hub.push_log(format!("finished: {}", r.summary));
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
                            self.status_hub.push_log(format!("error: {s}"));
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
        let mut args = PipelineCliArgs {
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
            job_id: None,
        };
        let id = self.jobs.enqueue_train(self.project.trainer);
        if let Some(job) = self.jobs.jobs.last_mut() {
            job.state = splat_jobs::JobState::Running;
        }
        args.job_id = Some(id);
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
