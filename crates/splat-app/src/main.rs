//! Round3DSplat egui desktop shell (GUI).
//!
//! CLI lives in the `splat-cli` binary so this target can use the Windows GUI
//! subsystem without losing a console for `pipeline` commands.

#![cfg_attr(windows, windows_subsystem = "windows")]

mod theme;

use eframe::egui;
use splat_app::{
    clear_scene_session, runtime_state_recent_files_path, spawn_pipeline_thread, spawn_status_http,
    stamp_now, CropObbStatus, LiveStatusSnapshot, PipelineCliArgs, ProgressPanel, RecentFiles,
    RunStage, StatusHub, UiPipelineMsg,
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
    StudioGround, TrainHud, ViewQuality, ViewSnap, ViewportGpu,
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

    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    // Raise storage/buffer limits so ~2M SH-3 splats (64B base + 96B rest) fit.
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(ref mut create) = wgpu_options.wgpu_setup {
        create.device_descriptor = std::sync::Arc::new(|adapter| {
            let info = adapter.get_info();
            let base = if info.backend == eframe::wgpu::Backend::Gl {
                eframe::wgpu::Limits::downlevel_webgl2_defaults()
            } else {
                eframe::wgpu::Limits::default()
            };
            let caps = adapter.limits();
            eframe::wgpu::DeviceDescriptor {
                label: Some("round3dsplat wgpu device"),
                required_features: eframe::wgpu::Features::default(),
                required_limits: eframe::wgpu::Limits {
                    max_texture_dimension_2d: caps.max_texture_dimension_2d,
                    max_storage_buffer_binding_size: caps.max_storage_buffer_binding_size,
                    max_buffer_size: caps.max_buffer_size,
                    ..base
                },
                memory_hints: eframe::wgpu::MemoryHints::default(),
            }
        });
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 560.0])
            .with_title("Round3DSplat")
            .with_drag_and_drop(true),
        wgpu_options,
        ..Default::default()
    };

    eframe::run_native(
        "Round3DSplat",
        options,
        Box::new(|cc| Ok(Box::new(Round3DSplatApp::new(cc)))),
    )
}

enum PlyLoadMsg {
    /// ``preserve_camera`` keeps the orbit target/eye (mid-train live preview hot-swap).
    Done {
        result: Result<(PathBuf, SplatScene), String>,
        preserve_camera: bool,
        quiet: bool,
    },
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
    /// gsplat image downsample (1 / 2 / 4); shared by box and full builds.
    data_factor: u32,
    view_quality: ViewQuality,
    scene: Option<SplatScene>,
    crop_count: Option<(CropFilter, usize)>,
    preview_root: Option<PathBuf>,
    input_count: Option<usize>,
    viewport: Option<Arc<ViewportGpu>>,
    hud: TrainHud,
    pipeline_rx: Option<mpsc::Receiver<UiPipelineMsg>>,
    cancel: Option<CancelToken>,
    ply_rx: Option<mpsc::Receiver<PlyLoadMsg>>,
    ply_loading: bool,
    /// Quiet mid-train preview load (no full-screen "Loading PLY…" overlay).
    ply_hot_swap: bool,
    /// Inspector: mid-train SH-0 live preview (default on).
    live_preview: bool,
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
    /// Open Recent MRU (`runtime_state/recent_files.json`).
    recent: RecentFiles,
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
            crop_count: None,
            preview_root: None,
            input_count: None,
            viewport,
            hud: TrainHud::default(),
            pipeline_rx: None,
            cancel: None,
            ply_rx: None,
            ply_loading: false,
            ply_hot_swap: false,
            live_preview: true,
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
            recent: runtime_state_recent_files_path()
                .map(|p| {
                    let mut r = RecentFiles::load(&p);
                    if r.drop_missing() {
                        let _ = r.save(&p);
                    }
                    r
                })
                .unwrap_or_default(),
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
        self.crop = CropFilter {
            show_wireframe: true,
            ..Default::default()
        };
        // SfM preview is where the user authors the crop — auto-fit once here.
        self.apply_loaded_scene(
            points_path,
            scene,
            /*fit_crop=*/ true,
            /*preserve_camera=*/ false,
            /*quiet=*/ false,
        );
        self.ply_path.clear();
        self.last_export_path = None;
        self.preview_root = Some(PathBuf::from(self.project_root.trim()));
        self.status = format!(
            "SfM preview: {} points (crop auto-fit + wireframe on)",
            pairs.len()
        );
        Ok(())
    }

    fn load_ply_path(&mut self, path: &Path) {
        self.load_ply_path_opts(path, /*preserve_camera=*/ false, /*quiet=*/ false);
    }

    /// Background PLY load. Live-preview hot-swap sets ``preserve_camera`` + ``quiet``.
    fn load_ply_path_opts(&mut self, path: &Path, preserve_camera: bool, quiet: bool) {
        let path = path.to_path_buf();
        if !quiet {
            self.ply_path = path.display().to_string();
            self.status = format!(
                "Loading {}…",
                path.file_name().and_then(|s| s.to_str()).unwrap_or("ply")
            );
        }
        self.ply_loading = true;
        self.ply_hot_swap = quiet;
        let (tx, rx) = mpsc::channel();
        self.ply_rx = Some(rx);
        std::thread::spawn(move || {
            let result = load_splat(&path)
                .map(|scene| (path.clone(), scene))
                .map_err(|e| e.to_string());
            let _ = tx.send(PlyLoadMsg::Done {
                result,
                preserve_camera,
                quiet,
            });
        });
    }

    /// Apply a loaded scene. ``fit_crop`` is true only for SfM preview (Step 1).
    /// Step 2 PLY reload must preserve the user crop box (no auto-fit overwrite).
    /// ``preserve_camera`` skips ``frame_bounds`` (mid-train live preview hot-swap).
    fn apply_loaded_scene(
        &mut self,
        path: PathBuf,
        scene: SplatScene,
        fit_crop: bool,
        preserve_camera: bool,
        quiet: bool,
    ) {
        if !preserve_camera {
            self.camera.frame_bounds(scene.center, scene.radius);
        }
        if !quiet {
            self.ply_path = path.display().to_string();
            self.status = format!(
                "Loaded {} Gaussians from {}",
                scene.len(),
                path.file_name().and_then(|s| s.to_str()).unwrap_or("ply")
            );
        } else {
            self.status = format!("Live preview · {} Gaussians", scene.len());
        }
        if fit_crop {
            self.auto_fit_crop_from_scene(&scene);
        }
        if let Some(gpu) = &self.viewport {
            gpu.upload_scene(&scene, self.view_quality);
        }
        self.crop_count = None;
        self.scene = Some(scene);
        self.ply_loading = false;
        self.ply_hot_swap = false;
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

    fn crop_kept_total(&mut self, training_box: bool) -> (usize, usize) {
        let Some(scene) = &self.scene else {
            return (0, 0);
        };
        let total = scene.len();
        let mut filter = self.crop.clone();
        if training_box {
            filter.crop_enabled = true;
            filter.max_scale_enabled = false;
        }
        if !filter.culling_active() {
            return (total, total);
        }
        if let Some((cached, count)) = &self.crop_count {
            if cached == &filter {
                return (*count, total);
            }
        }
        let rotation = filter.obb.rotation_matrix();
        let count = scene
            .gaussians
            .iter()
            .filter(|g| {
                filter.keeps_with_rotation(g.position.to_array(), g.scale.to_array(), &rotation)
            })
            .count();
        self.crop_count = Some((filter, count));
        (count, total)
    }

    fn build_live_status(&mut self) -> LiveStatusSnapshot {
        let (crop_kept, crop_total) = self.crop_kept_total(false);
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

    fn publish_live_status(&mut self) {
        let snap = stamp_now(self.build_live_status());
        self.status_hub.publish(snap);
        if let Err(e) = self.status_hub.maybe_flush_json(false) {
            tracing::debug!("live_status.json flush: {e}");
        }
    }

    fn ingest_dropped_path(&mut self, path: PathBuf) {
        if self.run_active() {
            self.status = "Finish or cancel the current job before switching projects.".into();
            return;
        }
        match classify_dropped_path(&path) {
            DropIngest::LoadSplat {
                splat,
                project_root,
            } => {
                // Remember what the user opened (dropped path), not only the resolved PLY.
                self.clear_scene();
                self.record_recent(path);
                if let Some(root) = project_root {
                    self.project_root = root.display().to_string();
                    self.status = format!("Opened export {}", root.display());
                }
                self.load_ply_path(&splat);
            }
            DropIngest::SpzUnsupported {
                path: p,
                project_root: _,
            } => {
                self.status = format!(
                    "SPZ not supported in the viewer yet — drop a .ply (found {}).",
                    p.display()
                );
            }
            DropIngest::SkipOutput(p) => {
                self.status = format!(
                    "Skipped output folder {} — pick the source media instead.",
                    p.display()
                );
            }
            DropIngest::SetInput(p) => {
                self.clear_scene();
                self.record_recent(p.clone());
                self.set_input_path(p);
            }
            DropIngest::Ignored(p) => {
                self.status = format!("Ignored drop: {}", p.display());
            }
        }
    }

    fn record_recent(&mut self, path: PathBuf) {
        self.recent.record(path);
        self.persist_recent();
    }

    fn persist_recent(&self) {
        let Some(path) = runtime_state_recent_files_path() else {
            return;
        };
        if let Err(e) = self.recent.save(&path) {
            tracing::debug!("recent_files.json save: {e}");
        }
    }

    fn refresh_recent_missing(&mut self) {
        if self.recent.drop_missing() {
            self.persist_recent();
        }
    }

    fn run_active(&self) -> bool {
        self.pipeline_rx.is_some() || self.progress.is_running() || self.export_busy
    }

    /// Reset viewer + session to the empty drop-card state (Clear Scene / Ctrl+N).
    fn clear_scene(&mut self) {
        if self.run_active() {
            self.status = "Cancel or finish the current run before clearing the scene.".into();
            return;
        }
        // Abandon in-flight PLY loads (no worker). Leave pipeline alone (guarded above).
        self.ply_rx = None;
        self.ply_loading = false;
        self.ply_hot_swap = false;
        self.export_rx = None;
        self.last_export_path = None;

        let mut has_scene = self.scene.is_some();
        clear_scene_session(
            &mut self.input_path,
            &mut self.project_root,
            &mut self.ply_path,
            &mut self.status,
            &mut self.progress.error,
            &mut self.progress.success,
            &mut has_scene,
        );
        debug_assert!(!has_scene);

        self.crop_count = None;
        self.preview_root = None;
        self.input_count = None;
        self.scene = None;
        if let Some(gpu) = &self.viewport {
            gpu.clear();
        }
        self.camera = OrbitCamera::default();
        self.crop = CropFilter::default();
        self.gizmo_mode = GizmoMode::Resize;
        self.gizmo_drag = GizmoDrag::None;
        self.gizmo_hover_face = None;
        self.gizmo_hover_ring = None;
        self.gizmo_hover_move = None;
        self.gizmo_readout = None;
        self.hud = TrainHud::default();
        self.project = ProjectManifest::new("untitled", TrainPreset::Quality);
        self.data_factor = TrainPreset::Quality.train_settings().data_factor;
        self.progress = ProgressPanel::default();
    }

    /// Native Open for .ply / video / image files — same ingest as DnD.
    fn open_file_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Open")
            .add_filter("Gaussian splat (PLY)", &["ply"])
            .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
            .add_filter(
                "Images",
                &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
            )
            .add_filter("All files", &["*"])
            .pick_file()
        {
            self.ingest_dropped_path(path);
        }
    }

    /// Native Open for project / export / media folders — same ingest as DnD.
    fn open_folder_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Open Folder")
            .pick_folder()
        {
            self.ingest_dropped_path(path);
        }
    }

    /// Ctrl+O / Open… — file dialog first; folders via Open… ▸ Folder….
    fn open_dialog(&mut self) {
        self.open_file_dialog();
    }

    fn set_input_path(&mut self, path: PathBuf) {
        self.input_path = path.display().to_string();
        let root = splat_core::default_project_root_for_input(&path);
        self.project_root = root.display().to_string();
        let existing = root.join("export").join("point_cloud.ply");
        if existing.is_file() {
            self.load_ply_path(&existing);
        }
        let min_images = splat_core::ObjectScaleCapture::default().image_count_min;
        let mut status = format!("Input {} → output {}", path.display(), root.display());
        self.input_count = splat_media::count_input_images(&path);
        if let Some(n) = self.input_count {
            if n > 0 && n < min_images as usize {
                status = format!(
                    "{status} — warning: {n} images (<{min_images}). 40+ overlapping views usually look sharper."
                );
            }
        }
        self.status = status;
    }

    fn browse_input_folder(&mut self) {
        // Same ingest path as File ▸ Open Folder… / drag-and-drop.
        self.open_folder_dialog();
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
        // Export the displayed scene, never an uncommitted path edit or an
        // earlier project's output. Sparse previews are not trained PLYs.
        let Some(source) = self.scene.as_ref().map(|scene| scene.source.clone()) else {
            return;
        };
        if !source.is_file()
            || !source
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("ply"))
        {
            self.progress
                .set_error("Load a trained PLY before exporting.");
            return;
        }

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
                    let stem = source.file_stem().unwrap_or_default().to_string_lossy();
                    let ply_dest = dest_dir.join(format!("{stem}_cropped.ply"));
                    let write_spz = format == ExportFormat::SpzV3;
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

        // File menu accelerators (Ctrl/Cmd+N Clear Scene, Ctrl/Cmd+O Open…).
        let (want_clear, want_open) = ctx.input(|i| {
            let chord = i.modifiers.command; // Ctrl on Windows/Linux, Cmd on macOS
            (
                chord && !i.modifiers.shift && i.key_pressed(egui::Key::N),
                chord && !i.modifiers.shift && i.key_pressed(egui::Key::O),
            )
        });
        if want_clear {
            self.clear_scene();
        } else if want_open {
            self.open_dialog();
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
        if let Some(gpu) = &self.viewport {
            if gpu.take_sort_needs_repaint() {
                ctx.request_repaint();
            }
        }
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

                // Single wgpu studio pass (gradient + vignette + fwidth grid) under splats.
                if let Some(gpu) = &self.viewport {
                    let ground = if let Some(scene) = &self.scene {
                        StudioGround::from_scene(&self.camera, scene.center, scene.radius)
                    } else {
                        StudioGround::from_camera(&self.camera)
                    };
                    // AA OBB is drawn in egui; suppress GPU hairline wire.
                    let mut filter = self.crop.clone();
                    filter.show_wireframe = false;
                    paint_viewport(
                        ui,
                        rect,
                        gpu,
                        &self.camera,
                        self.view_quality,
                        &filter,
                        ground,
                    );
                }

                if self.crop.show_wireframe {
                    self.paint_aa_obb_wire(ui, rect);
                    self.paint_gizmo_overlays(ui, rect);
                }

                if self.ply_loading && !self.ply_hot_swap {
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
                self.draw_orientation_widget(ui, rect);
                self.draw_inspector(ui, rect);
                self.draw_bottom_dock(ui, rect);
                self.draw_fps_readout(ui, rect);
                self.draw_gizmo_readout(ui, rect);

                let training = self.progress.is_running() || self.pipeline_rx.is_some();
                let camera_busy = response.dragged()
                    || response.drag_started()
                    || matches!(
                        self.gizmo_drag,
                        GizmoDrag::Face { .. } | GizmoDrag::Ring { .. } | GizmoDrag::Move { .. }
                    );
                if training {
                    // Idle throttle while training: wake for camera / gizmo / loads only.
                    // Progress + preview_ready already request_repaint in poll_pipeline.
                    if camera_busy || (self.ply_loading && !self.ply_hot_swap) || self.export_busy {
                        ctx.request_repaint();
                    } else if self.ply_loading {
                        ctx.request_repaint_after(std::time::Duration::from_millis(50));
                    }
                } else if self.export_busy {
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                } else if self.smoke_exit
                    || self.smoke_screenshot.is_some()
                    || self.ply_loading
                    || camera_busy
                {
                    // Smoke must keep ticking even with an empty unhovered viewport.
                    ctx.request_repaint();
                } else {
                    // Poll for background sorts and status without spinning the GPU.
                    ctx.request_repaint_after(std::time::Duration::from_millis(150));
                }

                // Smoke: after PLY is on GPU for a few frames, orbit slightly then screenshot.
                self.smoke_frames = self.smoke_frames.saturating_add(1);
                let smoke_min_frames = std::env::var("ROUND3DSPLAT_SMOKE_FRAMES")
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(4);
                if self.scene.is_some() && !self.ply_loading {
                    if self.smoke_exit && self.smoke_frames == 8 {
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
                } else if std::env::var_os("ROUND3DSPLAT_LOAD_PLY").is_none()
                    && std::env::var_os("ROUND3DSPLAT_LOAD_POINTS").is_none()
                {
                    // Empty-state smoke: allow screenshot, else quick exit.
                    if self.smoke_screenshot.is_some()
                        && !self.smoke_shot_requested
                        && self.smoke_frames >= 12.max(smoke_min_frames)
                    {
                        self.smoke_shot_requested = true;
                        println!("viewer_fps {:.1} splats 0 (empty)", self.fps);
                        ctx.send_viewport_cmd(
                            egui::ViewportCommand::Screenshot(Default::default()),
                        );
                    } else if self.smoke_exit
                        && self.smoke_screenshot.is_none()
                        && self.smoke_frames >= 2
                    {
                        tracing::info!("smoke exit after first frames (no PLY)");
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    } else if self.smoke_exit
                        && self.smoke_shot_requested
                        && self.smoke_frames >= 12.max(smoke_min_frames) + 90
                    {
                        // Failsafe: close if Screenshot event never arrives (busy GPU).
                        tracing::warn!("smoke empty-state screenshot timeout — closing");
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
                // Failsafe for loaded smoke screenshots too.
                if self.scene.is_some()
                    && self.smoke_exit
                    && self.smoke_shot_requested
                    && self.smoke_screenshot.is_some()
                    && self.smoke_frames >= 16.max(smoke_min_frames) + 90
                {
                    tracing::warn!("smoke loaded screenshot timeout — closing");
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
    fn paint_empty_drop_zone(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let dragging = ui.ctx().input(|i| !i.raw.hovered_files.is_empty());
        let card = egui::Rect::from_center_size(rect.center(), egui::vec2(440.0, 220.0));
        let radius = 18.0;
        let fill = if dragging {
            egui::Color32::from_rgba_unmultiplied(10, 132, 255, 36)
        } else {
            theme::GLASS_FILL
        };
        let stroke = if dragging {
            egui::Stroke::new(1.5, theme::ACCENT)
        } else {
            egui::Stroke::new(1.0, theme::HAIRLINE)
        };
        ui.painter().rect(
            card,
            egui::CornerRadius::same(radius as u8),
            fill,
            stroke,
            egui::StrokeKind::Outside,
        );
        theme::paint_lit_glass(ui.painter(), card, radius);

        let icon_c = card.center() - egui::vec2(0.0, 52.0);
        theme::paint_drop_icon(
            ui.painter(),
            icon_c,
            if dragging {
                theme::ACCENT
            } else {
                theme::TEXT_SECONDARY
            },
        );
        ui.painter().text(
            card.center() - egui::vec2(0.0, 18.0),
            egui::Align2::CENTER_CENTER,
            "Drop folder, video, or .ply",
            theme::heading_font(),
            theme::TEXT_PRIMARY,
        );

        // Browse… button (interactive).
        let browse_size = egui::vec2(96.0, 30.0);
        let browse_rect =
            egui::Rect::from_center_size(card.center() + egui::vec2(0.0, 22.0), browse_size);
        let browse_id = ui.id().with("empty_browse");
        let browse_resp = ui.interact(browse_rect, browse_id, egui::Sense::click());
        let browse_fill = if browse_resp.hovered() {
            theme::WHITE_12
        } else {
            theme::WHITE_08
        };
        ui.painter()
            .rect_filled(browse_rect, egui::CornerRadius::same(10), browse_fill);
        ui.painter().rect_stroke(
            browse_rect,
            egui::CornerRadius::same(10),
            egui::Stroke::new(1.0, theme::HAIRLINE),
            egui::StrokeKind::Outside,
        );
        ui.painter().text(
            browse_rect.center(),
            egui::Align2::CENTER_CENTER,
            "Browse…",
            theme::body_font(),
            theme::TEXT_PRIMARY,
        );
        if browse_resp.clicked() {
            self.browse_input_folder();
        }
        browse_resp.on_hover_text("Open a media folder");

        // Camera keycaps under the CTA.
        let key_y = card.bottom() - 28.0;
        let keys = [("LMB", "Orbit"), ("MMB", "Pan"), ("Scroll", "Zoom")];
        let total_w = 288.0;
        let mut x = card.center().x - total_w * 0.5;
        for (key, label) in keys {
            let key_rect =
                egui::Rect::from_min_size(egui::pos2(x, key_y - 8.0), egui::vec2(44.0, 18.0));
            ui.painter()
                .rect_filled(key_rect, egui::CornerRadius::same(5), theme::WHITE_08);
            ui.painter().text(
                key_rect.center(),
                egui::Align2::CENTER_CENTER,
                key,
                theme::section_font(),
                theme::TEXT_PRIMARY,
            );
            ui.painter().text(
                egui::pos2(key_rect.right() + 6.0, key_rect.center().y),
                egui::Align2::LEFT_CENTER,
                label,
                theme::section_font(),
                theme::TEXT_SECONDARY,
            );
            x += 96.0;
        }
    }

    fn draw_file_pill(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let origin = egui::pos2(rect.left() + 16.0, rect.top() + 16.0);
        egui::Area::new(egui::Id::new("file_pill"))
            .fixed_pos(origin)
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                let pill = theme::pill_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let label = if self.input_path.is_empty() {
                            if self.ply_path.is_empty() {
                                "Round3DSplat".to_string()
                            } else {
                                Path::new(&self.ply_path)
                                    .file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("PLY")
                                    .to_string()
                            }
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
                theme::paint_lit_glass(ui.painter(), pill.response.rect, 22.0);
                if self.file_popover_open {
                    ui.add_space(6.0);
                    theme::glass_frame().show(ui, |ui| {
                        ui.set_width(260.0);
                        theme::section_label(ui, "File");

                        let run_active = self.run_active();
                        let clear_resp = ui
                            .add_enabled(!run_active, file_menu_row("Clear Scene", "Ctrl+N"))
                            .on_disabled_hover_text(
                                "Cancel or finish the current run before clearing the scene",
                            )
                            .on_hover_text("Reset viewer to the empty drop card");
                        if clear_resp.clicked() {
                            self.clear_scene();
                            self.file_popover_open = false;
                        }

                        // Open… — File (Ctrl+O) + Folder (project / export / media).
                        ui.menu_button(
                            egui::RichText::new("Open…")
                                .font(theme::body_font())
                                .color(theme::TEXT_PRIMARY),
                            |ui| {
                                if ui
                                    .add(file_menu_row("File…", "Ctrl+O"))
                                    .on_hover_text("Open a .ply, video, or image")
                                    .clicked()
                                {
                                    self.open_file_dialog();
                                    ui.close_menu();
                                    self.file_popover_open = false;
                                }
                                if ui
                                    .button(
                                        egui::RichText::new("Folder…")
                                            .font(theme::body_font())
                                            .color(theme::TEXT_PRIMARY),
                                    )
                                    .on_hover_text("Open a project, export, or images/video folder")
                                    .clicked()
                                {
                                    self.open_folder_dialog();
                                    ui.close_menu();
                                    self.file_popover_open = false;
                                }
                            },
                        );

                        self.refresh_recent_missing();
                        ui.menu_button(
                            egui::RichText::new("Open Recent")
                                .font(theme::body_font())
                                .color(theme::TEXT_PRIMARY),
                            |ui| {
                                ui.set_min_width(220.0);
                                if self.recent.paths().is_empty() {
                                    ui.label(
                                        egui::RichText::new("No recent files")
                                            .font(theme::section_font())
                                            .color(theme::TEXT_SECONDARY),
                                    );
                                } else {
                                    let entries: Vec<PathBuf> = self.recent.paths().to_vec();
                                    for path in entries {
                                        let name = path
                                            .file_name()
                                            .and_then(|s| s.to_str())
                                            .map(|s| s.to_string())
                                            .unwrap_or_else(|| path.display().to_string());
                                        if ui
                                            .button(
                                                egui::RichText::new(name)
                                                    .font(theme::body_font())
                                                    .color(theme::TEXT_PRIMARY),
                                            )
                                            .on_hover_text(path.display().to_string())
                                            .clicked()
                                        {
                                            self.ingest_dropped_path(path);
                                            ui.close_menu();
                                            self.file_popover_open = false;
                                        }
                                    }
                                    ui.separator();
                                }
                                if ui
                                    .add_enabled(
                                        !self.recent.paths().is_empty(),
                                        egui::Button::new(
                                            egui::RichText::new("Clear Recent")
                                                .font(theme::body_font())
                                                .color(theme::TEXT_SECONDARY),
                                        ),
                                    )
                                    .clicked()
                                {
                                    self.recent.clear();
                                    self.persist_recent();
                                    ui.close_menu();
                                }
                            },
                        );

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(4.0);
                        if run_active {
                            ui.disable();
                        }
                        theme::section_label(ui, "Paths");
                        let input_edit = ui.add(
                            egui::TextEdit::singleline(&mut self.input_path)
                                .hint_text("Input")
                                .font(theme::numeric_font())
                                .desired_width(f32::INFINITY),
                        );
                        if input_edit.changed() {
                            self.preview_root = None;
                            self.input_count = None;
                        }
                        let root_edit = ui.add(
                            egui::TextEdit::singleline(&mut self.project_root)
                                .hint_text("Output")
                                .font(theme::numeric_font())
                                .desired_width(f32::INFINITY),
                        );
                        if root_edit.changed() {
                            self.preview_root = None;
                            self.last_export_path = None;
                        }
                        if root_edit.lost_focus() {
                            self.try_autoload_project_ply();
                        }
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.ply_path)
                                    .hint_text("PLY")
                                    .font(theme::numeric_font())
                                    .desired_width(160.0),
                            );
                            if ui
                                .add_enabled(!self.ply_loading, egui::Button::new("Load"))
                                .clicked()
                            {
                                let p = PathBuf::from(self.ply_path.trim());
                                if p.as_os_str().is_empty() {
                                    self.status = "Set a PLY path first.".into();
                                } else {
                                    self.ingest_dropped_path(p);
                                    self.file_popover_open = false;
                                }
                            }
                        });
                    });
                }
            });
    }

    fn draw_orientation_widget(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let _ = rect;
        egui::Area::new(egui::Id::new("orientation_widget"))
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-16.0, 16.0))
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                theme::pill_frame().show(ui, |ui| {
                    let outer = ui.min_rect();
                    theme::paint_lit_glass(ui.painter(), outer, 22.0);
                    ui.horizontal(|ui| {
                        self.paint_axis_gizmo(ui);
                        ui.add_space(4.0);
                        if ui
                            .add_enabled(self.scene.is_some(), egui::Button::new("Reset"))
                            .on_hover_text("Reset orbit framing")
                            .clicked()
                        {
                            self.reset_camera();
                        }
                        let flip = ui
                            .selectable_label(self.camera.flip_up, "Flip")
                            .on_hover_text("Flip world up (−Y / +Y)");
                        if flip.clicked() {
                            self.camera.flip_up = !self.camera.flip_up;
                        }
                    });
                });
            });
    }

    /// ±axis orientation triad: depth-sorted, dim negatives, labeled positives,
    /// hit-test on projected tips (Top/Bottom swap with `flip_up`).
    fn paint_axis_gizmo(&mut self, ui: &mut egui::Ui) {
        let size = egui::vec2(60.0, 60.0);
        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
        let c = rect.center();
        let len = 20.0;

        // Project with the live camera basis so flip_up matches the viewport.
        let eye = self.camera.eye();
        let target = self.camera.target;
        let mut forward = [target.x - eye.x, target.y - eye.y, target.z - eye.z];
        let fl = (forward[0] * forward[0] + forward[1] * forward[1] + forward[2] * forward[2])
            .sqrt()
            .max(1e-8);
        forward = [forward[0] / fl, forward[1] / fl, forward[2] / fl];
        let world_up = self.camera.up();
        // right = forward × up
        let mut right = [
            forward[1] * world_up.z - forward[2] * world_up.y,
            forward[2] * world_up.x - forward[0] * world_up.z,
            forward[0] * world_up.y - forward[1] * world_up.x,
        ];
        let rl = (right[0] * right[0] + right[1] * right[1] + right[2] * right[2])
            .sqrt()
            .max(1e-8);
        right = [right[0] / rl, right[1] / rl, right[2] / rl];
        // up = right × forward
        let up = [
            right[1] * forward[2] - right[2] * forward[1],
            right[2] * forward[0] - right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        ];
        let project = |vx: f32, vy: f32, vz: f32| -> (egui::Pos2, f32) {
            let sx = vx * right[0] + vy * right[1] + vz * right[2];
            let sy = vx * up[0] + vy * up[1] + vz * up[2];
            let depth = vx * forward[0] + vy * forward[1] + vz * forward[2];
            (c + egui::vec2(sx * len, -sy * len), depth)
        };

        let (pos_y_snap, neg_y_snap, pos_y_label, neg_y_label) = if self.camera.flip_up {
            // World up is −Y when flipped.
            (ViewSnap::Bottom, ViewSnap::Top, "Bottom", "Top")
        } else {
            (ViewSnap::Top, ViewSnap::Bottom, "Top", "Bottom")
        };

        struct Tip {
            tip: egui::Pos2,
            depth: f32,
            color: egui::Color32,
            positive: bool,
            label: Option<&'static str>,
            snap: ViewSnap,
            snap_name: &'static str,
        }

        let mut tips = vec![
            {
                let (p, d) = project(1.0, 0.0, 0.0);
                Tip {
                    tip: p,
                    depth: d,
                    color: theme::AXIS_X,
                    positive: true,
                    label: Some("X"),
                    snap: ViewSnap::Right,
                    snap_name: "Right",
                }
            },
            {
                let (p, d) = project(-1.0, 0.0, 0.0);
                Tip {
                    tip: p,
                    depth: d,
                    color: theme::AXIS_X,
                    positive: false,
                    label: None,
                    snap: ViewSnap::Left,
                    snap_name: "Left",
                }
            },
            {
                let (p, d) = project(0.0, 1.0, 0.0);
                Tip {
                    tip: p,
                    depth: d,
                    color: theme::AXIS_Y,
                    positive: true,
                    label: Some("Y"),
                    snap: pos_y_snap,
                    snap_name: pos_y_label,
                }
            },
            {
                let (p, d) = project(0.0, -1.0, 0.0);
                Tip {
                    tip: p,
                    depth: d,
                    color: theme::AXIS_Y,
                    positive: false,
                    label: None,
                    snap: neg_y_snap,
                    snap_name: neg_y_label,
                }
            },
            {
                let (p, d) = project(0.0, 0.0, 1.0);
                Tip {
                    tip: p,
                    depth: d,
                    color: theme::AXIS_Z,
                    positive: true,
                    label: Some("Z"),
                    snap: ViewSnap::Front,
                    snap_name: "Front",
                }
            },
            {
                let (p, d) = project(0.0, 0.0, -1.0);
                Tip {
                    tip: p,
                    depth: d,
                    color: theme::AXIS_Z,
                    positive: false,
                    label: None,
                    snap: ViewSnap::Back,
                    snap_name: "Back",
                }
            },
        ];
        // Descending depth: far first → near last (on top + win overlapping hits).
        // depth = tip·forward; smaller/negative is nearer the camera.
        tips.sort_by(|a, b| {
            b.depth
                .partial_cmp(&a.depth)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let painter = ui.painter();
        for tip in &tips {
            let color = if tip.positive {
                tip.color
            } else {
                egui::Color32::from_rgba_unmultiplied(
                    tip.color.r(),
                    tip.color.g(),
                    tip.color.b(),
                    90,
                )
            };
            let width = if tip.positive { 2.0 } else { 1.35 };
            theme::paint_aa_segment(painter, c, tip.tip, width, color);
            let r = if tip.positive { 4.5 } else { 3.0 };
            painter.circle_filled(tip.tip, r, color);
            if let Some(label) = tip.label {
                painter.text(
                    tip.tip + egui::vec2(6.0, -6.0),
                    egui::Align2::LEFT_BOTTOM,
                    label,
                    theme::section_font(),
                    tip.color,
                );
            }
        }
        painter.circle_filled(c, 3.0, egui::Color32::from_rgb(0xF5, 0xF5, 0xF7));

        // Hit-test projected tips (not fixed screen lobes).
        for (i, tip) in tips.iter().enumerate() {
            let hit = egui::Rect::from_center_size(tip.tip, egui::vec2(16.0, 16.0));
            let id = ui.id().with(("orient_tip", i));
            let resp = ui.interact(hit, id, egui::Sense::click());
            if resp.hovered() {
                ui.painter()
                    .circle_stroke(tip.tip, 7.0, egui::Stroke::new(1.0, theme::ACCENT));
            }
            if resp.clicked() {
                self.camera.snap_view(tip.snap);
                self.status = format!("View: {}", tip.snap_name);
            }
            resp.on_hover_text(format!("Snap {}", tip.snap_name));
        }
    }

    fn draw_inspector(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let busy = self.run_active() || self.ply_loading;
        let root = PathBuf::from(self.project_root.trim());
        let ready = !root.as_os_str().is_empty() && self.preview_root.as_ref() == Some(&root);
        let can_export = self.scene.as_ref().is_some_and(|s| {
            s.source
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("ply"))
        });
        // Extra vertical gap below the orientation pill (~64px widget + padding + gap).
        egui::Area::new(egui::Id::new("inspector"))
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-16.0, 16.0 + 108.0))
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                theme::inspector_frame().show(ui, |ui| {
                    ui.set_width(300.0);
                    let max_h = (rect.height() - 170.0).max(180.0);
                    ui.set_max_height(max_h);
                    egui::ScrollArea::vertical()
                        .max_height(max_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            theme::section_label(ui, "1   Scene preview");
                            ui.horizontal(|ui| {
                                if ui
                                    .add_enabled(
                                        !busy && !self.input_path.is_empty(),
                                        egui::Button::new("Preview Scene"),
                                    )
                                    .on_hover_text(
                                        "Estimate cameras and sparse points from the source media",
                                    )
                                    .on_disabled_hover_text("Open a video or image folder first")
                                    .clicked()
                                {
                                    self.start_sfm_preview_from_ui();
                                }
                                if !busy
                                    && !root.as_os_str().is_empty()
                                    && root.join("sfm/undistorted/sparse").is_dir()
                                    && ui
                                        .button("Reuse preview")
                                        .on_hover_text(
                                            "Load saved sparse points without rerunning COLMAP",
                                        )
                                        .clicked()
                                {
                                    if let Err(e) =
                                        self.load_sfm_preview_path(&root.join("sfm/undistorted"))
                                    {
                                        self.progress.set_error(e);
                                    }
                                }
                            });
                            if self.input_path.is_empty() && self.scene.is_none() {
                                ui.label("Open a video or a folder of overlapping photos.");
                            }
                            if let Some(n) = self.input_count {
                                if n < 40 {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(240, 190, 105),
                                        format!("{n} images · Aim for 40+ overlapping views"),
                                    );
                                }
                            }
                            ui.add_space(6.0);
                            theme::section_label(ui, "2   Training box");
                            ui.add_enabled_ui(!busy && self.scene.is_some(), |ui| {
                                let crop_resp = theme::ios_toggle(
                                    ui,
                                    &mut self.crop.crop_enabled,
                                    "Hide outside box",
                                );
                                if crop_resp.changed() && self.crop.crop_enabled {
                                    self.crop.show_wireframe = true;
                                }
                                theme::ios_toggle(
                                    ui,
                                    &mut self.crop.show_wireframe,
                                    "Show wireframe",
                                );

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
                                            egui::DragValue::new(
                                                &mut self.crop.obb.rotation_deg[i],
                                            )
                                            .speed(0.5)
                                            .suffix("°")
                                            .prefix(format!("{label} ")),
                                        );
                                    }
                                });

                                ui.horizontal(|ui| {
                                    if ui
                                        .add_enabled(
                                            self.scene.is_some(),
                                            egui::Button::new("Autofit"),
                                        )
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
                            });
                            let sparse = ready && !can_export;
                            let (kept, total) = self.crop_kept_total(sparse);
                            let too_few = sparse && kept < 10;
                            if too_few {
                                ui.colored_label(egui::Color32::from_rgb(240, 190, 105),
                                    format!("{kept} points inside. Expand the box to include at least 10."));
                            } else if total > 0 {
                                let label = if sparse { "Points inside box" } else { "Visible splats" };
                                ui.label(egui::RichText::new(format!("{label}   {kept} / {total}"))
                                    .font(theme::numeric_font()).color(theme::TEXT_SECONDARY));
                            }

                            ui.add_space(6.0);
                            theme::section_label(ui, "3   Build inside box");
                            ui.add_enabled_ui(!busy, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Resolution");
                                    for (factor, label) in
                                        [(1, "Full"), (2, "Half"), (4, "Quarter")]
                                    {
                                        ui.selectable_value(&mut self.data_factor, factor, label);
                                    }
                                });
                                theme::ios_toggle(ui, &mut self.live_preview, "Live preview");
                            });
                            if ready {
                                ui.label("Training uses only the box. Hiding points changes the view.");
                            } else {
                                ui.label("Run or reuse a preview to set your training box.");
                            }
                            if ui
                                .add_enabled(
                                    !busy && ready && !too_few,
                                    theme::accent_button("Build Highest Quality"),
                                )
                                .on_disabled_hover_text("Run or reuse a scene preview first")
                                .on_hover_text(
                                    "20,000 steps · up to 1 million splats inside this box",
                                )
                                .clicked()
                            {
                                self.start_quality_in_box_from_ui();
                            }
                            ui.add_space(6.0);
                            theme::section_label(ui, "4   Export");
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
                                if ui
                                    .add_enabled(!busy && can_export, egui::Button::new("Export"))
                                    .clicked()
                                {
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
                                    .add_enabled(
                                        !busy,
                                        egui::Button::new("Build entire scene (ignore box)"),
                                    )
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

    fn draw_bottom_dock(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let _ = rect;
        let running = self.progress.is_running() || self.pipeline_rx.is_some() || self.export_busy;
        let has_banner = self.progress.error.is_some() || self.progress.success.is_some();
        egui::Area::new(egui::Id::new("bottom_dock"))
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -18.0))
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                let inner = theme::dock_frame().show(ui, |ui| {
                    if running || has_banner {
                        ui.set_min_width(460.0);
                    }
                    ui.horizontal(|ui| {
                        if running {
                            ui.disable();
                        }
                        for (mode, icon, tip) in [
                            (GizmoMode::Resize, theme::DockIcon::Resize, "Resize"),
                            (GizmoMode::Rotate, theme::DockIcon::Rotate, "Rotate"),
                            (GizmoMode::Move, theme::DockIcon::Move, "Move"),
                        ] {
                            let selected = self.gizmo_mode == mode;
                            let (icon_rect, resp) = ui
                                .allocate_exact_size(egui::vec2(32.0, 32.0), egui::Sense::click());
                            let bg = if selected {
                                egui::Color32::from_rgba_unmultiplied(10, 132, 255, 70)
                            } else if resp.hovered() {
                                theme::WHITE_12
                            } else {
                                egui::Color32::TRANSPARENT
                            };
                            if bg.a() > 0 {
                                ui.painter().rect_filled(
                                    icon_rect,
                                    egui::CornerRadius::same(10),
                                    bg,
                                );
                            }
                            let color = if selected {
                                theme::ACCENT
                            } else {
                                theme::TEXT_PRIMARY
                            };
                            theme::paint_dock_icon(ui.painter(), icon_rect.center(), icon, color);
                            if resp.clicked() {
                                self.gizmo_mode = mode;
                                self.gizmo_drag = GizmoDrag::None;
                                self.crop.show_wireframe = true;
                            }
                            resp.on_hover_text(tip);
                        }

                        ui.add_space(4.0);
                        let (af_rect, af_resp) =
                            ui.allocate_exact_size(egui::vec2(32.0, 32.0), egui::Sense::click());
                        let af_enabled = self.scene.is_some();
                        let af_bg = if af_resp.hovered() && af_enabled {
                            theme::WHITE_12
                        } else {
                            egui::Color32::TRANSPARENT
                        };
                        if af_bg.a() > 0 {
                            ui.painter()
                                .rect_filled(af_rect, egui::CornerRadius::same(10), af_bg);
                        }
                        theme::paint_dock_icon(
                            ui.painter(),
                            af_rect.center(),
                            theme::DockIcon::Autofit,
                            if af_enabled {
                                theme::TEXT_PRIMARY
                            } else {
                                theme::TEXT_SECONDARY
                            },
                        );
                        if af_enabled && af_resp.clicked() {
                            if let Some(scene) = self.scene.clone() {
                                self.auto_fit_crop_from_scene(&scene);
                                self.status = "Crop autofit (10–90% opaque).".into();
                            }
                        }
                        af_resp.on_hover_text("Autofit crop");
                    });

                    if running || has_banner {
                        ui.add_space(6.0);
                        self.draw_dock_progress(ui, running);
                    }
                });
                theme::paint_lit_glass(
                    &ui.ctx().layer_painter(inner.response.layer_id),
                    inner.response.rect,
                    22.0,
                );
            });
    }

    fn draw_dock_progress(&mut self, ui: &mut egui::Ui, running: bool) {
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
            return;
        }
        if let Some(ok) = self.progress.success.clone() {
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
            return;
        }
        if !running {
            return;
        }

        // Stage dots: Media → SfM → Staging → Train → Export
        let stages = [
            (RunStage::PreparingMedia, "Media"),
            (RunStage::Sfm, "SfM"),
            (RunStage::Staging, "Staging"),
            (RunStage::Training, "Train"),
            (RunStage::Exporting, "Export"),
        ];
        let active = if self.export_busy && self.progress.stage == RunStage::Idle {
            RunStage::Exporting
        } else {
            self.progress.stage
        };
        let active_idx = stages.iter().position(|(s, _)| *s == active).unwrap_or(0);

        ui.horizontal(|ui| {
            for (i, (_, label)) in stages.iter().enumerate() {
                let on = i <= active_idx;
                let current = i == active_idx;
                let color = if current {
                    theme::ACCENT
                } else if on {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_SECONDARY
                };
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(8.0, 14.0), egui::Sense::hover());
                ui.painter().circle_filled(
                    dot_rect.center(),
                    if current { 3.5 } else { 2.5 },
                    color,
                );
                ui.label(
                    egui::RichText::new(*label)
                        .font(theme::section_font())
                        .color(color),
                );
                if i + 1 < stages.len() {
                    ui.label(
                        egui::RichText::new("→")
                            .font(theme::section_font())
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.pipeline_rx.is_some() && ui.small_button("Cancel").clicked() {
                    if let Some(token) = &self.cancel {
                        token.cancel();
                    }
                    self.status = "Cancel requested…".into();
                }
                ui.label(
                    egui::RichText::new(self.progress.elapsed_mm_ss())
                        .font(theme::numeric_font())
                        .color(theme::TEXT_SECONDARY),
                );
            });
        });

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

        // Slim progress edge (2–3px).
        let bar_w = ui.available_width().max(200.0);
        let (bar_rect, _) = ui.allocate_exact_size(egui::vec2(bar_w, 3.0), egui::Sense::hover());
        ui.painter().rect_filled(
            bar_rect,
            2.0,
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 18),
        );
        if let Some(frac) = self.progress.bar_fraction() {
            let fill = egui::Rect::from_min_size(
                bar_rect.min,
                egui::vec2(bar_rect.width() * frac.clamp(0.0, 1.0), bar_rect.height()),
            );
            ui.painter().rect_filled(fill, 2.0, theme::ACCENT);
            ui.label(
                egui::RichText::new(format!("{:.0}%", frac * 100.0))
                    .font(theme::numeric_font())
                    .color(theme::TEXT_SECONDARY),
            );
        } else {
            // Calm one-way sheen on the slim edge.
            let t = ui.input(|i| i.time) as f32;
            let phase = (t * 0.28).rem_euclid(1.0);
            let wash_w = bar_rect.width() * 0.35;
            let x = bar_rect.left() + phase * (bar_rect.width() + wash_w) - wash_w;
            let wash = egui::Rect::from_min_size(
                egui::pos2(x, bar_rect.top()),
                egui::vec2(wash_w, bar_rect.height()),
            )
            .intersect(bar_rect);
            if wash.width() > 1.0 {
                ui.painter().rect_filled(
                    wash,
                    2.0,
                    egui::Color32::from_rgba_unmultiplied(255, 255, 255, 55),
                );
            }
        }
    }

    fn draw_fps_readout(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        let _ = rect;
        let drawn = self
            .viewport
            .as_ref()
            .map(|g| drawn_splat_count(g))
            .unwrap_or(0);
        let text = format!(
            "{:.0} fps · {} splats",
            self.fps,
            Self::format_splat_count(drawn)
        );
        egui::Area::new(egui::Id::new("fps_readout"))
            .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(16.0, -18.0))
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                // Slim pill: hairline only, no heavy sheen wash.
                egui::Frame::new()
                    .fill(theme::GLASS_FILL)
                    .stroke(egui::Stroke::new(1.0, theme::HAIRLINE))
                    .corner_radius(egui::CornerRadius::same(14))
                    .shadow(egui::Shadow {
                        offset: [0, 6],
                        blur: 16,
                        spread: 0,
                        color: egui::Color32::from_black_alpha(48),
                    })
                    .inner_margin(egui::Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                        ui.label(
                            egui::RichText::new(text)
                                .font(theme::numeric_font())
                                .color(theme::TEXT_SECONDARY),
                        );
                    });
            });
    }

    fn format_splat_count(n: u32) -> String {
        if n == 0 {
            "0".into()
        } else if n >= 1_000_000 {
            format!("{:.1}M", n as f64 / 1_000_000.0)
        } else if n >= 1_000 {
            format!("{:.1}k", n as f64 / 1_000.0)
        } else {
            n.to_string()
        }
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
        if !self.crop.show_wireframe || self.run_active() {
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
            Ok(PlyLoadMsg::Done {
                result: Ok((path, scene)),
                preserve_camera,
                quiet,
            }) => {
                self.ply_rx = None;
                // PLY loads (including Step 2 train result) keep the authored crop.
                self.apply_loaded_scene(
                    path,
                    scene,
                    /*fit_crop=*/ false,
                    preserve_camera,
                    quiet,
                );
                ctx.request_repaint();
            }
            Ok(PlyLoadMsg::Done {
                result: Err(err),
                quiet,
                ..
            }) => {
                self.ply_rx = None;
                self.ply_loading = false;
                self.ply_hot_swap = false;
                if quiet {
                    // Live preview failures are non-fatal — keep training HUD.
                    tracing::warn!("live preview PLY load failed: {err}");
                    self.status = format!("Live preview skipped: {err}");
                } else {
                    let msg = format!("PLY load failed: {err}");
                    self.status = msg.clone();
                    self.progress.set_error(msg);
                }
                ctx.request_repaint();
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.ply_rx = None;
                self.ply_loading = false;
                self.ply_hot_swap = false;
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
        loop {
            match rx.try_recv() {
                Ok(msg) => messages.push(msg),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    if !messages
                        .iter()
                        .any(|m| matches!(m, UiPipelineMsg::Finished(_)))
                    {
                        messages.push(UiPipelineMsg::Finished(Err(
                            "Pipeline stopped unexpectedly. Check the job log.".into(),
                        )));
                    }
                    break;
                }
            }
        }
        if messages.is_empty() {
            // Slow poll while waiting — avoids idle GPU redraw every frame.
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
            return;
        }

        let mut done = false;
        let mut ply_to_load: Option<PathBuf> = None;
        let mut preview_to_load: Option<PathBuf> = None;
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
                UiPipelineMsg::PreviewReady(p) => {
                    self.status_hub.push_log(format!(
                        "preview_ready: {} iter={:?}",
                        p.path.display(),
                        p.iter
                    ));
                    if self.live_preview && p.path.is_file() {
                        preview_to_load = Some(p.path);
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
        if let Some(preview) = preview_to_load {
            // Camera-preserving wgpu hot-swap; skip if a final PLY is about to load.
            if !done && ply_to_load.is_none() {
                self.load_ply_path_opts(
                    &preview, /*preserve_camera=*/ true, /*quiet=*/ true,
                );
            }
        }
        if let Some(ply) = ply_to_load {
            self.load_ply_path(&ply);
        }
        if done {
            if self.ply_hot_swap {
                self.ply_rx = None;
                self.ply_loading = false;
                self.ply_hot_swap = false;
            }
            self.pipeline_rx = None;
            self.cancel = None;
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }

    fn start_pipeline_from_ui(&mut self) {
        self.preview_root = None;
        self.crop = CropFilter::default();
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
        self.preview_root = None;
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
        // These are viewer filters. The worker always receives the authored OBB.
        self.crop.show_wireframe = false;
        self.crop.crop_enabled = false;
        self.crop.max_scale_enabled = false;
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
            data_factor: Some(self.data_factor),
            sfm_only,
            skip_sfm,
            crop_aabb: None,
            crop_obb,
            job_id: None,
            live_preview: self.live_preview,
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

/// Sleek File-menu row: label + right-aligned shortcut hint.
fn file_menu_row(label: &str, shortcut: &str) -> egui::Button<'static> {
    let text = format!("{label}    {shortcut}");
    egui::Button::new(
        egui::RichText::new(text)
            .font(theme::body_font())
            .color(theme::TEXT_PRIMARY),
    )
    .fill(egui::Color32::TRANSPARENT)
}

/// How a drag-and-drop path should be ingested (pure; unit-tested).
#[derive(Debug, Clone, PartialEq, Eq)]
enum DropIngest {
    LoadSplat {
        splat: PathBuf,
        /// Project root for exports: parent of the `export/` folder, or `None` standalone.
        project_root: Option<PathBuf>,
    },
    /// Viewer cannot load SPZ yet — prefer a `.ply` sibling when present.
    SpzUnsupported {
        path: PathBuf,
        project_root: Option<PathBuf>,
    },
    SetInput(PathBuf),
    SkipOutput(PathBuf),
    Ignored(PathBuf),
}

fn export_folder_project_root(export_dir: &Path) -> Option<PathBuf> {
    export_dir.parent().map(|p| p.to_path_buf())
}

/// Prefer `.ply` over `.spz`; never hand unsupported SPZ to `load_splat`.
fn classify_export_splat(dir: &Path, project_root: Option<PathBuf>) -> Option<DropIngest> {
    let ply = dir.join("point_cloud.ply");
    if ply.is_file() {
        return Some(DropIngest::LoadSplat {
            splat: ply,
            project_root,
        });
    }
    let spz = dir.join("point_cloud.spz");
    if spz.is_file() {
        return Some(DropIngest::SpzUnsupported {
            path: spz,
            project_root,
        });
    }
    None
}

/// Resolve a dropped file/folder without touching COLMAP on image-free export dirs.
fn classify_dropped_path(path: &Path) -> DropIngest {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "ply" {
        return DropIngest::LoadSplat {
            splat: path.to_path_buf(),
            project_root: None,
        };
    }
    if ext == "spz" {
        return DropIngest::SpzUnsupported {
            path: path.to_path_buf(),
            project_root: None,
        };
    }
    if path.is_dir() {
        // Export folder dropped directly (`…/export` containing point_cloud.*).
        if let Some(action) = classify_export_splat(path, export_folder_project_root(path)) {
            return action;
        }
        // Project root with `export/point_cloud.*`.
        let export = path.join("export");
        if let Some(action) = classify_export_splat(&export, Some(path.to_path_buf())) {
            return action;
        }
    }
    if splat_media::is_skipped_output_dir(path) {
        return DropIngest::SkipOutput(path.to_path_buf());
    }
    if splat_media::is_video_path(path) || splat_media::is_image_path(path) || path.is_dir() {
        return DropIngest::SetInput(path.to_path_buf());
    }
    DropIngest::Ignored(path.to_path_buf())
}

#[cfg(test)]
mod drop_ingest_tests {
    use super::*;
    use std::fs;

    fn test_tmp_root() -> PathBuf {
        if let Ok(raw) = std::env::var("ROUND3DSPLAT_TEST_TMP") {
            let p = PathBuf::from(raw);
            let _ = fs::create_dir_all(&p);
            return p;
        }
        if let Ok(cargo) = std::env::var("CARGO_TARGET_DIR") {
            let p = PathBuf::from(cargo).join("test-tmp");
            let _ = fs::create_dir_all(&p);
            return p;
        }
        let p = PathBuf::from(r"D:\_CursorProjects\tmp").join("test-tmp");
        let _ = fs::create_dir_all(&p);
        p
    }

    fn test_temp_dir(label: &str) -> PathBuf {
        let dir = test_tmp_root().join(format!(
            "r3d-drop-{}-{}-{}",
            label,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dropping_export_dir_with_point_cloud_loads_splat_not_colmap() {
        let root = test_temp_dir("proj-export-ply");
        let export = root.join("export");
        fs::create_dir_all(&export).unwrap();
        let ply = export.join("point_cloud.ply");
        fs::write(&ply, b"ply\n").unwrap();
        // Dropping the export folder — load splat; project_root is parent.
        match classify_dropped_path(&export) {
            DropIngest::LoadSplat {
                splat,
                project_root,
            } => {
                assert_eq!(splat, ply);
                assert_eq!(project_root.as_deref(), Some(root.as_path()));
            }
            other => panic!("expected LoadSplat, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dropping_spz_only_export_reports_unsupported() {
        let root = test_temp_dir("proj-export-spz");
        let export = root.join("export");
        fs::create_dir_all(&export).unwrap();
        let spz = export.join("point_cloud.spz");
        fs::write(&spz, b"NGSP").unwrap();
        match classify_dropped_path(&export) {
            DropIngest::SpzUnsupported { path, project_root } => {
                assert_eq!(path, spz);
                assert_eq!(project_root.as_deref(), Some(root.as_path()));
            }
            other => panic!("expected SpzUnsupported, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dropping_export_prefers_ply_over_spz() {
        let root = test_temp_dir("proj-both");
        let export = root.join("export");
        fs::create_dir_all(&export).unwrap();
        let ply = export.join("point_cloud.ply");
        let spz = export.join("point_cloud.spz");
        fs::write(&ply, b"ply\n").unwrap();
        fs::write(&spz, b"NGSP").unwrap();
        match classify_dropped_path(&export) {
            DropIngest::LoadSplat { splat, .. } => assert_eq!(splat, ply),
            other => panic!("expected LoadSplat ply, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dropping_project_root_with_export_subfolder_still_loads() {
        let root = test_temp_dir("project");
        let export = root.join("export");
        fs::create_dir_all(&export).unwrap();
        let ply = export.join("point_cloud.ply");
        fs::write(&ply, b"ply\n").unwrap();
        match classify_dropped_path(&root) {
            DropIngest::LoadSplat {
                splat,
                project_root,
            } => {
                assert_eq!(splat, ply);
                assert_eq!(project_root.as_deref(), Some(root.as_path()));
            }
            other => panic!("expected LoadSplat, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dropping_standalone_spz_file_is_unsupported() {
        let dir = test_temp_dir("spz-file");
        let spz = dir.join("cloud.spz");
        fs::write(&spz, b"NGSP").unwrap();
        match classify_dropped_path(&spz) {
            DropIngest::SpzUnsupported { path, project_root } => {
                assert_eq!(path, spz);
                assert!(project_root.is_none());
            }
            other => panic!("expected SpzUnsupported, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
