use super::*;
use serde::{Deserialize, Serialize};
use splat_core::Obb;

#[derive(Default)]
pub(super) struct Studio {
    pub hidden: bool,
    pub report: Option<CaptureReport>,
    pub floor: Option<floor::Floor>,
    pub face: Option<usize>,
    pub y_up: bool,
    pub highlight: Option<usize>,
    pub strength: cleanup::Strength,
    pub original: Option<PathBuf>,
    pub cleaned: Option<PathBuf>,
    pub alternate: Option<SplatScene>,
    pub reference: Option<(PathBuf, Obb)>,
    pub registered: Option<usize>,
    pub history: History,
    pub cleaning: bool,
    pub saved: bool,
}

#[derive(Default)]
pub(super) struct History {
    pub replaying: bool,
    undo: Vec<Obb>,
    redo: Vec<Obb>,
    pending: Option<Obb>,
}
impl History {
    pub fn track(&mut self, before: Obb, after: Obb, dragging: bool) {
        if before != after {
            self.pending.get_or_insert(before);
        }
        if !dragging {
            if let Some(start) = self.pending.take() {
                if start != after {
                    if self.undo.len() == 100 {
                        self.undo.remove(0);
                    }
                    self.undo.push(start);
                    self.redo.clear();
                }
            }
        }
    }
    fn change(&mut self, current: &mut Obb, redo: bool) {
        let (from, to) = if redo {
            (&mut self.redo, &mut self.undo)
        } else {
            (&mut self.undo, &mut self.redo)
        };
        if let Some(old) = from.pop() {
            self.replaying = true;
            to.push(std::mem::replace(current, old));
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Session {
    #[serde(default)]
    floor: Option<floor::Floor>,
    obb: Obb,
    preset: TrainPreset,
    factor: u32,
    target: [f32; 3],
    yaw: f32,
    pitch: f32,
    distance: f32,
    flip: bool,
    #[serde(default)]
    orthographic: bool,
    points: PathBuf,
    modified: u64,
}

fn modified(p: &Path) -> anyhow::Result<u64> {
    Ok(p.metadata()?
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)?
        .as_millis() as u64)
}

#[derive(Serialize, Deserialize)]
struct BuildInfo {
    #[serde(default)]
    report: Option<CaptureReport>,
    #[serde(default)]
    floor: Option<floor::Floor>,
    obb: Obb,
    ply_time: u64,
    sparse_time: u64,
}

fn matching_build(ply: &Path) -> Option<(PathBuf, BuildInfo)> {
    if ply.file_name()? != "point_cloud.ply" {
        return None;
    }
    let export = ply.parent()?;
    if export.file_name()? != "export" {
        return None;
    }
    let info: BuildInfo =
        serde_json::from_slice(&std::fs::read(ply.with_extension("build.json")).ok()?).ok()?;
    let points = resolve_points3d_path(&export.parent()?.join("sfm/undistorted/sparse"))?;
    if modified(ply).ok()? != info.ply_time || modified(&points).ok()? != info.sparse_time {
        return None;
    }
    Some((points, info))
}

#[derive(Deserialize, Serialize, Clone)]
pub(super) struct CaptureReport {
    pub views: Vec<ViewReport>,
    pub rejected: u64,
    pub cap: u64,
}

#[derive(Deserialize, Serialize, Clone)]
pub(super) struct ViewReport {
    pub name: String,
    pub flags: Vec<String>,
    pub sharpness: f64,
    pub clipped: f64,
}

impl Round3DSplatApp {
    pub(super) fn remember_build(&self, ply: &Path) -> anyhow::Result<()> {
        if let Some((points, obb)) = &self.studio.reference {
            let report = ply
                .parent()
                .and_then(Path::parent)
                .and_then(|r| std::fs::read(r.join("train/capture_quality.json")).ok())
                .and_then(|bytes| serde_json::from_slice(&bytes).ok());
            let info = BuildInfo {
                report,
                floor: self.studio.floor,
                obb: *obb,
                ply_time: modified(ply)?,
                sparse_time: modified(points)?,
            };
            std::fs::write(
                ply.with_extension("build.json"),
                serde_json::to_vec_pretty(&info)?,
            )?;
        }
        Ok(())
    }

    pub(super) fn recover_build(&mut self, ply: &Path) {
        let build = matching_build(ply);
        self.set_floor(
            build
                .as_ref()
                .and_then(|(_, b)| b.floor)
                .or_else(|| floor::Floor::from_header(ply)),
        );
        if self.studio.floor.is_some() {
            self.camera.yaw = std::f32::consts::FRAC_PI_2;
            self.camera.pitch = 0.16;
        }
        self.studio.report = build.as_ref().and_then(|(_, b)| b.report.clone());
        self.studio.reference = build.map(|(path, b)| (path, b.obb));
        if let Some((_, obb)) = self.studio.reference {
            self.crop.obb = obb;
            self.crop.obb_reset = obb;
        }
    }

    pub(super) fn save_selection(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.studio.original.is_none(),
            "Open the sparse preview before saving a training selection."
        );
        let root = self
            .preview_root
            .as_ref()
            .filter(|r| !r.as_os_str().is_empty())
            .ok_or_else(|| anyhow::anyhow!("Open a project preview first."))?;
        let points = resolve_points3d_path(&root.join("sfm/undistorted/sparse"))
            .ok_or_else(|| anyhow::anyhow!("Missing preview points."))?;
        let state = Session {
            floor: self.studio.floor,
            obb: self.crop.obb,
            preset: self.project.preset,
            factor: self.data_factor,
            target: self.camera.target.to_array(),
            yaw: self.camera.yaw,
            pitch: self.camera.pitch,
            distance: self.camera.distance,
            flip: self.camera.flip_up,
            orthographic: self.camera.orthographic,
            modified: modified(&points)?,
            points,
        };
        let tmp = root.join("selection.json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&state)?)?;
        std::fs::rename(tmp, root.join("selection.json"))?;
        self.studio.saved = true;
        Ok(())
    }

    pub(super) fn reuse_selection(&mut self, root: &Path) -> anyhow::Result<()> {
        let dir = root.join("sfm/undistorted");
        let saved = root.join("selection.json");
        let state = if saved.is_file() {
            let s: Session = serde_json::from_slice(&std::fs::read(saved)?)?;
            let points = resolve_points3d_path(&dir.join("sparse"));
            if points.as_ref() == Some(&s.points)
                && modified(&s.points)? == s.modified
                && s.obb.size.iter().all(|&n| n > 0.)
                && [1, 2, 4].contains(&s.factor)
                && s.distance > 0.
            {
                Some(s)
            } else {
                None
            }
        } else {
            None
        };
        self.load_sfm_preview_path(&dir)
            .map_err(anyhow::Error::msg)?;
        if let Some(s) = state {
            self.set_floor(s.floor);
            self.crop.obb = s.obb;
            self.project.preset = s.preset;
            self.data_factor = s.factor;
            self.camera.target = s.target.into();
            self.camera.yaw = s.yaw;
            self.camera.pitch = s.pitch;
            self.camera.distance = s.distance;
            self.camera.flip_up = s.flip;
            self.camera.orthographic = s.orthographic;
            self.studio.saved = true;
        }
        Ok(())
    }

    pub(super) fn focus_box(&mut self) {
        self.camera.target = self.crop.obb.center.into();
        let diameter = self.crop.obb.size.iter().map(|v| v * v).sum::<f32>().sqrt();
        self.camera.distance = (0.55 * diameter / (self.camera.fov_y_radians * 0.5).sin()).max(0.1);
    }

    pub(super) fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        ctx.input(|i| {
            use egui::Key;
            if i.key_pressed(Key::Space) {
                self.studio.hidden = !self.studio.hidden;
            }
            if i.key_pressed(Key::Escape) {
                self.studio.hidden = false;
            }
            if self.scene.is_none() || self.run_active() || self.ply_loading {
                return;
            }
            if i.key_pressed(Key::Num5) {
                self.camera.orthographic = !self.camera.orthographic;
            }
            for (key, front, back) in [
                (Key::Num1, ViewSnap::Front, ViewSnap::Back),
                (Key::Num3, ViewSnap::Right, ViewSnap::Left),
                (Key::Num7, ViewSnap::Top, ViewSnap::Bottom),
            ] {
                if i.key_pressed(key) {
                    self.camera.orthographic = true;
                    self.camera
                        .snap_view(if i.modifiers.command { back } else { front });
                }
            }
            if i.modifiers.command {
                if i.key_pressed(Key::Z) || i.key_pressed(Key::Y) {
                    self.studio.history.change(
                        &mut self.crop.obb,
                        i.modifiers.shift || i.key_pressed(Key::Y),
                    );
                    self.crop.show_wireframe = true;
                }
                if i.key_pressed(Key::S) && self.studio.original.is_none() {
                    if let Err(e) = self.save_selection() {
                        self.progress.set_error(e.to_string());
                    }
                }
                return;
            }
            if i.key_pressed(Key::F) {
                if self.crop.show_wireframe {
                    self.focus_box()
                } else {
                    self.reset_camera()
                }
            }
            for (key, mode) in [
                (Key::W, GizmoMode::Move),
                (Key::E, GizmoMode::Rotate),
                (Key::R, GizmoMode::Resize),
            ] {
                if i.key_pressed(key) {
                    self.gizmo_mode = mode;
                    self.crop.show_wireframe = true;
                    self.gizmo_drag = GizmoDrag::None;
                }
            }
        });
    }

    pub(super) fn history_buttons(&mut self, ui: &mut egui::Ui) {
        for (redo, label, enabled) in [
            (false, "Undo", !self.studio.history.undo.is_empty()),
            (true, "Redo", !self.studio.history.redo.is_empty()),
        ] {
            if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                self.studio.history.change(&mut self.crop.obb, redo);
                self.crop.show_wireframe = true;
            }
        }
    }

    pub(super) fn compare_version(&mut self, path: &Path) {
        if let Some(scene) = self.studio.alternate.take().filter(|s| s.source == path) {
            self.apply_loaded_scene(path.to_owned(), scene, false, true, false);
        } else {
            self.load_ply_path_opts(path, true, false);
        }
    }

    pub(super) fn start_cleanup(&mut self) {
        let Some(source) = self.studio.original.clone() else {
            return;
        };
        let reference = self.studio.reference.clone();
        let level = self.studio.strength;
        self.studio.cleaning = true;
        self.export_busy = true;
        let (tx, rx) = mpsc::channel();
        self.export_rx = Some(rx);
        self.progress.begin(RunStage::Exporting);
        std::thread::spawn(move || {
            let result = cleanup::clean(&source, reference, level).map_err(|e| e.to_string());
            let _ = tx.send(ExportMsg::Done(result));
        });
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drag_is_one_edit_and_new_edit_invalidates_redo() {
        let mut h = History::default();
        let a = Obb::default();
        let mut b = a;
        b.center[0] = 1.;
        let mut c = b;
        c.size[2] = 3.;
        h.track(a, b, true);
        h.track(b, c, true);
        h.track(c, c, false);
        let mut current = c;
        h.change(&mut current, false);
        assert_eq!(current, a);
        h.change(&mut current, true);
        assert_eq!(current, c);
        h.change(&mut current, false);
        h.track(a, b, false);
        assert!(h.redo.is_empty());
    }

    // Opt-in GPU integration check. Requires a scratch project containing only
    // a copy of sfm/undistorted. Never train over an existing result.
    #[test]
    #[ignore = "requires a scratch COLMAP project and CUDA"]
    fn studio_job() {
        let root =
            PathBuf::from(std::env::var_os("ROUND3DSPLAT_TEST_PROJECT").expect("test project"));
        assert!(!root.join("export").exists() && !root.join("selection.json").exists());
        let mut app = Round3DSplatApp::with_viewport(None);
        app.project_root = root.display().to_string();
        app.reuse_selection(&root).unwrap();
        let mut bbox = app.crop.obb;
        bbox.rotation_deg[0] = 12.;
        app.crop.obb = bbox;
        app.set_floor(Some(floor::Floor {
            anchor: bbox,
            face: 2,
            y_up: false,
        }));
        app.camera.orthographic = true;
        app.camera.yaw = 0.25;
        app.project.preset = TrainPreset::Fast;
        app.data_factor = 4;
        app.save_selection().unwrap();
        app.camera.yaw = 0.;
        app.crop.obb = Obb::default();
        app.reuse_selection(&root).unwrap();
        assert_eq!(app.crop.obb, bbox);
        assert_eq!(app.camera.yaw, 0.25);
        assert!(app.camera.orthographic && app.camera.grid.is_some());
        let ctx = egui::Context::default();
        let wait = |app: &mut Round3DSplatApp| {
            let start = Instant::now();
            while app.run_active() || app.ply_loading {
                assert!(start.elapsed().as_secs() < 900, "job timeout");
                app.poll_pipeline(&ctx);
                app.poll_ply_load(&ctx);
                app.poll_export(&ctx);
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            assert!(app.progress.error.is_none(), "{:?}", app.progress.error);
        };
        app.start_quality_in_box_from_ui();
        wait(&mut app);
        let original = app.studio.original.clone().unwrap();
        assert_eq!(matching_build(&original).unwrap().1.obb, bbox);
        assert!(original.with_extension("spz").is_file());
        assert!(app.camera.grid.is_some());
        assert!(app.studio.report.is_some());
        let count = app.scene.as_ref().unwrap().len();
        assert!(count > 0);
        app.start_cleanup();
        wait(&mut app);
        assert!(app.studio.cleaned.as_ref().unwrap().is_file());
        assert!(app.scene.as_ref().unwrap().len() <= count);
        let cleaned = app.studio.cleaned.clone().unwrap();
        let camera = app.camera.yaw;
        app.compare_version(&original);
        wait(&mut app);
        assert_eq!(app.scene.as_ref().unwrap().len(), count);
        app.compare_version(&cleaned);
        wait(&mut app);
        assert_eq!(app.scene.as_ref().unwrap().source, cleaned);
        assert_eq!(app.camera.yaw, camera);
        assert_eq!(app.studio.original, Some(original));
        println!(
            "Cleaned {} of {} splats retained",
            app.scene.unwrap().len(),
            count
        );
    }
}
