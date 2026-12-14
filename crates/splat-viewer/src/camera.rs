//! Orbit camera for the splat viewport.

use glam::{Mat4, Vec3};

/// Named cardinal orbit snaps used by the orientation widget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewSnap {
    Front,
    Back,
    Left,
    Right,
    Top,
    Bottom,
}

/// Orbit camera state for the UI / GPU viewer.
#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub orthographic: bool,
    /// Grid-to-reconstruction rotation and origin. Keep picking and training in source coordinates.
    pub grid: Option<(glam::Quat, Vec3)>,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_radians: f32,
    /// When true, world up is `-Y` (common COLMAP / OpenCV convention flip).
    pub flip_up: bool,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            orthographic: false,
            grid: None,
            yaw: 0.6,
            pitch: 0.35,
            distance: 3.0,
            fov_y_radians: 60f32.to_radians(),
            // COLMAP / OpenCV convention: Flip-Y on by default.
            flip_up: true,
        }
    }
}

impl OrbitCamera {
    /// Restore yaw/pitch/distance/target from scene bounds; keeps `flip_up`.
    pub fn reset_view(&mut self, center: Vec3, radius: f32) {
        self.frame_bounds(center, radius);
    }

    pub fn up(&self) -> Vec3 {
        if let Some((q, _)) = self.grid {
            q * Vec3::Y
        } else if self.flip_up {
            -Vec3::Y
        } else {
            Vec3::Y
        }
    }

    pub fn eye(&self) -> Vec3 {
        let cp = if self.pitch.abs() >= std::f32::consts::FRAC_PI_2 {
            0.
        } else {
            self.pitch.cos()
        };
        let distance = self.distance + if self.orthographic { 100. } else { 0. };
        let y_sign = if self.grid.is_none() && self.flip_up {
            -1.0
        } else {
            1.0
        };
        let offset = Vec3::new(
            distance * self.yaw.cos() * cp,
            y_sign * distance * self.pitch.sin(),
            distance * self.yaw.sin() * cp,
        );
        self.target + self.grid.map_or(offset, |(q, _)| q * offset)
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye(), self.target, self.view_up())
    }

    pub fn view_up(&self) -> Vec3 {
        if self.pitch.abs() >= std::f32::consts::FRAC_PI_2 {
            let v = -self.pitch.signum() * Vec3::Z;
            self.grid.map_or(v, |(q, _)| q * v)
        } else {
            self.up()
        }
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = self.view_matrix();
        if self.orthographic {
            let h = self.distance * (self.fov_y_radians * 0.5).tan();
            let w = h * aspect.max(0.01);
            return Mat4::orthographic_rh(-w, w, -h, h, 0.05, 1.0e4) * view;
        }
        let proj = Mat4::perspective_rh(self.fov_y_radians, aspect.max(0.01), 0.05, 1.0e4);
        proj * view
    }

    /// Pixel focals for the 3DGS Jacobian (`fy = 0.5 * h / tan(fovy/2)`).
    ///
    /// For square pixels `fx == fy`; horizontal FOV is carried by the projection aspect.
    pub fn focal_px(&self, _width: f32, height: f32) -> (f32, f32) {
        let fy = 0.5 * height.max(1.0) / (self.fov_y_radians * 0.5).tan().max(1e-4);
        let scale = if self.orthographic {
            fy / self.distance
        } else {
            fy
        };
        (scale, scale)
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * 0.01;
        self.pitch = (self.pitch + dy * 0.01).clamp(-1.4, 1.4);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let eye = self.eye();
        let forward = (self.target - eye).normalize_or_zero();
        let right = forward.cross(self.view_up()).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let scale = self.distance * 0.0025;
        self.target += right * (-dx * scale) + up * (dy * scale);
    }

    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance * (1.0 - delta * 0.1)).clamp(0.15, 500.0);
    }

    pub fn frame_bounds(&mut self, center: Vec3, radius: f32) {
        self.target = center;
        self.distance = (radius * 2.5).max(0.75);
        self.pitch = 0.35;
        self.yaw = 0.6;
    }

    /// Snap yaw/pitch to a cardinal view; keeps target + distance + `flip_up`.
    ///
    /// Top/Bottom place the eye on the **world-up / world-down** side.
    /// With `flip_up`, world up is −Y, so Top sits at lower world Y.
    /// Pitch sign is always the same: `eye.y = target.y + y_sign * dist * sin(pitch)`
    /// with `y_sign = flip_up ? -1 : +1`, so +pitch moves the eye along world-up.
    pub fn snap_view(&mut self, snap: ViewSnap) {
        const TOP: f32 = std::f32::consts::FRAC_PI_2;
        match snap {
            ViewSnap::Front => {
                self.yaw = std::f32::consts::FRAC_PI_2;
                self.pitch = 0.0;
            }
            ViewSnap::Back => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 0.0;
            }
            ViewSnap::Right => {
                self.yaw = 0.0;
                self.pitch = 0.0;
            }
            ViewSnap::Left => {
                self.yaw = std::f32::consts::PI;
                self.pitch = 0.0;
            }
            ViewSnap::Top => {
                self.yaw = std::f32::consts::FRAC_PI_2;
                // +pitch → eye along world-up for both flip conventions.
                self.pitch = TOP;
            }
            ViewSnap::Bottom => {
                self.yaw = std::f32::consts::FRAC_PI_2;
                self.pitch = -TOP;
            }
        }
    }

    /// World → NDC (`x,y` in `[-1,1]`, `z` depth). `None` if behind / non-finite.
    pub fn world_to_ndc(&self, world: [f32; 3], aspect: f32) -> Option<[f32; 3]> {
        let clip = self.view_proj(aspect) * glam::Vec4::new(world[0], world[1], world[2], 1.0);
        if clip.w.abs() < 1e-8 || !clip.w.is_finite() {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if !ndc.x.is_finite() || !ndc.y.is_finite() || !ndc.z.is_finite() {
            return None;
        }
        Some([ndc.x, ndc.y, ndc.z])
    }

    /// Picking ray from the perspective eye or the orthographic near plane.
    pub fn screen_ray(
        &self,
        screen: [f32; 2],
        viewport_min: [f32; 2],
        viewport_size: [f32; 2],
    ) -> ([f32; 3], [f32; 3]) {
        let w = viewport_size[0].max(1.0);
        let h = viewport_size[1].max(1.0);
        let aspect = w / h;
        let ndc_x = ((screen[0] - viewport_min[0]) / w) * 2.0 - 1.0;
        // egui y grows downward; NDC y grows upward.
        let ndc_y = 1.0 - ((screen[1] - viewport_min[1]) / h) * 2.0;
        let inv = self.view_proj(aspect).inverse();
        let near_h = inv * glam::Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near = near_h.truncate() / near_h.w.max(1e-8);
        let far = far_h.truncate() / far_h.w.max(1e-8);
        let dir = (far - near).normalize_or_zero();
        let eye = if self.orthographic { near } else { self.eye() };
        ([eye.x, eye.y, eye.z], [dir.x, dir.y, dir.z])
    }
}

#[cfg(test)]
mod tests {
    use super::{OrbitCamera, ViewSnap};
    use glam::Vec3;

    #[test]
    fn exact_views_have_parallel_picking_rays_and_constant_scale() {
        let mut cam = OrbitCamera {
            orthographic: true,
            grid: Some((glam::Quat::from_rotation_z(0.48), Vec3::ZERO)),
            ..Default::default()
        };
        for snap in [
            ViewSnap::Front,
            ViewSnap::Back,
            ViewSnap::Left,
            ViewSnap::Right,
            ViewSnap::Top,
            ViewSnap::Bottom,
        ] {
            cam.snap_view(snap);
            let ray = |x| cam.screen_ray([x, 400.], [0.; 2], [800.; 2]);
            let (o, d) = ray(200.);
            let (p, e) = ray(600.);
            assert!(Vec3::from(d).dot(Vec3::from(e)) > 0.99999);
            assert!(Vec3::from(o).distance(Vec3::from(p)) > 0.5);
            for depth in [30., 150.] {
                let world = Vec3::from(o) + Vec3::from(d) * depth;
                let ndc = cam.world_to_ndc(world.to_array(), 1.).unwrap();
                assert!((ndc[0] + 0.5).abs() < 1e-4 && ndc[1].abs() < 1e-4);
            }
        }
    }

    #[test]
    fn flip_up_defaults_on() {
        assert!(OrbitCamera::default().flip_up);
    }

    #[test]
    fn reset_view_preserves_flip_up() {
        let mut cam = OrbitCamera {
            flip_up: false,
            ..Default::default()
        };
        cam.orbit(10.0, 5.0);
        cam.reset_view(Vec3::new(1.0, 2.0, 3.0), 4.0);
        assert!(!cam.flip_up);
        assert_eq!(cam.target, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn snap_view_sets_cardinals() {
        let mut cam = OrbitCamera::default();
        cam.snap_view(ViewSnap::Front);
        assert!((cam.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        assert!(cam.pitch.abs() < 1e-5);
        cam.snap_view(ViewSnap::Right);
        assert!(cam.yaw.abs() < 1e-5);
        cam.snap_view(ViewSnap::Top);
        assert!(cam.pitch.abs() > 1.0);
    }

    #[test]
    fn snap_top_bottom_respect_world_y() {
        let mut cam = OrbitCamera {
            target: Vec3::ZERO,
            orthographic: false,
            grid: None,
            distance: 10.0,
            flip_up: true,
            ..Default::default()
        };
        // flip_up: world up = −Y → Top sits at lower world Y.
        cam.snap_view(ViewSnap::Top);
        assert!(
            cam.eye().y < cam.target.y,
            "flip_up Top should be on −Y side, eye.y={}",
            cam.eye().y
        );
        cam.snap_view(ViewSnap::Bottom);
        assert!(
            cam.eye().y > cam.target.y,
            "flip_up Bottom should be on +Y side, eye.y={}",
            cam.eye().y
        );

        cam.flip_up = false;
        cam.snap_view(ViewSnap::Top);
        assert!(
            cam.eye().y > cam.target.y,
            "+Y-up Top should be on +Y side, eye.y={}",
            cam.eye().y
        );
        cam.snap_view(ViewSnap::Bottom);
        assert!(
            cam.eye().y < cam.target.y,
            "+Y-up Bottom should be on −Y side, eye.y={}",
            cam.eye().y
        );
    }
}
