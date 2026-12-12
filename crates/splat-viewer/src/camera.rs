//! Orbit camera for the splat viewport.

use glam::{Mat4, Vec3};

/// Orbit camera state for the UI / GPU viewer.
#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    pub target: Vec3,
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
        if self.flip_up {
            -Vec3::Y
        } else {
            Vec3::Y
        }
    }

    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let y_sign = if self.flip_up { -1.0 } else { 1.0 };
        let offset = Vec3::new(
            self.distance * self.yaw.cos() * cp,
            y_sign * self.distance * self.pitch.sin(),
            self.distance * self.yaw.sin() * cp,
        );
        self.target + offset
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye(), self.target, self.up())
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = self.view_matrix();
        let proj = Mat4::perspective_rh(self.fov_y_radians, aspect.max(0.01), 0.05, 1.0e4);
        proj * view
    }

    /// Pixel focals for the 3DGS Jacobian (`fy = 0.5 * h / tan(fovy/2)`).
    ///
    /// For square pixels `fx == fy`; horizontal FOV is carried by the projection aspect.
    pub fn focal_px(&self, _width: f32, height: f32) -> (f32, f32) {
        let fy = 0.5 * height.max(1.0) / (self.fov_y_radians * 0.5).tan().max(1e-4);
        (fy, fy)
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * 0.01;
        self.pitch = (self.pitch + dy * 0.01).clamp(-1.4, 1.4);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let eye = self.eye();
        let forward = (self.target - eye).normalize_or_zero();
        let right = forward.cross(self.up()).normalize_or_zero();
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
