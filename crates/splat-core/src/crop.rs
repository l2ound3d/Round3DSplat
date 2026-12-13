//! AABB crop box + max-scale floater filter shared by viewer and export.

use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box in world space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for Aabb {
    fn default() -> Self {
        Self {
            min: [-1.0, -1.0, -1.0],
            max: [1.0, 1.0, 1.0],
        }
    }
}

impl Aabb {
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self {
            min: [min[0].min(max[0]), min[1].min(max[1]), min[2].min(max[2])],
            max: [min[0].max(max[0]), min[1].max(max[1]), min[2].max(max[2])],
        }
    }

    pub fn from_center_size(center: [f32; 3], size: [f32; 3]) -> Self {
        let half = [
            size[0].abs() * 0.5,
            size[1].abs() * 0.5,
            size[2].abs() * 0.5,
        ];
        Self::new(
            [
                center[0] - half[0],
                center[1] - half[1],
                center[2] - half[2],
            ],
            [
                center[0] + half[0],
                center[1] + half[1],
                center[2] + half[2],
            ],
        )
    }

    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    pub fn size(&self) -> [f32; 3] {
        [
            (self.max[0] - self.min[0]).max(0.0),
            (self.max[1] - self.min[1]).max(0.0),
            (self.max[2] - self.min[2]).max(0.0),
        ]
    }

    pub fn contains(&self, p: [f32; 3]) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
            && p[2] >= self.min[2]
            && p[2] <= self.max[2]
    }

    /// Flat `[min_x, min_y, min_z, max_x, max_y, max_z]` for CLI / worker JSON.
    pub fn to_flat6(self) -> [f32; 6] {
        [
            self.min[0],
            self.min[1],
            self.min[2],
            self.max[0],
            self.max[1],
            self.max[2],
        ]
    }

    pub fn from_flat6(v: [f32; 6]) -> Self {
        Self::new([v[0], v[1], v[2]], [v[3], v[4], v[5]])
    }

    /// Eight corners of the box (for camera projection / wireframe).
    pub fn corners(&self) -> [[f32; 3]; 8] {
        let (x0, y0, z0) = (self.min[0], self.min[1], self.min[2]);
        let (x1, y1, z1) = (self.max[0], self.max[1], self.max[2]);
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ]
    }

    /// Twelve line segments (24 endpoints) for a wireframe draw.
    pub fn edge_endpoints(&self) -> [[f32; 3]; 24] {
        let (x0, y0, z0) = (self.min[0], self.min[1], self.min[2]);
        let (x1, y1, z1) = (self.max[0], self.max[1], self.max[2]);
        let c = [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        // 12 edges × 2 endpoints
        [
            c[0], c[1], c[1], c[2], c[2], c[3], c[3], c[0], // bottom
            c[4], c[5], c[5], c[6], c[6], c[7], c[7], c[4], // top
            c[0], c[4], c[1], c[5], c[2], c[6], c[3], c[7], // verticals
        ]
    }
}

/// Minimum opacity used by robust percentile auto-fit (matches viewer frame).
pub const ROBUST_MIN_OPACITY: f32 = 0.05;

/// Crop + floater filter applied live in the viewport and at export time.
#[derive(Debug, Clone, PartialEq)]
pub struct CropFilter {
    pub crop_enabled: bool,
    pub show_wireframe: bool,
    pub aabb: Aabb,
    /// Snapshot used by Reset (filled on auto-fit / load).
    pub aabb_reset: Aabb,
    pub max_scale_enabled: bool,
    /// Cull when `max(scale_x, scale_y, scale_z)` (linear) exceeds this.
    pub max_scale: f32,
}

impl Default for CropFilter {
    fn default() -> Self {
        let aabb = Aabb::default();
        Self {
            crop_enabled: false,
            show_wireframe: false,
            aabb,
            aabb_reset: aabb,
            max_scale_enabled: false,
            max_scale: 1.0,
        }
    }
}

impl CropFilter {
    /// Whether any filter that removes Gaussians is active.
    pub fn culling_active(&self) -> bool {
        self.crop_enabled || self.max_scale_enabled
    }

    pub fn keeps(&self, position: [f32; 3], scale_linear: [f32; 3]) -> bool {
        if self.crop_enabled && !self.aabb.contains(position) {
            return false;
        }
        if self.max_scale_enabled {
            let m = scale_linear[0].max(scale_linear[1]).max(scale_linear[2]);
            if m > self.max_scale {
                return false;
            }
        }
        true
    }

    /// Keep count / total for HUD + export preview.
    pub fn count_kept(&self, positions: &[[f32; 3]], scales_linear: &[[f32; 3]]) -> (usize, usize) {
        let total = positions.len().min(scales_linear.len());
        let mut kept = 0usize;
        for i in 0..total {
            if self.keeps(positions[i], scales_linear[i]) {
                kept += 1;
            }
        }
        (kept, total)
    }

    pub fn reset_bounds(&mut self) {
        self.aabb = self.aabb_reset;
    }

    /// Auto-fit AABB from robust percentiles and remember it for Reset.
    pub fn auto_fit(&mut self, positions: &[[f32; 3]], opacities: &[f32], lo: f32, hi: f32) {
        let aabb = robust_aabb(positions, Some(opacities), lo, hi);
        self.aabb = aabb;
        self.aabb_reset = aabb;
    }
}

/// Floater-resistant AABB from per-axis percentiles (default 10–90%).
///
/// When `opacities` is provided, points with opacity ≤ [`ROBUST_MIN_OPACITY`]
/// are skipped (falls back to all positions if none remain).
pub fn robust_aabb(positions: &[[f32; 3]], opacities: Option<&[f32]>, lo: f32, hi: f32) -> Aabb {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new();
    for (i, p) in positions.iter().enumerate() {
        if let Some(ops) = opacities {
            if ops.get(i).copied().unwrap_or(0.0) <= ROBUST_MIN_OPACITY {
                continue;
            }
        }
        xs.push(p[0]);
        ys.push(p[1]);
        zs.push(p[2]);
    }
    if xs.is_empty() {
        for p in positions {
            xs.push(p[0]);
            ys.push(p[1]);
            zs.push(p[2]);
        }
    }
    if xs.is_empty() {
        return Aabb::default();
    }
    let x0 = percentile_sorted(&mut xs, lo);
    let x1 = percentile_sorted(&mut xs, hi);
    let y0 = percentile_sorted(&mut ys, lo);
    let y1 = percentile_sorted(&mut ys, hi);
    let z0 = percentile_sorted(&mut zs, lo);
    let z1 = percentile_sorted(&mut zs, hi);
    Aabb::new([x0, y0, z0], [x1, y1, z1])
}

fn percentile_sorted(values: &mut [f32], p: f32) -> f32 {
    debug_assert!(!values.is_empty());
    values.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n == 1 {
        return values[0];
    }
    let t = (p.clamp(0.0, 1.0) * (n - 1) as f32).clamp(0.0, (n - 1) as f32);
    let i = t.floor() as usize;
    let f = t - i as f32;
    if i + 1 >= n {
        values[n - 1]
    } else {
        values[i] * (1.0 - f) + values[i + 1] * f
    }
}

/// Linear scale from PLY log-scale components.
pub fn scale_linear_from_log(scales_log: [f32; 3]) -> [f32; 3] {
    [
        scales_log[0].exp(),
        scales_log[1].exp(),
        scales_log[2].exp(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aabb_center_size_roundtrip() {
        let a = Aabb::from_center_size([1.0, 2.0, 3.0], [4.0, 6.0, 8.0]);
        assert!((a.center()[0] - 1.0).abs() < 1e-5);
        assert!((a.size()[1] - 6.0).abs() < 1e-5);
        assert!(a.contains([1.0, 2.0, 3.0]));
        assert!(!a.contains([10.0, 2.0, 3.0]));
    }

    #[test]
    fn robust_aabb_ignores_distant_floaters() {
        let mut positions = Vec::new();
        let mut opacities = Vec::new();
        for i in 0..100 {
            let t = (i as f32) / 99.0;
            positions.push([t, t * 0.1, -t * 0.2]);
            opacities.push(0.8);
        }
        positions.push([500.0, 500.0, 500.0]);
        opacities.push(0.9);
        positions.push([-200.0, 0.0, 0.0]);
        opacities.push(0.01);

        let aabb = robust_aabb(&positions, Some(&opacities), 0.10, 0.90);
        let c = aabb.center();
        assert!(c[0].abs() < 2.0 && c[1].abs() < 2.0 && c[2].abs() < 2.0);
        let size = aabb.size();
        assert!(size[0] < 5.0 && size[1] < 5.0 && size[2] < 5.0);
    }

    #[test]
    fn crop_and_max_scale_filter() {
        let mut f = CropFilter {
            crop_enabled: true,
            aabb: Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
            aabb_reset: Aabb::default(),
            show_wireframe: true,
            max_scale_enabled: true,
            max_scale: 0.5,
        };
        assert!(f.keeps([0.0, 0.0, 0.0], [0.1, 0.1, 0.1]));
        assert!(!f.keeps([2.0, 0.0, 0.0], [0.1, 0.1, 0.1]));
        assert!(!f.keeps([0.0, 0.0, 0.0], [0.1, 0.8, 0.1]));

        let positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let scales = [[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.9, 0.1, 0.1]];
        let (kept, total) = f.count_kept(&positions, &scales);
        assert_eq!(total, 3);
        assert_eq!(kept, 1);

        f.reset_bounds();
        assert_eq!(f.aabb, f.aabb_reset);
    }

    #[test]
    fn scale_linear_from_log_exp() {
        let lin = scale_linear_from_log([0.0, (2.0f32).ln(), (0.5f32).ln()]);
        assert!((lin[0] - 1.0).abs() < 1e-5);
        assert!((lin[1] - 2.0).abs() < 1e-5);
        assert!((lin[2] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn edge_endpoints_has_twelve_segments() {
        let a = Aabb::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        assert_eq!(a.edge_endpoints().len(), 24);
    }

    #[test]
    fn flat6_roundtrip_and_corners() {
        let a = Aabb::from_flat6([-1.0, -2.0, -3.0, 4.0, 5.0, 6.0]);
        assert_eq!(a.to_flat6(), [-1.0, -2.0, -3.0, 4.0, 5.0, 6.0]);
        assert_eq!(a.corners().len(), 8);
        assert!(a.contains([0.0, 0.0, 0.0]));
        assert!(!a.contains([-2.0, 0.0, 0.0]));
    }
}
