//! AABB + oriented crop box (OBB) shared by viewer, export, and workers.
//!
//! # Euler convention (yaw / pitch / roll)
//!
//! `Obb::rotation_deg` is `[yaw, pitch, roll]` in **degrees**.
//! World transform uses column vectors:
//!
//! ```text
//! p_world = R * p_local + center
//! R = Ry(yaw) * Rx(pitch) * Rz(roll)
//! ```
//!
//! Right-handed axes; positive angles are counter-clockwise looking along the
//! axis toward the origin. When `rotation_deg == [0, 0, 0]`, `R = I` and the
//! box is identical to the AABB `center ± size/2`.
//!
//! Containment: `abs(R^T * (p - center)) <= size/2` (inclusive).

use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box in world space (legacy CLI `--crop-aabb`).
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
        Obb::from_aabb(*self).edge_endpoints()
    }

    /// Convert to a zero-rotation OBB (identical geometry).
    pub fn to_obb(self) -> Obb {
        Obb::from_aabb(self)
    }
}

/// Oriented bounding box: center, full-size extents, Euler yaw/pitch/roll degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Obb {
    pub center: [f32; 3],
    pub size: [f32; 3],
    /// `[yaw, pitch, roll]` degrees — see module docs for `R = Ry * Rx * Rz`.
    pub rotation_deg: [f32; 3],
}

impl Default for Obb {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0, 0.0],
            size: [2.0, 2.0, 2.0],
            rotation_deg: [0.0, 0.0, 0.0],
        }
    }
}

impl Obb {
    pub fn new(center: [f32; 3], size: [f32; 3], rotation_deg: [f32; 3]) -> Self {
        Self {
            center,
            size: [size[0].abs(), size[1].abs(), size[2].abs()],
            rotation_deg,
        }
    }

    pub fn from_aabb(aabb: Aabb) -> Self {
        Self::new(aabb.center(), aabb.size(), [0.0, 0.0, 0.0])
    }

    /// Flat `[cx,cy,cz, sx,sy,sz, yaw,pitch,roll]` for CLI `--crop-obb`.
    pub fn to_flat9(self) -> [f32; 9] {
        [
            self.center[0],
            self.center[1],
            self.center[2],
            self.size[0],
            self.size[1],
            self.size[2],
            self.rotation_deg[0],
            self.rotation_deg[1],
            self.rotation_deg[2],
        ]
    }

    pub fn from_flat9(v: [f32; 9]) -> Self {
        Self::new([v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]])
    }

    /// When rotation is zero, the equivalent AABB; otherwise `None`.
    pub fn as_aabb_aligned(&self) -> Option<Aabb> {
        if self.rotation_deg.iter().all(|a| a.abs() < 1e-6) {
            Some(Aabb::from_center_size(self.center, self.size))
        } else {
            None
        }
    }

    /// Degrees → radians helper.
    fn deg_to_rad(d: f32) -> f32 {
        d * (std::f32::consts::PI / 180.0)
    }

    /// `R = Ry(yaw) * Rx(pitch) * Rz(roll)` as row-major 3×3 (`R[row][col]`).
    pub fn rotation_matrix(&self) -> [[f32; 3]; 3] {
        rotation_matrix_ypr(
            self.rotation_deg[0],
            self.rotation_deg[1],
            self.rotation_deg[2],
        )
    }

    /// Local half-extents.
    pub fn half_size(&self) -> [f32; 3] {
        [self.size[0] * 0.5, self.size[1] * 0.5, self.size[2] * 0.5]
    }

    /// `abs(R^T * (p - center)) <= size/2` (inclusive).
    ///
    /// Prefer [`Self::contains_with_rotation`] in hot loops — this recomputes `R`.
    pub fn contains(&self, p: [f32; 3]) -> bool {
        self.contains_with_rotation(p, &self.rotation_matrix())
    }

    /// Like [`Self::contains`] with a precomputed [`Self::rotation_matrix`].
    pub fn contains_with_rotation(&self, p: [f32; 3], r: &[[f32; 3]; 3]) -> bool {
        let d = [
            p[0] - self.center[0],
            p[1] - self.center[1],
            p[2] - self.center[2],
        ];
        // local = R^T * d
        let local = [
            r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2],
            r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2],
            r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2],
        ];
        let h = self.half_size();
        local[0].abs() <= h[0] && local[1].abs() <= h[1] && local[2].abs() <= h[2]
    }

    /// Eight corners in world space (local ±half mapped by R).
    pub fn corners(&self) -> [[f32; 3]; 8] {
        let r = self.rotation_matrix();
        let h = self.half_size();
        let locals = [
            [-h[0], -h[1], -h[2]],
            [h[0], -h[1], -h[2]],
            [h[0], h[1], -h[2]],
            [-h[0], h[1], -h[2]],
            [-h[0], -h[1], h[2]],
            [h[0], -h[1], h[2]],
            [h[0], h[1], h[2]],
            [-h[0], h[1], h[2]],
        ];
        let mut out = [[0.0f32; 3]; 8];
        for (i, loc) in locals.iter().enumerate() {
            out[i] = [
                r[0][0] * loc[0] + r[0][1] * loc[1] + r[0][2] * loc[2] + self.center[0],
                r[1][0] * loc[0] + r[1][1] * loc[1] + r[1][2] * loc[2] + self.center[1],
                r[2][0] * loc[0] + r[2][1] * loc[1] + r[2][2] * loc[2] + self.center[2],
            ];
        }
        out
    }

    /// Twelve edges × 2 endpoints (24 positions) for wireframe.
    pub fn edge_endpoints(&self) -> [[f32; 3]; 24] {
        let c = self.corners();
        [
            c[0], c[1], c[1], c[2], c[2], c[3], c[3], c[0], // bottom
            c[4], c[5], c[5], c[6], c[6], c[7], c[7], c[4], // top
            c[0], c[4], c[1], c[5], c[2], c[6], c[3], c[7], // verticals
        ]
    }

    /// Face index → local axis (`0=X, 1=Y, 2=Z`) and outward sign (`+1` / `-1`).
    pub fn face_axis_sign(face: usize) -> (usize, f32) {
        let axis = face / 2;
        let sign = if face % 2 == 0 { 1.0 } else { -1.0 };
        (axis, sign)
    }

    /// World-space center of face `0=+X … 5=-Z`.
    pub fn face_center(&self, face: usize) -> [f32; 3] {
        let (axis, sign) = Self::face_axis_sign(face);
        let h = self.half_size();
        let mut local = [0.0f32; 3];
        local[axis] = sign * h[axis];
        let r = self.rotation_matrix();
        [
            r[0][0] * local[0] + r[0][1] * local[1] + r[0][2] * local[2] + self.center[0],
            r[1][0] * local[0] + r[1][1] * local[1] + r[1][2] * local[2] + self.center[1],
            r[2][0] * local[0] + r[2][1] * local[1] + r[2][2] * local[2] + self.center[2],
        ]
    }

    /// Unit outward face normal in world space (`0=+X … 5=-Z`).
    pub fn face_normal(&self, face: usize) -> [f32; 3] {
        let (axis, sign) = Self::face_axis_sign(face);
        let r = self.rotation_matrix();
        // Column `axis` of R is the local-axis direction in world.
        let n = [r[0][axis] * sign, r[1][axis] * sign, r[2][axis] * sign];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-8);
        [n[0] / len, n[1] / len, n[2] / len]
    }

    /// RGB for face handles: Apple axis colors X#FF453A Y#30D158 Z#0A84FF.
    pub fn face_rgb(face: usize) -> [f32; 3] {
        match face / 2 {
            0 => [1.0, 0.271, 0.227],   // #FF453A
            1 => [0.188, 0.820, 0.345], // #30D158
            _ => [0.039, 0.518, 1.0],   // #0A84FF
        }
    }

    /// Four corner indices (into [`Self::corners`]) for face `0=+X … 5=-Z`.
    pub fn face_corner_indices(face: usize) -> [usize; 4] {
        // corners: 0(--),1(+-),2(++),3(-+) on z-, 4..7 on z+
        match face {
            0 => [1, 2, 6, 5], // +X
            1 => [0, 3, 7, 4], // -X
            2 => [3, 2, 6, 7], // +Y
            3 => [0, 1, 5, 4], // -Y
            4 => [4, 5, 6, 7], // +Z
            _ => [0, 1, 2, 3], // -Z
        }
    }

    /// Drag a face along its outward normal; opposite face stays fixed.
    ///
    /// `delta_along_normal` is world displacement along [`Self::face_normal`].
    /// Size is clamped to at least [`FACE_MIN_SIZE`] per axis.
    pub fn drag_face(&mut self, face: usize, delta_along_normal: f32) {
        let (axis, _) = Self::face_axis_sign(face);
        let new_size = (self.size[axis] + delta_along_normal).max(FACE_MIN_SIZE);
        let applied = new_size - self.size[axis];
        if applied.abs() < 1e-12 {
            return;
        }
        self.size[axis] = new_size;
        let n = self.face_normal(face);
        self.center[0] += n[0] * applied * 0.5;
        self.center[1] += n[1] * applied * 0.5;
        self.center[2] += n[2] * applied * 0.5;
    }

    /// Ring radius for rotate gizmos: `0.6 * max(size)`.
    pub fn ring_radius(&self) -> f32 {
        0.6 * self.size[0].max(self.size[1]).max(self.size[2])
    }

    /// World unit axis for ring `0=Pitch/X, 1=Yaw/Y, 2=Roll/Z`.
    pub fn ring_axis_world(&self, axis: usize) -> [f32; 3] {
        let r = self.rotation_matrix();
        let a = axis.min(2);
        let n = [r[0][a], r[1][a], r[2][a]];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-8);
        [n[0] / len, n[1] / len, n[2] / len]
    }

    /// Sample a closed ring polyline in the plane of `axis` (Pitch/Yaw/Roll).
    pub fn ring_polyline(&self, axis: usize, segments: usize) -> Vec<[f32; 3]> {
        let segments = segments.max(8);
        let n = self.ring_axis_world(axis);
        let (u, v) = orthonormal_basis(n);
        let radius = self.ring_radius();
        let mut pts = Vec::with_capacity(segments + 1);
        for i in 0..=segments {
            let t = std::f32::consts::TAU * (i as f32) / (segments as f32);
            let (c, s) = (t.cos(), t.sin());
            pts.push([
                self.center[0] + radius * (u[0] * c + v[0] * s),
                self.center[1] + radius * (u[1] * c + v[1] * s),
                self.center[2] + radius * (u[2] * c + v[2] * s),
            ]);
        }
        pts
    }
}

/// Minimum OBB size along any axis when resizing faces.
pub const FACE_MIN_SIZE: f32 = 0.05;

/// Build an orthonormal pair `(u, v)` spanning the plane with normal `n`.
pub fn orthonormal_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let abs_x = n[0].abs();
    let abs_y = n[1].abs();
    let abs_z = n[2].abs();
    let helper = if abs_x <= abs_y && abs_x <= abs_z {
        [1.0, 0.0, 0.0]
    } else if abs_y <= abs_z {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let u = normalize3(cross3(n, helper));
    let v = normalize3(cross3(n, u));
    (u, v)
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// Ray–plane intersection. Returns world point when the ray hits the plane.
pub fn ray_plane_intersect(
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    plane_p: [f32; 3],
    plane_n: [f32; 3],
) -> Option<[f32; 3]> {
    let denom = dot3(plane_n, ray_d);
    if denom.abs() < 1e-8 {
        return None;
    }
    let t = dot3(plane_n, sub3(plane_p, ray_o)) / denom;
    if !t.is_finite() {
        return None;
    }
    Some([
        ray_o[0] + ray_d[0] * t,
        ray_o[1] + ray_d[1] * t,
        ray_o[2] + ray_d[2] * t,
    ])
}

/// Closest points between two skew lines; returns `(t_ray, t_axis)` parameters.
///
/// `axis_d` / `ray_d` should be unit-length. Returns `None` when parallel.
pub fn closest_ray_axis_params(
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    axis_o: [f32; 3],
    axis_d: [f32; 3],
) -> Option<(f32, f32)> {
    let w0 = sub3(ray_o, axis_o);
    let a = dot3(ray_d, ray_d);
    let b = dot3(ray_d, axis_d);
    let c = dot3(axis_d, axis_d);
    let d = dot3(ray_d, w0);
    let e = dot3(axis_d, w0);
    let denom = a * c - b * b;
    if denom.abs() < 1e-10 {
        return None;
    }
    let t_ray = (b * e - c * d) / denom;
    let t_axis = (a * e - b * d) / denom;
    if !t_ray.is_finite() || !t_axis.is_finite() {
        return None;
    }
    Some((t_ray, t_axis))
}

/// Signed angle (radians) of `point` around `axis_n` in the plane through `center`.
///
/// Returns `0.0` (never NaN) when the projected vector is degenerate.
pub fn ring_angle_rad(center: [f32; 3], axis_n: [f32; 3], point: [f32; 3]) -> f32 {
    let (u, v) = orthonormal_basis(axis_n);
    let d = sub3(point, center);
    let x = dot3(d, u);
    let y = dot3(d, v);
    if !x.is_finite() || !y.is_finite() || (x * x + y * y) < 1e-16 {
        return 0.0;
    }
    let a = y.atan2(x);
    if a.is_finite() {
        a
    } else {
        0.0
    }
}

/// Shortest signed delta from `from` to `to` in radians (no NaN).
pub fn angle_delta_rad(from: f32, to: f32) -> f32 {
    if !from.is_finite() || !to.is_finite() {
        return 0.0;
    }
    let mut d = to - from;
    while d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    }
    while d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    if d.is_finite() {
        d
    } else {
        0.0
    }
}

/// Shared Rust/Python matrix: `R = Ry(yaw) * Rx(pitch) * Rz(roll)` (degrees).
pub fn rotation_matrix_ypr(yaw_deg: f32, pitch_deg: f32, roll_deg: f32) -> [[f32; 3]; 3] {
    let y = Obb::deg_to_rad(yaw_deg);
    let p = Obb::deg_to_rad(pitch_deg);
    let r = Obb::deg_to_rad(roll_deg);
    let (cy, sy) = (y.cos(), y.sin());
    let (cp, sp) = (p.cos(), p.sin());
    let (cr, sr) = (r.cos(), r.sin());

    // Ry
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    // Rx
    let rx = [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]];
    // Rz
    let rz = [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]];

    mat3_mul(ry, mat3_mul(rx, rz))
}

fn mat3_mul(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Rodrigues axis–angle matrix (right-handed, column vectors).
pub fn rotation_matrix_axis_angle(axis: [f32; 3], angle_rad: f32) -> [[f32; 3]; 3] {
    let k = normalize3(axis);
    let (c, s) = (angle_rad.cos(), angle_rad.sin());
    let t = 1.0 - c;
    let (x, y, z) = (k[0], k[1], k[2]);
    [
        [t * x * x + c, t * x * y - z * s, t * x * z + y * s],
        [t * x * y + z * s, t * y * y + c, t * y * z - x * s],
        [t * x * z - y * s, t * y * z + x * s, t * z * z + c],
    ]
}

/// Decompose `R = Ry(yaw) * Rx(pitch) * Rz(roll)` into degrees `[yaw, pitch, roll]`.
pub fn euler_ypr_deg_from_matrix(r: [[f32; 3]; 3]) -> [f32; 3] {
    // R[1][2] = -sin(pitch)
    let sp = (-r[1][2]).clamp(-1.0, 1.0);
    let pitch = sp.asin();
    let cp = pitch.cos();
    let (yaw, roll) = if cp.abs() > 1e-6 {
        (r[0][2].atan2(r[2][2]), r[1][0].atan2(r[1][1]))
    } else {
        // Gimbal lock: fold into yaw, zero roll.
        ((-r[2][0]).atan2(r[0][0]), 0.0)
    };
    [yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees()]
}

/// Rotate an OBB whose start Euler is `start_rotation_deg` by `dtheta_rad` about a
/// **frozen** world axis: `R_new = R_axis(dθ) * R_start`, then re-decompose to YPR.
pub fn rotation_deg_after_world_axis_drag(
    start_rotation_deg: [f32; 3],
    start_axis_world: [f32; 3],
    dtheta_rad: f32,
) -> [f32; 3] {
    let r_start = rotation_matrix_ypr(
        start_rotation_deg[0],
        start_rotation_deg[1],
        start_rotation_deg[2],
    );
    let r_delta = rotation_matrix_axis_angle(start_axis_world, dtheta_rad);
    let r_new = mat3_mul(r_delta, r_start);
    euler_ypr_deg_from_matrix(r_new)
}

/// Apply Rodrigues `R_axis(θ)` to a vector.
pub fn rotate_vec_axis_angle(v: [f32; 3], axis: [f32; 3], angle_rad: f32) -> [f32; 3] {
    let r = rotation_matrix_axis_angle(axis, angle_rad);
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

/// Minimum opacity used by robust percentile auto-fit (matches viewer frame).
pub const ROBUST_MIN_OPACITY: f32 = 0.05;

/// Default max linear scale as a fraction of the crop box's minimum full extent.
///
/// Object-centric captures use ~`0.08 * min(sx,sy,sz)` so sky/floater streaks
/// (often >> box size) are culled while object Gaussians remain.
pub const EXTENT_MAX_SCALE_FRAC: f32 = 0.08;

/// How many σ past the OBB a mean may sit before extent cull rejects it.
pub const EXTENT_SIGMA_PAST_OBB: f32 = 3.0;

/// `EXTENT_MAX_SCALE_FRAC * min(size)` (floored away from zero).
pub fn extent_max_scale_for_size(size: [f32; 3]) -> f32 {
    let min_dim = size[0].min(size[1]).min(size[2]).max(1e-6);
    EXTENT_MAX_SCALE_FRAC * min_dim
}

/// Crop + floater filter applied live in the viewport and at export time.
#[derive(Debug, Clone, PartialEq)]
pub struct CropFilter {
    pub crop_enabled: bool,
    pub show_wireframe: bool,
    pub obb: Obb,
    /// Snapshot used by Reset (filled on auto-fit / load).
    pub obb_reset: Obb,
    /// Optional max-scale cull (default off — enable with crop or UI toggle).
    pub max_scale_enabled: bool,
    /// Cull when `max(scale_x, scale_y, scale_z)` (linear) exceeds this.
    /// Synced from the OBB via [`Self::sync_extent_max_scale`] on auto-fit.
    pub max_scale: f32,
}

impl Default for CropFilter {
    fn default() -> Self {
        let obb = Obb::default();
        Self {
            crop_enabled: false,
            show_wireframe: false,
            obb,
            obb_reset: obb,
            max_scale_enabled: false,
            max_scale: extent_max_scale_for_size(obb.size),
        }
    }
}

impl CropFilter {
    /// Whether any filter that removes Gaussians is active.
    pub fn culling_active(&self) -> bool {
        self.crop_enabled || self.max_scale_enabled
    }

    /// Set `max_scale` from [`extent_max_scale_for_size`] of the current OBB.
    pub fn sync_extent_max_scale(&mut self) {
        self.max_scale = extent_max_scale_for_size(self.obb.size);
    }

    /// True when the mean lies more than `EXTENT_SIGMA_PAST_OBB * sigma` outside the OBB.
    ///
    /// Prefer [`Self::is_3sigma_past_obb_with_rotation`] in hot loops.
    pub fn is_3sigma_past_obb(&self, position: [f32; 3], sigma: f32) -> bool {
        self.is_3sigma_past_obb_with_rotation(position, sigma, &self.obb.rotation_matrix())
    }

    /// Like [`Self::is_3sigma_past_obb`] with a precomputed OBB rotation matrix.
    pub fn is_3sigma_past_obb_with_rotation(
        &self,
        position: [f32; 3],
        sigma: f32,
        r: &[[f32; 3]; 3],
    ) -> bool {
        if sigma <= 1e-12 {
            return !self.obb.contains_with_rotation(position, r);
        }
        let d = [
            position[0] - self.obb.center[0],
            position[1] - self.obb.center[1],
            position[2] - self.obb.center[2],
        ];
        let local = [
            r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2],
            r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2],
            r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2],
        ];
        let h = self.obb.half_size();
        let excess = [
            (local[0].abs() - h[0]).max(0.0),
            (local[1].abs() - h[1]).max(0.0),
            (local[2].abs() - h[2]).max(0.0),
        ];
        let dist = (excess[0] * excess[0] + excess[1] * excess[1] + excess[2] * excess[2]).sqrt();
        dist > EXTENT_SIGMA_PAST_OBB * sigma
    }

    pub fn keeps(&self, position: [f32; 3], scale_linear: [f32; 3]) -> bool {
        self.keeps_with_rotation(position, scale_linear, &self.obb.rotation_matrix())
    }

    /// Like [`Self::keeps`] with a precomputed OBB rotation (one `sin/cos` set per crop update).
    pub fn keeps_with_rotation(
        &self,
        position: [f32; 3],
        scale_linear: [f32; 3],
        r: &[[f32; 3]; 3],
    ) -> bool {
        if self.crop_enabled && !self.obb.contains_with_rotation(position, r) {
            return false;
        }
        // Giant-scale / 3σ-past cull only when crop is enabled (object export path).
        if self.crop_enabled && self.max_scale_enabled {
            let m = scale_linear[0].max(scale_linear[1]).max(scale_linear[2]);
            let limit = if self.max_scale > 0.0 {
                self.max_scale
            } else {
                extent_max_scale_for_size(self.obb.size)
            };
            if m > limit {
                return false;
            }
            if self.is_3sigma_past_obb_with_rotation(position, m, r) {
                return false;
            }
        } else if self.max_scale_enabled && !self.crop_enabled {
            // Standalone floater slider (no crop): only the absolute max_scale limit.
            let m = scale_linear[0].max(scale_linear[1]).max(scale_linear[2]);
            if m > self.max_scale {
                return false;
            }
        }
        true
    }

    /// Indices that pass the crop/scale filter. Computes OBB `R` once.
    pub fn kept_indices(&self, positions: &[[f32; 3]], scales_linear: &[[f32; 3]]) -> Vec<u32> {
        let total = positions.len().min(scales_linear.len());
        if !self.culling_active() {
            return (0..total as u32).collect();
        }
        let r = self.obb.rotation_matrix();
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            if self.keeps_with_rotation(positions[i], scales_linear[i], &r) {
                out.push(i as u32);
            }
        }
        out
    }

    /// Keep count / total for HUD + export preview.
    pub fn count_kept(&self, positions: &[[f32; 3]], scales_linear: &[[f32; 3]]) -> (usize, usize) {
        let total = positions.len().min(scales_linear.len());
        if !self.culling_active() {
            return (total, total);
        }
        let r = self.obb.rotation_matrix();
        let mut kept = 0usize;
        for i in 0..total {
            if self.keeps_with_rotation(positions[i], scales_linear[i], &r) {
                kept += 1;
            }
        }
        (kept, total)
    }

    pub fn reset_bounds(&mut self) {
        self.obb = self.obb_reset;
        self.sync_extent_max_scale();
    }

    /// Auto-fit AABB (zero rotation) from robust percentiles and remember for Reset.
    pub fn auto_fit(&mut self, positions: &[[f32; 3]], opacities: &[f32], lo: f32, hi: f32) {
        let aabb = robust_aabb(positions, Some(opacities), lo, hi);
        let obb = Obb::from_aabb(aabb);
        self.obb = obb;
        self.obb_reset = obb;
        self.sync_extent_max_scale();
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

/// True when a directory name is a Round3DSplat project output folder.
pub fn is_project_output_dir_name(name: &str) -> bool {
    name == "Round3DSplat" || name.ends_with("_Round3DSplat")
}

/// Default project root next to an input file/dir: `<dir>/Round3DSplat` or `<stem>_Round3DSplat`.
///
/// Directories (existing, or paths without a file extension) get a child
/// `Round3DSplat`. Files / extension-bearing paths get `<stem>_Round3DSplat`.
pub fn default_project_root_for_input(input: &std::path::Path) -> std::path::PathBuf {
    let name = input.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if is_project_output_dir_name(name) {
        return input.parent().unwrap_or(input).join("Round3DSplat");
    }
    let treat_as_dir = input.is_dir() || input.extension().is_none();
    if treat_as_dir {
        return input.join("Round3DSplat");
    }
    let parent = input.parent().unwrap_or_else(|| std::path::Path::new("."));
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("media");
    parent.join(format!("{stem}_Round3DSplat"))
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
            obb: Obb::from_aabb(Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])),
            obb_reset: Obb::default(),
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
        assert_eq!(f.obb, f.obb_reset);
    }

    #[test]
    fn crop_off_keeps_all_and_culling_inactive() {
        let f = CropFilter::default();
        assert!(!f.crop_enabled);
        assert!(!f.max_scale_enabled);
        assert!(!f.culling_active());
        // Giants and far means stay when crop is off.
        assert!(f.keeps([0.0, 0.0, 0.0], [50.0, 50.0, 50.0]));
        assert!(f.keeps([100.0, 0.0, 0.0], [0.01, 0.01, 0.01]));
    }

    #[test]
    fn crop_on_extent_max_scale_rejects_giants() {
        // Box size 2 → limit 0.08 * 2 = 0.16; 3σ / giant cull only with crop_enabled.
        let f = CropFilter {
            crop_enabled: true,
            show_wireframe: false,
            obb: Obb::from_aabb(Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])),
            obb_reset: Obb::default(),
            max_scale_enabled: true,
            max_scale: 0.16,
        };
        assert!(f.culling_active());
        assert!(f.keeps([0.0, 0.0, 0.0], [0.05, 0.05, 0.05]));
        assert!(!f.keeps([0.0, 0.0, 0.0], [0.5, 0.05, 0.05]));
        assert!(!f.keeps([10.0, 0.0, 0.0], [0.01, 0.01, 0.01]));
    }

    #[test]
    fn auto_fit_syncs_extent_max_scale() {
        let mut f = CropFilter::default();
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.5],
        ];
        let opacities = [1.0, 1.0, 1.0, 1.0];
        f.auto_fit(&positions, &opacities, 0.0, 1.0);
        let expected = extent_max_scale_for_size(f.obb.size);
        assert!((f.max_scale - expected).abs() < 1e-5);
        // auto_fit does not force max_scale_enabled on.
        assert!(!f.max_scale_enabled);
        f.crop_enabled = true;
        f.max_scale_enabled = true;
        assert!(!f.keeps(f.obb.center, [expected * 2.0, 0.01, 0.01]));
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
        let o = Obb::new([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [15.0, -10.0, 5.0]);
        assert_eq!(o.edge_endpoints().len(), 24);
    }

    #[test]
    fn flat6_roundtrip_and_corners() {
        let a = Aabb::from_flat6([-1.0, -2.0, -3.0, 4.0, 5.0, 6.0]);
        assert_eq!(a.to_flat6(), [-1.0, -2.0, -3.0, 4.0, 5.0, 6.0]);
        assert_eq!(a.corners().len(), 8);
        assert!(a.contains([0.0, 0.0, 0.0]));
        assert!(!a.contains([-2.0, 0.0, 0.0]));
    }

    #[test]
    fn zero_rotation_obb_matches_aabb() {
        let aabb = Aabb::from_center_size([1.0, -2.0, 0.5], [4.0, 6.0, 2.0]);
        let obb = Obb::from_aabb(aabb);
        assert!(obb.as_aabb_aligned().is_some());
        for p in [
            [1.0, -2.0, 0.5],
            [2.9, -2.0, 0.5],
            [-0.9, 0.9, 1.4],
            [10.0, 0.0, 0.0],
            [1.0, -5.1, 0.5],
        ] {
            assert_eq!(aabb.contains(p), obb.contains(p), "mismatch at {p:?}");
        }
    }

    #[test]
    fn rotated_obb_excludes_axis_aligned_outlier() {
        // Unit cube centered at origin, yaw 45° about Y — point on +X axis outside.
        let obb = Obb::new([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [45.0, 0.0, 0.0]);
        assert!(obb.contains([0.0, 0.0, 0.0]));
        // World +X at 1.5 exceeds the rotated half-extents.
        assert!(!obb.contains([1.5, 0.0, 0.0]));
        // Local +X (half=1) maps to Ry(45)*[0.9,0,0] = [0.9*cos45, 0, -0.9*sin45].
        let inside_along_local_x = [
            45f32.to_radians().cos() * 0.9,
            0.0,
            -45f32.to_radians().sin() * 0.9,
        ];
        assert!(obb.contains(inside_along_local_x));
    }

    #[test]
    fn rotation_matrix_identity_at_zero() {
        let r = rotation_matrix_ypr(0.0, 0.0, 0.0);
        for (i, row) in r.iter().enumerate() {
            for (j, val) in row.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((val - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn rotation_matrix_yaw_90_parity_fixture() {
        // Golden values shared with workers/gsplat/test_obb_parity.py
        let r = rotation_matrix_ypr(90.0, 0.0, 0.0);
        assert!((r[0][0] - 0.0).abs() < 1e-5);
        assert!((r[0][2] - 1.0).abs() < 1e-5);
        assert!((r[2][0] - (-1.0)).abs() < 1e-5);
        assert!((r[2][2] - 0.0).abs() < 1e-5);
        assert!((r[1][1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rotation_matrix_compound_parity_fixture() {
        let r = rotation_matrix_ypr(30.0, -15.0, 45.0);
        // Golden values from the shared closed-form (see test_obb_parity.py).
        // f32 literals truncated to representable precision (clippy excessive_precision).
        let expected = [
            [0.520_866_1, -0.703_878_8, 0.482_962_9],
            [0.683_012_7, 0.683_012_7, 0.258_819_05],
            [-0.512_047_05, 0.195_059_75, 0.836_516_3],
        ];
        for (i, row) in r.iter().enumerate() {
            for (j, val) in row.iter().enumerate() {
                assert!(
                    (val - expected[i][j]).abs() < 1e-5,
                    "R[{i}][{j}]={val} vs {}",
                    expected[i][j]
                );
            }
        }
    }

    #[test]
    fn flat9_roundtrip() {
        let o = Obb::new([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [10.0, -20.0, 30.0]);
        assert_eq!(Obb::from_flat9(o.to_flat9()), o);
    }

    #[test]
    fn default_project_root_naming() {
        let dir = std::path::Path::new("/data/capture");
        assert_eq!(
            default_project_root_for_input(dir),
            std::path::PathBuf::from("/data/capture/Round3DSplat")
        );
        let vid = std::path::Path::new("/data/clip.mp4");
        assert_eq!(
            default_project_root_for_input(vid),
            std::path::PathBuf::from("/data/clip_Round3DSplat")
        );
        assert!(is_project_output_dir_name("Round3DSplat"));
        assert!(is_project_output_dir_name("clip_Round3DSplat"));
        assert!(!is_project_output_dir_name("frames"));
    }

    #[test]
    fn drag_face_aabb_anchors_opposite() {
        let mut obb = Obb::from_aabb(Aabb::from_center_size([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]));
        // +X face outward by 1 → size.x=3, center.x=0.5; -X face stays at x=-1.
        obb.drag_face(0, 1.0);
        assert!((obb.size[0] - 3.0).abs() < 1e-5);
        assert!((obb.center[0] - 0.5).abs() < 1e-5);
        let left = obb.face_center(1);
        assert!((left[0] + 1.0).abs() < 1e-4);

        // Inward past min_size clamps.
        let mut tiny = Obb::from_aabb(Aabb::from_center_size([0.0, 0.0, 0.0], [0.1, 0.1, 0.1]));
        tiny.drag_face(0, -10.0);
        assert!((tiny.size[0] - FACE_MIN_SIZE).abs() < 1e-6);
    }

    #[test]
    fn drag_face_rotated_moves_along_local_axis() {
        // Ry(90): local +X → world −Z (R col0 = [0,0,-1]).
        let mut obb = Obb::new([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [90.0, 0.0, 0.0]);
        let n = obb.face_normal(0);
        assert!((n[0]).abs() < 1e-4);
        assert!((n[2] + 1.0).abs() < 1e-4);
        let opposite_before = obb.face_center(1);
        obb.drag_face(0, 2.0);
        assert!((obb.size[0] - 4.0).abs() < 1e-5);
        let opposite_after = obb.face_center(1);
        assert!((opposite_before[0] - opposite_after[0]).abs() < 1e-3);
        assert!((opposite_before[1] - opposite_after[1]).abs() < 1e-3);
        assert!((opposite_before[2] - opposite_after[2]).abs() < 1e-3);
    }

    #[test]
    fn ray_plane_and_axis_helpers_finite() {
        let hit = ray_plane_intersect(
            [0.0, 0.0, -2.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        )
        .expect("hit");
        assert!((hit[2]).abs() < 1e-5);
        assert!(ray_plane_intersect(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        )
        .is_none());

        let (t_ray, t_axis) = closest_ray_axis_params(
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        )
        .expect("skew");
        assert!(t_ray.is_finite() && t_axis.is_finite());
        assert!(closest_ray_axis_params(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        )
        .is_none());
    }

    #[test]
    fn ring_angle_plane_no_nan() {
        let obb = Obb::new([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [25.0, -12.0, 8.0]);
        for axis in 0..3 {
            let n = obb.ring_axis_world(axis);
            let pts = obb.ring_polyline(axis, 32);
            assert_eq!(pts.len(), 33);
            let a0 = ring_angle_rad(obb.center, n, pts[0]);
            let a1 = ring_angle_rad(obb.center, n, pts[8]);
            assert!(a0.is_finite() && a1.is_finite());
            let d = angle_delta_rad(a0, a1);
            assert!(d.is_finite());
            assert!(!d.is_nan());
        }
        // Degenerate point at center → 0, not NaN.
        let z = ring_angle_rad([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]);
        assert_eq!(z, 0.0);
        assert!(!angle_delta_rad(f32::NAN, 1.0).is_nan());
        assert_eq!(angle_delta_rad(f32::NAN, 1.0), 0.0);
    }

    #[test]
    fn euler_ypr_roundtrip_matches_matrix() {
        for ypr in [
            [0.0, 0.0, 0.0],
            [25.0, -12.0, 8.0],
            [90.0, 0.0, 0.0],
            [-40.0, 30.0, -15.0],
        ] {
            let r = rotation_matrix_ypr(ypr[0], ypr[1], ypr[2]);
            let back = euler_ypr_deg_from_matrix(r);
            let r2 = rotation_matrix_ypr(back[0], back[1], back[2]);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (r[i][j] - r2[i][j]).abs() < 1e-4,
                        "ypr={ypr:?} back={back:?} R[{i}][{j}]"
                    );
                }
            }
        }
    }

    #[test]
    fn ring_world_axis_drag_at_tilted_obb() {
        // Must-fix fixture: each ring rotates points about its frozen world axis.
        let start = [25.0, -12.0, 8.0];
        let obb = Obb::new([1.0, -0.5, 2.0], [2.0, 3.0, 4.0], start);
        let dtheta = 35f32.to_radians();
        for axis in 0..3 {
            let start_axis = obb.ring_axis_world(axis);
            let corners_before = obb.corners();
            let new_rot = rotation_deg_after_world_axis_drag(start, start_axis, dtheta);

            let r_start = rotation_matrix_ypr(start[0], start[1], start[2]);
            let r_delta = rotation_matrix_axis_angle(start_axis, dtheta);
            let r_expected = mat3_mul(r_delta, r_start);
            let r_from_euler = rotation_matrix_ypr(new_rot[0], new_rot[1], new_rot[2]);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (r_expected[i][j] - r_from_euler[i][j]).abs() < 1e-4,
                        "axis={axis} euler round-trip R[{i}][{j}]"
                    );
                }
            }

            let mut after = obb;
            after.rotation_deg = new_rot;
            let corners_after = after.corners();
            for k in 0..8 {
                let before = sub3(corners_before[k], obb.center);
                let got = sub3(corners_after[k], obb.center);
                // Axial component unchanged under rotation about that axis.
                assert!((dot3(before, start_axis) - dot3(got, start_axis)).abs() < 1e-4);
                let expected = rotate_vec_axis_angle(before, start_axis, dtheta);
                for c in 0..3 {
                    assert!(
                        (expected[c] - got[c]).abs() < 1e-4,
                        "axis={axis} corner={k} comp={c}"
                    );
                }
            }
        }
    }
}
