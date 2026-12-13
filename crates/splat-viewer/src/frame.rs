//! Robust auto-frame bounds that ignore low-opacity floaters / outliers.

use crate::Gaussian;
use glam::Vec3;

const MIN_OPACITY: f32 = 0.05;

/// Compute a floater-resistant center + radius from opaque Gaussians.
///
/// Uses the per-axis median as the center and the 10–90% percentile AABB for
/// extent, so distant floaters do not yank the orbit camera.
pub fn robust_frame_bounds(gaussians: &[Gaussian]) -> (Vec3, f32) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new();
    for g in gaussians {
        if g.opacity <= MIN_OPACITY {
            continue;
        }
        xs.push(g.position.x);
        ys.push(g.position.y);
        zs.push(g.position.z);
    }
    if xs.is_empty() {
        // Fall back to all positions if everything is transparent.
        for g in gaussians {
            xs.push(g.position.x);
            ys.push(g.position.y);
            zs.push(g.position.z);
        }
    }
    if xs.is_empty() {
        return (Vec3::ZERO, 0.25);
    }

    let cx = percentile_sorted(&mut xs.clone(), 0.5);
    let cy = percentile_sorted(&mut ys.clone(), 0.5);
    let cz = percentile_sorted(&mut zs.clone(), 0.5);
    let center = Vec3::new(cx, cy, cz);

    let x0 = percentile_sorted(&mut xs, 0.10);
    let x1 = percentile_sorted(&mut xs, 0.90);
    let y0 = percentile_sorted(&mut ys, 0.10);
    let y1 = percentile_sorted(&mut ys, 0.90);
    let z0 = percentile_sorted(&mut zs, 0.10);
    let z1 = percentile_sorted(&mut zs, 0.90);
    let extent = Vec3::new(x1 - x0, y1 - y0, z1 - z0);
    let radius = (extent.length() * 0.5).max(0.25);
    (center, radius)
}

/// Linear-interpolated percentile in `[0, 1]` over a mutable slice (sorted in place).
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

#[cfg(test)]
mod tests {
    use super::*;

    fn g(pos: Vec3, opacity: f32) -> Gaussian {
        Gaussian {
            position: pos,
            f_dc: crate::rgb_to_sh_dc([1.0, 1.0, 1.0]),
            sh_rest: [0.0; 45],
            sh_degree: 0,
            opacity,
            scale: Vec3::splat(0.01),
            rotation: [1.0, 0.0, 0.0, 0.0],
        }
    }

    #[test]
    fn robust_frame_ignores_distant_floaters() {
        let mut gaussians = Vec::new();
        for i in 0..100 {
            let t = (i as f32) / 99.0;
            gaussians.push(g(Vec3::new(t, t * 0.1, -t * 0.2), 0.8));
        }
        // Opaque floater far away.
        gaussians.push(g(Vec3::new(500.0, 500.0, 500.0), 0.9));
        // Transparent near-outlier should also be ignored.
        gaussians.push(g(Vec3::new(-200.0, 0.0, 0.0), 0.01));

        let (center, radius) = robust_frame_bounds(&gaussians);
        assert!(
            center.length() < 2.0,
            "center should stay near the cluster, got {center}"
        );
        assert!(
            radius < 5.0,
            "radius must not expand to the floater, got {radius}"
        );
    }

    #[test]
    fn robust_frame_skips_transparent_only_cloud() {
        let gaussians = vec![g(Vec3::ZERO, 0.01), g(Vec3::X, 0.02), g(Vec3::Y * 2.0, 0.0)];
        // All below threshold → fallback uses all positions.
        let (center, radius) = robust_frame_bounds(&gaussians);
        assert!(center.is_finite());
        assert!(radius >= 0.25);
    }
}
