//! Back-to-front depth ordering for `look_at_rh` view space.

use glam::{Mat4, Vec3};
use splat_core::CropFilter;

/// Build draw-order indices: ascending view-space **z** (farthest first).
///
/// With [`Mat4::look_at_rh`], the camera looks down −Z, so more-negative `z`
/// is farther from the eye. Ascending sort therefore paints back-to-front for
/// premultiplied alpha blending.
pub fn sort_indices_back_to_front(view: Mat4, positions: &[[f32; 3]]) -> Vec<u32> {
    sort_indices_back_to_front_filtered(view, positions, None, None)
}

/// Like [`sort_indices_back_to_front`], but live-culls with an optional crop filter.
///
/// When `filter` is active, only positions that pass AABB / max-scale are
/// included in the index buffer (scales must be linear, matching the filter).
pub fn sort_indices_back_to_front_filtered(
    view: Mat4,
    positions: &[[f32; 3]],
    scales_linear: Option<&[[f32; 3]]>,
    filter: Option<&CropFilter>,
) -> Vec<u32> {
    let cull = filter.map(|f| f.culling_active()).unwrap_or(false);
    let mut keys: Vec<(f32, u32)> = positions
        .iter()
        .enumerate()
        .filter(|(i, p)| {
            if !cull {
                return true;
            }
            let Some(f) = filter else {
                return true;
            };
            let scale = scales_linear
                .and_then(|s| s.get(*i).copied())
                .unwrap_or([0.0, 0.0, 0.0]);
            f.keeps(**p, scale)
        })
        .map(|(i, p)| {
            let view_z = (view * Vec3::from_array(*p).extend(1.0)).z;
            (view_z, i as u32)
        })
        .collect();
    keys.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    keys.into_iter().map(|(_, i)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn ascending_view_z_is_back_to_front_for_look_at_rh() {
        // Camera at +Z looking at origin: world −Z is farther than the origin.
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let positions = [
            [0.0, 0.0, 0.0],   // nearer
            [0.0, 0.0, -10.0], // farther
            [0.0, 0.0, -2.0],  // mid
        ];
        let near_z = (view * Vec3::ZERO.extend(1.0)).z;
        let far_z = (view * Vec3::new(0.0, 0.0, -10.0).extend(1.0)).z;
        assert!(
            far_z < near_z,
            "farther points must have smaller (more negative) view z: far={far_z} near={near_z}"
        );

        let order = sort_indices_back_to_front(view, &positions);
        assert_eq!(order, vec![1, 2, 0], "expected farthest → nearest indices");
    }

    #[test]
    fn filtered_sort_drops_culled_points() {
        use splat_core::{Aabb, CropFilter};
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let positions = [[0.0, 0.0, 0.0], [10.0, 0.0, -2.0], [0.0, 0.0, -5.0]];
        let scales = [[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]];
        let filter = CropFilter {
            crop_enabled: true,
            show_wireframe: false,
            obb: splat_core::Obb::from_aabb(Aabb::new([-1.0, -1.0, -10.0], [1.0, 1.0, 1.0])),
            obb_reset: splat_core::Obb::default(),
            max_scale_enabled: false,
            max_scale: 1.0,
        };
        let order =
            sort_indices_back_to_front_filtered(view, &positions, Some(&scales), Some(&filter));
        assert_eq!(order, vec![2, 0]);
    }
}
