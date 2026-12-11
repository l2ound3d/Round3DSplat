//! Back-to-front depth ordering for `look_at_rh` view space.

use glam::{Mat4, Vec3};

/// Build draw-order indices: ascending view-space **z** (farthest first).
///
/// With [`Mat4::look_at_rh`], the camera looks down −Z, so more-negative `z`
/// is farther from the eye. Ascending sort therefore paints back-to-front for
/// premultiplied alpha blending.
pub fn sort_indices_back_to_front(view: Mat4, positions: &[[f32; 3]]) -> Vec<u32> {
    let mut keys: Vec<(f32, u32)> = positions
        .iter()
        .enumerate()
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
}
