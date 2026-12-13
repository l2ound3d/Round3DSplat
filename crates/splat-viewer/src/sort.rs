//! Back-to-front depth ordering for `look_at_rh` view space.
//!
//! Hot path: parallel LSD radix sort over sortable `u32` depth keys (rayon),
//! driven from a background worker so the wgpu `prepare()` callback never
//! blocks on 1–2M splats during camera orbit.

use glam::{Mat4, Vec3};
use rayon::prelude::*;
use splat_core::CropFilter;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};

/// Opacity below this is dropped at upload / sort (near-invisible).
pub const MIN_DRAW_OPACITY: f32 = 0.005;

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
    let kept = match filter {
        Some(f) if f.culling_active() => {
            let scales = scales_linear.unwrap_or(&[]);
            Arc::new(f.kept_indices(positions, scales))
        }
        _ => Arc::new((0..positions.len() as u32).collect()),
    };
    sort_kept_indices_back_to_front(view, positions, &kept)
}

/// Sort a precomputed kept-index list (crop cache) by ascending view-z.
pub fn sort_kept_indices_back_to_front(
    view: Mat4,
    positions: &[[f32; 3]],
    kept: &[u32],
) -> Vec<u32> {
    if kept.is_empty() {
        return Vec::new();
    }
    let mut keys: Vec<(u32, u32)> = kept
        .par_iter()
        .filter_map(|&i| {
            let p = positions.get(i as usize)?;
            let view_z = (view * Vec3::from_array(*p).extend(1.0)).z;
            Some((float_to_sortable_u32(view_z), i))
        })
        .collect();
    parallel_radix_sort_pairs(&mut keys);
    keys.into_iter().map(|(_, i)| i).collect()
}

/// IEEE-754 → monotonically sortable `u32` (negatives before positives).
pub fn float_to_sortable_u32(f: f32) -> u32 {
    let bits = f.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// Parallel LSD radix sort on `(key, index)` pairs by ascending `key`.
///
/// Histograms are reduced with rayon; scatter stays sequential (cache-friendly
/// and free of cross-thread write hazards).
pub fn parallel_radix_sort_pairs(items: &mut [(u32, u32)]) {
    let n = items.len();
    if n <= 1 {
        return;
    }
    // Small inputs: sequential unstable is cheaper than radix setup.
    if n < 4096 {
        items.sort_unstable_by_key(|(k, _)| *k);
        return;
    }
    let mut src: Vec<(u32, u32)> = items.to_vec();
    let mut dst = vec![(0u32, 0u32); n];
    for shift in (0..32).step_by(8) {
        let counts = src
            .par_iter()
            .fold(
                || [0usize; 256],
                |mut local, &(k, _)| {
                    local[((k >> shift) & 0xff) as usize] += 1;
                    local
                },
            )
            .reduce(
                || [0usize; 256],
                |mut a, b| {
                    for i in 0..256 {
                        a[i] += b[i];
                    }
                    a
                },
            );
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for i in 0..256 {
            offsets[i] = sum;
            sum += counts[i];
        }
        for &pair in &src {
            let b = ((pair.0 >> shift) & 0xff) as usize;
            let slot = offsets[b];
            dst[slot] = pair;
            offsets[b] = slot + 1;
        }
        std::mem::swap(&mut src, &mut dst);
    }
    items.copy_from_slice(&src);
}

/// Request / result for the background depth-sort worker.
#[derive(Clone)]
pub struct SortRequest {
    pub generation: u64,
    /// Scene upload epoch — reject results from a superseded scene.
    pub scene_epoch: u64,
    pub view: Mat4,
    pub positions: Arc<Vec<[f32; 3]>>,
    pub kept: Arc<Vec<u32>>,
}

#[derive(Clone)]
pub struct SortResult {
    pub generation: u64,
    pub scene_epoch: u64,
    pub indices: Vec<u32>,
}

/// Double-buffered async depth sorter: `prepare()` never waits on the sort.
pub struct AsyncDepthSorter {
    req_tx: Sender<SortRequest>,
    /// Latest completed result (may lag the camera by a frame).
    ready: Arc<Mutex<Option<SortResult>>>,
    next_generation: AtomicU64,
    /// Set when a new result is published (app should `request_repaint`).
    pub needs_repaint: Arc<AtomicBool>,
}

impl AsyncDepthSorter {
    pub fn spawn() -> Self {
        let (req_tx, req_rx) = mpsc::channel::<SortRequest>();
        let ready = Arc::new(Mutex::new(None));
        let needs_repaint = Arc::new(AtomicBool::new(false));
        let ready_bg = Arc::clone(&ready);
        let repaint_bg = Arc::clone(&needs_repaint);
        let _ = std::thread::Builder::new()
            .name("splat-depth-sort".into())
            .spawn(move || sort_worker_loop(req_rx, ready_bg, repaint_bg));
        Self {
            req_tx,
            ready,
            next_generation: AtomicU64::new(1),
            needs_repaint,
        }
    }

    pub fn submit(
        &self,
        scene_epoch: u64,
        view: Mat4,
        positions: Arc<Vec<[f32; 3]>>,
        kept: Arc<Vec<u32>>,
    ) -> u64 {
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let _ = self.req_tx.send(SortRequest {
            generation,
            scene_epoch,
            view,
            positions,
            kept,
        });
        generation
    }

    /// Take a completed result if its generation is `>= min_generation`.
    pub fn take_ready(&self, min_generation: u64) -> Option<SortResult> {
        let mut guard = self.ready.lock().expect("sort ready");
        match guard.as_ref() {
            Some(r) if r.generation >= min_generation => guard.take(),
            _ => None,
        }
    }

    pub fn take_needs_repaint(&self) -> bool {
        self.needs_repaint.swap(false, Ordering::AcqRel)
    }
}

fn sort_worker_loop(
    rx: Receiver<SortRequest>,
    ready: Arc<Mutex<Option<SortResult>>>,
    needs_repaint: Arc<AtomicBool>,
) {
    while let Ok(first) = rx.recv() {
        let mut latest = first;
        loop {
            match rx.try_recv() {
                Ok(newer) => latest = newer,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break,
            }
        }
        let indices = sort_kept_indices_back_to_front(latest.view, &latest.positions, &latest.kept);
        *ready.lock().expect("sort ready") = Some(SortResult {
            generation: latest.generation,
            scene_epoch: latest.scene_epoch,
            indices,
        });
        needs_repaint.store(true, Ordering::Release);
    }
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

    #[test]
    fn radix_sort_matches_unstable_on_random_keys() {
        // Stay above the sequential fast-path threshold (4096) without ballooning
        // rayon worker stacks under `cargo test --workspace` on Windows.
        let mut pairs: Vec<(u32, u32)> = (0..8_192u32)
            .map(|i| (i.wrapping_mul(2654435761), i))
            .collect();
        let mut expected = pairs.clone();
        expected.sort_unstable_by_key(|(k, _)| *k);
        parallel_radix_sort_pairs(&mut pairs);
        assert_eq!(pairs, expected);
    }

    #[test]
    fn sortable_u32_preserves_float_order() {
        let samples = [-10.0f32, -2.0, -0.0, 0.0, 1.5, 100.0];
        let mut keys: Vec<_> = samples
            .iter()
            .enumerate()
            .map(|(i, &f)| (float_to_sortable_u32(f), i as u32))
            .collect();
        keys.sort_unstable_by_key(|(k, _)| *k);
        let order: Vec<_> = keys.into_iter().map(|(_, i)| i).collect();
        assert_eq!(order, vec![0, 1, 2, 3, 4, 5]);
    }
}
