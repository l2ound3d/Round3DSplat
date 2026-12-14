//! Non-destructive cleanup. Work on the original PLY, never the viewport sample.
use splat_core::Obb;
use splat_export::{read_raw_gaussians, write_raw_gaussians};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

type Point = [f32; 3];

#[derive(Default, Clone, Copy, PartialEq, Debug)]
pub enum Strength {
    Gentle,
    #[default]
    Balanced,
    Strong,
}

struct Support {
    cells: HashMap<[i32; 3], Vec<Point>>,
    radius: f32,
}

impl Support {
    fn cell(&self, p: Point) -> [i32; 3] {
        p.map(|x| (x / self.radius).floor() as i32)
    }
    fn new(points: impl Iterator<Item = Point>, radius: f32) -> Self {
        let mut grid = Self {
            cells: HashMap::new(),
            radius,
        };
        for p in points {
            let key = grid.cell(p);
            grid.cells.entry(key).or_default().push(p);
        }
        grid
    }
    fn nearby(&self, point: Point) -> bool {
        let [x, y, z] = self.cell(point);
        let r2 = self.radius * self.radius;
        for i in x.saturating_sub(1)..=x.saturating_add(1) {
            for j in y.saturating_sub(1)..=y.saturating_add(1) {
                for k in z.saturating_sub(1)..=z.saturating_add(1) {
                    if let Some(points) = self.cells.get(&[i, j, k]) {
                        if points.iter().any(|p| {
                            (p[0] - point[0]).powi(2)
                                + (p[1] - point[1]).powi(2)
                                + (p[2] - point[2]).powi(2)
                                <= r2
                        }) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

pub fn clean(
    source: &Path,
    sparse: Option<(PathBuf, Obb)>,
    strength: Strength,
) -> anyhow::Result<PathBuf> {
    let mut data = read_raw_gaussians(source)?;
    anyhow::ensure!(!data.is_empty(), "The source has no splats.");
    let (reach, limit, floor) = match strength {
        Strength::Gentle => (0.14, 0.025, 0.005_f32),
        Strength::Balanced => (0.084, 0.0154, 0.005),
        Strength::Strong => (0.055, 0.011, 0.025),
    };
    let (grid, scale_limit) = if let Some((path, obb)) = sparse {
        let points = splat_sfm::load_points3d(&path)?;
        let extent = obb.size.into_iter().fold(f32::INFINITY, f32::min);
        let rot = obb.rotation_matrix();
        let grid = Support::new(
            points
                .iter()
                .map(|p| p.position)
                .filter(|p| obb.contains_with_rotation(*p, &rot)),
            reach * extent,
        );
        anyhow::ensure!(
            !grid.cells.is_empty(),
            "No sparse points found in the saved selection."
        );
        (Some(grid), (limit * extent).ln())
    } else {
        // Imported PLYs have no registered cameras. Use relative scale outliers.
        let mut scales: Vec<f32> = data
            .iter()
            .map(|g| g.scales_log.into_iter().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        let mid = scales.len() / 2;
        let median = *scales.select_nth_unstable_by(mid, f32::total_cmp).1;
        let ratio: f32 = match strength {
            Strength::Gentle => 12.,
            Strength::Balanced => 6.,
            Strength::Strong => 3.,
        };
        (None, median + ratio.ln())
    };
    let opacity = (floor / (1. - floor)).ln();
    data.retain(|g| {
        g.opacity_logit >= opacity
            && g.position.iter().all(|v| v.is_finite())
            && g.scales_log
                .iter()
                .all(|v| v.is_finite() && *v <= scale_limit)
            && grid.as_ref().is_none_or(|grid| grid.nearby(g.position))
    });
    anyhow::ensure!(
        !data.is_empty(),
        "Cleanup removed every splat. Try Gentle or check your box."
    );
    let stem = source.file_stem().unwrap_or_default().to_string_lossy();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let dest = source.with_file_name(format!("{stem}_clean_{stamp}.ply"));
    let tmp = dest.with_extension("partial");
    write_raw_gaussians(&tmp, &data)?;
    std::fs::rename(tmp, &dest)?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn search_crosses_cell_boundaries_but_rejects_diagonals() {
        let grid = Support::new([[-0.01, 0., 0.]].into_iter(), 1.);
        assert!(grid.nearby([0.98, 0., 0.]));
        assert!(!grid.nearby([0.8, 0.8, 0.]));
    }
    #[test]
    fn cleaned_version_preserves_source_and_sh() {
        let path = std::env::temp_dir().join(format!("r3d-test-{}.ply", std::process::id()));
        let g = splat_export::RawGaussian {
            position: [0.; 3],
            scales_log: [-5.; 3],
            opacity_logit: 1.,
            color_sh: [0.1; 3],
            rotation_xyzw: [0., 0., 0., 1.],
            sh_rest_rgb: vec![[0.2; 3]; 15],
            sh_degree: 3,
        };
        let mut large = g.clone();
        large.scales_log = [1.; 3];
        write_raw_gaussians(&path, &[g.clone(), g.clone(), large]).unwrap();
        let out = clean(&path, None, Strength::Balanced).unwrap();
        assert_eq!(read_raw_gaussians(&path).unwrap().len(), 3);
        assert_eq!(read_raw_gaussians(&out).unwrap(), vec![g.clone(), g]);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(out).unwrap();
    }
}
