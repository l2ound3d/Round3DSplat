//! Export helpers: PLY copy, native SPZ v3, SOG later via splat-transform.

mod ply;
mod spz;

pub use ply::{read_raw_gaussians, write_oriented_ply, write_raw_gaussians, PlyError, RawGaussian};
pub use spz::{
    pack_quaternion_smallest_three, read_spz_v3, spz_path_beside_ply,
    unpack_quaternion_smallest_three, write_spz_v3, SpzError, SpzHeader, COLOR_SCALE, SPZ_MAGIC,
    SPZ_VERSION_V3,
};

use splat_core::{scale_linear_from_log, CropFilter};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// Canonical uncompressed archive / interchange.
    Ply,
    /// PlayCanvas SOG delivery format.
    Sog,
    /// Niantic SPZ (prefer v3 for Spark-family viewers).
    SpzV3,
}

#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    #[error("export not implemented yet: {0:?}")]
    NotImplemented(ExportFormat),
    #[error("crop/filter kept zero Gaussians — refusing to overwrite export")]
    EmptyCrop,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Ply(#[from] PlyError),
    #[error(transparent)]
    Spz(#[from] SpzError),
}

/// True when `a` and `b` name the same file (literal or after canonicalize).
fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// Copy or convert a trained splat into `dest`.
///
/// PLY self-export (`source == dest`) skips the copy so Windows does not fail
/// with "same file"; SPZ conversion still writes the sibling `.spz`.
pub fn export_splat(
    source_ply: impl AsRef<Path>,
    dest: impl AsRef<Path>,
    format: ExportFormat,
) -> Result<PathBuf, ExportError> {
    let source = source_ply.as_ref();
    let dest = dest.as_ref().to_path_buf();
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    match format {
        ExportFormat::Ply => {
            if !same_path(source, &dest) {
                std::fs::copy(source, &dest)?;
            }
            Ok(dest)
        }
        ExportFormat::SpzV3 => {
            let gaussians = read_raw_gaussians(source)?;
            write_spz_v3(&dest, &gaussians)?;
            Ok(dest)
        }
        ExportFormat::Sog => Err(ExportError::NotImplemented(ExportFormat::Sog)),
    }
}

/// Write / copy PLY to `ply_dest` and SPZ v3 beside it (same stem).
pub fn export_ply_and_spz(
    source_ply: impl AsRef<Path>,
    ply_dest: impl AsRef<Path>,
) -> Result<(PathBuf, PathBuf), ExportError> {
    let ply = export_splat(source_ply.as_ref(), ply_dest.as_ref(), ExportFormat::Ply)?;
    let spz = export_spz_beside_ply(&ply)?;
    Ok((ply, spz))
}

/// Convert `ply_path` to SPZ v3 next to it (`stem.spz`).
pub fn export_spz_beside_ply(ply_path: impl AsRef<Path>) -> Result<PathBuf, ExportError> {
    let ply_path = ply_path.as_ref();
    let dest = spz_path_beside_ply(ply_path);
    let gaussians = read_raw_gaussians(ply_path)?;
    write_spz_v3(&dest, &gaussians)?;
    Ok(dest)
}

/// Filter Gaussians with [`CropFilter`] (AABB + max-scale).
pub fn filter_raw_gaussians(gaussians: &[RawGaussian], filter: &CropFilter) -> Vec<RawGaussian> {
    if !filter.culling_active() {
        return gaussians.to_vec();
    }
    let r = filter.obb.rotation_matrix();
    gaussians
        .iter()
        .filter(|g| filter.keeps_with_rotation(g.position, scale_linear_from_log(g.scales_log), &r))
        .cloned()
        .collect()
}

/// Replace `dest` with the contents of `tmp` (deletes `dest` first on Windows).
fn replace_file(tmp: &Path, dest: &Path) -> Result<(), ExportError> {
    if dest.exists() {
        std::fs::remove_file(dest)?;
    }
    std::fs::rename(tmp, dest)?;
    Ok(())
}

/// Export a cropped/filtered PLY (and optional SPZ) — same-path overwrite safe.
///
/// Reads `source_ply` fully, applies `filter`, writes PLY to `ply_dest` via a
/// temp sibling (so `source == dest` works on Windows), then optionally writes
/// sibling `.spz`.
pub fn export_cropped(
    source_ply: impl AsRef<Path>,
    ply_dest: impl AsRef<Path>,
    filter: &CropFilter,
    write_spz: bool,
) -> Result<(PathBuf, Option<PathBuf>), ExportError> {
    let source = source_ply.as_ref();
    let ply_dest = ply_dest.as_ref().to_path_buf();
    let gaussians = read_raw_gaussians(source)?;
    let kept = filter_raw_gaussians(&gaussians, filter);
    // Refuse empty crops before any dest write/replace (including same-path).
    if kept.is_empty() {
        return Err(ExportError::EmptyCrop);
    }

    if let Some(parent) = ply_dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let ply_tmp = {
        let stem = ply_dest
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("point_cloud.ply");
        ply_dest.with_file_name(format!(".{stem}.partial"))
    };
    write_raw_gaussians(&ply_tmp, &kept)?;
    replace_file(&ply_tmp, &ply_dest)?;

    let spz = if write_spz {
        let spz_dest = spz_path_beside_ply(&ply_dest);
        let spz_tmp = {
            let stem = spz_dest
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("point_cloud.spz");
            spz_dest.with_file_name(format!(".{stem}.partial"))
        };
        write_spz_v3(&spz_tmp, &kept)?;
        replace_file(&spz_tmp, &spz_dest)?;
        Some(spz_dest)
    } else {
        None
    };
    Ok((ply_dest, spz))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_minimal_gaussian_ply(path: &Path) {
        let body = b"\
ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
end_header
0 0 0 0 0 0 0 -2 -2 -2 1 0 0 0
";
        std::fs::write(path, body).unwrap();
    }

    #[test]
    fn ply_copy_roundtrip() {
        let dir = std::env::temp_dir().join(format!("r3d-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("in.ply");
        let dest = dir.join("out.ply");
        std::fs::write(&src, b"ply\n").unwrap();
        let out = export_splat(&src, &dest, ExportFormat::Ply).unwrap();
        assert_eq!(out, dest);
        assert_eq!(std::fs::read(&dest).unwrap(), b"ply\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sog_not_implemented() {
        let dir = std::env::temp_dir().join(format!("r3d-sog-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("in.ply");
        std::fs::write(&src, b"ply\n").unwrap();
        let err = export_splat(&src, dir.join("out.sog"), ExportFormat::Sog).unwrap_err();
        assert!(matches!(
            err,
            ExportError::NotImplemented(ExportFormat::Sog)
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spz_gzip_magic_and_roundtrip() {
        let dir = std::env::temp_dir().join(format!("r3d-export-spz-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ply = dir.join("cloud.ply");
        write_minimal_gaussian_ply(&ply);
        let spz = dir.join("cloud.spz");
        export_splat(&ply, &spz, ExportFormat::SpzV3).unwrap();
        let bytes = std::fs::read(&spz).unwrap();
        assert_eq!(&[bytes[0], bytes[1]], &[0x1f, 0x8b]);
        let (header, gaussians) = read_spz_v3(&spz).unwrap();
        assert_eq!(header.magic, SPZ_MAGIC);
        assert_eq!(header.version, SPZ_VERSION_V3);
        assert_eq!(gaussians.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_spz_beside_ply_writes_sibling() {
        let dir = std::env::temp_dir().join(format!("r3d-beside-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ply = dir.join("point_cloud.ply");
        write_minimal_gaussian_ply(&ply);
        let spz = export_spz_beside_ply(&ply).unwrap();
        assert_eq!(spz, dir.join("point_cloud.spz"));
        assert!(spz.is_file());
        let (ply2, spz2) = export_ply_and_spz(&ply, dir.join("copy.ply")).unwrap();
        assert_eq!(ply2, dir.join("copy.ply"));
        assert_eq!(spz2, dir.join("copy.spz"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn self_export_skips_ply_copy_still_writes_spz() {
        let dir = std::env::temp_dir().join(format!("r3d-self-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ply = dir.join("point_cloud.ply");
        write_minimal_gaussian_ply(&ply);
        let before = std::fs::read(&ply).unwrap();
        let out = export_splat(&ply, &ply, ExportFormat::Ply).unwrap();
        assert_eq!(out, ply);
        assert_eq!(std::fs::read(&ply).unwrap(), before);
        let (ply2, spz) = export_ply_and_spz(&ply, &ply).unwrap();
        assert_eq!(ply2, ply);
        assert_eq!(spz, dir.join("point_cloud.spz"));
        assert!(spz.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_two_gaussian_ply(path: &Path) {
        let body = b"\
ply
format ascii 1.0
element vertex 2
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
end_header
0 0 0 0 0 0 0 -2 -2 -2 1 0 0 0
10 0 0 0 0 0 0 -2 -2 -2 1 0 0 0
";
        std::fs::write(path, body).unwrap();
    }

    #[test]
    fn export_cropped_filters_and_same_file_safe() {
        use splat_core::{Aabb, CropFilter};
        let dir = std::env::temp_dir().join(format!("r3d-crop-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ply = dir.join("point_cloud.ply");
        write_two_gaussian_ply(&ply);

        let filter = CropFilter {
            crop_enabled: true,
            show_wireframe: false,
            obb: splat_core::Obb::from_aabb(Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])),
            obb_reset: splat_core::Obb::default(),
            max_scale_enabled: false,
            max_scale: 1.0,
        };
        // Overwrite the same path — must not fail on Windows.
        let (out, spz) = export_cropped(&ply, &ply, &filter, true).unwrap();
        assert_eq!(out, ply);
        assert!(spz.unwrap().is_file());
        let kept = read_raw_gaussians(&ply).unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].position, [0.0, 0.0, 0.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_cropped_empty_refuses_before_touching_dest() {
        use splat_core::{Aabb, CropFilter};
        let dir = std::env::temp_dir().join(format!("r3d-empty-crop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("in.ply");
        write_minimal_gaussian_ply(&src);
        let dest = dir.join("out.ply");
        let marker = b"do-not-overwrite-me\n";
        std::fs::write(&dest, marker).unwrap();

        // AABB excludes the only Gaussian at origin.
        let filter = CropFilter {
            crop_enabled: true,
            show_wireframe: false,
            obb: splat_core::Obb::from_aabb(Aabb::new([10.0, 10.0, 10.0], [11.0, 11.0, 11.0])),
            obb_reset: splat_core::Obb::default(),
            max_scale_enabled: false,
            max_scale: 1.0,
        };
        let err = export_cropped(&src, &dest, &filter, true).unwrap_err();
        assert!(matches!(err, ExportError::EmptyCrop));
        assert_eq!(std::fs::read(&dest).unwrap(), marker);
        assert!(!dir.join(".out.ply.partial").exists());
        assert!(!dir.join("out.spz").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_cropped_max_scale_filters_floaters() {
        use splat_core::CropFilter;
        let dir = std::env::temp_dir().join(format!("r3d-maxscale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ply = dir.join("in.ply");
        // scale_0 = 0 → linear 1.0; scale_0 = 2 → linear ~7.4
        let body = b"\
ply
format ascii 1.0
element vertex 2
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
end_header
0 0 0 0 0 0 0 0 0 0 1 0 0 0
1 0 0 0 0 0 0 2 2 2 1 0 0 0
";
        std::fs::write(&ply, body).unwrap();
        let filter = CropFilter {
            crop_enabled: false,
            show_wireframe: false,
            obb: Default::default(),
            obb_reset: Default::default(),
            max_scale_enabled: true,
            max_scale: 2.0,
        };
        let dest = dir.join("out.ply");
        let (out, none) = export_cropped(&ply, &dest, &filter, false).unwrap();
        assert!(none.is_none());
        let kept = read_raw_gaussians(&out).unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].position[0], 0.0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
