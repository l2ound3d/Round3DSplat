//! Export helpers: PLY copy, native SPZ v3, SOG later via splat-transform.

mod ply;
mod spz;

pub use ply::{read_raw_gaussians, PlyError, RawGaussian};
pub use spz::{
    pack_quaternion_smallest_three, read_spz_v3, spz_path_beside_ply,
    unpack_quaternion_smallest_three, write_spz_v3, SpzError, SpzHeader, COLOR_SCALE, SPZ_MAGIC,
    SPZ_VERSION_V3,
};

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
}
