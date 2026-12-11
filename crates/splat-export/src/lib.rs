//! Export helpers: PLY copy for MVP; SOG/SPZ later via splat-transform.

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
}

/// Copy or convert a trained splat into `dest`.
pub fn export_splat(
    source_ply: impl AsRef<Path>,
    dest: impl AsRef<Path>,
    format: ExportFormat,
) -> Result<PathBuf, ExportError> {
    match format {
        ExportFormat::Ply => {
            let dest = dest.as_ref().to_path_buf();
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::copy(source_ply.as_ref(), &dest)?;
            Ok(dest)
        }
        other => Err(ExportError::NotImplemented(other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
