//! Export stubs: validate PLY; shell out to splat-transform for SOG/SPZ later.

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

/// Copy or convert a trained splat into `dest` — stub.
pub fn export_splat(
    _source_ply: impl AsRef<Path>,
    _dest: impl AsRef<Path>,
    format: ExportFormat,
) -> Result<PathBuf, ExportError> {
    Err(ExportError::NotImplemented(format))
}
