//! Media ingest stubs (ffmpeg frame extract later).

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePolicy {
    /// Fixed frames-per-second extract.
    FixedFps { fps: u32 },
    /// Scene-change detection with a max fps cap (future).
    SceneDetect { max_fps: u32 },
}

impl Default for FramePolicy {
    fn default() -> Self {
        Self::FixedFps { fps: 3 }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    #[error("ffmpeg extract not implemented yet")]
    NotImplemented,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Extract frames from a video into `out_dir` — stub.
pub fn extract_frames(
    _video: impl AsRef<Path>,
    _out_dir: impl AsRef<Path>,
    _policy: FramePolicy,
) -> Result<Vec<PathBuf>, MediaError> {
    Err(MediaError::NotImplemented)
}
