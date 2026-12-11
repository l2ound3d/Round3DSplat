//! Splat viewer stub.
//!
//! Future: integrate [`wgpu-3dgs-viewer`](https://crates.io/crates/wgpu-3dgs-viewer)
//! with egui paint callbacks for orbit viewing of PLY / SPZ.

use std::path::{Path, PathBuf};

/// Handle for a loaded splat scene (placeholder).
#[derive(Debug, Clone)]
pub struct SplatScene {
    pub source: PathBuf,
}

#[derive(Debug, thiserror::Error)]
pub enum ViewerError {
    #[error("viewer not implemented yet: cannot load {0}")]
    NotImplemented(PathBuf),
}

/// Load a PLY/SPZ for display — stub returns [`ViewerError::NotImplemented`].
pub fn load_splat(path: impl AsRef<Path>) -> Result<SplatScene, ViewerError> {
    let path = path.as_ref().to_path_buf();
    Err(ViewerError::NotImplemented(path))
}

/// Orbit camera state placeholder for the UI.
#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.2,
            distance: 3.0,
        }
    }
}
