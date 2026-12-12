//! Project model, quality/fast presets, runtime paths, and filesystem layout.

mod crop;
mod presets;
mod runtime;

pub use crop::*;
pub use presets::*;
pub use runtime::*;

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Trainer backend selected for a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainerKind {
    /// gsplat MCMC + antialiased (Quality).
    GsplatMcmc,
    /// Brush native Fast path.
    BrushFast,
}

/// High-level training preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainPreset {
    Quality,
    /// Labelled BrushFast in the project model; the MVP pipeline still runs
    /// gsplat absgrad (see `docs/fast-preset.md`).
    Fast,
}

impl TrainPreset {
    pub fn default_trainer(self) -> TrainerKind {
        match self {
            Self::Quality => TrainerKind::GsplatMcmc,
            Self::Fast => TrainerKind::BrushFast,
        }
    }
}

/// On-disk project root for one capture / reconstruction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectManifest {
    pub name: String,
    pub version: u32,
    pub preset: TrainPreset,
    pub trainer: TrainerKind,
    /// Relative paths under the project root.
    pub media_dir: PathBuf,
    pub frames_dir: PathBuf,
    pub sfm_dir: PathBuf,
    pub train_dir: PathBuf,
    pub export_dir: PathBuf,
}

impl ProjectManifest {
    pub const CURRENT_VERSION: u32 = 1;

    pub fn new(name: impl Into<String>, preset: TrainPreset) -> Self {
        Self {
            name: name.into(),
            version: Self::CURRENT_VERSION,
            preset,
            trainer: preset.default_trainer(),
            media_dir: PathBuf::from("media"),
            frames_dir: PathBuf::from("frames"),
            sfm_dir: PathBuf::from("sfm"),
            train_dir: PathBuf::from("train"),
            export_dir: PathBuf::from("export"),
        }
    }

    pub fn load(path: &Path) -> Result<Self, CoreError> {
        let data = std::fs::read_to_string(path)?;
        let manifest: Self = serde_json::from_str(&data)?;
        if manifest.version != Self::CURRENT_VERSION {
            return Err(CoreError::UnsupportedVersion {
                found: manifest.version,
                expected: Self::CURRENT_VERSION,
            });
        }
        Ok(manifest)
    }

    pub fn save(&self, path: &Path) -> Result<(), CoreError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let data = serde_json::to_string_pretty(self)?;
        std::fs::write(path, data)?;
        Ok(())
    }

    pub fn absolute(&self, root: &Path, rel: &Path) -> PathBuf {
        root.join(rel)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported project manifest version {found} (expected {expected})")]
    UnsupportedVersion { found: u32, expected: u32 },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_defaults_to_gsplat() {
        assert_eq!(
            TrainPreset::Quality.default_trainer(),
            TrainerKind::GsplatMcmc
        );
    }

    #[test]
    fn load_rejects_unsupported_version() {
        let dir =
            std::env::temp_dir().join(format!("round3dsplat-manifest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("project.json");

        let mut manifest = ProjectManifest::new("demo", TrainPreset::Fast);
        manifest.version = ProjectManifest::CURRENT_VERSION + 1;
        std::fs::write(&path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();

        match ProjectManifest::load(&path) {
            Err(CoreError::UnsupportedVersion { found, expected }) => {
                assert_eq!(found, ProjectManifest::CURRENT_VERSION + 1);
                assert_eq!(expected, ProjectManifest::CURRENT_VERSION);
            }
            other => panic!("expected UnsupportedVersion, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_accepts_current_version() {
        let dir =
            std::env::temp_dir().join(format!("round3dsplat-manifest-ok-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("project.json");

        let manifest = ProjectManifest::new("demo", TrainPreset::Quality);
        manifest.save(&path).unwrap();
        let loaded = ProjectManifest::load(&path).unwrap();
        assert_eq!(loaded.version, ProjectManifest::CURRENT_VERSION);
        assert_eq!(loaded.name, "demo");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
