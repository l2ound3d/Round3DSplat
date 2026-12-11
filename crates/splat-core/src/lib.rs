//! Project model, quality/fast presets, and filesystem layout helpers.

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
}

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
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
}
