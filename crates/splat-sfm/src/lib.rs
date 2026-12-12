//! COLMAP command builders + sparse points3D parsers.
//!
//! Default SfM uses COLMAP 4.x `global_mapper` (GLOMAP-in-COLMAP) with a
//! pipeline-level fallback to incremental `mapper`. Execution is left to the
//! job supervisor; this crate only constructs argv.

mod points3d;

pub use points3d::{
    load_points3d, load_points3d_bin, load_points3d_txt, resolve_points3d_path, SparsePoint,
};

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapperKind {
    /// Robust incremental SfM (`colmap mapper`).
    Incremental,
    /// Fast path (GLOMAP-in-COLMAP `global_mapper`). Default for object-scale.
    Global,
}

impl Default for MapperKind {
    fn default() -> Self {
        Self::Global
    }
}

impl MapperKind {
    pub fn colmap_subcommand(self) -> &'static str {
        match self {
            Self::Incremental => "mapper",
            Self::Global => "global_mapper",
        }
    }
}

/// How the CLI/GUI selects SfM mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MapperMode {
    /// Prefer `global_mapper`, fall back to incremental `mapper` on failure.
    #[default]
    Auto,
    /// Force `global_mapper` only (no fallback).
    Global,
    /// Force incremental `mapper` only.
    Incremental,
}

impl MapperMode {
    pub fn primary(self) -> MapperKind {
        match self {
            Self::Auto | Self::Global => MapperKind::Global,
            Self::Incremental => MapperKind::Incremental,
        }
    }

    /// Whether the pipeline should retry with incremental after a global failure.
    pub fn allow_incremental_fallback(self) -> bool {
        matches!(self, Self::Auto)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatcherKind {
    /// Small still sets / object orbits.
    Exhaustive,
    /// Video sequences with temporal order.
    Sequential,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColmapPlan {
    pub mapper: MapperKind,
    pub matcher: MatcherKind,
    pub single_camera: bool,
    /// When true and `mapper` is Global, the pipeline may retry Incremental.
    #[serde(default = "default_true")]
    pub fallback_to_incremental: bool,
}

fn default_true() -> bool {
    true
}

impl Default for ColmapPlan {
    fn default() -> Self {
        Self {
            mapper: MapperKind::Global,
            matcher: MatcherKind::Exhaustive,
            single_camera: true,
            fallback_to_incremental: true,
        }
    }
}

impl ColmapPlan {
    pub fn from_mode(mode: MapperMode) -> Self {
        Self {
            mapper: mode.primary(),
            fallback_to_incremental: mode.allow_incremental_fallback(),
            ..Self::default()
        }
    }
}

/// One COLMAP CLI invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColmapCommand {
    pub subcommand: String,
    pub args: Vec<String>,
}

impl ColmapCommand {
    /// Full argv after the colmap binary: `[subcommand, ...]`.
    pub fn argv(&self) -> Vec<String> {
        let mut v = vec![self.subcommand.clone()];
        v.extend(self.args.iter().cloned());
        v
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SfmError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid points3D {path}: {reason}")]
    InvalidPoints3d { path: PathBuf, reason: String },
}

/// Layout under `sfm_dir` for an MVP COLMAP run.
#[derive(Debug, Clone)]
pub struct ColmapPaths {
    pub database: PathBuf,
    pub sparse: PathBuf,
    pub dense_workspace: PathBuf,
    pub undistorted: PathBuf,
}

impl ColmapPaths {
    pub fn for_sfm_dir(sfm_dir: &Path) -> Self {
        Self {
            database: sfm_dir.join("database.db"),
            sparse: sfm_dir.join("sparse"),
            dense_workspace: sfm_dir.join("dense"),
            undistorted: sfm_dir.join("undistorted"),
        }
    }
}

/// Build feature + match commands (shared by primary mapper and fallback).
pub fn build_feature_match_commands(
    images_dir: &Path,
    paths: &ColmapPaths,
    plan: &ColmapPlan,
) -> Vec<ColmapCommand> {
    let mut cmds = Vec::new();

    let mut feature_args = vec![
        "--database_path".into(),
        paths.database.display().to_string(),
        "--image_path".into(),
        images_dir.display().to_string(),
    ];
    if plan.single_camera {
        feature_args.push("--ImageReader.single_camera".into());
        feature_args.push("1".into());
    }
    cmds.push(ColmapCommand {
        subcommand: "feature_extractor".into(),
        args: feature_args,
    });

    match plan.matcher {
        MatcherKind::Exhaustive => cmds.push(ColmapCommand {
            subcommand: "exhaustive_matcher".into(),
            args: vec![
                "--database_path".into(),
                paths.database.display().to_string(),
            ],
        }),
        MatcherKind::Sequential => cmds.push(ColmapCommand {
            subcommand: "sequential_matcher".into(),
            args: vec![
                "--database_path".into(),
                paths.database.display().to_string(),
            ],
        }),
    }

    cmds
}

pub fn build_mapper_command(
    images_dir: &Path,
    paths: &ColmapPaths,
    mapper: MapperKind,
) -> ColmapCommand {
    ColmapCommand {
        subcommand: mapper.colmap_subcommand().into(),
        args: vec![
            "--database_path".into(),
            paths.database.display().to_string(),
            "--image_path".into(),
            images_dir.display().to_string(),
            "--output_path".into(),
            paths.sparse.display().to_string(),
        ],
    }
}

pub fn build_undistorter_command(images_dir: &Path, paths: &ColmapPaths) -> ColmapCommand {
    let sparse0 = paths.sparse.join("0");
    ColmapCommand {
        subcommand: "image_undistorter".into(),
        args: vec![
            "--image_path".into(),
            images_dir.display().to_string(),
            "--input_path".into(),
            sparse0.display().to_string(),
            "--output_path".into(),
            paths.undistorted.display().to_string(),
            "--output_type".into(),
            "COLMAP".into(),
        ],
    }
}

/// Build the COLMAP sequence for the plan's primary mapper (no fallback cmds).
pub fn build_colmap_commands(
    images_dir: &Path,
    paths: &ColmapPaths,
    plan: &ColmapPlan,
) -> Vec<ColmapCommand> {
    let mut cmds = build_feature_match_commands(images_dir, paths, plan);
    cmds.push(build_mapper_command(images_dir, paths, plan.mapper));
    cmds.push(build_undistorter_command(images_dir, paths));
    cmds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_plan_uses_global_mapper() {
        let paths = ColmapPaths::for_sfm_dir(Path::new("/proj/sfm"));
        let cmds = build_colmap_commands(Path::new("/proj/frames"), &paths, &ColmapPlan::default());
        let subs: Vec<_> = cmds.iter().map(|c| c.subcommand.as_str()).collect();
        assert_eq!(
            subs,
            [
                "feature_extractor",
                "exhaustive_matcher",
                "global_mapper",
                "image_undistorter"
            ]
        );
        assert!(ColmapPlan::default().fallback_to_incremental);
        assert!(cmds[0]
            .args
            .windows(2)
            .any(|w| w[0] == "--ImageReader.single_camera" && w[1] == "1"));
    }

    #[test]
    fn incremental_override_uses_mapper() {
        let plan = ColmapPlan {
            mapper: MapperKind::Incremental,
            fallback_to_incremental: false,
            ..ColmapPlan::default()
        };
        let paths = ColmapPaths::for_sfm_dir(Path::new("sfm"));
        let cmds = build_colmap_commands(Path::new("frames"), &paths, &plan);
        assert_eq!(cmds[2].subcommand, "mapper");
    }

    #[test]
    fn auto_mode_prefers_global_with_fallback() {
        let plan = ColmapPlan::from_mode(MapperMode::Auto);
        assert_eq!(plan.mapper, MapperKind::Global);
        assert!(plan.fallback_to_incremental);
        let forced = ColmapPlan::from_mode(MapperMode::Global);
        assert_eq!(forced.mapper, MapperKind::Global);
        assert!(!forced.fallback_to_incremental);
    }

    #[test]
    fn video_plan_can_use_sequential_matcher() {
        let plan = ColmapPlan {
            matcher: MatcherKind::Sequential,
            ..ColmapPlan::default()
        };
        let paths = ColmapPaths::for_sfm_dir(Path::new("sfm"));
        let cmds = build_colmap_commands(Path::new("frames"), &paths, &plan);
        assert_eq!(cmds[1].subcommand, "sequential_matcher");
    }
}
