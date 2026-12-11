//! COLMAP command builders (quality = incremental mapper).
//!
//! Execution is left to the job supervisor; this crate only constructs argv.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapperKind {
    /// Robust default for object-scale quality.
    Incremental,
    /// Fast path (GLOMAP-in-COLMAP); prune outliers before train.
    Global,
}

impl Default for MapperKind {
    fn default() -> Self {
        Self::Incremental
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
}

impl Default for ColmapPlan {
    fn default() -> Self {
        Self {
            mapper: MapperKind::Incremental,
            matcher: MatcherKind::Exhaustive,
            single_camera: true,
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

/// Build the quality-oriented COLMAP sequence for object-scale captures.
pub fn build_colmap_commands(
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

    match plan.mapper {
        MapperKind::Incremental => cmds.push(ColmapCommand {
            subcommand: "mapper".into(),
            args: vec![
                "--database_path".into(),
                paths.database.display().to_string(),
                "--image_path".into(),
                images_dir.display().to_string(),
                "--output_path".into(),
                paths.sparse.display().to_string(),
            ],
        }),
        MapperKind::Global => cmds.push(ColmapCommand {
            // COLMAP 4.x integrated global mapper (GLOMAP).
            subcommand: "global_mapper".into(),
            args: vec![
                "--database_path".into(),
                paths.database.display().to_string(),
                "--image_path".into(),
                images_dir.display().to_string(),
                "--output_path".into(),
                paths.sparse.display().to_string(),
            ],
        }),
    }

    // Undistort from sparse model 0 (incremental default).
    let sparse0 = paths.sparse.join("0");
    cmds.push(ColmapCommand {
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
    });

    cmds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_plan_uses_incremental_and_exhaustive() {
        let paths = ColmapPaths::for_sfm_dir(Path::new("/proj/sfm"));
        let cmds = build_colmap_commands(Path::new("/proj/frames"), &paths, &ColmapPlan::default());
        let subs: Vec<_> = cmds.iter().map(|c| c.subcommand.as_str()).collect();
        assert_eq!(
            subs,
            [
                "feature_extractor",
                "exhaustive_matcher",
                "mapper",
                "image_undistorter"
            ]
        );
        assert!(cmds[0]
            .args
            .windows(2)
            .any(|w| w[0] == "--ImageReader.single_camera" && w[1] == "1"));
        assert!(cmds[3]
            .args
            .iter()
            .any(|a| a.ends_with("undistorted") || a.contains("undistorted")));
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
