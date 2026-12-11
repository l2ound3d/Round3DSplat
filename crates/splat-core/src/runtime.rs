//! Discover / configure external tools (ffmpeg, COLMAP, Python).
//!
//! Portable `runtime/` bundles come later. For MVP, bring-your-own paths via
//! env vars (preferred) or `PATH` lookup. Windows host notes:
//! `docs/windows-mvp-train.md`.

use serde::{Deserialize, Serialize};
use std::env;
use std::path::{Path, PathBuf};

/// Environment variable names (highest priority first per tool).
pub mod env_keys {
    pub const FFMPEG: &str = "ROUND3DSPLAT_FFMPEG";
    pub const COLMAP: &str = "ROUND3DSPLAT_COLMAP";
    pub const PYTHON: &str = "ROUND3DSPLAT_PYTHON";
    /// Directory containing the gsplat worker entry (`worker.py` or package).
    pub const WORKER_DIR: &str = "ROUND3DSPLAT_GSPLAT_WORKER";
    /// Set to `1`/`true` to allow real GPU training (opt-in; off in CI).
    pub const ALLOW_GPU: &str = "ROUND3DSPLAT_ALLOW_GPU";
}

/// Resolved paths to external binaries used by the MVP pipeline.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimePaths {
    pub ffmpeg: PathBuf,
    pub colmap: PathBuf,
    pub python: PathBuf,
    /// Optional override for `workers/gsplat` location.
    #[serde(default)]
    pub gsplat_worker_dir: Option<PathBuf>,
}

#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error("tool not found: {tool} (set {hint} or add it to PATH)")]
    NotFound { tool: String, hint: String },
}

impl RuntimePaths {
    /// Resolve tools from env overrides, then `PATH`.
    pub fn discover() -> Result<Self, RuntimeError> {
        Ok(Self {
            ffmpeg: resolve_tool("ffmpeg", env_keys::FFMPEG, &["ffmpeg", "ffmpeg.exe"])?,
            colmap: resolve_tool("colmap", env_keys::COLMAP, &["colmap", "colmap.exe"])?,
            python: resolve_tool(
                "python",
                env_keys::PYTHON,
                &["python", "python3", "python.exe"],
            )?,
            gsplat_worker_dir: env::var_os(env_keys::WORKER_DIR).map(PathBuf::from),
        })
    }

    /// Build from explicit paths (tests / config files).
    pub fn from_paths(
        ffmpeg: impl Into<PathBuf>,
        colmap: impl Into<PathBuf>,
        python: impl Into<PathBuf>,
    ) -> Self {
        Self {
            ffmpeg: ffmpeg.into(),
            colmap: colmap.into(),
            python: python.into(),
            gsplat_worker_dir: None,
        }
    }

    /// Whether the process environment opts into real GPU training.
    pub fn allow_gpu_from_env() -> bool {
        match env::var(env_keys::ALLOW_GPU) {
            Ok(v) => matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
            Err(_) => false,
        }
    }
}

fn resolve_tool(tool: &str, env_key: &str, candidates: &[&str]) -> Result<PathBuf, RuntimeError> {
    if let Ok(value) = env::var(env_key) {
        let path = PathBuf::from(value);
        if path_is_usable(&path) {
            return Ok(path);
        }
        return Err(RuntimeError::NotFound {
            tool: tool.into(),
            hint: env_key.into(),
        });
    }
    for name in candidates {
        if let Some(found) = find_on_path(name) {
            return Ok(found);
        }
    }
    Err(RuntimeError::NotFound {
        tool: tool.into(),
        hint: env_key.into(),
    })
}

fn path_is_usable(path: &Path) -> bool {
    path.is_file() || path.exists()
}

/// Return the absolute path to `name` if it exists on `PATH`.
pub fn find_on_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        // Windows: accept name without extension when PATH entry is exact.
        #[cfg(windows)]
        {
            for ext in ["exe", "bat", "cmd"] {
                let with_ext = dir.join(format!("{name}.{ext}"));
                if with_ext.is_file() {
                    return Some(with_ext);
                }
            }
        }
    }
    None
}

/// Documented example paths for the Windows 11 + RTX 5090 host (BYO install).
///
/// These are **examples**, not probed at runtime. See `docs/windows-mvp-train.md`
/// and the project store `docs/5090-deps-install.md`.
pub mod windows_examples {
    pub const COLMAP_BIN: &str = r"C:\Users\sojii\Tools\colmap-4.2.1-cuda\bin\colmap.exe";
    pub const CUDA_HOME: &str = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8";
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn from_paths_keeps_explicit_values() {
        let paths = RuntimePaths::from_paths("/bin/ffmpeg", "/bin/colmap", "/bin/python3");
        assert_eq!(paths.ffmpeg, PathBuf::from("/bin/ffmpeg"));
        assert_eq!(paths.colmap, PathBuf::from("/bin/colmap"));
        assert_eq!(paths.python, PathBuf::from("/bin/python3"));
    }

    #[test]
    fn env_override_wins_over_path() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = env::temp_dir().join(format!("r3d-runtime-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let fake = dir.join("my-ffmpeg");
        fs::write(&fake, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&fake).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&fake, perms).unwrap();
        }

        env::set_var(env_keys::FFMPEG, &fake);
        let resolved = resolve_tool("ffmpeg", env_keys::FFMPEG, &["ffmpeg"]).unwrap();
        assert_eq!(resolved, fake);
        env::remove_var(env_keys::FFMPEG);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn allow_gpu_defaults_false() {
        let _guard = ENV_LOCK.lock().unwrap();
        env::remove_var(env_keys::ALLOW_GPU);
        assert!(!RuntimePaths::allow_gpu_from_env());
        env::set_var(env_keys::ALLOW_GPU, "1");
        assert!(RuntimePaths::allow_gpu_from_env());
        env::remove_var(env_keys::ALLOW_GPU);
    }
}
