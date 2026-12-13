//! Discover / configure external tools (ffmpeg, COLMAP, Python).
//!
//! Resolution order:
//! 1. CLI / explicit overrides (`--python`, …)
//! 2. Env overrides (`ROUND3DSPLAT_*`)
//! 3. Paths under `<exe_dir>/runtime/` (and a few exe-adjacent fallbacks)
//! 4. `PATH` lookup for ffmpeg/COLMAP only
//!
//! Python is **not** taken from bare `PATH` (avoids WindowsApps stubs / Hermes
//! agent venvs). Use `--python`, `ROUND3DSPLAT_PYTHON`, a portable
//! `runtime/python`, a project `.venv`, or `uv`-managed interpreters.
//! Windows host notes: `docs/windows-mvp-train.md`, `docs/portable-build.md`.

use serde::{Deserialize, Serialize};
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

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
    #[error("python not found: set {hint}, pass --python, create .venv, or install via uv")]
    PythonNotFound { hint: String },
    #[error("GPU preflight failed: {0}")]
    GpuPreflight(String),
}

impl RuntimePaths {
    /// Resolve ffmpeg/COLMAP/Python: CLI → env → exe `runtime/` → PATH.
    pub fn discover() -> Result<Self, RuntimeError> {
        Self::discover_with_python(None)
    }

    /// Like [`discover`](Self::discover) but honors an explicit `--python` path.
    pub fn discover_with_python(python: Option<&Path>) -> Result<Self, RuntimeError> {
        Ok(Self {
            ffmpeg: resolve_tool(
                "ffmpeg",
                env_keys::FFMPEG,
                &portable_tool_candidates("ffmpeg"),
                &["ffmpeg", "ffmpeg.exe"],
            )?,
            colmap: resolve_tool(
                "colmap",
                env_keys::COLMAP,
                &portable_tool_candidates("colmap"),
                &["colmap", "colmap.exe"],
            )?,
            python: resolve_python(python)?,
            gsplat_worker_dir: resolve_worker_dir(),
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

/// Resolve a usable Python interpreter (never bare PATH — avoids Hermes / Store stubs).
///
/// Order: CLI `--python` → `ROUND3DSPLAT_PYTHON` → exe `runtime/` → project venv → `uv`.
pub fn resolve_python(explicit: Option<&Path>) -> Result<PathBuf, RuntimeError> {
    if let Some(path) = explicit {
        if path_is_usable(path) {
            return Ok(path.to_path_buf());
        }
        return Err(RuntimeError::PythonNotFound {
            hint: format!("--python {}", path.display()),
        });
    }
    if let Ok(value) = env::var(env_keys::PYTHON) {
        let path = PathBuf::from(&value);
        if path_is_usable(&path) {
            return Ok(path);
        }
        return Err(RuntimeError::PythonNotFound {
            hint: env_keys::PYTHON.into(),
        });
    }
    for candidate in portable_python_candidates() {
        if path_is_usable(&candidate) {
            return Ok(candidate);
        }
    }
    for candidate in venv_python_candidates() {
        if path_is_usable(&candidate) {
            return Ok(candidate);
        }
    }
    if let Some(uv_py) = find_uv_python() {
        return Ok(uv_py);
    }
    Err(RuntimeError::PythonNotFound {
        hint: env_keys::PYTHON.into(),
    })
}

/// Directory containing the running binary, when available.
pub fn exe_dir() -> Option<PathBuf> {
    env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
}

/// `<exe_dir>/runtime` when that folder exists.
pub fn portable_runtime_dir() -> Option<PathBuf> {
    let dir = exe_dir()?.join("runtime");
    dir.is_dir().then_some(dir)
}

fn portable_tool_candidates(tool: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(exe) = exe_dir() else {
        return out;
    };
    let runtime = exe.join("runtime");
    #[cfg(windows)]
    let exe_name = format!("{tool}.exe");
    #[cfg(not(windows))]
    let exe_name = tool.to_string();
    // Common portable layouts.
    out.push(runtime.join(&exe_name));
    out.push(runtime.join("bin").join(&exe_name));
    out.push(runtime.join(tool).join(&exe_name));
    out.push(exe.join(&exe_name));
    out
}

fn portable_python_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(exe) = exe_dir() else {
        return out;
    };
    let runtime = exe.join("runtime");
    // Embeddable / relocated installs put python.exe at the tree root.
    out.push(runtime.join("python").join("python.exe"));
    out.push(runtime.join("python").join("python"));
    // Windows venv staged as runtime/python/ (Scripts/python.exe).
    out.push(runtime.join("python").join("Scripts").join("python.exe"));
    out.push(runtime.join("python").join("bin").join("python3"));
    out.push(runtime.join("python").join("bin").join("python"));
    out.push(runtime.join(".venv").join("Scripts").join("python.exe"));
    out.push(runtime.join(".venv").join("bin").join("python3"));
    out.push(runtime.join(".venv").join("bin").join("python"));
    out.push(runtime.join("Scripts").join("python.exe"));
    out
}

/// Locate `workers/gsplat`: env override, else portable beside the exe.
pub fn discover_gsplat_worker_dir() -> Option<PathBuf> {
    if let Some(value) = env::var_os(env_keys::WORKER_DIR) {
        let path = PathBuf::from(value);
        if path.is_dir() {
            return Some(path);
        }
    }
    if let Some(exe) = exe_dir() {
        for candidate in [
            exe.join("runtime").join("workers").join("gsplat"),
            exe.join("workers").join("gsplat"),
        ] {
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
    }
    None
}

fn resolve_worker_dir() -> Option<PathBuf> {
    discover_gsplat_worker_dir()
}

fn venv_python_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    // Walk cwd and a few parents for project .venv / venv.
    let mut dir = Some(cwd.as_path());
    for _ in 0..4 {
        let Some(d) = dir else { break };
        out.push(d.join(".venv").join("Scripts").join("python.exe"));
        out.push(d.join(".venv").join("bin").join("python3"));
        out.push(d.join(".venv").join("bin").join("python"));
        out.push(d.join("venv").join("Scripts").join("python.exe"));
        out.push(d.join("venv").join("bin").join("python3"));
        dir = d.parent();
    }
    out
}

fn find_uv_python() -> Option<PathBuf> {
    let uv = find_on_path("uv")?;
    let mut cmd = Command::new(uv);
    cmd.args(["python", "find"]);
    apply_create_no_window(&mut cmd);
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text.lines().next()?.trim();
    if line.is_empty() {
        return None;
    }
    let path = PathBuf::from(line);
    path_is_usable(&path).then_some(path)
}

/// Verify torch + gsplat import and CUDA sm_120 (Blackwell / RTX 5090) before GPU train.
pub fn preflight_gpu_python(python: &Path) -> Result<(), RuntimeError> {
    let script = r#"
import sys
try:
    import torch
    import gsplat  # noqa: F401
except Exception as exc:
    print(f"import_failed:{exc}", file=sys.stderr)
    sys.exit(2)
if not torch.cuda.is_available():
    print("cuda_unavailable", file=sys.stderr)
    sys.exit(3)
major, minor = torch.cuda.get_device_capability(0)
sm = f"sm_{major}{minor}"
print(sm)
if (major, minor) != (12, 0):
    print(f"need_sm_120_got_{sm}", file=sys.stderr)
    sys.exit(4)
"#;
    run_python_preflight(python, script, "torch+gsplat+sm_120")
}

/// Verify `examples/simple_trainer.py` + tyro (and friends) before COLMAP/GPU train.
///
/// The gsplat pip wheel omits examples/. Portable builds ship them under
/// `workers/gsplat/examples/`; `GSPLAT_SIMPLE_TRAINER` remains an override.
pub fn preflight_gsplat_trainer(
    python: &Path,
    worker_dir: Option<&Path>,
) -> Result<(), RuntimeError> {
    let worker = worker_dir
        .map(|p| p.display().to_string())
        .unwrap_or_default()
        // Escape for embedding in a Python string literal.
        .replace('\\', "\\\\")
        .replace('\'', "\\'");
    let script = format!(
        r#"
import os, sys
from pathlib import Path

WORKER_DIR = Path(r'{worker}') if r'{worker}' else None

def find_trainer():
    cands = []
    env = os.environ.get("GSPLAT_SIMPLE_TRAINER", "").strip()
    if env:
        cands.append(Path(env))
    if WORKER_DIR is not None:
        cands.append(WORKER_DIR / "examples" / "simple_trainer.py")
        runtime = WORKER_DIR.parent.parent
        cands.append(runtime / "gsplat_examples" / "simple_trainer.py")
    try:
        py = Path(sys.executable).resolve()
        for root in (py.parent, py.parent.parent, py.parent.parent.parent):
            cands.append(root / "workers" / "gsplat" / "examples" / "simple_trainer.py")
            cands.append(root / "gsplat_examples" / "simple_trainer.py")
            cands.append(root / "runtime" / "workers" / "gsplat" / "examples" / "simple_trainer.py")
            cands.append(root / "runtime" / "gsplat_examples" / "simple_trainer.py")
    except Exception:
        pass
    try:
        import gsplat
        cands.append(Path(gsplat.__file__).resolve().parent.parent / "examples" / "simple_trainer.py")
    except Exception:
        pass
    seen = set()
    for c in cands:
        try:
            resolved = c.expanduser().resolve()
        except OSError:
            continue
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        if resolved.is_file():
            return resolved
    return None

trainer = find_trainer()
if trainer is None:
    print(
        "simple_trainer_missing: expected workers/gsplat/examples/simple_trainer.py "
        "(portable bundle) or set GSPLAT_SIMPLE_TRAINER",
        file=sys.stderr,
    )
    sys.exit(2)

missing = []
for mod in ("tyro", "tqdm", "yaml", "PIL"):
    try:
        __import__(mod if mod != "PIL" else "PIL.Image")
    except Exception as exc:
        missing.append(f"{{mod}}:{{exc}}")
if missing:
    print("deps_missing:" + ",".join(missing), file=sys.stderr)
    sys.exit(3)
print(str(trainer))
"#
    );
    run_python_preflight(python, &script, "simple_trainer+tyro")
}

fn apply_create_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = cmd;
}

fn run_python_preflight(python: &Path, script: &str, label: &str) -> Result<(), RuntimeError> {
    let mut cmd = Command::new(python);
    cmd.args(["-c", script]);
    apply_create_no_window(&mut cmd);
    let output = cmd
        .output()
        .map_err(|e| RuntimeError::GpuPreflight(format!("spawn {}: {e}", python.display())))?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    Err(RuntimeError::GpuPreflight(format!(
        "{label} check failed (status {}): {}{}",
        output.status,
        stderr.trim(),
        if stdout.trim().is_empty() {
            String::new()
        } else {
            format!(" ({})", stdout.trim())
        }
    )))
}

fn resolve_tool(
    tool: &str,
    env_key: &str,
    portable: &[PathBuf],
    path_names: &[&str],
) -> Result<PathBuf, RuntimeError> {
    // Env (developer / CI overrides) before portable exe layout, then PATH.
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
    for candidate in portable {
        if path_is_usable(candidate) {
            return Ok(candidate.clone());
        }
    }
    for name in path_names {
        if let Some(found) = find_on_path(name) {
            return Ok(found);
        }
    }
    Err(RuntimeError::NotFound {
        tool: tool.into(),
        hint: env_key.into(),
    })
}

/// True only for an existing regular file (not a directory / dangling alias).
pub fn path_is_usable(path: &Path) -> bool {
    path.is_file()
}

/// Return the absolute path to `name` if it exists on `PATH`.
pub fn find_on_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if path_is_usable(&candidate) {
            return Some(candidate);
        }
        // Windows: accept name without extension when PATH entry is exact.
        #[cfg(windows)]
        {
            for ext in ["exe", "bat", "cmd"] {
                let with_ext = dir.join(format!("{name}.{ext}"));
                if path_is_usable(&with_ext) {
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
        #[cfg(windows)]
        let fake = dir.join("my-ffmpeg.exe");
        #[cfg(not(windows))]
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
        let resolved = resolve_tool("ffmpeg", env_keys::FFMPEG, &[], &["ffmpeg"]).unwrap();
        assert_eq!(resolved, fake);
        env::remove_var(env_keys::FFMPEG);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn env_wins_over_portable_candidate() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = env::temp_dir().join(format!("r3d-portable-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let portable = dir.join("portable-ffmpeg.exe");
        let env_tool = dir.join("env-ffmpeg.exe");
        fs::write(&portable, b"x").unwrap();
        fs::write(&env_tool, b"x").unwrap();
        env::set_var(env_keys::FFMPEG, &env_tool);
        let resolved =
            resolve_tool("ffmpeg", env_keys::FFMPEG, &[portable.clone()], &["ffmpeg"]).unwrap();
        assert_eq!(resolved, env_tool);
        env::remove_var(env_keys::FFMPEG);
        let resolved_portable =
            resolve_tool("ffmpeg", env_keys::FFMPEG, &[portable.clone()], &["ffmpeg"]).unwrap();
        assert_eq!(resolved_portable, portable);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn path_is_usable_requires_file() {
        let dir = env::temp_dir().join(format!("r3d-usable-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(!path_is_usable(&dir));
        let file = dir.join("tool.bin");
        fs::write(&file, b"x").unwrap();
        assert!(path_is_usable(&file));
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

    #[test]
    fn resolve_python_prefers_explicit() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = env::temp_dir().join(format!("r3d-py-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let py = dir.join("python.exe");
        fs::write(&py, b"x").unwrap();
        env::remove_var(env_keys::PYTHON);
        let resolved = resolve_python(Some(&py)).unwrap();
        assert_eq!(resolved, py);
        let _ = fs::remove_dir_all(&dir);
    }
}
