//! Most-recently-used open paths (`<exe_dir>/runtime_state/recent_files.json`).

use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Hard cap for Open Recent (newest first).
pub const RECENT_FILES_MAX: usize = 10;

/// MRU list persisted beside the portable exe — never under `%APPDATA%`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecentFiles {
    #[serde(default)]
    paths: Vec<PathBuf>,
}

impl RecentFiles {
    pub fn new() -> Self {
        Self { paths: Vec::new() }
    }

    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    /// Load from disk. Missing or invalid files yield an empty list.
    pub fn load(path: &Path) -> Self {
        let Ok(bytes) = fs::read(path) else {
            return Self::new();
        };
        serde_json::from_slice::<RecentFiles>(&bytes).unwrap_or_default()
    }

    /// Atomic write (temp + rename), creating parent dirs as needed.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_vec_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tmp = path.with_extension("json.tmp");
        {
            let mut f = fs::File::create(&tmp)?;
            use std::io::Write;
            f.write_all(&body)?;
            f.write_all(b"\n")?;
            f.sync_all()?;
        }
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Insert `path` at the front, dedupe (case-sensitive path equality), cap at [`RECENT_FILES_MAX`].
    pub fn record(&mut self, path: PathBuf) {
        if path.as_os_str().is_empty() {
            return;
        }
        self.paths.retain(|p| p != &path);
        self.paths.insert(0, path);
        if self.paths.len() > RECENT_FILES_MAX {
            self.paths.truncate(RECENT_FILES_MAX);
        }
    }

    pub fn clear(&mut self) {
        self.paths.clear();
    }

    /// Drop entries whose path no longer exists. Returns true if the list changed.
    pub fn drop_missing(&mut self) -> bool {
        let before = self.paths.len();
        self.paths.retain(|p| p.exists());
        self.paths.len() != before
    }
}

/// `<exe_dir>/runtime_state/recent_files.json` when the exe dir is known.
pub fn runtime_state_recent_files_path() -> Option<PathBuf> {
    let exe = splat_core::exe_dir()?;
    Some(exe.join("runtime_state").join("recent_files.json"))
}

/// Testable Clear Scene field reset (paths / banners / empty-state flag).
pub fn clear_scene_session(
    input_path: &mut String,
    project_root: &mut String,
    ply_path: &mut String,
    status: &mut String,
    error: &mut Option<String>,
    success: &mut Option<String>,
    has_scene: &mut bool,
) {
    input_path.clear();
    project_root.clear();
    ply_path.clear();
    *error = None;
    *success = None;
    *has_scene = false;
    *status = "Drop media or a .ply — LMB orbit, MMB/RMB pan, scroll zoom.".into();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_tmp_root() -> PathBuf {
        if let Ok(raw) = std::env::var("ROUND3DSPLAT_TEST_TMP") {
            let p = PathBuf::from(raw);
            let _ = fs::create_dir_all(&p);
            assert_d_safe(&p);
            return p;
        }
        let p = PathBuf::from(r"D:\_CursorProjects\Round3DSplat\.local\tmp\test-tmp");
        let _ = fs::create_dir_all(&p);
        assert_d_safe(&p);
        p
    }

    fn assert_d_safe(p: &Path) {
        let s = p.to_string_lossy();
        assert!(
            !(s.starts_with("C:") || s.starts_with("c:")),
            "test temp must not use C:\\: {}",
            p.display()
        );
        // Never use the OS temp root (often C:\Users\...\AppData\Local\Temp).
        let os_tmp = std::env::temp_dir();
        assert_ne!(
            p,
            os_tmp.as_path(),
            "test temp must not be std::env::temp_dir()"
        );
    }

    fn test_temp_dir(label: &str) -> PathBuf {
        let dir = test_tmp_root().join(format!(
            "r3d-recent-{}-{}-{}",
            label,
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert_d_safe(&dir);
        dir
    }

    #[test]
    fn record_dedups_and_moves_to_front() {
        let mut r = RecentFiles::new();
        r.record(PathBuf::from(r"D:\a\one.ply"));
        r.record(PathBuf::from(r"D:\a\two.ply"));
        r.record(PathBuf::from(r"D:\a\one.ply"));
        assert_eq!(
            r.paths(),
            &[
                PathBuf::from(r"D:\a\one.ply"),
                PathBuf::from(r"D:\a\two.ply"),
            ]
        );
    }

    #[test]
    fn record_caps_at_ten_newest_first() {
        let mut r = RecentFiles::new();
        for i in 0..15 {
            r.record(PathBuf::from(format!(r"D:\cap\{i}.ply")));
        }
        assert_eq!(r.paths().len(), RECENT_FILES_MAX);
        assert_eq!(r.paths()[0], PathBuf::from(r"D:\cap\14.ply"));
        assert_eq!(r.paths()[9], PathBuf::from(r"D:\cap\5.ply"));
        assert!(!r.paths().iter().any(|p| p.ends_with("0.ply")));
    }

    #[test]
    fn load_save_roundtrip() {
        let dir = test_temp_dir("roundtrip");
        let path = dir.join("recent_files.json");
        let mut r = RecentFiles::new();
        r.record(PathBuf::from(r"D:\proj\export"));
        r.record(PathBuf::from(r"D:\media\clip.mp4"));
        r.save(&path).unwrap();
        let loaded = RecentFiles::load(&path);
        assert_eq!(loaded, r);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_missing_yields_empty() {
        let dir = test_temp_dir("missing");
        let path = dir.join("nope.json");
        assert!(RecentFiles::load(&path).paths().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn drop_missing_paths_and_clear() {
        let dir = test_temp_dir("drop-missing");
        let keep = dir.join("keep.ply");
        fs::write(&keep, b"ply\n").unwrap();
        let gone = dir.join("gone.ply");
        let mut r = RecentFiles::new();
        r.record(gone);
        r.record(keep.clone());
        assert!(r.drop_missing());
        assert_eq!(r.paths(), &[keep]);
        r.clear();
        assert!(r.paths().is_empty());
        let path = dir.join("recent_files.json");
        r.save(&path).unwrap();
        assert!(RecentFiles::load(&path).paths().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_scene_session_snapshot_resets() {
        // Pure reset contract used by Clear Scene (Ctrl+N).
        let mut input = String::from(r"D:\media");
        let mut project_root = String::from(r"D:\media\Round3DSplat");
        let mut ply = String::from(r"D:\media\Round3DSplat\export\point_cloud.ply");
        let mut status = String::from("Loaded 12 Gaussians");
        let mut error = Some(String::from("boom"));
        let mut success = Some(String::from("ok"));
        let mut has_scene = true;

        clear_scene_session(
            &mut input,
            &mut project_root,
            &mut ply,
            &mut status,
            &mut error,
            &mut success,
            &mut has_scene,
        );

        assert!(input.is_empty());
        assert!(project_root.is_empty());
        assert!(ply.is_empty());
        assert!(error.is_none());
        assert!(success.is_none());
        assert!(!has_scene);
        assert!(status.to_ascii_lowercase().contains("drop"));
    }
}
