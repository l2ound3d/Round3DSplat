//! Video/still ingest and ffmpeg frame extraction.

use std::path::{Path, PathBuf};
use std::process::Command;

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
    #[error("ffmpeg failed: {0}")]
    Ffmpeg(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a supported media path: {0}")]
    Unsupported(PathBuf),
}

const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "mov", "mkv", "avi", "webm", "m4v", "wmv", "ts", "m2ts", "mpg", "mpeg",
];

const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp"];

pub fn is_video_path(path: &Path) -> bool {
    ext_in(path, VIDEO_EXTENSIONS)
}

pub fn is_image_path(path: &Path) -> bool {
    ext_in(path, IMAGE_EXTENSIONS)
}

fn ext_in(path: &Path, exts: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| exts.iter().any(|x| e.eq_ignore_ascii_case(x)))
        .unwrap_or(false)
}

/// Build ffmpeg argv (without the binary) for frame extraction.
///
/// Output pattern: `<out_dir>/frame_%06d.jpg`
pub fn build_extract_args(video: &Path, out_dir: &Path, policy: FramePolicy) -> Vec<String> {
    let pattern = out_dir.join("frame_%06d.jpg");
    let mut args = vec!["-y".into(), "-i".into(), video.display().to_string()];
    match policy {
        FramePolicy::FixedFps { fps } => {
            args.push("-vf".into());
            args.push(format!("fps={fps}"));
        }
        FramePolicy::SceneDetect { max_fps } => {
            // Conservative scene-detect expression with fps cap; may over-extract
            // on noisy video — callers can switch to FixedFps.
            args.push("-vf".into());
            args.push(format!("select='gt(scene,0.3)',fps={max_fps}"));
            args.push("-fps_mode".into());
            args.push("vfr".into());
        }
    }
    args.push("-q:v".into());
    args.push("2".into());
    args.push(pattern.display().to_string());
    args
}

/// Run ffmpeg to extract frames. Returns sorted frame paths.
pub fn extract_frames(
    ffmpeg: &Path,
    video: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    policy: FramePolicy,
) -> Result<Vec<PathBuf>, MediaError> {
    let video = video.as_ref();
    let out_dir = out_dir.as_ref();
    if !is_video_path(video) {
        return Err(MediaError::Unsupported(video.to_path_buf()));
    }
    std::fs::create_dir_all(out_dir)?;
    clear_frame_images(out_dir)?;
    let args = build_extract_args(video, out_dir, policy);
    let status = Command::new(ffmpeg)
        .args(&args)
        .status()
        .map_err(|e| MediaError::Ffmpeg(format!("spawn {}: {e}", ffmpeg.display())))?;
    if !status.success() {
        return Err(MediaError::Ffmpeg(format!(
            "exit {status} ({})",
            ffmpeg.display()
        )));
    }
    list_frames(out_dir)
}

/// Remove prior extract artifacts so a re-run does not mix stale frames.
fn clear_frame_images(out_dir: &Path) -> Result<(), MediaError> {
    if !out_dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(out_dir)? {
        let path = entry?.path();
        if is_image_path(&path) {
            let _ = std::fs::remove_file(&path);
        }
    }
    Ok(())
}

fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

fn source_lives_in_dir(src: &Path, dir: &Path) -> bool {
    match src.parent() {
        Some(parent) => same_dir(parent, dir),
        None => false,
    }
}

/// Copy or link still images into `out_dir` (sorted by name).
pub fn import_stills(
    sources: &[PathBuf],
    out_dir: impl AsRef<Path>,
) -> Result<Vec<PathBuf>, MediaError> {
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir)?;
    let mut images: Vec<&PathBuf> = sources.iter().filter(|p| is_image_path(p)).collect();
    images.sort();

    // Never clear when sources already live in out_dir (e.g. input == frames_dir).
    if images.iter().any(|src| source_lives_in_dir(src, out_dir)) {
        return list_frames(out_dir);
    }

    clear_frame_images(out_dir)?;
    let mut out = Vec::with_capacity(images.len());
    for (i, src) in images.into_iter().enumerate() {
        let ext = src.extension().and_then(|e| e.to_str()).unwrap_or("jpg");
        let dest = out_dir.join(format!("frame_{i:06}.{ext}"));
        std::fs::copy(src, &dest)?;
        out.push(dest);
    }
    Ok(out)
}

/// True when a directory should never be treated as media input (project outputs).
pub fn is_skipped_output_dir(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name == "Round3DSplat" || name.ends_with("_Round3DSplat"))
}

/// Import a single media path: video → extract; image → copy; directory → copy images.
pub fn ingest_media(
    ffmpeg: &Path,
    input: &Path,
    frames_dir: &Path,
    policy: FramePolicy,
) -> Result<Vec<PathBuf>, MediaError> {
    if input.is_dir() {
        if is_skipped_output_dir(input) {
            return Err(MediaError::Unsupported(input.to_path_buf()));
        }
        // Same folder as frames_dir: reuse existing images; clearing would wipe sources.
        if same_dir(input, frames_dir) {
            return list_frames(frames_dir);
        }
        let mut sources = Vec::new();
        for entry in std::fs::read_dir(input)? {
            let path = entry?.path();
            // Never descend into / copy from Round3DSplat output trees.
            if path.is_dir() && is_skipped_output_dir(&path) {
                continue;
            }
            if is_image_path(&path) {
                sources.push(path);
            }
        }
        return import_stills(&sources, frames_dir);
    }
    if is_video_path(input) {
        return extract_frames(ffmpeg, input, frames_dir, policy);
    }
    if is_image_path(input) {
        return import_stills(&[input.to_path_buf()], frames_dir);
    }
    Err(MediaError::Unsupported(input.to_path_buf()))
}

pub fn list_frames(dir: &Path) -> Result<Vec<PathBuf>, MediaError> {
    let mut frames = Vec::new();
    if !dir.exists() {
        return Ok(frames);
    }
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if is_image_path(&path) {
            frames.push(path);
        }
    }
    frames.sort();
    Ok(frames)
}

/// Count still images for a dropped/browsed input (folder or single image).
///
/// Returns `None` for videos (frame count unknown until extract) or unsupported paths.
pub fn count_input_images(input: &Path) -> Option<usize> {
    if input.is_dir() {
        if is_skipped_output_dir(input) {
            return None;
        }
        let mut n = 0usize;
        let entries = std::fs::read_dir(input).ok()?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() && is_skipped_output_dir(&path) {
                continue;
            }
            if is_image_path(&path) {
                n += 1;
            }
        }
        return Some(n);
    }
    if is_image_path(input) {
        return Some(1);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_fps_args_include_fps_filter_and_pattern() {
        let args = build_extract_args(
            Path::new("clip.mp4"),
            Path::new("/tmp/frames"),
            FramePolicy::FixedFps { fps: 3 },
        );
        assert!(args.windows(2).any(|w| w[0] == "-vf" && w[1] == "fps=3"));
        assert_eq!(args[0], "-y");
        assert!(args.iter().any(|a| a.ends_with("frame_%06d.jpg")));
        assert!(args.contains(&"clip.mp4".to_string()));
    }

    #[test]
    fn scene_detect_args_include_select_filter() {
        let args = build_extract_args(
            Path::new("a.mov"),
            Path::new("out"),
            FramePolicy::SceneDetect { max_fps: 5 },
        );
        let vf = args
            .windows(2)
            .find(|w| w[0] == "-vf")
            .map(|w| w[1].as_str())
            .unwrap();
        assert!(vf.contains("scene"));
        assert!(vf.contains("fps=5"));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "-fps_mode" && w[1] == "vfr"));
        assert!(!args.iter().any(|a| a == "-vsync"));
    }

    #[test]
    fn video_extension_detection() {
        assert!(is_video_path(Path::new("x.MP4")));
        assert!(!is_video_path(Path::new("x.jpg")));
        assert!(is_image_path(Path::new("x.PNG")));
        assert_eq!(count_input_images(Path::new("clip.mp4")), None);
        assert_eq!(count_input_images(Path::new("shot.jpg")), Some(1));
    }

    #[test]
    fn skips_round3dsplat_output_dirs() {
        assert!(is_skipped_output_dir(Path::new("/data/Round3DSplat")));
        assert!(is_skipped_output_dir(Path::new(
            r"D:\cap\clip_Round3DSplat"
        )));
        assert!(!is_skipped_output_dir(Path::new("/data/frames")));
    }

    #[test]
    fn import_stills_same_dir_does_not_wipe_sources() {
        let dir = std::env::temp_dir().join(format!("r3d-stills-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("shot_a.jpg");
        let b = dir.join("shot_b.png");
        std::fs::write(&a, b"a").unwrap();
        std::fs::write(&b, b"b").unwrap();

        let frames = import_stills(&[a.clone(), b.clone()], &dir).unwrap();
        assert!(a.is_file(), "source wiped");
        assert!(b.is_file(), "source wiped");
        assert_eq!(frames.len(), 2);

        let via_ingest =
            ingest_media(Path::new("ffmpeg"), &dir, &dir, FramePolicy::default()).unwrap();
        assert!(a.is_file());
        assert!(b.is_file());
        assert_eq!(via_ingest.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
