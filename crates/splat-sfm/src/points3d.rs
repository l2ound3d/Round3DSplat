//! COLMAP `points3D.txt` / `points3D.bin` parsers for SfM preview.

use crate::SfmError;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// One sparse reconstruction point (XYZ + optional RGB).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparsePoint {
    pub position: [f32; 3],
    /// 0–1 linear RGB when present; otherwise white.
    pub color: [f32; 3],
}

/// Prefer TXT beside the path, else BIN, under `sparse/0` or `sparse/`.
pub fn resolve_points3d_path(sparse_dir: &Path) -> Option<PathBuf> {
    for root in [sparse_dir.join("0"), sparse_dir.to_path_buf()] {
        let txt = root.join("points3D.txt");
        if txt.is_file() {
            return Some(txt);
        }
        let bin = root.join("points3D.bin");
        if bin.is_file() {
            return Some(bin);
        }
    }
    None
}

/// Load sparse points from a COLMAP `points3D.txt` or `points3D.bin` path.
pub fn load_points3d(path: &Path) -> Result<Vec<SparsePoint>, SfmError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "txt" => load_points3d_txt(path),
        "bin" => load_points3d_bin(path),
        _ => {
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("points3D.txt"))
            {
                load_points3d_txt(path)
            } else {
                load_points3d_bin(path)
            }
        }
    }
}

/// Parse COLMAP text `points3D.txt`.
pub fn load_points3d_txt(path: &Path) -> Result<Vec<SparsePoint>, SfmError> {
    let file = File::open(path).map_err(SfmError::Io)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(SfmError::Io)?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let _id = parts.next();
        let x: f64 = parse_f64(parts.next(), path)?;
        let y: f64 = parse_f64(parts.next(), path)?;
        let z: f64 = parse_f64(parts.next(), path)?;
        let r = parse_u8_opt(parts.next()).unwrap_or(255);
        let g = parse_u8_opt(parts.next()).unwrap_or(255);
        let b = parse_u8_opt(parts.next()).unwrap_or(255);
        out.push(SparsePoint {
            position: [x as f32, y as f32, z as f32],
            color: [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0],
        });
    }
    Ok(out)
}

/// Parse COLMAP binary `points3D.bin` (little-endian).
pub fn load_points3d_bin(path: &Path) -> Result<Vec<SparsePoint>, SfmError> {
    let mut file = File::open(path).map_err(SfmError::Io)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).map_err(SfmError::Io)?;
    if buf.len() < 8 {
        return Err(SfmError::InvalidPoints3d {
            path: path.to_path_buf(),
            reason: "file too short for points3D.bin header".into(),
        });
    }
    let mut off = 0usize;
    let num = read_u64_le(&buf, &mut off)?;
    let mut out = Vec::with_capacity(num.min(1_000_000) as usize);
    for _ in 0..num {
        let _id = read_u64_le(&buf, &mut off)?;
        let x = read_f64_le(&buf, &mut off)?;
        let y = read_f64_le(&buf, &mut off)?;
        let z = read_f64_le(&buf, &mut off)?;
        let r = read_u8(&buf, &mut off)?;
        let g = read_u8(&buf, &mut off)?;
        let b = read_u8(&buf, &mut off)?;
        let _error = read_f64_le(&buf, &mut off)?;
        let track_len = read_u64_le(&buf, &mut off)?;
        let track_bytes = track_len
            .checked_mul(8)
            .ok_or_else(|| SfmError::InvalidPoints3d {
                path: path.to_path_buf(),
                reason: "track length overflow".into(),
            })?;
        if off + track_bytes as usize > buf.len() {
            return Err(SfmError::InvalidPoints3d {
                path: path.to_path_buf(),
                reason: "truncated track data".into(),
            });
        }
        off += track_bytes as usize;
        out.push(SparsePoint {
            position: [x as f32, y as f32, z as f32],
            color: [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0],
        });
    }
    Ok(out)
}

fn parse_f64(raw: Option<&str>, path: &Path) -> Result<f64, SfmError> {
    let s = raw.ok_or_else(|| SfmError::InvalidPoints3d {
        path: path.to_path_buf(),
        reason: "missing xyz field".into(),
    })?;
    s.parse().map_err(|_| SfmError::InvalidPoints3d {
        path: path.to_path_buf(),
        reason: format!("invalid float '{s}'"),
    })
}

fn parse_u8_opt(raw: Option<&str>) -> Option<u8> {
    raw.and_then(|s| s.parse().ok())
}

fn read_u64_le(buf: &[u8], off: &mut usize) -> Result<u64, SfmError> {
    if *off + 8 > buf.len() {
        return Err(SfmError::InvalidPoints3d {
            path: PathBuf::from("points3D.bin"),
            reason: "unexpected EOF reading u64".into(),
        });
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[*off..*off + 8]);
    *off += 8;
    Ok(u64::from_le_bytes(b))
}

fn read_f64_le(buf: &[u8], off: &mut usize) -> Result<f64, SfmError> {
    if *off + 8 > buf.len() {
        return Err(SfmError::InvalidPoints3d {
            path: PathBuf::from("points3D.bin"),
            reason: "unexpected EOF reading f64".into(),
        });
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[*off..*off + 8]);
    *off += 8;
    Ok(f64::from_le_bytes(b))
}

fn read_u8(buf: &[u8], off: &mut usize) -> Result<u8, SfmError> {
    if *off >= buf.len() {
        return Err(SfmError::InvalidPoints3d {
            path: PathBuf::from("points3D.bin"),
            reason: "unexpected EOF reading u8".into(),
        });
    }
    let v = buf[*off];
    *off += 1;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parse_points3d_txt_skips_comments() {
        let dir = std::env::temp_dir().join(format!("r3d-p3d-txt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("points3D.txt");
        let mut f = File::create(&path).unwrap();
        writeln!(f, "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]").unwrap();
        writeln!(f, "1 0.5 -1.0 2.0 10 20 30 0.1 2 1 0 2 1").unwrap();
        writeln!(f, "2 1.0 1.0 1.0 255 0 0 0.2").unwrap();
        let pts = load_points3d_txt(&path).unwrap();
        assert_eq!(pts.len(), 2);
        assert!((pts[0].position[0] - 0.5).abs() < 1e-5);
        assert!((pts[0].color[0] - 10.0 / 255.0).abs() < 1e-5);
        assert!((pts[1].color[0] - 1.0).abs() < 1e-5);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_points3d_bin_roundtrip_layout() {
        let dir = std::env::temp_dir().join(format!("r3d-p3d-bin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("points3D.bin");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u64.to_le_bytes()); // num
        bytes.extend_from_slice(&42u64.to_le_bytes()); // id
        bytes.extend_from_slice(&1.5f64.to_le_bytes());
        bytes.extend_from_slice(&(-2.5f64).to_le_bytes());
        bytes.extend_from_slice(&3.25f64.to_le_bytes());
        bytes.extend_from_slice(&[100u8, 150u8, 200u8]);
        bytes.extend_from_slice(&0.01f64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // empty track
        std::fs::write(&path, &bytes).unwrap();
        let pts = load_points3d_bin(&path).unwrap();
        assert_eq!(pts.len(), 1);
        assert!((pts[0].position[0] - 1.5).abs() < 1e-5);
        assert!((pts[0].position[1] + 2.5).abs() < 1e-5);
        assert!((pts[0].color[2] - 200.0 / 255.0).abs() < 1e-5);
        let resolved = resolve_points3d_path(&dir).unwrap();
        assert_eq!(resolved, path);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
