//! Minimal 3DGS PLY loader (ASCII + binary little-endian).

use crate::{Gaussian, SplatScene, ViewerError};
use glam::Vec3;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLe,
}

#[derive(Debug, Clone)]
struct Prop {
    name: String,
    kind: PropKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PropKind {
    F32,
    F64,
    I32,
    U8,
    Other(u8),
}

impl PropKind {
    fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 => 8,
            Self::U8 => 1,
            Self::Other(n) => n as usize,
        }
    }

    fn parse(type_name: &str) -> Self {
        match type_name {
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            "int" | "int32" => Self::I32,
            "uchar" | "uint8" | "char" => Self::U8,
            "ushort" | "uint16" => Self::Other(2),
            "uint" | "uint32" => Self::Other(4),
            _ => Self::Other(4),
        }
    }
}

/// Load a 3D Gaussian Splatting PLY into a [`SplatScene`].
pub fn load_ply(path: impl AsRef<Path>) -> Result<SplatScene, ViewerError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| ViewerError::Io(path.to_path_buf(), e))?;
    let mut reader = BufReader::new(file);
    let (format, vertex_count, props) = parse_header(&mut reader, path)?;
    let gaussians = match format {
        PlyFormat::Ascii => read_ascii(&mut reader, vertex_count, &props)?,
        PlyFormat::BinaryLe => read_binary_le(&mut reader, vertex_count, &props)?,
    };
    if gaussians.is_empty() {
        return Err(ViewerError::Empty(path.to_path_buf()));
    }
    Ok(SplatScene::from_gaussians(path.to_path_buf(), gaussians))
}

fn parse_header<R: BufRead>(
    reader: &mut R,
    path: &Path,
) -> Result<(PlyFormat, usize, Vec<Prop>), ViewerError> {
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| ViewerError::Io(path.to_path_buf(), e))?;
    if !line.trim().eq_ignore_ascii_case("ply") {
        return Err(ViewerError::InvalidPly(
            path.to_path_buf(),
            "missing ply magic".into(),
        ));
    }

    let mut format = None;
    let mut vertex_count = None;
    let mut props = Vec::new();
    let mut in_vertex = false;

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| ViewerError::Io(path.to_path_buf(), e))?;
        if n == 0 {
            return Err(ViewerError::InvalidPly(
                path.to_path_buf(),
                "unexpected EOF in header".into(),
            ));
        }
        let trimmed = line.trim();
        if trimmed == "end_header" {
            break;
        }
        if trimmed.starts_with("comment") || trimmed.starts_with("obj_info") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("format ") {
            format = Some(if rest.starts_with("ascii") {
                PlyFormat::Ascii
            } else if rest.starts_with("binary_little_endian") {
                PlyFormat::BinaryLe
            } else {
                return Err(ViewerError::InvalidPly(
                    path.to_path_buf(),
                    format!("unsupported format: {rest}"),
                ));
            });
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("element ") {
            let mut parts = rest.split_whitespace();
            let name = parts.next().unwrap_or("");
            let count: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            in_vertex = name == "vertex";
            if in_vertex {
                vertex_count = Some(count);
                props.clear();
            }
            continue;
        }
        if in_vertex {
            if let Some(rest) = trimmed.strip_prefix("property ") {
                let mut parts = rest.split_whitespace();
                let ty = parts.next().unwrap_or("float");
                if ty == "list" {
                    // Skip list properties (rare in 3DGS PLY).
                    continue;
                }
                let name = parts.next().unwrap_or("").to_string();
                props.push(Prop {
                    name,
                    kind: PropKind::parse(ty),
                });
            }
        }
    }

    let format = format
        .ok_or_else(|| ViewerError::InvalidPly(path.to_path_buf(), "missing format".into()))?;
    let vertex_count = vertex_count.ok_or_else(|| {
        ViewerError::InvalidPly(path.to_path_buf(), "missing vertex element".into())
    })?;
    Ok((format, vertex_count, props))
}

fn index_map(props: &[Prop]) -> HashMap<&str, usize> {
    props
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.as_str(), i))
        .collect()
}

fn gaussian_from_values(vals: &HashMap<&str, f32>) -> Option<Gaussian> {
    let x = *vals.get("x")?;
    let y = *vals.get("y")?;
    let z = *vals.get("z")?;
    let f_dc_0 = vals.get("f_dc_0").copied().unwrap_or(0.0);
    let f_dc_1 = vals.get("f_dc_1").copied().unwrap_or(0.0);
    let f_dc_2 = vals.get("f_dc_2").copied().unwrap_or(0.0);
    // SH0 DC → linear RGB (approx).
    const SH_C0: f32 = 0.282_094_79;
    let r = (0.5 + SH_C0 * f_dc_0).clamp(0.0, 1.0);
    let g = (0.5 + SH_C0 * f_dc_1).clamp(0.0, 1.0);
    let b = (0.5 + SH_C0 * f_dc_2).clamp(0.0, 1.0);
    let opacity_logit = vals.get("opacity").copied().unwrap_or(0.0);
    let opacity = 1.0 / (1.0 + (-opacity_logit).exp());
    let sx = vals.get("scale_0").copied().unwrap_or(-5.0).exp();
    let sy = vals.get("scale_1").copied().unwrap_or(-5.0).exp();
    let sz = vals.get("scale_2").copied().unwrap_or(-5.0).exp();
    let radius = (sx * sx + sy * sy + sz * sz).sqrt().max(1e-4);
    Some(Gaussian {
        position: Vec3::new(x, y, z),
        color: [r, g, b],
        opacity: opacity.clamp(0.0, 1.0),
        radius,
    })
}

fn read_ascii<R: BufRead>(
    reader: &mut R,
    count: usize,
    props: &[Prop],
) -> Result<Vec<Gaussian>, ViewerError> {
    let names: Vec<&str> = props.iter().map(|p| p.name.as_str()).collect();
    let mut out = Vec::with_capacity(count.min(4_000_000));
    let mut line = String::new();
    for _ in 0..count {
        line.clear();
        reader.read_line(&mut line)?;
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < names.len() {
            continue;
        }
        let mut vals = HashMap::new();
        for (name, field) in names.iter().zip(fields.iter()) {
            if let Ok(v) = field.parse::<f32>() {
                vals.insert(*name, v);
            }
        }
        if let Some(g) = gaussian_from_values(&vals) {
            out.push(g);
        }
    }
    Ok(out)
}

fn read_binary_le<R: Read>(
    reader: &mut R,
    count: usize,
    props: &[Prop],
) -> Result<Vec<Gaussian>, ViewerError> {
    let stride: usize = props.iter().map(|p| p.kind.size()).sum();
    if stride == 0 {
        return Ok(Vec::new());
    }
    let idx = index_map(props);
    let mut buf = vec![0u8; stride];
    let mut out = Vec::with_capacity(count.min(4_000_000));
    for _ in 0..count {
        reader.read_exact(&mut buf)?;
        let mut vals: HashMap<&str, f32> = HashMap::new();
        let mut offset = 0usize;
        for prop in props {
            let v = match prop.kind {
                PropKind::F32 => {
                    let v = f32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
                    offset += 4;
                    v
                }
                PropKind::F64 => {
                    let v = f64::from_le_bytes(buf[offset..offset + 8].try_into().unwrap()) as f32;
                    offset += 8;
                    v
                }
                PropKind::I32 => {
                    let v = i32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()) as f32;
                    offset += 4;
                    v
                }
                PropKind::U8 => {
                    let v = buf[offset] as f32;
                    offset += 1;
                    v
                }
                PropKind::Other(n) => {
                    offset += n as usize;
                    continue;
                }
            };
            vals.insert(prop.name.as_str(), v);
        }
        let _ = &idx;
        if let Some(g) = gaussian_from_values(&vals) {
            out.push(g);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn loads_ascii_placeholder_ply() {
        let dir = std::env::temp_dir().join(format!("r3d-ply-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.ply");
        let mut f = File::create(&path).unwrap();
        write!(
            f,
            "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nproperty float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nend_header\n0 0 0 1 0 0 0 -4 -4 -4\n1 0 0 0 1 0 0 -4 -4 -4\n"
        )
        .unwrap();
        let scene = load_ply(&path).unwrap();
        assert_eq!(scene.len(), 2);
        assert!(scene.source.ends_with("tiny.ply"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
