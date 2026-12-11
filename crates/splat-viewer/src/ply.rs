//! Minimal 3DGS PLY loader (ASCII + binary little-endian).
//!
//! Property locations are resolved once from the header (field index + byte
//! offset). Per-vertex parsing never builds a HashMap.

use crate::{Gaussian, SplatScene, ViewerError};
use glam::Vec3;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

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

/// Resolved header locations for the fields we care about.
#[derive(Debug, Clone)]
struct VertexLayout {
    /// Total vertex byte size (binary).
    stride: usize,
    x: FieldLoc,
    y: FieldLoc,
    z: FieldLoc,
    f_dc_0: Option<FieldLoc>,
    f_dc_1: Option<FieldLoc>,
    f_dc_2: Option<FieldLoc>,
    opacity: Option<FieldLoc>,
    scale_0: Option<FieldLoc>,
    scale_1: Option<FieldLoc>,
    scale_2: Option<FieldLoc>,
}

#[derive(Debug, Clone, Copy)]
struct FieldLoc {
    /// Property index within the vertex element (ASCII column).
    index: usize,
    /// Byte offset within the binary vertex record.
    byte_offset: usize,
    kind: PropKind,
}

/// Load a 3D Gaussian Splatting PLY into a [`SplatScene`].
pub fn load_ply(path: impl AsRef<Path>) -> Result<SplatScene, ViewerError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| ViewerError::Io(path.to_path_buf(), e))?;
    let mut reader = BufReader::new(file);
    let (format, vertex_count, props) = parse_header(&mut reader, path)?;
    let layout = VertexLayout::from_props(&props).ok_or_else(|| {
        ViewerError::InvalidPly(path.to_path_buf(), "missing x/y/z vertex properties".into())
    })?;
    let gaussians = match format {
        PlyFormat::Ascii => read_ascii(&mut reader, vertex_count, &layout)?,
        PlyFormat::BinaryLe => read_binary_le(&mut reader, vertex_count, &layout)?,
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

impl VertexLayout {
    fn from_props(props: &[Prop]) -> Option<Self> {
        let mut byte_offsets = Vec::with_capacity(props.len());
        let mut running = 0usize;
        for p in props {
            byte_offsets.push(running);
            running += p.kind.size();
        }

        let loc = |name: &str| -> Option<FieldLoc> {
            props.iter().enumerate().find_map(|(i, p)| {
                (p.name == name).then_some(FieldLoc {
                    index: i,
                    byte_offset: byte_offsets[i],
                    kind: p.kind,
                })
            })
        };

        Some(Self {
            stride: running,
            x: loc("x")?,
            y: loc("y")?,
            z: loc("z")?,
            f_dc_0: loc("f_dc_0"),
            f_dc_1: loc("f_dc_1"),
            f_dc_2: loc("f_dc_2"),
            opacity: loc("opacity"),
            scale_0: loc("scale_0"),
            scale_1: loc("scale_1"),
            scale_2: loc("scale_2"),
        })
    }
}

fn read_f32_bytes(buf: &[u8], loc: FieldLoc) -> Result<f32, ViewerError> {
    let off = loc.byte_offset;
    let need = match loc.kind {
        PropKind::F32 | PropKind::I32 => 4,
        PropKind::F64 => 8,
        PropKind::U8 => 1,
        PropKind::Other(_) => 0,
    };
    if need > 0 && off.saturating_add(need) > buf.len() {
        return Err(ViewerError::InvalidPly(
            PathBuf::from("<ply>"),
            format!(
                "property byte range {}..{} exceeds vertex stride {}",
                off,
                off + need,
                buf.len()
            ),
        ));
    }
    Ok(match loc.kind {
        PropKind::F32 => {
            let bytes: [u8; 4] = buf[off..off + 4]
                .try_into()
                .map_err(|_| ViewerError::InvalidPly(PathBuf::from("<ply>"), "f32 slice".into()))?;
            f32::from_le_bytes(bytes)
        }
        PropKind::F64 => {
            let bytes: [u8; 8] = buf[off..off + 8]
                .try_into()
                .map_err(|_| ViewerError::InvalidPly(PathBuf::from("<ply>"), "f64 slice".into()))?;
            f64::from_le_bytes(bytes) as f32
        }
        PropKind::I32 => {
            let bytes: [u8; 4] = buf[off..off + 4]
                .try_into()
                .map_err(|_| ViewerError::InvalidPly(PathBuf::from("<ply>"), "i32 slice".into()))?;
            i32::from_le_bytes(bytes) as f32
        }
        PropKind::U8 => buf[off] as f32,
        PropKind::Other(_) => 0.0,
    })
}

fn read_f32_field(fields: &[&str], loc: Option<FieldLoc>, default: f32) -> f32 {
    let Some(loc) = loc else {
        return default;
    };
    fields
        .get(loc.index)
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn sh0_rgb(f_dc_0: f32, f_dc_1: f32, f_dc_2: f32) -> [f32; 3] {
    const SH_C0: f32 = 0.282_094_79;
    [
        (0.5 + SH_C0 * f_dc_0).clamp(0.0, 1.0),
        (0.5 + SH_C0 * f_dc_1).clamp(0.0, 1.0),
        (0.5 + SH_C0 * f_dc_2).clamp(0.0, 1.0),
    ]
}

fn radius_from_scales(sx: f32, sy: f32, sz: f32) -> f32 {
    (sx * sx + sy * sy + sz * sz).sqrt().max(1e-4)
}

fn gaussian_from_fields(layout: &VertexLayout, fields: &[&str]) -> Option<Gaussian> {
    let x: f32 = fields.get(layout.x.index)?.parse().ok()?;
    let y: f32 = fields.get(layout.y.index)?.parse().ok()?;
    let z: f32 = fields.get(layout.z.index)?.parse().ok()?;
    let color = sh0_rgb(
        read_f32_field(fields, layout.f_dc_0, 0.0),
        read_f32_field(fields, layout.f_dc_1, 0.0),
        read_f32_field(fields, layout.f_dc_2, 0.0),
    );
    let opacity_logit = read_f32_field(fields, layout.opacity, 0.0);
    let opacity = (1.0 / (1.0 + (-opacity_logit).exp())).clamp(0.0, 1.0);
    let sx = read_f32_field(fields, layout.scale_0, -5.0).exp();
    let sy = read_f32_field(fields, layout.scale_1, -5.0).exp();
    let sz = read_f32_field(fields, layout.scale_2, -5.0).exp();
    Some(Gaussian {
        position: Vec3::new(x, y, z),
        color,
        opacity,
        radius: radius_from_scales(sx, sy, sz),
    })
}

fn gaussian_from_binary(layout: &VertexLayout, buf: &[u8]) -> Result<Gaussian, ViewerError> {
    let get = |loc: Option<FieldLoc>, default: f32| -> Result<f32, ViewerError> {
        match loc {
            Some(l) => read_f32_bytes(buf, l),
            None => Ok(default),
        }
    };
    let color = sh0_rgb(
        get(layout.f_dc_0, 0.0)?,
        get(layout.f_dc_1, 0.0)?,
        get(layout.f_dc_2, 0.0)?,
    );
    let opacity_logit = get(layout.opacity, 0.0)?;
    let opacity = (1.0 / (1.0 + (-opacity_logit).exp())).clamp(0.0, 1.0);
    let sx = get(layout.scale_0, -5.0)?.exp();
    let sy = get(layout.scale_1, -5.0)?.exp();
    let sz = get(layout.scale_2, -5.0)?.exp();
    Ok(Gaussian {
        position: Vec3::new(
            read_f32_bytes(buf, layout.x)?,
            read_f32_bytes(buf, layout.y)?,
            read_f32_bytes(buf, layout.z)?,
        ),
        color,
        opacity,
        radius: radius_from_scales(sx, sy, sz),
    })
}

fn read_ascii<R: BufRead>(
    reader: &mut R,
    count: usize,
    layout: &VertexLayout,
) -> Result<Vec<Gaussian>, ViewerError> {
    let need = (layout.x.index.max(layout.y.index).max(layout.z.index)) + 1;
    let mut out = Vec::with_capacity(count.min(4_000_000));
    let mut line = String::new();
    for _ in 0..count {
        line.clear();
        reader.read_line(&mut line)?;
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < need {
            continue;
        }
        if let Some(g) = gaussian_from_fields(layout, &fields) {
            out.push(g);
        }
    }
    Ok(out)
}

fn read_binary_le<R: Read>(
    reader: &mut R,
    count: usize,
    layout: &VertexLayout,
) -> Result<Vec<Gaussian>, ViewerError> {
    let stride = layout.stride;
    if stride == 0 {
        return Ok(Vec::new());
    }
    let mut buf = vec![0u8; stride];
    let mut out = Vec::with_capacity(count.min(4_000_000));
    for _ in 0..count {
        reader.read_exact(&mut buf)?;
        out.push(gaussian_from_binary(layout, &buf)?);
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

    #[test]
    fn read_f32_bytes_rejects_short_buffer() {
        let loc = FieldLoc {
            index: 0,
            byte_offset: 0,
            kind: PropKind::F32,
        };
        let err = read_f32_bytes(&[0u8; 2], loc).unwrap_err();
        assert!(err.to_string().contains("exceeds vertex stride"));
    }

    #[test]
    fn layout_resolves_header_offsets_once() {
        let props = vec![
            Prop {
                name: "x".into(),
                kind: PropKind::F32,
            },
            Prop {
                name: "y".into(),
                kind: PropKind::F32,
            },
            Prop {
                name: "z".into(),
                kind: PropKind::F32,
            },
            Prop {
                name: "opacity".into(),
                kind: PropKind::F32,
            },
        ];
        let layout = VertexLayout::from_props(&props).unwrap();
        assert_eq!(layout.stride, 16);
        assert_eq!(layout.x.byte_offset, 0);
        assert_eq!(layout.opacity.unwrap().byte_offset, 12);
        assert_eq!(layout.opacity.unwrap().index, 3);
    }
}
