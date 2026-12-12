//! Minimal 3DGS PLY reader → [`RawGaussian`] for SPZ export.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// Unpacked Gaussian attributes as stored in a typical 3DGS PLY.
#[derive(Debug, Clone, PartialEq)]
pub struct RawGaussian {
    pub position: [f32; 3],
    /// SH degree-0 DC coefficients (`f_dc_0..2`), not display RGB.
    pub color_sh: [f32; 3],
    pub opacity_logit: f32,
    pub scales_log: [f32; 3],
    /// Quaternion in xyzw order (PLY `rot_0` is w).
    pub rotation_xyzw: [f32; 4],
    /// Higher-order SH coeffs as RGB triplets (`sh_dim` entries).
    pub sh_rest_rgb: Vec<[f32; 3]>,
    pub sh_degree: u8,
}

#[derive(Debug, thiserror::Error)]
pub enum PlyError {
    #[error("io error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid PLY {path}: {reason}")]
    Invalid { path: PathBuf, reason: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLe,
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

#[derive(Debug, Clone)]
struct Prop {
    name: String,
    kind: PropKind,
}

#[derive(Debug, Clone, Copy)]
struct FieldLoc {
    index: usize,
    byte_offset: usize,
    kind: PropKind,
}

#[derive(Debug, Clone)]
struct VertexLayout {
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
    rot_0: Option<FieldLoc>,
    rot_1: Option<FieldLoc>,
    rot_2: Option<FieldLoc>,
    rot_3: Option<FieldLoc>,
    f_rest: Vec<FieldLoc>,
}

/// Read a 3DGS (or xyz-only placeholder) PLY into raw Gaussians.
pub fn read_raw_gaussians(path: impl AsRef<Path>) -> Result<Vec<RawGaussian>, PlyError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|source| PlyError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let (format, vertex_count, props) = parse_header(&mut reader, path)?;
    let layout = VertexLayout::from_props(&props).ok_or_else(|| PlyError::Invalid {
        path: path.to_path_buf(),
        reason: "missing x/y/z vertex properties".into(),
    })?;
    match format {
        PlyFormat::Ascii => read_ascii(&mut reader, vertex_count, &layout, path),
        PlyFormat::BinaryLe => read_binary_le(&mut reader, vertex_count, &layout, path),
    }
}

fn parse_header<R: BufRead>(
    reader: &mut R,
    path: &Path,
) -> Result<(PlyFormat, usize, Vec<Prop>), PlyError> {
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|source| PlyError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !line.trim().eq_ignore_ascii_case("ply") {
        return Err(PlyError::Invalid {
            path: path.to_path_buf(),
            reason: "missing ply magic".into(),
        });
    }

    let mut format = None;
    let mut vertex_count = None;
    let mut props = Vec::new();
    let mut in_vertex = false;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|source| PlyError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            return Err(PlyError::Invalid {
                path: path.to_path_buf(),
                reason: "unexpected EOF in header".into(),
            });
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
                return Err(PlyError::Invalid {
                    path: path.to_path_buf(),
                    reason: format!("unsupported format: {rest}"),
                });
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

    let format = format.ok_or_else(|| PlyError::Invalid {
        path: path.to_path_buf(),
        reason: "missing format".into(),
    })?;
    let vertex_count = vertex_count.ok_or_else(|| PlyError::Invalid {
        path: path.to_path_buf(),
        reason: "missing vertex element".into(),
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

        let mut f_rest = Vec::new();
        for i in 0..72 {
            // SH degree ≤ 4 → 24 coeffs × 3 channels.
            let name = format!("f_rest_{i}");
            if let Some(l) = loc(&name) {
                f_rest.push(l);
            } else {
                break;
            }
        }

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
            rot_0: loc("rot_0"),
            rot_1: loc("rot_1"),
            rot_2: loc("rot_2"),
            rot_3: loc("rot_3"),
            f_rest,
        })
    }
}

fn sh_degree_from_rest_count(n: usize) -> u8 {
    let dim = n / 3;
    if dim < 3 {
        0
    } else if dim < 8 {
        1
    } else if dim < 15 {
        2
    } else if dim < 24 {
        3
    } else {
        4
    }
}

fn raw_from_values(
    layout: &VertexLayout,
    get: impl Fn(Option<FieldLoc>, f32) -> f32,
) -> RawGaussian {
    let w = get(layout.rot_0, 1.0);
    let x = get(layout.rot_1, 0.0);
    let y = get(layout.rot_2, 0.0);
    let z = get(layout.rot_3, 0.0);

    let rest_count = layout.f_rest.len();
    let sh_degree = sh_degree_from_rest_count(rest_count);
    let sh_dim = rest_count / 3;
    let mut sh_rest_rgb = Vec::with_capacity(sh_dim);
    // PLY stores [R…][G…][B…] groups; convert to per-coeff RGB.
    for k in 0..sh_dim {
        let r = get(Some(layout.f_rest[k]), 0.0);
        let g = get(Some(layout.f_rest[k + sh_dim]), 0.0);
        let b = get(Some(layout.f_rest[k + 2 * sh_dim]), 0.0);
        sh_rest_rgb.push([r, g, b]);
    }

    RawGaussian {
        position: [
            get(Some(layout.x), 0.0),
            get(Some(layout.y), 0.0),
            get(Some(layout.z), 0.0),
        ],
        color_sh: [
            get(layout.f_dc_0, 0.0),
            get(layout.f_dc_1, 0.0),
            get(layout.f_dc_2, 0.0),
        ],
        opacity_logit: get(layout.opacity, 0.0),
        scales_log: [
            get(layout.scale_0, -5.0),
            get(layout.scale_1, -5.0),
            get(layout.scale_2, -5.0),
        ],
        rotation_xyzw: [x, y, z, w],
        sh_rest_rgb,
        sh_degree,
    }
}

fn read_f32_bytes(buf: &[u8], loc: FieldLoc) -> Result<f32, String> {
    let off = loc.byte_offset;
    let need = loc.kind.size();
    if need > 0 && off.saturating_add(need) > buf.len() {
        return Err(format!(
            "property byte range {}..{} exceeds vertex stride {}",
            off,
            off + need,
            buf.len()
        ));
    }
    Ok(match loc.kind {
        PropKind::F32 => {
            let bytes: [u8; 4] = buf[off..off + 4]
                .try_into()
                .map_err(|_| "f32 slice".to_string())?;
            f32::from_le_bytes(bytes)
        }
        PropKind::F64 => {
            let bytes: [u8; 8] = buf[off..off + 8]
                .try_into()
                .map_err(|_| "f64 slice".to_string())?;
            f64::from_le_bytes(bytes) as f32
        }
        PropKind::I32 => {
            let bytes: [u8; 4] = buf[off..off + 4]
                .try_into()
                .map_err(|_| "i32 slice".to_string())?;
            i32::from_le_bytes(bytes) as f32
        }
        PropKind::U8 => buf[off] as f32,
        PropKind::Other(_) => 0.0,
    })
}

fn read_ascii<R: BufRead>(
    reader: &mut R,
    count: usize,
    layout: &VertexLayout,
    path: &Path,
) -> Result<Vec<RawGaussian>, PlyError> {
    let mut out = Vec::with_capacity(count.min(4_000_000));
    let mut line = String::new();
    for _ in 0..count {
        line.clear();
        reader.read_line(&mut line).map_err(|source| PlyError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let fields: Vec<&str> = line.split_whitespace().collect();
        let get = |loc: Option<FieldLoc>, default: f32| -> f32 {
            let Some(loc) = loc else {
                return default;
            };
            fields
                .get(loc.index)
                .and_then(|s| s.parse().ok())
                .unwrap_or(default)
        };
        out.push(raw_from_values(layout, get));
    }
    Ok(out)
}

fn read_binary_le<R: Read>(
    reader: &mut R,
    count: usize,
    layout: &VertexLayout,
    path: &Path,
) -> Result<Vec<RawGaussian>, PlyError> {
    let mut out = Vec::with_capacity(count.min(4_000_000));
    let mut buf = vec![0u8; layout.stride];
    for _ in 0..count {
        reader.read_exact(&mut buf).map_err(|source| PlyError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let get = |loc: Option<FieldLoc>, default: f32| -> f32 {
            match loc {
                Some(l) => read_f32_bytes(&buf, l).unwrap_or(default),
                None => default,
            }
        };
        out.push(raw_from_values(layout, get));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn ascii_xyz_placeholder_gets_defaults() {
        let dir = std::env::temp_dir().join(format!("r3d-ply-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("placeholder.ply");
        fs::write(
            &path,
            b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n",
        )
        .unwrap();
        let g = read_raw_gaussians(&path).unwrap();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].position, [1.0, 2.0, 3.0]);
        assert_eq!(g[0].rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(g[0].sh_degree, 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
