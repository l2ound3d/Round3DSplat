//! Minimal 3DGS PLY loader (ASCII + binary little-endian).
//!
//! Parses `x/y/z`, `scale_0..2`, `rot_0..3`, `opacity`, `f_dc_0..2`, and optional
//! `f_rest_0..44` (degree-3). Missing rest → SH-0 fallback (live_preview / SPZ).

use crate::sh::reindex_sh_rest_to_15;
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
    rot_0: Option<FieldLoc>,
    rot_1: Option<FieldLoc>,
    rot_2: Option<FieldLoc>,
    rot_3: Option<FieldLoc>,
    /// Up to 45 `f_rest_*` locations (degree 3). Empty → SH-0.
    f_rest: Vec<FieldLoc>,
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
            rot_0: loc("rot_0"),
            rot_1: loc("rot_1"),
            rot_2: loc("rot_2"),
            rot_3: loc("rot_3"),
            f_rest: (0..45)
                .filter_map(|i| loc(&format!("f_rest_{i}")))
                .collect(),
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

fn normalize_quat(w: f32, x: f32, y: f32, z: f32) -> [f32; 4] {
    let len = (w * w + x * x + y * y + z * z).sqrt();
    if len < 1e-8 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [w / len, x / len, y / len, z / len]
    }
}

struct RawVertex {
    position: [f32; 3],
    f_dc: [f32; 3],
    sh_rest: [f32; 45],
    sh_degree: u8,
    opacity_logit: f32,
    scale_log: [f32; 3],
    rotation: [f32; 4],
}

fn gaussian_from_raw(raw: RawVertex) -> Gaussian {
    let opacity = (1.0 / (1.0 + (-raw.opacity_logit).exp())).clamp(0.0, 1.0);
    // PLY rest uses degree stride (3/8/15); store fixed 15-per-channel for GPU.
    let sh_rest = reindex_sh_rest_to_15(raw.sh_degree, &raw.sh_rest);
    Gaussian {
        position: Vec3::from_array(raw.position),
        f_dc: raw.f_dc,
        sh_rest,
        sh_degree: raw.sh_degree,
        opacity,
        scale: Vec3::new(
            raw.scale_log[0].exp(),
            raw.scale_log[1].exp(),
            raw.scale_log[2].exp(),
        ),
        rotation: normalize_quat(
            raw.rotation[0],
            raw.rotation[1],
            raw.rotation[2],
            raw.rotation[3],
        ),
    }
}

fn sh_degree_from_rest_count(n: usize) -> u8 {
    match n {
        0 => 0,
        1..=9 => 1,
        10..=24 => 2,
        _ => 3,
    }
}

fn read_sh_rest_fields(layout: &VertexLayout, fields: &[&str]) -> ([f32; 45], u8) {
    let mut rest = [0.0f32; 45];
    for (i, loc) in layout.f_rest.iter().enumerate().take(45) {
        rest[i] = fields
            .get(loc.index)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
    }
    (rest, sh_degree_from_rest_count(layout.f_rest.len()))
}

fn read_sh_rest_binary(layout: &VertexLayout, buf: &[u8]) -> Result<([f32; 45], u8), ViewerError> {
    let mut rest = [0.0f32; 45];
    for (i, loc) in layout.f_rest.iter().enumerate().take(45) {
        rest[i] = read_f32_bytes(buf, *loc)?;
    }
    Ok((rest, sh_degree_from_rest_count(layout.f_rest.len())))
}

fn gaussian_from_fields(layout: &VertexLayout, fields: &[&str]) -> Option<Gaussian> {
    let x: f32 = fields.get(layout.x.index)?.parse().ok()?;
    let y: f32 = fields.get(layout.y.index)?.parse().ok()?;
    let z: f32 = fields.get(layout.z.index)?.parse().ok()?;
    let (sh_rest, sh_degree) = read_sh_rest_fields(layout, fields);
    Some(gaussian_from_raw(RawVertex {
        position: [x, y, z],
        f_dc: [
            read_f32_field(fields, layout.f_dc_0, 0.0),
            read_f32_field(fields, layout.f_dc_1, 0.0),
            read_f32_field(fields, layout.f_dc_2, 0.0),
        ],
        sh_rest,
        sh_degree,
        opacity_logit: read_f32_field(fields, layout.opacity, 0.0),
        scale_log: [
            read_f32_field(fields, layout.scale_0, -5.0),
            read_f32_field(fields, layout.scale_1, -5.0),
            read_f32_field(fields, layout.scale_2, -5.0),
        ],
        rotation: [
            read_f32_field(fields, layout.rot_0, 1.0),
            read_f32_field(fields, layout.rot_1, 0.0),
            read_f32_field(fields, layout.rot_2, 0.0),
            read_f32_field(fields, layout.rot_3, 0.0),
        ],
    }))
}

fn gaussian_from_binary(layout: &VertexLayout, buf: &[u8]) -> Result<Gaussian, ViewerError> {
    let get = |loc: Option<FieldLoc>, default: f32| -> Result<f32, ViewerError> {
        match loc {
            Some(l) => read_f32_bytes(buf, l),
            None => Ok(default),
        }
    };
    let (sh_rest, sh_degree) = read_sh_rest_binary(layout, buf)?;
    Ok(gaussian_from_raw(RawVertex {
        position: [
            read_f32_bytes(buf, layout.x)?,
            read_f32_bytes(buf, layout.y)?,
            read_f32_bytes(buf, layout.z)?,
        ],
        f_dc: [
            get(layout.f_dc_0, 0.0)?,
            get(layout.f_dc_1, 0.0)?,
            get(layout.f_dc_2, 0.0)?,
        ],
        sh_rest,
        sh_degree,
        opacity_logit: get(layout.opacity, 0.0)?,
        scale_log: [
            get(layout.scale_0, -5.0)?,
            get(layout.scale_1, -5.0)?,
            get(layout.scale_2, -5.0)?,
        ],
        rotation: [
            get(layout.rot_0, 1.0)?,
            get(layout.rot_1, 0.0)?,
            get(layout.rot_2, 0.0)?,
            get(layout.rot_3, 0.0)?,
        ],
    }))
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
    use std::path::PathBuf;

    fn test_tmp_root() -> PathBuf {
        if let Ok(raw) = std::env::var("ROUND3DSPLAT_TEST_TMP") {
            let p = PathBuf::from(raw);
            let _ = std::fs::create_dir_all(&p);
            return p;
        }
        if let Ok(cargo) = std::env::var("CARGO_TARGET_DIR") {
            let p = PathBuf::from(cargo).join("test-tmp");
            let _ = std::fs::create_dir_all(&p);
            return p;
        }
        let p = PathBuf::from(r"D:\_CursorProjects\tmp").join("test-tmp");
        let _ = std::fs::create_dir_all(&p);
        p
    }

    fn test_temp_dir(label: &str) -> PathBuf {
        let dir = test_tmp_root().join(format!(
            "r3d-ply-{}-{}-{}",
            label,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn loads_ascii_anisotropic_ply() {
        let dir = test_temp_dir("ascii");
        let path = dir.join("tiny.ply");
        let mut f = File::create(&path).unwrap();
        write!(
            f,
            "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nproperty float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nproperty float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n0 0 0 1 0 0 0 -4 -5 -4 1 0 0 0\n1 0 0 0 1 0 0 -4 -4 -6 0.7071 0 0.7071 0\n"
        )
        .unwrap();
        let scene = load_ply(&path).unwrap();
        assert_eq!(scene.len(), 2);
        assert!(scene.source.ends_with("tiny.ply"));
        let g0 = scene.gaussians[0];
        assert_eq!(g0.sh_degree, 0);
        assert!((g0.rotation[0] - 1.0).abs() < 1e-5);
        assert!((g0.scale.x - (-4.0f32).exp()).abs() < 1e-6);
        let g1 = scene.gaussians[1];
        assert!(g1.scale.z < g1.scale.x); // anisotropic
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_ascii_sh3_rest_when_present() {
        let dir = test_temp_dir("sh3");
        let path = dir.join("sh3.ply");
        let mut header = String::from(
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n",
        );
        for i in 0..45 {
            header.push_str(&format!("property float f_rest_{i}\n"));
        }
        header.push_str(
            "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nproperty float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n",
        );
        let mut body = String::from("0 0 0 0.1 -0.2 0.05 ");
        for i in 0..45 {
            body.push_str(&format!("{} ", (i as f32) * 0.01));
        }
        body.push_str("0 -4 -4 -4 1 0 0 0\n");
        let mut f = File::create(&path).unwrap();
        write!(f, "{header}{body}").unwrap();
        let scene = load_ply(&path).unwrap();
        let g = scene.gaussians[0];
        assert_eq!(g.sh_degree, 3);
        assert!((g.f_dc[0] - 0.1).abs() < 1e-5);
        assert!((g.sh_rest[0] - 0.0).abs() < 1e-5);
        assert!((g.sh_rest[44] - 0.44).abs() < 1e-5);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_deg1_rest_reindexed_to_15() {
        let dir = test_temp_dir("sh1");
        let path = dir.join("sh1.ply");
        let mut header = String::from(
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n",
        );
        for i in 0..9 {
            header.push_str(&format!("property float f_rest_{i}\n"));
        }
        header.push_str(
            "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nproperty float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n",
        );
        // R=1,2,3 G=4,5,6 B=7,8,9
        let body = "0 0 0 0 0 0 1 2 3 4 5 6 7 8 9 0 -4 -4 -4 1 0 0 0\n";
        let mut f = File::create(&path).unwrap();
        write!(f, "{header}{body}").unwrap();
        let g = load_ply(&path).unwrap().gaussians[0];
        assert_eq!(g.sh_degree, 1);
        assert!((g.sh_rest[0] - 1.0).abs() < 1e-5);
        assert!((g.sh_rest[15] - 4.0).abs() < 1e-5);
        assert!((g.sh_rest[30] - 7.0).abs() < 1e-5);
        assert!((g.sh_rest[3]).abs() < 1e-5);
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
    fn layout_resolves_rot_offsets() {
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
                name: "rot_0".into(),
                kind: PropKind::F32,
            },
            Prop {
                name: "rot_1".into(),
                kind: PropKind::F32,
            },
        ];
        let layout = VertexLayout::from_props(&props).unwrap();
        assert_eq!(layout.stride, 20);
        assert_eq!(layout.rot_0.unwrap().byte_offset, 12);
        assert_eq!(layout.rot_1.unwrap().index, 4);
    }
}
