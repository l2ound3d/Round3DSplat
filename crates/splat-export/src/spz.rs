//! Niantic SPZ v3 (gzip) writer / reader.
//!
//! Layout after gunzip (little-endian):
//! - 16-byte header: magic `0x5053474E`, version 3, num_points, sh_degree,
//!   fractional_bits=12, flags, reserved
//! - positions (24-bit fixed × 3), alphas, colors (SH DC), scales, rotations
//!   (smallest-three quats), then SH rest

use crate::ply::RawGaussian;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::f32::consts::FRAC_1_SQRT_2;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Little-endian `NGSP`.
pub const SPZ_MAGIC: u32 = 0x5053_474E;
pub const SPZ_VERSION_V3: u32 = 3;
const FRACTIONAL_BITS: u8 = 12;
/// SH DC packing scale (Niantic / Spark-compatible).
pub const COLOR_SCALE: f32 = 0.15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpzHeader {
    pub magic: u32,
    pub version: u32,
    pub num_points: u32,
    pub sh_degree: u8,
    pub fractional_bits: u8,
    pub flags: u8,
    pub reserved: u8,
}

impl SpzHeader {
    pub fn v3(num_points: u32, sh_degree: u8) -> Self {
        Self {
            magic: SPZ_MAGIC,
            version: SPZ_VERSION_V3,
            num_points,
            sh_degree,
            fractional_bits: FRACTIONAL_BITS,
            flags: 0,
            reserved: 0,
        }
    }

    fn write_bytes(self) -> [u8; 16] {
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&self.magic.to_le_bytes());
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.num_points.to_le_bytes());
        buf[12] = self.sh_degree;
        buf[13] = self.fractional_bits;
        buf[14] = self.flags;
        buf[15] = self.reserved;
        buf
    }

    fn read_bytes(buf: &[u8]) -> Result<Self, SpzError> {
        if buf.len() < 16 {
            return Err(SpzError::Truncated);
        }
        let magic = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let num_points = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        Ok(Self {
            magic,
            version,
            num_points,
            sh_degree: buf[12],
            fractional_bits: buf[13],
            flags: buf[14],
            reserved: buf[15],
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpzError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid SPZ magic {0:#x}")]
    BadMagic(u32),
    #[error("unsupported SPZ version {0}")]
    BadVersion(u32),
    #[error("truncated SPZ payload")]
    Truncated,
    #[error("empty gaussian set")]
    Empty,
    #[error("{0}")]
    Message(String),
}

fn dim_for_degree(degree: u8) -> usize {
    match degree {
        0 => 0,
        1 => 3,
        2 => 8,
        3 => 15,
        4 => 24,
        _ => 0,
    }
}

fn to_u8(x: f32) -> u8 {
    x.clamp(0.0, 255.0).round() as u8
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn inv_sigmoid(mut x: f32) -> f32 {
    x = x.clamp(1e-6, 1.0 - 1e-6);
    (x / (1.0 - x)).ln()
}

fn quantize_sh(sh: f32) -> u8 {
    // Full 8-bit buckets (sh1Bits=shRestBits=8 → step 1).
    let q = (sh * 128.0 + 128.0).round() as i32;
    q.clamp(0, 255) as u8
}

fn unquantize_sh(sh: u8) -> f32 {
    (sh as f32 - 128.0) / 128.0
}

fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 < f32::EPSILON {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / n2.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

/// Pack xyzw quaternion with smallest-three encoding (SPZ v3).
pub fn pack_quaternion_smallest_three(rotation: [f32; 4]) -> [u8; 4] {
    let q = normalize_quat(rotation);
    let mut i_largest = 0usize;
    for i in 1..4 {
        if q[i].abs() > q[i_largest].abs() {
            i_largest = i;
        }
    }
    let negate = q[i_largest] < 0.0;
    let c_mask = (1u32 << 9) - 1;
    let mut comp = i_largest as u32;
    for (i, &comp_q) in q.iter().enumerate() {
        if i == i_largest {
            continue;
        }
        let negbit = u32::from((comp_q < 0.0) ^ negate);
        let mag = ((c_mask as f32) * (comp_q.abs() / FRAC_1_SQRT_2) + 0.5).floor() as u32;
        let mag = mag.min(c_mask);
        comp = (comp << 10) | (negbit << 9) | mag;
    }
    [
        (comp & 0xff) as u8,
        ((comp >> 8) & 0xff) as u8,
        ((comp >> 16) & 0xff) as u8,
        ((comp >> 24) & 0xff) as u8,
    ]
}

/// Unpack smallest-three quaternion to xyzw.
pub fn unpack_quaternion_smallest_three(bytes: [u8; 4]) -> [f32; 4] {
    let mut comp = u32::from(bytes[0])
        | (u32::from(bytes[1]) << 8)
        | (u32::from(bytes[2]) << 16)
        | (u32::from(bytes[3]) << 24);
    const C_MASK: u32 = (1 << 9) - 1;
    let i_largest = (comp >> 30) as usize;
    let mut rotation = [0.0f32; 4];
    let mut sum_sq = 0.0f32;
    for i in (0..4).rev() {
        if i == i_largest {
            continue;
        }
        let mag = comp & C_MASK;
        let negbit = (comp >> 9) & 1;
        comp >>= 10;
        let mut val = FRAC_1_SQRT_2 * (mag as f32) / (C_MASK as f32);
        if negbit == 1 {
            val = -val;
        }
        rotation[i] = val;
        sum_sq += val * val;
    }
    rotation[i_largest] = (1.0 - sum_sq).max(0.0).sqrt();
    rotation
}

/// Signed 24-bit range used for SPZ fixed-point positions.
const I24_MIN: i32 = -8_388_608;
const I24_MAX: i32 = 8_388_607;

fn write_i24_le(out: &mut Vec<u8>, value: i32) {
    let v = value.clamp(I24_MIN, I24_MAX) as u32;
    out.push((v & 0xff) as u8);
    out.push(((v >> 8) & 0xff) as u8);
    out.push(((v >> 16) & 0xff) as u8);
}

fn read_i24_le(buf: &[u8]) -> Result<i32, SpzError> {
    if buf.len() < 3 {
        return Err(SpzError::Truncated);
    }
    let mut fixed = i32::from(buf[0]) | (i32::from(buf[1]) << 8) | (i32::from(buf[2]) << 16);
    if (fixed & 0x0080_0000) != 0 {
        fixed |= !0x00ff_ffff;
    }
    Ok(fixed)
}

fn encode_payload(gaussians: &[RawGaussian]) -> Result<(SpzHeader, Vec<u8>), SpzError> {
    if gaussians.is_empty() {
        return Err(SpzError::Empty);
    }
    let sh_degree = gaussians.iter().map(|g| g.sh_degree).max().unwrap_or(0);
    let sh_dim = dim_for_degree(sh_degree);
    let header = SpzHeader::v3(gaussians.len() as u32, sh_degree);
    let scale = (1u32 << u32::from(header.fractional_bits)) as f32;

    let mut positions = Vec::with_capacity(gaussians.len() * 9);
    let mut alphas = Vec::with_capacity(gaussians.len());
    let mut colors = Vec::with_capacity(gaussians.len() * 3);
    let mut scales = Vec::with_capacity(gaussians.len() * 3);
    let mut rotations = Vec::with_capacity(gaussians.len() * 4);
    let mut sh = Vec::with_capacity(gaussians.len() * sh_dim * 3);

    for g in gaussians {
        for &p in &g.position {
            let fixed = (p * scale).round() as i32;
            write_i24_le(&mut positions, fixed);
        }
        alphas.push(to_u8(sigmoid(g.opacity_logit) * 255.0));
        for &c in &g.color_sh {
            colors.push(to_u8(c * (COLOR_SCALE * 255.0) + (0.5 * 255.0)));
        }
        for &s in &g.scales_log {
            scales.push(to_u8((s + 10.0) * 16.0));
        }
        rotations.extend_from_slice(&pack_quaternion_smallest_three(g.rotation_xyzw));
        // Channel-major SH rest: [R0..Rk][G0..Gk][B0..Bk].
        for channel in 0..3 {
            for k in 0..sh_dim {
                let rgb = g.sh_rest_rgb.get(k).copied().unwrap_or([0.0, 0.0, 0.0]);
                sh.push(quantize_sh(rgb[channel]));
            }
        }
    }

    let mut payload = Vec::new();
    payload.extend_from_slice(&header.write_bytes());
    payload.extend_from_slice(&positions);
    payload.extend_from_slice(&alphas);
    payload.extend_from_slice(&colors);
    payload.extend_from_slice(&scales);
    payload.extend_from_slice(&rotations);
    payload.extend_from_slice(&sh);
    Ok((header, payload))
}

fn decode_payload(payload: &[u8]) -> Result<(SpzHeader, Vec<RawGaussian>), SpzError> {
    let header = SpzHeader::read_bytes(payload)?;
    if header.magic != SPZ_MAGIC {
        return Err(SpzError::BadMagic(header.magic));
    }
    if header.version != SPZ_VERSION_V3 {
        return Err(SpzError::BadVersion(header.version));
    }
    let n = header.num_points as usize;
    let sh_dim = dim_for_degree(header.sh_degree);
    let scale = 1.0 / ((1u32 << u32::from(header.fractional_bits)) as f32);

    fn take<'a>(off: &mut usize, len: usize, payload: &'a [u8]) -> Result<&'a [u8], SpzError> {
        let end = off.checked_add(len).ok_or(SpzError::Truncated)?;
        if end > payload.len() {
            return Err(SpzError::Truncated);
        }
        let slice = &payload[*off..end];
        *off = end;
        Ok(slice)
    }

    let mut off = 16usize;
    let positions = take(&mut off, n * 9, payload)?;
    let alphas = take(&mut off, n, payload)?;
    let colors = take(&mut off, n * 3, payload)?;
    let scales = take(&mut off, n * 3, payload)?;
    let rotations = take(&mut off, n * 4, payload)?;
    let sh = take(&mut off, n * sh_dim * 3, payload)?;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut position = [0.0f32; 3];
        for c in 0..3 {
            let fixed = read_i24_le(&positions[(i * 3 + c) * 3..(i * 3 + c) * 3 + 3])?;
            position[c] = fixed as f32 * scale;
        }
        let color_sh = [
            ((colors[i * 3] as f32 / 255.0) - 0.5) / COLOR_SCALE,
            ((colors[i * 3 + 1] as f32 / 255.0) - 0.5) / COLOR_SCALE,
            ((colors[i * 3 + 2] as f32 / 255.0) - 0.5) / COLOR_SCALE,
        ];
        let opacity_logit = inv_sigmoid(alphas[i] as f32 / 255.0);
        let scales_log = [
            scales[i * 3] as f32 / 16.0 - 10.0,
            scales[i * 3 + 1] as f32 / 16.0 - 10.0,
            scales[i * 3 + 2] as f32 / 16.0 - 10.0,
        ];
        let rot_bytes = [
            rotations[i * 4],
            rotations[i * 4 + 1],
            rotations[i * 4 + 2],
            rotations[i * 4 + 3],
        ];
        let rotation_xyzw = unpack_quaternion_smallest_three(rot_bytes);
        // Inverse of channel-major pack: [R0..Rk][G0..Gk][B0..Bk].
        let mut sh_rest_rgb = Vec::with_capacity(sh_dim);
        let sh_base = i * sh_dim * 3;
        for k in 0..sh_dim {
            sh_rest_rgb.push([
                unquantize_sh(sh[sh_base + k]),
                unquantize_sh(sh[sh_base + sh_dim + k]),
                unquantize_sh(sh[sh_base + 2 * sh_dim + k]),
            ]);
        }
        out.push(RawGaussian {
            position,
            color_sh,
            opacity_logit,
            scales_log,
            rotation_xyzw,
            sh_rest_rgb,
            sh_degree: header.sh_degree,
        });
    }
    Ok((header, out))
}

/// Write SPZ v3 (gzip-wrapped) from raw Gaussians.
pub fn write_spz_v3(
    path: impl AsRef<Path>,
    gaussians: &[RawGaussian],
) -> Result<SpzHeader, SpzError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let (header, payload) = encode_payload(gaussians)?;
    let file = std::fs::File::create(path)?;
    let mut enc = GzEncoder::new(file, Compression::default());
    enc.write_all(&payload)?;
    enc.finish()?;
    Ok(header)
}

/// Read SPZ v3 (gzip-wrapped) into raw Gaussians.
pub fn read_spz_v3(path: impl AsRef<Path>) -> Result<(SpzHeader, Vec<RawGaussian>), SpzError> {
    let path = path.as_ref();
    let file = std::fs::File::open(path).map_err(SpzError::Io)?;
    let mut dec = GzDecoder::new(file);
    let mut payload = Vec::new();
    dec.read_to_end(&mut payload)?;
    decode_payload(&payload)
}

/// Convenience: PLY path → SPZ path beside it (same stem, `.spz`).
pub fn spz_path_beside_ply(ply: &Path) -> PathBuf {
    ply.with_extension("spz")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quat_smallest_three_roundtrip() {
        let samples = [
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
            [0.1, 0.2, 0.3, 0.9],
        ];
        for q in samples {
            let n = normalize_quat(q);
            let packed = pack_quaternion_smallest_three(n);
            let unpacked = unpack_quaternion_smallest_three(packed);
            let dot: f32 = n.iter().zip(unpacked.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (dot.abs() - 1.0).abs() < 0.02,
                "quat roundtrip failed for {q:?}: dot={dot}"
            );
        }
    }

    #[test]
    fn spz_v3_roundtrip_disk() {
        let dir = std::env::temp_dir().join(format!("r3d-spz-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cloud.spz");
        let gaussians = vec![RawGaussian {
            position: [1.25, -2.5, 0.125],
            color_sh: [0.1, -0.2, 0.05],
            opacity_logit: 1.5,
            scales_log: [-2.0, -1.5, -3.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            sh_rest_rgb: vec![],
            sh_degree: 0,
        }];
        let header = write_spz_v3(&path, &gaussians).unwrap();
        assert_eq!(header.magic, SPZ_MAGIC);
        assert_eq!(header.version, SPZ_VERSION_V3);
        assert_eq!(header.fractional_bits, FRACTIONAL_BITS);

        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes[0], 0x1f);
        assert_eq!(bytes[1], 0x8b);

        let (h2, back) = read_spz_v3(&path).unwrap();
        assert_eq!(h2.num_points, 1);
        assert!((back[0].position[0] - 1.25).abs() < 1.0 / 4096.0 * 2.0);
        assert!((back[0].color_sh[0] - 0.1).abs() < 0.02);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn i24_positions_clamp_to_signed_range() {
        let mut out = Vec::new();
        write_i24_le(&mut out, i32::MAX);
        write_i24_le(&mut out, i32::MIN);
        assert_eq!(read_i24_le(&out[0..3]).unwrap(), I24_MAX);
        assert_eq!(read_i24_le(&out[3..6]).unwrap(), I24_MIN);
    }

    #[test]
    fn degree1_sh_bytes_are_channel_major() {
        // Distinct per-channel coeffs so layout is unambiguous.
        let gaussians = vec![RawGaussian {
            position: [0.0, 0.0, 0.0],
            color_sh: [0.0, 0.0, 0.0],
            opacity_logit: 0.0,
            scales_log: [-5.0, -5.0, -5.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            sh_rest_rgb: vec![
                [0.10, 0.20, 0.30], // coeff 0 → R/G/B
                [0.40, 0.50, 0.60], // coeff 1
                [0.70, 0.80, 0.90], // coeff 2
            ],
            sh_degree: 1,
        }];
        let (_header, payload) = encode_payload(&gaussians).unwrap();
        // Header 16 + pos 9 + alpha 1 + color 3 + scale 3 + rot 4 = 36; SH = 9 bytes.
        assert_eq!(payload.len(), 16 + 9 + 1 + 3 + 3 + 4 + 9);
        let sh = &payload[36..];
        let expected = [
            quantize_sh(0.10),
            quantize_sh(0.40),
            quantize_sh(0.70), // R0..R2
            quantize_sh(0.20),
            quantize_sh(0.50),
            quantize_sh(0.80), // G0..G2
            quantize_sh(0.30),
            quantize_sh(0.60),
            quantize_sh(0.90), // B0..B2
        ];
        assert_eq!(sh, expected, "expected [R0..Rk][G0..Gk][B0..Bk]");

        let (_h, back) = decode_payload(&payload).unwrap();
        assert_eq!(back[0].sh_degree, 1);
        assert_eq!(back[0].sh_rest_rgb.len(), 3);
        for (want, got) in gaussians[0]
            .sh_rest_rgb
            .iter()
            .zip(back[0].sh_rest_rgb.iter())
        {
            for c in 0..3 {
                assert!(
                    (want[c] - got[c]).abs() < 0.02,
                    "SH roundtrip channel {c}: want {} got {}",
                    want[c],
                    got[c]
                );
            }
        }
    }
}
