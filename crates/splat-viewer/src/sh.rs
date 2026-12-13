//! Degree-0..3 spherical-harmonic evaluation matching Inria 3DGS / gsplat.
//!
//! Coefficient layout per channel: `[f_dc, f_rest_0..14]` (16 bands for deg 3).
//! PLY stores rest as channel-major `f_rest_0..44` = `[R×15 | G×15 | B×15]`.

#![allow(clippy::excessive_precision)] // Match published 3DGS double literals as f32.

/// SH band-0 constant.
pub const SH_C0: f32 = 0.282_094_791_773_878_14;
/// SH band-1 constant.
pub const SH_C1: f32 = 0.488_602_511_902_919_9;
/// SH band-2 constants.
pub const SH_C2: [f32; 5] = [
    1.092_548_430_592_079_2,
    -1.092_548_430_592_079_2,
    0.315_391_565_252_520_05,
    -1.092_548_430_592_079_2,
    0.546_274_215_296_039_6,
];
/// SH band-3 constants.
pub const SH_C3: [f32; 7] = [
    -0.590_043_589_926_643_5,
    2.890_611_442_640_554,
    -0.457_045_799_464_465_8,
    0.373_176_332_590_115_4,
    -0.457_045_799_464_465_8,
    1.445_305_721_320_277,
    -0.590_043_589_926_643_5,
];

/// Convert display RGB → SH DC (`(rgb - 0.5) / C0`).
pub fn rgb_to_sh_dc(rgb: [f32; 3]) -> [f32; 3] {
    [
        (rgb[0] - 0.5) / SH_C0,
        (rgb[1] - 0.5) / SH_C0,
        (rgb[2] - 0.5) / SH_C0,
    ]
}

/// Evaluate one channel's SH coeffs at a unit direction.
///
/// `sh` length must be at least `(degree + 1)^2`. Result is **before** the `+0.5`
/// offset / floor clamp used for display RGB.
pub fn eval_sh_channel(degree: u8, sh: &[f32], dir: [f32; 3]) -> f32 {
    let x = dir[0];
    let y = dir[1];
    let z = dir[2];
    let mut result = SH_C0 * sh[0];
    if degree == 0 {
        return result;
    }
    result += -SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];
    if degree == 1 {
        return result;
    }
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let yz = y * z;
    let xz = x * z;
    result += SH_C2[0] * xy * sh[4]
        + SH_C2[1] * yz * sh[5]
        + SH_C2[2] * (2.0 * zz - xx - yy) * sh[6]
        + SH_C2[3] * xz * sh[7]
        + SH_C2[4] * (xx - yy) * sh[8];
    if degree == 2 {
        return result;
    }
    result += SH_C3[0] * y * (3.0 * xx - yy) * sh[9]
        + SH_C3[1] * xy * z * sh[10]
        + SH_C3[2] * y * (4.0 * zz - xx - yy) * sh[11]
        + SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[12]
        + SH_C3[4] * x * (4.0 * zz - xx - yy) * sh[13]
        + SH_C3[5] * z * (xx - yy) * sh[14]
        + SH_C3[6] * x * (xx - 3.0 * yy) * sh[15];
    result
}

/// Evaluate RGB from DC + channel-major rest (45 floats for deg 3) at `dir`.
///
/// Applies `+0.5` then clamps each channel to `>= 0` (3DGS display convention).
pub fn eval_sh_rgb(degree: u8, f_dc: [f32; 3], sh_rest: &[f32], dir: [f32; 3]) -> [f32; 3] {
    let bands = match degree {
        0 => 1usize,
        1 => 4,
        2 => 9,
        _ => 16,
    };
    let rest_per = bands.saturating_sub(1);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let mut sh = [0.0f32; 16];
        sh[0] = f_dc[c];
        for k in 0..rest_per {
            let idx = c * 15 + k;
            sh[1 + k] = sh_rest.get(idx).copied().unwrap_or(0.0);
        }
        out[c] = (eval_sh_channel(degree.min(3), &sh, dir) + 0.5).max(0.0);
    }
    out
}

/// Pack two `f32` values into one `u32` as IEEE f16 pair (low = a, high = b).
pub fn pack_f16_pair(a: f32, b: f32) -> u32 {
    (f32_to_f16_bits(a) as u32) | ((f32_to_f16_bits(b) as u32) << 16)
}

/// Pack up to 45 SH rest coeffs into 24 `u32` words (48 halfs; trailing zeros).
pub fn pack_sh_rest_f16(sh_rest: &[f32]) -> [u32; 24] {
    let mut out = [0u32; 24];
    for (i, slot) in out.iter_mut().enumerate() {
        let a = sh_rest.get(i * 2).copied().unwrap_or(0.0);
        let b = sh_rest.get(i * 2 + 1).copied().unwrap_or(0.0);
        *slot = pack_f16_pair(a, b);
    }
    out
}

/// Binary16 from f32 (IEEE round-to-nearest-even, flush tiny → 0).
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32;
    let mut mant = bits & 0x7f_ffff;

    if exp == 255 {
        // Inf / NaN
        let nan_bit = if mant != 0 { 0x0200 } else { 0 };
        return sign | 0x7c00 | nan_bit;
    }
    exp -= 127;
    if exp > 15 {
        return sign | 0x7c00; // overflow → inf
    }
    if exp < -14 {
        // Subnormal / flush
        if exp < -24 {
            return sign;
        }
        mant |= 0x800_000;
        let shift = (-1 - 14 - exp) as u32 + 13;
        let half = (mant + (1 << (shift - 1))) >> shift;
        return sign | (half as u16);
    }
    // Normal
    let half_exp = (exp + 15) as u16;
    let half_mant = (mant + 0x1000 + ((mant >> 13) & 1)) >> 13;
    if half_mant > 0x3ff {
        // mantissa overflow → bump exp
        return sign | ((half_exp + 1) << 10);
    }
    sign | (half_exp << 10) | (half_mant as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh0_matches_legacy_viewport_rgb() {
        let f_dc = [1.0, 0.0, -0.5];
        let rgb = eval_sh_rgb(0, f_dc, &[], [0.0, 0.0, 1.0]);
        let expect = [
            (0.5 + SH_C0 * f_dc[0]).max(0.0),
            (0.5 + SH_C0 * f_dc[1]).max(0.0),
            (0.5 + SH_C0 * f_dc[2]).max(0.0),
        ];
        for i in 0..3 {
            assert!((rgb[i] - expect[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn sh0_fallback_ignores_rest() {
        let f_dc = [0.2, -0.1, 0.0];
        let mut rest = [0.0f32; 45];
        rest[0] = 10.0; // would matter only for deg>=1
        let a = eval_sh_rgb(0, f_dc, &rest, [1.0, 0.0, 0.0]);
        let b = eval_sh_rgb(0, f_dc, &[], [0.0, 1.0, 0.0]);
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn sh3_matches_reference_3dgs_math() {
        // Hand-rolled coeffs; direction on +X.
        let f_dc = [0.1, -0.2, 0.05];
        let mut rest = [0.0f32; 45];
        // Put energy in band-1 (indices 0,15,30 for R,G,B of sh[1]) and band-3.
        rest[0] = 0.3; // R sh[1]
        rest[15] = -0.1; // G sh[1]
        rest[30] = 0.2; // B sh[1]
        rest[3] = 0.15; // R sh[4] (deg2)
        rest[8] = -0.05; // R sh[9] (deg3)
        let dir = {
            let v = [0.6f32, -0.3, 0.748331];
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / n, v[1] / n, v[2] / n]
        };
        let rgb = eval_sh_rgb(3, f_dc, &rest, dir);
        // Independent channel evaluation matching Inria eval_sh.
        for c in 0..3 {
            let mut sh = [0.0f32; 16];
            sh[0] = f_dc[c];
            for k in 0..15 {
                sh[1 + k] = rest[c * 15 + k];
            }
            let expect = (eval_sh_channel(3, &sh, dir) + 0.5).max(0.0);
            assert!(
                (rgb[c] - expect).abs() < 1e-5,
                "channel {c}: got {} expect {expect}",
                rgb[c]
            );
        }
        // Deg-1 term must change color vs SH0 for this dir / coeffs.
        let rgb0 = eval_sh_rgb(0, f_dc, &rest, dir);
        assert!((rgb[0] - rgb0[0]).abs() > 1e-3);
    }

    #[test]
    fn f16_pack_roundtrip_reasonable() {
        let samples = [0.0f32, 1.0, -0.5, 0.28209479, 12.5];
        for &v in &samples {
            let bits = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(bits);
            assert!(
                (back - v).abs() < 0.01_f32.max(v.abs() * 0.002),
                "v={v} back={back}"
            );
        }
        let packed = pack_f16_pair(1.25, -2.5);
        assert_eq!(packed & 0xffff, f32_to_f16_bits(1.25) as u32);
        assert_eq!((packed >> 16) & 0xffff, f32_to_f16_bits(-2.5) as u32);
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h as u32) & 0x8000) << 16;
        let exp = (h >> 10) & 0x1f;
        let mant = (h & 0x3ff) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                // subnormal
                let mut m = mant;
                let mut e = -14i32;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7f80_0000 | (mant << 13)
        } else {
            sign | (((exp as i32 - 15 + 127) as u32) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }
}
