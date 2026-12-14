//! In-app Gaussian splat viewer: PLY load + wgpu/egui anisotropic 3DGS viewport.
//!
//! Uses a first-party wgpu paint callback (eframe 0.31 / wgpu 24). The
//! `wgpu-3dgs-viewer` crate currently targets newer wgpu than this workspace
//! pins, so we ship a compatible anisotropic PLY renderer here.

mod camera;
mod frame;
mod gpu;
mod ply;
mod sh;
mod sort;

pub use camera::{OrbitCamera, ViewSnap};
pub use frame::robust_frame_bounds;
pub use gpu::{drawn_splat_count, paint_viewport, StudioGround, ViewportGpu};
pub use ply::load_ply;
pub use sh::{eval_sh_channel, eval_sh_rgb, rgb_to_sh_dc, SH_C0};
pub use sort::{sort_indices_back_to_front, sort_indices_back_to_front_filtered, MIN_DRAW_OPACITY};

use glam::Vec3;
use std::path::PathBuf;
use std::sync::Arc;

/// One anisotropic Gaussian (SH coeffs + scale + quaternion).
#[derive(Debug, Clone, Copy)]
pub struct Gaussian {
    pub position: Vec3,
    /// SH degree-0 DC (`f_dc_0..2`), not display RGB.
    pub f_dc: [f32; 3],
    /// Higher-order SH rest in PLY channel-major order (`f_rest_0..44`).
    pub sh_rest: [f32; 45],
    /// `0` when rest absent; `3` when a full degree-3 set was parsed.
    pub sh_degree: u8,
    pub opacity: f32,
    /// Linear scales (already `exp(scale_i)` from the PLY).
    pub scale: Vec3,
    /// Unit quaternion `(w, x, y, z)` matching 3DGS `rot_0..3`.
    pub rotation: [f32; 4],
}

impl Gaussian {
    /// Isotropic fallback radius (RMS of linear scales) for bounds / HUD.
    pub fn radius(&self) -> f32 {
        self.scale.length().max(1e-4)
    }

    /// SH-0 display RGB (`+0.5`, clamp ≥ 0) — independent of view direction.
    pub fn sh0_rgb(&self) -> [f32; 3] {
        eval_sh_rgb(0, self.f_dc, &[], [0.0, 0.0, 1.0])
    }
}

/// Loaded splat scene ready for the viewport / HUD.
#[derive(Debug, Clone)]
pub struct SplatScene {
    pub source: PathBuf,
    pub gaussians: Vec<Gaussian>,
    pub center: Vec3,
    pub radius: f32,
}

impl SplatScene {
    pub fn from_gaussians(source: PathBuf, gaussians: Vec<Gaussian>) -> Self {
        let (center, radius) = robust_frame_bounds(&gaussians);
        Self {
            source,
            gaussians,
            center,
            radius,
        }
    }

    /// Build a lightweight preview scene from SfM sparse points (tiny isotropic blobs).
    pub fn from_preview_points(
        source: PathBuf,
        points: &[([f32; 3], [f32; 3])],
        point_scale: f32,
    ) -> Self {
        let scale = Vec3::splat(point_scale.max(1e-4));
        let gaussians: Vec<Gaussian> = points
            .iter()
            .map(|(pos, color)| Gaussian {
                position: Vec3::from_array(*pos),
                f_dc: rgb_to_sh_dc(*color),
                sh_rest: [0.0; 45],
                sh_degree: 0,
                opacity: 1.0,
                scale,
                rotation: [1.0, 0.0, 0.0, 0.0],
            })
            .collect();
        Self::from_gaussians(source, gaussians)
    }

    pub fn len(&self) -> usize {
        self.gaussians.len()
    }

    pub fn is_empty(&self) -> bool {
        self.gaussians.is_empty()
    }
}

/// Load a PLY/SPZ for display. SPZ is not implemented yet.
pub fn load_splat(path: impl AsRef<std::path::Path>) -> Result<SplatScene, ViewerError> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "ply" => load_ply(path),
        "spz" => Err(ViewerError::UnsupportedFormat(path.to_path_buf())),
        _ => Err(ViewerError::UnsupportedFormat(path.to_path_buf())),
    }
}

/// Viewport render quality toggle (independent of train Quality/Fast preset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewQuality {
    #[default]
    Quality,
    Fast,
}

impl ViewQuality {
    pub fn label(self) -> &'static str {
        match self {
            Self::Quality => "Quality",
            Self::Fast => "Fast",
        }
    }

    pub fn sample_stride(self) -> usize {
        match self {
            Self::Quality => 1,
            Self::Fast => 4,
        }
    }

    /// Multiplier applied to linear scales when uploading instances.
    pub fn scale_boost(self) -> f32 {
        match self {
            Self::Quality => 1.0,
            Self::Fast => 1.25,
        }
    }
}

/// Live training progress for the viewport HUD.
#[derive(Debug, Clone, Default)]
pub struct TrainHud {
    pub fraction: Option<f32>,
    pub iter: Option<u64>,
    pub max_iter: Option<u64>,
    pub loss: Option<f64>,
    pub psnr: Option<f64>,
    pub message: Option<String>,
}

impl TrainHud {
    /// Estimate PSNR from an L2-style loss when the worker does not emit PSNR.
    pub fn with_loss(mut self, loss: Option<f64>) -> Self {
        self.loss = loss;
        if self.psnr.is_none() {
            self.psnr = loss.and_then(estimate_psnr_from_loss);
        }
        self
    }
}

/// Rough PSNR from MSE-like loss (`-10 log10(loss)`). Returns `None` for non-positive loss.
pub fn estimate_psnr_from_loss(loss: f64) -> Option<f64> {
    if loss > 1e-12 {
        Some(-10.0 * loss.log10())
    } else {
        None
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ViewerError {
    #[error("io error reading {0}: {1}")]
    Io(PathBuf, #[source] std::io::Error),
    #[error("invalid PLY {0}: {1}")]
    InvalidPly(PathBuf, String),
    #[error("empty splat file: {0}")]
    Empty(PathBuf),
    #[error("unsupported splat format: {0}")]
    UnsupportedFormat(PathBuf),
}

impl From<std::io::Error> for ViewerError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(PathBuf::from("<io>"), value)
    }
}

/// Init GPU resources using the eframe wgpu render-state target format.
pub fn init_viewport_gpu(
    cc: &eframe::CreationContext<'_>,
) -> Option<(Arc<ViewportGpu>, wgpu::TextureFormat)> {
    let rs = cc.wgpu_render_state.as_ref()?;
    let gpu = ViewportGpu::new();
    gpu::warm_pipeline(&rs.device, rs.target_format, &gpu);
    Some((gpu, rs.target_format))
}

// Re-export wgpu TextureFormat path via eframe for callers that need the type.
pub use eframe::egui_wgpu::wgpu;
