//! Object-scale training / capture presets.
//!
//! Defaults are **sensible starting points** for car-size-or-smaller scenes,
//! oriented to gsplat docs and the project pipeline brief. They are **not**
//! measured benchmarks on a 5090 — do not treat them as validated PSNR/time.

use serde::{Deserialize, Serialize};

use crate::{TrainPreset, TrainerKind};

/// Capture guidance for object-centric scenes (car or smaller).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectScaleCapture {
    /// Prefer at least this many frames after extract / still import.
    pub image_count_min: u32,
    /// Soft upper target; more is fine if coverage needs it.
    pub image_count_max: u32,
    /// Default fixed-fps extract for slow walk-arounds / turntables.
    pub extract_fps: u32,
}

impl Default for ObjectScaleCapture {
    fn default() -> Self {
        Self {
            // Enough parallax for COLMAP on a tabletop / vehicle-scale object
            // without drowning SfM in near-duplicates.
            image_count_min: 40,
            image_count_max: 160,
            extract_fps: 3,
        }
    }
}

/// Densification / train strategy for the gsplat worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GsplatStrategy {
    /// MCMC densification (Quality path).
    Mcmc,
    /// Default densify + absgrad (faster / fewer primitives).
    Absgrad,
}

/// Allowed gsplat `Parser` downsample factors (`images` / `images_2` / `images_4`).
pub const DATA_FACTORS: [u32; 3] = [1, 2, 4];

/// Concrete knobs passed to the gsplat worker / simple_trainer-style CLI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainSettings {
    pub strategy: GsplatStrategy,
    pub cap_max: u64,
    pub max_steps: u64,
    pub antialiased: bool,
    pub sh_degree: u32,
    /// Optional appearance opt (exposure-varying sets); off by default for MVP.
    pub app_opt: bool,
    pub trainer: TrainerKind,
    /// Image downsample factor for gsplat (`1` = full res, `2`/`4` = `images_{N}/`).
    #[serde(default = "default_data_factor")]
    pub data_factor: u32,
}

fn default_data_factor() -> u32 {
    1
}

impl TrainSettings {
    /// Quality path: gsplat MCMC + antialiased (M15 faster defaults).
    pub fn quality() -> Self {
        Self {
            strategy: GsplatStrategy::Mcmc,
            // 1M cap + half-res + 20k steps ≈ 8–12 min on 5090 vs prior ~57 min / 2M / 30k.
            cap_max: 1_000_000,
            max_steps: 20_000,
            antialiased: true,
            sh_degree: 3,
            app_opt: false,
            trainer: TrainerKind::GsplatMcmc,
            data_factor: 2,
        }
    }

    /// Faster gsplat path (still Apache-2.0). Brush Fast remains a separate trainer.
    pub fn fast_gsplat() -> Self {
        Self {
            strategy: GsplatStrategy::Absgrad,
            cap_max: 500_000,
            max_steps: 10_000,
            antialiased: true,
            sh_degree: 3,
            app_opt: false,
            trainer: TrainerKind::GsplatMcmc,
            // Half-res by default — cuts VRAM/wall on high-res stills (Fountain 3k).
            data_factor: 2,
        }
    }

    pub fn for_preset(preset: TrainPreset) -> Self {
        match preset {
            TrainPreset::Quality => Self::quality(),
            // Fast UI preset still documents Brush as default trainer; when the
            // gsplat worker runs under Fast, use absgrad knobs.
            TrainPreset::Fast => Self::fast_gsplat(),
        }
    }

    /// Return `factor` when it is 1, 2, or 4; otherwise `None`.
    pub fn parse_data_factor(factor: u32) -> Option<u32> {
        DATA_FACTORS.contains(&factor).then_some(factor)
    }

    /// Human-readable notes shipped beside the preset (not metrics).
    pub fn documentation(&self) -> &'static str {
        match self.strategy {
            GsplatStrategy::Mcmc => {
                "Quality: gsplat MCMC + antialiased; cap_max≈1M, 20k steps, data_factor=2. \
                 M15 faster defaults (target ~8–12 min on 5090) — see docs/benchmarks-5090.md."
            }
            GsplatStrategy::Absgrad => {
                "Fast: verified gsplat absgrad (10k steps, antialiased, data_factor=2). \
                 See docs/fast-preset.md — UI label remains BrushFast but the pipeline \
                 runs absgrad until Brush spawn is reliable."
            }
        }
    }
}

impl TrainPreset {
    pub fn object_scale_capture(self) -> ObjectScaleCapture {
        let _ = self;
        ObjectScaleCapture::default()
    }

    pub fn train_settings(self) -> TrainSettings {
        TrainSettings::for_preset(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_enables_mcmc_and_antialias() {
        let q = TrainSettings::quality();
        assert_eq!(q.strategy, GsplatStrategy::Mcmc);
        assert!(q.antialiased);
        assert_eq!(q.max_steps, 20_000);
        assert_eq!(q.cap_max, 1_000_000);
        assert_eq!(q.data_factor, 2);
    }

    #[test]
    fn fast_defaults_half_res_data_factor() {
        let f = TrainSettings::fast_gsplat();
        assert_eq!(f.strategy, GsplatStrategy::Absgrad);
        assert_eq!(f.max_steps, 10_000);
        assert_eq!(f.data_factor, 2);
    }

    #[test]
    fn data_factor_accepts_only_one_two_four() {
        assert_eq!(TrainSettings::parse_data_factor(1), Some(1));
        assert_eq!(TrainSettings::parse_data_factor(2), Some(2));
        assert_eq!(TrainSettings::parse_data_factor(4), Some(4));
        assert_eq!(TrainSettings::parse_data_factor(3), None);
        assert_eq!(TrainSettings::parse_data_factor(0), None);
    }

    #[test]
    fn object_scale_image_band_is_documented_range() {
        let c = ObjectScaleCapture::default();
        assert!(c.image_count_min < c.image_count_max);
        assert_eq!(c.extract_fps, 3);
    }
}
