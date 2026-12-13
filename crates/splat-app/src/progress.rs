//! Live sidebar progress / error / success state for pipeline + export runs.

use splat_jobs::WorkerProgress;
use std::time::{Duration, Instant};

/// High-level stage shown in the main sidebar (not Advanced).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunStage {
    Idle,
    PreparingMedia,
    Sfm,
    Staging,
    Training,
    Exporting,
}

impl RunStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "",
            Self::PreparingMedia => "Preparing media",
            Self::Sfm => "SfM",
            Self::Staging => "Staging",
            Self::Training => "Training",
            Self::Exporting => "Exporting",
        }
    }

    /// Map a worker / pipeline progress message onto a stage when possible.
    pub fn from_message(msg: &str) -> Option<Self> {
        let lower = msg.to_ascii_lowercase();
        if lower.contains("export") {
            Some(Self::Exporting)
        } else if lower.contains("stag") || lower.contains("crop data") {
            Some(Self::Staging)
        } else if lower.contains("prepar") || lower.contains("ingest") || lower.contains("ffmpeg") {
            Some(Self::PreparingMedia)
        } else if lower.contains("sfm")
            || lower.contains("colmap")
            || lower.contains("mapper")
            || lower.contains("feature")
        {
            Some(Self::Sfm)
        } else if lower.contains("train") || lower.contains("mcmc") || lower.contains("optim") {
            Some(Self::Training)
        } else {
            None
        }
    }
}

/// Sidebar progress panel state.
#[derive(Debug, Clone)]
pub struct ProgressPanel {
    pub stage: RunStage,
    pub started_at: Option<Instant>,
    pub fraction: Option<f32>,
    pub iter: Option<u64>,
    pub max_iter: Option<u64>,
    pub loss: Option<f64>,
    pub psnr: Option<f64>,
    pub message: Option<String>,
    pub error: Option<String>,
    pub success: Option<String>,
}

impl Default for ProgressPanel {
    fn default() -> Self {
        Self {
            stage: RunStage::Idle,
            started_at: None,
            fraction: None,
            iter: None,
            max_iter: None,
            loss: None,
            psnr: None,
            message: None,
            error: None,
            success: None,
        }
    }
}

impl ProgressPanel {
    pub fn is_running(&self) -> bool {
        self.stage != RunStage::Idle
    }

    pub fn begin(&mut self, stage: RunStage) {
        self.stage = stage;
        self.started_at = Some(Instant::now());
        self.fraction = None;
        self.iter = None;
        self.max_iter = None;
        self.loss = None;
        self.psnr = None;
        self.message = None;
        self.error = None;
        self.success = None;
    }

    pub fn set_error(&mut self, msg: impl Into<String>) {
        self.error = Some(msg.into());
        self.success = None;
        self.stage = RunStage::Idle;
        self.started_at = None;
    }

    pub fn dismiss_error(&mut self) {
        self.error = None;
    }

    pub fn set_success(&mut self, msg: impl Into<String>) {
        self.success = Some(msg.into());
        self.error = None;
        self.stage = RunStage::Idle;
        self.started_at = None;
    }

    pub fn dismiss_success(&mut self) {
        self.success = None;
    }

    pub fn elapsed(&self) -> Duration {
        self.started_at
            .map(|t| t.elapsed())
            .unwrap_or(Duration::ZERO)
    }

    pub fn elapsed_mm_ss(&self) -> String {
        let secs = self.elapsed().as_secs();
        format!("{:02}:{:02}", secs / 60, secs % 60)
    }

    /// Exact train fraction in `0..=1` when known; otherwise `None` (indeterminate).
    pub fn bar_fraction(&self) -> Option<f32> {
        if self.stage != RunStage::Training {
            return None;
        }
        if let Some(f) = self.fraction {
            return Some(f.clamp(0.0, 1.0));
        }
        match (self.iter, self.max_iter) {
            (Some(i), Some(m)) if m > 0 => Some((i as f32 / m as f32).clamp(0.0, 1.0)),
            _ => None,
        }
    }

    pub fn apply_worker_progress(&mut self, p: &WorkerProgress) {
        if let Some(f) = p.fraction {
            self.fraction = Some(f.clamp(0.0, 1.0));
        }
        if let Some(i) = p.iter {
            self.iter = Some(i);
        }
        if let Some(m) = p.max_iter {
            self.max_iter = Some(m);
        }
        if let Some(loss) = p.loss {
            self.loss = Some(loss);
        }
        if let Some(psnr) = p.psnr {
            self.psnr = Some(psnr);
        }
        if let Some(msg) = p.message.as_ref() {
            self.message = Some(msg.clone());
            if let Some(stage) = RunStage::from_message(msg) {
                self.stage = stage;
            } else if p.iter.is_some() || p.fraction.is_some() {
                self.stage = RunStage::Training;
            }
        } else if p.iter.is_some() || p.fraction.is_some() {
            self.stage = RunStage::Training;
        }
    }

    pub fn stage_line(&self) -> String {
        let mut line = self.stage.label().to_string();
        if self.stage == RunStage::Training {
            let iter = self.iter.unwrap_or(0);
            let max = self.max_iter.unwrap_or(0);
            let psnr = self
                .psnr
                .map(|p| format!("{p:.2}"))
                .unwrap_or_else(|| "—".into());
            let loss = self
                .loss
                .map(|l| format!("{l:.5}"))
                .unwrap_or_else(|| "—".into());
            line = format!("Training  iter {iter}/{max}  PSNR {psnr}  loss {loss}");
        } else if let Some(msg) = &self.message {
            if !msg.is_empty() && self.stage != RunStage::Idle {
                line = format!("{} — {msg}", self.stage.label());
            }
        }
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_error_success_lifecycle() {
        let mut p = ProgressPanel::default();
        assert!(!p.is_running());
        p.begin(RunStage::PreparingMedia);
        assert!(p.is_running());
        assert!(p.error.is_none());
        p.set_error("missing sfm/undistorted");
        assert!(!p.is_running());
        assert_eq!(p.error.as_deref(), Some("missing sfm/undistorted"));
        p.dismiss_error();
        assert!(p.error.is_none());

        p.begin(RunStage::Training);
        p.apply_worker_progress(&WorkerProgress {
            fraction: Some(0.5),
            iter: Some(1500),
            max_iter: Some(3000),
            loss: Some(0.02),
            psnr: Some(28.5),
            eta_secs: None,
            message: Some("mcmc".into()),
        });
        assert_eq!(p.stage, RunStage::Training);
        assert!((p.bar_fraction().unwrap() - 0.5).abs() < 1e-6);
        let line = p.stage_line();
        assert!(line.contains("1500/3000"));
        assert!(line.contains("28.50"));
        p.set_success("done");
        assert_eq!(p.success.as_deref(), Some("done"));
        assert!(!p.is_running());
    }

    #[test]
    fn stage_from_message_and_indeterminate() {
        assert_eq!(
            RunStage::from_message("Preparing media…"),
            Some(RunStage::PreparingMedia)
        );
        assert_eq!(
            RunStage::from_message("SfM feature extract"),
            Some(RunStage::Sfm)
        );
        assert_eq!(
            RunStage::from_message("Staging crop data"),
            Some(RunStage::Staging)
        );
        assert_eq!(
            RunStage::from_message("Training MCMC"),
            Some(RunStage::Training)
        );
        assert_eq!(
            RunStage::from_message("Exporting PLY"),
            Some(RunStage::Exporting)
        );

        let mut p = ProgressPanel::default();
        p.begin(RunStage::Sfm);
        assert!(p.bar_fraction().is_none());
        p.stage = RunStage::Training;
        p.iter = Some(10);
        p.max_iter = Some(100);
        assert!((p.bar_fraction().unwrap() - 0.1).abs() < 1e-6);
        assert_eq!(p.elapsed_mm_ss(), "00:00");
    }

    #[test]
    fn validation_error_does_not_leave_running() {
        let mut p = ProgressPanel::default();
        p.begin(RunStage::Staging);
        // Simulate Build Highest Quality validation fail.
        p.set_error("Build Highest Quality needs sfm/undistorted — run Preview Scene first.");
        assert!(!p.is_running());
        assert!(p.error.as_ref().unwrap().contains("sfm/undistorted"));
        assert!(p.success.is_none());
    }
}
