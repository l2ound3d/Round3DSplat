//! Round3DSplat console CLI (`pipeline`, …).

use clap::{Parser, Subcommand, ValueEnum};
use splat_app::{run_pipeline, PipelineCliArgs};
use splat_core::TrainPreset;
use splat_jobs::JobSupervisor;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "splat-cli",
    about = "Round3DSplat — object-scale Gaussian splat creator (CLI)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the MVP pipeline: ingest → COLMAP → gsplat → PLY.
    Pipeline {
        /// Video file, image, or directory of stills.
        #[arg(long)]
        input: PathBuf,
        /// Project working directory (frames/sfm/train/export/jobs).
        #[arg(long)]
        project_root: PathBuf,
        #[arg(long, value_enum, default_value_t = PresetArg::Quality)]
        preset: PresetArg,
        /// Skip ffmpeg/COLMAP/GPU; drive the Python worker in dry-run mode.
        #[arg(long)]
        dry_run: bool,
        /// Allow real GPU training (also set ROUND3DSPLAT_ALLOW_GPU=1).
        #[arg(long)]
        allow_gpu: bool,
        /// Override workers/gsplat directory.
        #[arg(long)]
        worker_dir: Option<PathBuf>,
        /// Explicit Python interpreter (preferred over env / .venv discovery).
        #[arg(long)]
        python: Option<PathBuf>,
        /// Fixed extract fps when input is video (ignored for stills).
        #[arg(long, default_value_t = 3)]
        fps: u32,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PresetArg {
    Quality,
    Fast,
}

impl From<PresetArg> for TrainPreset {
    fn from(value: PresetArg) -> Self {
        match value {
            PresetArg::Quality => TrainPreset::Quality,
            PresetArg::Fast => TrainPreset::Fast,
        }
    }
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Pipeline {
            input,
            project_root,
            preset,
            dry_run,
            allow_gpu,
            worker_dir,
            python,
            fps,
        } => {
            let args = PipelineCliArgs {
                input,
                project_root,
                preset: preset.into(),
                dry_run,
                allow_gpu,
                worker_dir,
                python,
                fps,
                hide_console: false,
            };
            let mut supervisor = JobSupervisor::new();
            let result = run_pipeline(&args, &mut supervisor, None)?;
            println!("job {}", result.job_id.0);
            println!("frames {}", result.frames.len());
            if let Some(ply) = result.ply {
                println!("ply {}", ply.display());
            }
            if result.dry_run {
                println!("mode dry-run");
            }
            let settings = args.preset.train_settings();
            println!("preset_notes {}", settings.documentation());
            Ok(())
        }
    }
}
