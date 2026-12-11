# Round3DSplat

Local high-quality Gaussian splat creator for object-scale scenes (roughly car-size or smaller).

Rust owns the egui app, job orchestration, and wgpu viewer. Training Quality uses an isolated **gsplat** (Python/CUDA) worker; **Brush** is the Fast native fallback. CUDA stays out of the UI process.

License: **Apache-2.0**.

## Workspace crates

| Crate | Role |
| --- | --- |
| `splat-app` | egui / eframe desktop shell + `pipeline` CLI |
| `splat-core` | Project model, object-scale presets, runtime path discovery |
| `splat-jobs` | Job queue, MVP pipeline, JSONL worker protocol |
| `splat-sfm` | COLMAP command builders |
| `splat-viewer` | In-app splat viewer stub (`wgpu-3dgs-viewer` later) |
| `splat-media` | Video/still ingest + ffmpeg frame extract |
| `splat-export` | PLY / SOG / SPZ export helpers |

Worker: [`workers/gsplat/`](workers/gsplat/) · Protocol: [`docs/worker-protocol.md`](docs/worker-protocol.md) · Windows train: [`docs/windows-mvp-train.md`](docs/windows-mvp-train.md)

## Object-scale presets

Documented defaults (not 5090 benches):

| Preset | Capture | Train |
| --- | --- | --- |
| Quality | ~40–160 frames / ~3 fps extract | gsplat **MCMC**, `cap_max≈2M`, 30k steps, **antialiased** |
| Fast | same | gsplat absgrad 0.5M / 10k (UI Fast trainer remains Brush) |

## MVP pipeline

```text
import media → ffmpeg extract (if video) → COLMAP → gsplat MCMC → PLY
```

Dry-run (no GPU — CI-safe):

```bash
cargo run -p splat-app -- pipeline \
  --input /path/to/video.mp4 \
  --project-root /tmp/r3d-demo \
  --dry-run
```

Real GPU train is **opt-in**: `--allow-gpu` and `ROUND3DSPLAT_ALLOW_GPU=1`, plus BYO ffmpeg/COLMAP/Python. Cargo feature `gpu-train` documents the same intent; cloud CI leaves it off.

### Tool env vars

| Variable | Purpose |
| --- | --- |
| `ROUND3DSPLAT_FFMPEG` | ffmpeg binary |
| `ROUND3DSPLAT_COLMAP` | COLMAP binary |
| `ROUND3DSPLAT_PYTHON` | Python with torch/gsplat (or any Python for dry-run) |
| `ROUND3DSPLAT_GSPLAT_WORKER` | Path to `workers/gsplat` |
| `ROUND3DSPLAT_ALLOW_GPU` | `1` to allow real training |

## Prerequisites

- **Rust** 1.88.0 (see [`rust-toolchain.toml`](rust-toolchain.toml))
- **Python 3** on `PATH` for the worker (dry-run needs no CUDA)
- **GPU training** (optional): NVIDIA driver + CUDA 12.8, PyTorch cu128 with `sm_120`, gsplat — see [`docs/windows-mvp-train.md`](docs/windows-mvp-train.md)

Smoke check (UI one frame):

```bash
ROUND3DSPLAT_SMOKE=1 cargo run -p splat-app
```

### Windows 11

1. Rustup (`x86_64-pc-windows-msvc`) + VS 2022 Build Tools (C++).
2. BYO COLMAP / ffmpeg / CUDA Python as above.
3. `cargo run -p splat-app -- pipeline --dry-run ...`

## Status

MVP pipeline wired (CLI + minimal egui hooks). Viewer / SOG-SPZ export / Brush spawn still stubby. Portable `runtime/` bundle is future work.
