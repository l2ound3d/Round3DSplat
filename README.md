# Round3DSplat

Local high-quality Gaussian splat creator for object-scale scenes (roughly car-size or smaller).

Rust owns the egui app, job orchestration, and wgpu viewer. Training Quality uses an isolated **gsplat** (Python/CUDA) worker; **Brush** is the Fast native fallback. CUDA stays out of the UI process.

License: **Apache-2.0**.

## Workspace crates

| Crate | Role |
| --- | --- |
| `splat-app` | egui GUI (`splat-app`) + console CLI (`splat-cli`) |
| `splat-core` | Project model, object-scale presets, runtime path discovery |
| `splat-jobs` | Job queue, MVP pipeline, JSONL worker protocol |
| `splat-sfm` | COLMAP command builders |
| `splat-viewer` | In-app wgpu/egui PLY splat viewport (orbit + Quality/Fast) |
| `splat-media` | Video/still ingest + ffmpeg frame extract |
| `splat-export` | PLY / SOG / SPZ export helpers |

Worker: [`workers/gsplat/`](workers/gsplat/) · Protocol: [`docs/worker-protocol.md`](docs/worker-protocol.md) · Windows train: [`docs/windows-mvp-train.md`](docs/windows-mvp-train.md) · Portable zip: [`docs/portable-build.md`](docs/portable-build.md) · 5090 benches: [`docs/benchmarks-5090.md`](docs/benchmarks-5090.md)

## Object-scale presets

Documented defaults (not 5090 benches):

| Preset | Capture | Train |
| --- | --- | --- |
| Quality | ~40–160 frames / ~3 fps extract | gsplat **MCMC**, `cap_max≈1M`, 20k steps, `data_factor=2`, **antialiased** |
| Fast | same | verified **gsplat absgrad** / 10k (label BrushFast; see [`docs/fast-preset.md`](docs/fast-preset.md)) |

## MVP pipeline

```text
import media → ffmpeg extract (if video) → COLMAP global_mapper (GLOMAP; Auto→incremental fallback)
  → gsplat (MCMC / absgrad) → PLY + SPZ v3
```

Dry-run (no GPU — CI-safe):

```bash
cargo run -p splat-app --bin splat-cli -- pipeline \
  --input /path/to/video.mp4 \
  --project-root /tmp/r3d-demo \
  --dry-run \
  --python /path/to/.venv/bin/python
```

Real GPU train from the **CLI** is **opt-in**: **both** `--allow-gpu` and `ROUND3DSPLAT_ALLOW_GPU=1`, plus BYO ffmpeg/COLMAP/Python. The **desktop app** enables GPU by default (no env gate). Cargo feature `gpu-train` documents the same intent; cloud CI leaves it off. Oriented crop boxes: [`docs/obb-crop.md`](docs/obb-crop.md).

Python is **not** taken from bare `PATH` (avoids Windows Store stubs / unrelated agent venvs). Discovery order: CLI → `ROUND3DSPLAT_*` env → portable `<exe>/runtime/` → project `.venv` / `uv` (ffmpeg/COLMAP may also use `PATH`).

### Tool env vars

| Variable | Purpose |
| --- | --- |
| `ROUND3DSPLAT_FFMPEG` | ffmpeg binary (before portable `runtime/` / PATH) |
| `ROUND3DSPLAT_COLMAP` | COLMAP binary |
| `ROUND3DSPLAT_PYTHON` | Python with torch/gsplat (or any Python for dry-run) |
| `ROUND3DSPLAT_GSPLAT_WORKER` | Path to `workers/gsplat` |
| `ROUND3DSPLAT_ALLOW_GPU` | `1` to allow real training |

Portable packaging: `.\scripts\package-portable.ps1 -Zip` → `dist/Round3DSplat-win64/` — see [`docs/portable-build.md`](docs/portable-build.md).

Train image downsample: presets set `data_factor` (Quality **2**, Fast **2**); override with `splat-cli --data-factor`, the app selector, or `ROUND3DSPLAT_DATA_FACTOR` (`1`/`2`/`4`). The resolution selector applies to both box and full-scene builds.

### Build only the selected region

1. Open a video or image folder, then choose **Preview Scene**. **Reuse preview** loads an existing sparse reconstruction.
2. Move, rotate and resize the wireframe. Check the number of points inside. **Hide outside box** changes the viewport and manual crop exports. The training box applies even with this toggle off.
3. Choose **Full**, **Half** or **Quarter** training resolution and click **Build Highest Quality**. The trainer initializes from in-box points, masks rays that miss the box and constrains Gaussian centers throughout optimization. [Box behavior and limits](docs/obb-crop.md)
4. Open the exported PLY or SPZ. A manual cropped export uses a separate `_cropped` filename.

The separate **Advanced → Build entire scene** action ignores the box.

### CLI example

```bash
# Step 1 — stop after COLMAP undistorted + points3D (no train / no GPU gate)
cargo run -p splat-app --bin splat-cli -- pipeline \
  --input /path/to/images --project-root /tmp/r3d --sfm-only

# Step 2 — reuse SfM; Quality MCMC inside AABB (requires --allow-gpu + env)
cargo run -p splat-app --bin splat-cli -- pipeline \
  --project-root /tmp/r3d --skip-sfm --allow-gpu --preset quality \
  --crop-aabb min_x,min_y,min_z,max_x,max_y,max_z
```

## Prerequisites

- **Rust** 1.88.0 (see [`rust-toolchain.toml`](rust-toolchain.toml))
- **Python 3** via `--python` / `ROUND3DSPLAT_PYTHON` / `.venv` / `uv` (dry-run needs no CUDA)
- **GPU training** (optional): NVIDIA driver + CUDA 12.8, PyTorch cu128 with `sm_120`, gsplat + cloned `examples/simple_trainer.py` — see [`docs/windows-mvp-train.md`](docs/windows-mvp-train.md)

Smoke check (UI one frame):

```bash
ROUND3DSPLAT_SMOKE=1 cargo run -p splat-app
```

Anisotropic viewer smoke (Windows, loads PLY + screenshot):

```powershell
$env:ROUND3DSPLAT_LOAD_PLY="D:\captures\round3dsplat-object-spike\e2e-splat-cli\export\point_cloud.ply"
$env:ROUND3DSPLAT_SMOKE_SCREENSHOT="media\m3-aniso-viewer-smoke.png"
$env:ROUND3DSPLAT_SMOKE="1"
cargo run -p splat-app --release
```

### Windows 11

1. Rustup (`x86_64-pc-windows-msvc`) + VS 2022 Build Tools (C++).
2. BYO COLMAP / ffmpeg / CUDA Python as above.
3. `cargo run -p splat-app --bin splat-cli -- pipeline --dry-run --python …`

## Status

MVP pipeline wired (CLI + egui). Default SfM is COLMAP **global_mapper** with incremental fallback; Fast trains via **gsplat absgrad**; export writes **PLY + SPZ v3**. In-app **wgpu** anisotropic 3DGS PLY viewer with orbit camera (Flip-Y default on, Reset camera), auto-load PLY after train / project drop, background SPZ/PLY export + Explorer reveal, drag-drop media/PLY, and live train progress/PSNR HUD. Fresh SfM clears `sfm/database.db` with sparse/undistorted. Portable Windows zip via `scripts/package-portable.ps1` with exe-relative `runtime/` discovery.

> Note: `wgpu-3dgs-viewer` currently targets newer `wgpu` than egui/eframe 0.31; this repo ships a compatible first-party anisotropic viewport until the stack is bumped.
