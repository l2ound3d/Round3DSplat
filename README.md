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

### Build only the selected region

1. Open a video or image folder and choose **Preview Scene**. This first pass uses the whole scene to locate the cameras. Choose **Reuse preview & selection** to reopen a saved preview.
2. Fit the box around the subject. Press **W** to move, **E** to rotate, **R** to resize and **F** to focus. Outside points fade. **Hide outside points** affects only the preview. Include at least 10 points and check the fit from several angles.
3. Use **Ctrl+Z** and **Ctrl+Y** to undo and redo box edits. **Ctrl+S** saves the box, camera and preset to `selection.json`. The app also saves before a box build.
4. Choose **High** or **Ultra** and click **Build Highest Quality**. For a quicker check, choose **Draft** or **Standard** and click **Build fast splat**.
5. Under **Review & export**, try **Create cleaned copy**. Compare **Original** and **Cleaned** at the same angle. Cleanup can remove fine detail, so inspect the edges before choosing **Save as**. Choose PLY for editing or SPZ for a smaller file. **Crop view and export** applies an optional additional crop.

| Preset | Steps | Training resolution |
| --- | ---: | --- |
| Draft | 10,000 | Quarter |
| Standard | 10,000 | Half |
| High | 20,000 | Half |
| Ultra | 20,000 | Full |

Both box builds seed from inside points, mask camera rays that miss the box and constrain Gaussian centers during optimization. Rays through the box can still include background color. See [box behavior and limits](docs/obb-crop.md). **Build entire scene (ignore box)** bypasses these constraints. Previous build outputs are backed up under `export/history`.

For CLI training, use `--data-factor` or `ROUND3DSPLAT_DATA_FACTOR` with 1 (full), 2 (half) or 4 (quarter).

### Adjust the box precisely

Drag the colored handles to resize, the rings to rotate, or the arrows to move along a local axis. Drag the center dot to move across the screen. Hold **Shift** for one-tenth speed, **Ctrl** to snap changes in 0.1 scene units or 10°, or **Ctrl+Shift** for 0.01 units or 1°. Snapping measures change from the start of the drag.

Use the six view buttons beside the axis widget (**Views** on narrow windows) for orthographic views. Click **Ortho** or **Persp** to switch projection.

### Level a scene

1. Open **Level scene to box** in the preview or review panel. Press **5** to switch perspective and orthographic projection. **1**, **3**, and **7** snap to front, right, and top in orthographic mode. Hold **Ctrl** for back, left, and bottom. The keypad (Num Lock on) and the number row both work.
2. Use **E** to rotate the box and **R** to place a face along the real floor. Check from two sides. Choose the floor face by its teal highlight. **+Y** commonly points down in the original reconstruction.
3. Choose **Z up** or **Y up** and click **Set floor**. The whole cloud is leveled and the face center becomes the origin. The horizontal line in side views marks height zero. Later crop changes leave this floor fixed. Use **Realign to face** to update it or **Clear floor** to revert.
4. Save the preview with **Ctrl+S** or use **Save floor to project** on a linked build. **Save as** bakes the rotation and translation into a new PLY or SPZ, including Gaussian orientations and directional colors. Disable **Crop view and export** and scale filtering to keep every splat. The reconstruction and automatic training files stay in their camera frame. Aligned PLY copies record their up axis for reopening.

### Capture checks

Box training checks clipping and relative sharpness within the selection. It reduces the sampling weight of outliers and skips empty views. **Training photos** shows flagged images on a linked result. The detailed report lives in `train/capture_quality.json`. High and Ultra limit MCMC growth using the number of effective training views and seed points, up to the configured ceiling.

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
