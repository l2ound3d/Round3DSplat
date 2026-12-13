# Windows MVP train (RTX 5090 / BYO tools)

Cloud CI does **not** run GPU training. On the Windows 11 + RTX 5090 host, bring your own tools and opt in explicitly.

## Tool paths (examples from host install)

| Tool | Example path / notes |
| --- | --- |
| COLMAP 4.2.1 CUDA | `C:\Users\sojii\Tools\colmap-4.2.1-cuda\bin\colmap.exe` |
| CUDA 12.8 | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8` |
| ffmpeg | Whatever is on `PATH`, or set `ROUND3DSPLAT_FFMPEG` |
| Python | uv/venv with **torch cu128** + **gsplat ≥1.5.3** (JIT/sm_120) |

Set env (PowerShell):

```powershell
$env:ROUND3DSPLAT_COLMAP = "C:\Users\sojii\Tools\colmap-4.2.1-cuda\bin\colmap.exe"
$env:ROUND3DSPLAT_FFMPEG = "ffmpeg"   # or full path to ffmpeg.exe
$env:ROUND3DSPLAT_PYTHON = "C:\path\to\.venv\Scripts\python.exe"
$env:ROUND3DSPLAT_GSPLAT_WORKER = "$PWD\workers\gsplat"
$env:ROUND3DSPLAT_ALLOW_GPU = "1"
$env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:CUDA_PATH = $env:CUDA_HOME
$env:TORCH_CUDA_ARCH_LIST = "12.0"
```

Use a **VS 2022 Developer** shell (`vcvars64.bat`) the first time gsplat JIT-builds CUDA extensions (and keep `cl` / `ninja` on `PATH` for later imports — torch’s JIT loader still probes the toolchain). The worker prepends the interpreter’s `Scripts` dir so the `ninja` wheel is found without activating the venv. See project store `docs/5090-deps-install.md` for the `small` macro / MSVC flag patches if JIT fails on Windows.

## Object-scale presets

| Preset | Capture | Train knobs |
| --- | --- | --- |
| **Quality** | ~40–160 frames (still set or video @ ~3 fps) | gsplat **MCMC**, `cap_max≈1e6`, **20k** steps, `data_factor=2`, **antialiased** |
| **Fast** | same capture band | **gsplat absgrad** (verified), **10k** steps, `data_factor=2`, antialiased on — UI still labels BrushFast; see [`fast-preset.md`](fast-preset.md) |

SfM defaults to COLMAP **`global_mapper`** (GLOMAP-in-COLMAP) with Auto-mode fallback to incremental `mapper` (`--mapper auto|global|incremental`). After train, the pipeline writes **PLY** plus **SPZ v3** beside it under `export/`.

Measured wall times / PSNR / SPZ sizes on the RTX 5090 host: [`docs/benchmarks-5090.md`](benchmarks-5090.md).

## Full pipeline (Rust CLI)

Dry-run (no GPU — safe anywhere):

```bat
cargo run -p splat-app --bin splat-cli -- pipeline --input path\to\video.mp4 --project-root D:\captures\demo --dry-run --python path\to\.venv\Scripts\python.exe
```

Real GPU train (5090 host) — requires **both** `--allow-gpu` and `ROUND3DSPLAT_ALLOW_GPU=1`:

```bat
cargo run -p splat-app --bin splat-cli -- pipeline --input path\to\video.mp4 --project-root D:\captures\demo --allow-gpu --preset quality --python path\to\.venv\Scripts\python.exe
```

Python is resolved from `--python`, `ROUND3DSPLAT_PYTHON`, a project `.venv`, or `uv python find` — never from bare `PATH` (avoids Windows Store stubs / unrelated agent venvs).

## Direct gsplat `simple_trainer` (Quality)

After COLMAP undistorted images exist (or a COLMAP-format data dir):

```powershell
# Developer shell + CUDA env as above
& $env:ROUND3DSPLAT_PYTHON `
  $env:GSPLAT_SIMPLE_TRAINER `
  mcmc `
  --disable_viewer `
  --save_ply `
  --ply_steps 20000 `
  --strategy.cap-max 1000000 `
  --data_factor 2 `
  --data_dir D:\captures\demo\sfm\undistorted `
  --result_dir D:\captures\demo\train `
  --max_steps 20000 `
  --test_every 10000 `
  --antialiased
```

`examples/simple_trainer.py` is **not** in the pip wheel — clone `nerfstudio-project/gsplat` and set `GSPLAT_SIMPLE_TRAINER` to `<repo>/examples/simple_trainer.py`. Fast/absgrad maps to the `default` subcommand plus `--strategy.absgrad`.

Pinned Python packages for this host: [`workers/gsplat/requirements-5090.txt`](../workers/gsplat/requirements-5090.txt).

### Spike overrides (optional)

| Env | Purpose |
| --- | --- |
| `ROUND3DSPLAT_DATA_FACTOR` | Override gsplat `data_factor` (`1`/`2`/`4`; else preset: Quality=2, Fast=2) |
| `ROUND3DSPLAT_MAX_STEPS` | Override preset `max_steps` for short benches |

The worker converts COLMAP 4.x sparse models to TXT (and drops incompatible `.bin`) so the pinned legacy `pycolmap.SceneManager` can load them. If `fused-ssim` CUDA fails to build on Windows, install a pure-PyTorch `fused_ssim` fallback with the same API.

Copy the resulting `*.ply` to `export\point_cloud.ply`, or let the Round3DSplat worker do that when `--allow-gpu` succeeds.

## Worker-only dry-run

```powershell
& $env:ROUND3DSPLAT_PYTHON workers\gsplat\worker.py `
  --job-dir D:\captures\demo\jobs\test `
  --config D:\captures\demo\jobs\test\config.json `
  --dry-run
```
