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

Use a **VS 2022 Developer** shell (`vcvars64.bat`) the first time gsplat JIT-builds CUDA extensions. See project store `docs/5090-deps-install.md` for the `small` macro / MSVC flag patches if JIT fails on Windows.

## Object-scale presets (documentation only — not 5090 benches)

| Preset | Capture | Train knobs |
| --- | --- | --- |
| **Quality** | ~40–160 frames (still set or video @ ~3 fps) | gsplat **MCMC**, `cap_max≈2e6`, **30k** steps, **antialiased** |
| **Fast (gsplat)** | same capture band | **absgrad**, `cap_max≈0.5e6`, **10k** steps, antialiased on |

These are starting points from the pipeline brief / gsplat docs, **not** measured PSNR or wall-time on this GPU.

## Full pipeline (Rust CLI)

Dry-run (no GPU — safe anywhere):

```bat
cargo run -p splat-app -- pipeline --input path\to\video.mp4 --project-root D:\captures\demo --dry-run
```

Real GPU train (5090 host):

```bat
cargo run -p splat-app -- pipeline --input path\to\video.mp4 --project-root D:\captures\demo --allow-gpu --preset quality
```

## Direct gsplat `simple_trainer` (Quality)

After COLMAP undistorted images exist (or a COLMAP-format data dir):

```powershell
# Developer shell + CUDA env as above
& $env:ROUND3DSPLAT_PYTHON `
  $env:GSPLAT_SIMPLE_TRAINER `
  mcmc `
  --data_dir D:\captures\demo\sfm\undistorted `
  --result_dir D:\captures\demo\train `
  --max_steps 30000 `
  --cap_max 2000000 `
  --antialiased
```

Set `GSPLAT_SIMPLE_TRAINER` to your checkout of gsplat’s `examples/simple_trainer.py` if it is not found next to the installed package.

Copy the resulting `*.ply` to `export\point_cloud.ply`, or let the Round3DSplat worker do that when `--allow-gpu` succeeds.

## Worker-only dry-run

```powershell
& $env:ROUND3DSPLAT_PYTHON workers\gsplat\worker.py `
  --job-dir D:\captures\demo\jobs\test `
  --config D:\captures\demo\jobs\test\config.json `
  --dry-run
```
