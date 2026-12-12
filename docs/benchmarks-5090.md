# RTX 5090 benchmarks (Strecha Fountain-P11)

**Date:** 2026-12-11 (America/Los_Angeles)  
**Host:** Windows 11 Pro (`10.0.26200`), NVIDIA GeForce RTX 5090 (`sm_120`), driver 621.01  
**Repo tip for this run:** `cursor/m4-bench-5090-8c19` (from `main` @ `6e0a334`)  
**Dataset:** Strecha Fountain-P11 — 11× 3072×2048 PNG  
**Source:** `https://cvg-data.inf.ethz.ch/local-feature-evaluation-schoenberger2017/Strecha-Fountain.zip`  
**Images:** `D:\captures\round3dsplat-object-spike\Fountain\images`

## Verdict

| Check | Result |
| --- | ---: |
| E2E `--preset fast --mapper auto` | **PASS** |
| E2E `--preset quality --mapper auto` | **PASS** |
| SfM mapper used | **Global** (`global_mapper` / GLOMAP-in-COLMAP) on both |
| Fast train strategy | **gsplat absgrad** (`DefaultStrategy.absgrad=true`, 10k steps) |
| Quality train strategy | **gsplat MCMC** (`cap_max=2e6`, 30k steps) |
| SPZ v3 beside PLY | **PASS** (gzip magic, version=3, matching point counts) |
| SPZ round-trip (PLY→SPZ→read) | **PASS** (Fast export) |

---

## Environment

| Item | Value |
| --- | --- |
| Python | `C:\Users\sojii\AppData\Local\Temp\round3dsplat-5090-smoke\.venv` (3.13.13) |
| torch | 2.11.0+cu128 (`sm_120` in arch list) |
| gsplat | 1.5.3 (JIT / Windows patches from host deps install) |
| simple_trainer | `C:\Users\sojii\src\gsplat\examples\simple_trainer.py` |
| COLMAP | 4.2.1 CUDA — `C:\Users\sojii\Tools\colmap-4.2.1-cuda\bin\colmap.exe` |
| CUDA | 12.8.1 / `TORCH_CUDA_ARCH_LIST=12.0` |
| splat-cli | release build from this branch |
| Allow-GPU gate | `--allow-gpu` + `ROUND3DSPLAT_ALLOW_GPU=1` |

First GPU import in a shell still needs **VS 2022 `vcvars64`** so torch JIT can see `cl` (even when `gsplat_cuda.pyd` already exists). The worker prepends the venv `Scripts` directory so `ninja.exe` is on `PATH` without activating the venv.

---

## Quality vs Fast (same capture)

| | **Fast (absgrad 10k)** | **Quality (MCMC 30k)** |
| --- | ---: | ---: |
| Wall time (ingest→SfM→train→export) | **~754 s** (~12.6 min) | **~2351 s** (~39.2 min) |
| Train `ellipse_time` | 703.6 s | 2301.6 s |
| Mapper | Global | Global |
| Val PSNR | **21.59** | **24.54** |
| Val SSIM | 0.875 | 0.911 |
| Val LPIPS | 0.200 | 0.136 |
| Splat count | 1,516,167 | **2,000,000** (hit `cap_max`) |
| PLY | 341.2 MiB | 450.1 MiB |
| SPZ v3 | 54.9 MiB | 93.6 MiB |
| SPZ / PLY | 0.161 (~6.2×) | 0.208 (~4.8×) |
| Viewer HUD FPS (uncapped) | ~1.5k | ~2.3k |

On this 11-view outdoor sculpture set, **Quality adds ~+2.9 dB PSNR** for ~3.1× wall time and hits the 2M MCMC cap. Fast still produces a usable SPZ (~55 MiB) with Global SfM and absgrad densification.

---

## Fast preset (detail)

```text
splat-cli pipeline \
  --input  D:\captures\round3dsplat-object-spike\Fountain\images \
  --project-root D:\captures\round3dsplat-m4-bench\fast-fountain-2 \
  --preset fast --mapper auto --allow-gpu
```

| Metric | Value |
| --- | ---: |
| Wall time | **~754 s** (~12.6 min) |
| Train `ellipse_time` | **703.6 s** |
| Frames | 11 |
| Mapper | **Global** |
| Val PSNR @ 10k | **21.59** |
| Val SSIM | 0.875 |
| Val LPIPS | 0.200 |
| Splat count | **1,516,167** |
| PLY size | **341.2 MiB** (357,816,890 B) |
| SPZ v3 size | **54.9 MiB** (57,609,642 B) |
| SPZ header | magic `NGSP` (`0x5053474E`), **version 3**, `num_points=1516167`, `sh_degree=3`, `frac_bits=12` |

`train/cfg.yml`: `DefaultStrategy.absgrad: true`, `max_steps: 10000`, `data_factor: 1`. Job config `settings.strategy` was `"absgrad"`.

### SPZ round-trip

- Pipeline wrote `export/point_cloud.spz` beside the PLY.
- Gunzipped header: version **3**, point count matches PLY `element vertex 1516167`.
- Local rewrite via `splat_export::{read_raw_gaussians, write_spz_v3, read_spz_v3}`: **ok** (sample positional quant error ~1e-4, expected for 12-bit fixed positions).

---

## Quality preset (detail)

```text
splat-cli pipeline \
  --input  D:\captures\round3dsplat-object-spike\Fountain\images \
  --project-root D:\captures\round3dsplat-m4-bench\quality-fountain \
  --preset quality --mapper auto --allow-gpu
```

| Metric | Value |
| --- | ---: |
| Wall time | **~2351 s** (~39.2 min) |
| Train `ellipse_time` | **2301.6 s** |
| Mapper | **Global** |
| Val PSNR @ 30k | **24.54** |
| Val SSIM | 0.911 |
| Val LPIPS | 0.136 |
| Splat count | **2,000,000** |
| PLY size | **450.1 MiB** (472,001,478 B) |
| SPZ v3 size | **93.6 MiB** (98,099,660 B) |
| SPZ header | version **3**, `num_points=2000000` |

---

## Viewer FPS notes

Measured with:

```powershell
$env:ROUND3DSPLAT_SMOKE = "1"
$env:ROUND3DSPLAT_SMOKE_FRAMES = "120"   # or 300
$env:ROUND3DSPLAT_LOAD_PLY = "<export\point_cloud.ply>"
.\target\release\splat-app.exe
# prints: viewer_fps <ema> splats <n>
```

The HUD value is an EMA of `1/dt` between egui `update` calls with continuous `request_repaint` (uncapped). Treat it as a **throughput upper bound** for the anisotropic wgpu path on this GPU; interactive viewing remains refresh-rate limited. Smoke screenshot of the Fast cloud: `D:\captures\round3dsplat-m4-bench\fast-viewer-smoke.png`.

---

## Artifact paths

| Item | Path |
| --- | --- |
| Fast project | `D:\captures\round3dsplat-m4-bench\fast-fountain-2\` |
| Fast PLY / SPZ | `...\fast-fountain-2\export\point_cloud.{ply,spz}` |
| Fast val stats | `...\fast-fountain-2\train\stats\val_step9999.json` |
| Quality project | `D:\captures\round3dsplat-m4-bench\quality-fountain\` |
| Quality PLY / SPZ | `...\quality-fountain\export\point_cloud.{ply,spz}` |
| Quality val stats | `...\quality-fountain\train\stats\val_step29999.json` |
| Smoke venv | `C:\Users\sojii\AppData\Local\Temp\round3dsplat-5090-smoke\.venv` |
