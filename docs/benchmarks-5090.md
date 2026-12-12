# RTX 5090 benchmarks (Strecha Fountain-P11)

**Date:** 2026-12-11 (America/Los_Angeles)  
**Host:** Windows 11 Pro (`10.0.26200`), NVIDIA GeForce RTX 5090 (`sm_120`), driver 621.01  
**Repo tips:** M4 full-res Fast/Quality @ `cursor/m4-bench-5090-8c19`; M5 Fast `data_factor=2` @ `cursor/m5-data-factor-portable-1ece` (from `main` @ `539a808`)  
**Dataset:** Strecha Fountain-P11 — 11× 3072×2048 PNG  
**Source:** `https://cvg-data.inf.ethz.ch/local-feature-evaluation-schoenberger2017/Strecha-Fountain.zip`  
**Images:** `D:\captures\round3dsplat-object-spike\Fountain\images`

## Verdict

| Check | Result |
| --- | ---: |
| E2E `--preset fast --mapper auto` (`data_factor=1`, M4) | **PASS** |
| E2E `--preset fast --data-factor 2` (M5 Fast default) | **PASS** |
| E2E `--preset quality --mapper auto` | **PASS** |
| SfM mapper used | **Global** (`global_mapper` / GLOMAP-in-COLMAP) on all |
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

First GPU import in a shell still needs **VS 2022 `vcvars64`** so torch JIT can see `cl` (even when `gsplat_cuda.pyd` already exists). The worker prepends the venv `Scripts` directory so `ninja.exe` is on `PATH`, and prepends `%CUDA_HOME%\bin` (or `CUDA_PATH`) so `nvcc` is found without a manually activated toolkit.

---

## Fast `data_factor=2` (M5 default) vs full-res Fast / Quality

| | **Fast df=2 (M5)** | **Fast df=1 (M4)** | **Quality (M4)** |
| --- | ---: | ---: | ---: |
| Wall time (ingest→SfM→train→export) | **~399 s** (~6.6 min) | **~754 s** (~12.6 min) | **~2351 s** (~39.2 min) |
| Train `ellipse_time` | **346.8 s** | 703.6 s | 2301.6 s |
| `data_factor` | **2** (1536×1023) | 1 (3072×2048) | 1 |
| Mapper | Global | Global | Global |
| Val PSNR | **17.77** | **21.59** | **24.54** |
| Val SSIM | 0.791 | 0.875 | 0.911 |
| Val LPIPS | 0.278 | 0.200 | 0.136 |
| Splat count | 1,394,425 | 1,516,167 | **2,000,000** |
| PLY | 313.8 MiB | 341.2 MiB | 450.1 MiB |
| SPZ v3 | 50.4 MiB | 54.9 MiB | 93.6 MiB |

Half-res Fast (~`data_factor=2`) cuts wall time by ~**1.9×** vs full-res Fast on this set, with ~**−3.8 dB** val PSNR (metrics are on the downsampled views). Quality remains the accuracy path.

### M5 Fast `data_factor=2` detail

```text
splat-cli pipeline \
  --input  D:\captures\round3dsplat-object-spike\Fountain\images \
  --project-root D:\captures\round3dsplat-m5\fast-fountain-df2 \
  --preset fast --mapper auto --allow-gpu --data-factor 2
```

| Metric | Value |
| --- | ---: |
| Wall time | **~399 s** (~6.6 min) |
| Train `ellipse_time` | **346.8 s** |
| Frames | 11 |
| Mapper | **Global** |
| Val PSNR @ 10k | **17.77** |
| Val SSIM | 0.791 |
| Val LPIPS | 0.278 |
| Splat count | **1,394,425** |
| PLY size | **313.8 MiB** (329,085,778 B) |
| SPZ v3 size | **50.4 MiB** (52,815,138 B) |
| SPZ header | magic `NGSP`, **version 3**, `num_points=1394425` |

`train/cfg.yml`: `DefaultStrategy.absgrad: true`, `max_steps: 10000`, `data_factor: 2`. Job config `settings.data_factor` was `2`.

Artifact: `D:\captures\round3dsplat-m5\fast-fountain-df2\`

---

## Quality vs Fast full-res (M4, same capture)

| | **Fast (absgrad 10k, df=1)** | **Quality (MCMC 30k)** |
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
| Fast df=2 (M5) project | `D:\captures\round3dsplat-m5\fast-fountain-df2\` |
| Fast df=2 PLY / SPZ | `...\fast-fountain-df2\export\point_cloud.{ply,spz}` |
| Fast df=2 val stats | `...\fast-fountain-df2\train\stats\val_step9999.json` |
| Fast df=1 (M4) project | `D:\captures\round3dsplat-m4-bench\fast-fountain-2\` |
| Fast df=1 PLY / SPZ | `...\fast-fountain-2\export\point_cloud.{ply,spz}` |
| Fast df=1 val stats | `...\fast-fountain-2\train\stats\val_step9999.json` |
| Quality project | `D:\captures\round3dsplat-m4-bench\quality-fountain\` |
| Quality PLY / SPZ | `...\quality-fountain\export\point_cloud.{ply,spz}` |
| Quality val stats | `...\quality-fountain\train\stats\val_step29999.json` |
| Smoke venv | `C:\Users\sojii\AppData\Local\Temp\round3dsplat-5090-smoke\.venv` |
