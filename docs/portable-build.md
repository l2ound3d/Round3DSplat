# Portable Windows build

Ship Round3DSplat as a self-contained folder (zip) that resolves ffmpeg, COLMAP, Python, and the gsplat worker from a `runtime/` tree beside the exe — before env vars or `PATH`.

## Layout

```text
Round3DSplat-portable/
  Round3DSplat.exe          # GUI (renamed from splat-app.exe)
  splat-cli.exe
  README-portable.txt
  runtime/
    ffmpeg.exe              # optional until you copy it
    bin/
      colmap.exe            # optional
    python/                 # optional torch+gsplat env
      python.exe
      …
    workers/
      gsplat/               # copied from repo workers/gsplat
```

## Build the zip skeleton

From a developer machine with Rust 1.88 + MSVC:

```powershell
cd C:\path\to\Round3DSplat
.\scripts\package-portable.ps1 -Zip
```

Optional host tools:

```powershell
.\scripts\package-portable.ps1 -Zip `
  -Ffmpeg C:\Tools\ffmpeg\bin\ffmpeg.exe `
  -Colmap C:\Users\sojii\Tools\colmap-4.2.1-cuda\bin\colmap.exe `
  -PythonDir C:\path\to\gsplat-venv
```

Output defaults to `dist/Round3DSplat-portable/` plus `dist/Round3DSplat-portable.zip`.

`-SkipBuild` restages from an existing `target/release` without rebuilding.

## Runtime discovery order

Implemented in `splat-core` (`RuntimePaths::discover`):

1. **CLI / explicit** — e.g. `--python`
2. **Env overrides** — `ROUND3DSPLAT_FFMPEG`, `ROUND3DSPLAT_COLMAP`, `ROUND3DSPLAT_PYTHON`, `ROUND3DSPLAT_GSPLAT_WORKER`
3. **Beside the exe** — `<exe_dir>/runtime/…` (and a few exe-adjacent fallbacks)
4. **`PATH`** — ffmpeg / COLMAP only (Python never uses bare `PATH`)

Python portable candidates include:

- `runtime/python/python.exe`
- `runtime/python/bin/python3`
- `runtime/.venv/Scripts/python.exe`

Worker candidates:

- `runtime/workers/gsplat`
- `workers/gsplat` (next to the exe)

## Filling `runtime/`

| Slot | Source on this host (examples) |
| --- | --- |
| ffmpeg | Any static Windows build → `runtime/ffmpeg.exe` |
| COLMAP | CUDA COLMAP 4.x → `runtime/bin/colmap.exe` (+ its DLL directory on `PATH` or beside the exe if needed) |
| Python | A venv / embeddable with PyTorch cu128 + gsplat (sm_120) → `runtime/python/` |
| Worker | Always staged by the packager from `workers/gsplat` |

GPU training still requires NVIDIA driver + CUDA-compatible torch, and the usual `ROUND3DSPLAT_ALLOW_GPU=1` / `--allow-gpu` opt-in. Dry-run works with any Python that can import the worker’s stdlib deps.

A full CUDA+torch tree is often **several GB**; accept occasional rebuilds when bumping torch/gsplat. See [`windows-mvp-train.md`](windows-mvp-train.md) for the BYO 5090 stack.

## Verify

```powershell
cd dist\Round3DSplat-portable
.\splat-cli.exe pipeline --help
$env:ROUND3DSPLAT_SMOKE = "1"
.\Round3DSplat.exe
```

With tools populated, a dry-run pipeline should resolve Python from `runtime/python` without setting `ROUND3DSPLAT_PYTHON`.
