# Portable Windows build

Ship Round3DSplat as a self-contained folder (zip) that resolves ffmpeg, COLMAP, Python, and the gsplat worker from a `runtime/` tree beside the exe — before env vars or `PATH`.

## Layout

```text
Round3DSplat-win64/
  Round3DSplat.exe          # GUI (renamed from splat-app.exe)
  splat-cli.exe
  README-portable.txt
  runtime/
    ffmpeg.exe              # optional until you copy it (+ sibling DLLs if any)
    bin/
      colmap.exe            # optional
      *.dll                 # COLMAP CUDA siblings (Qt, OpenImageIO, …)
    python/                 # optional torch+gsplat env / venv
      python.exe            # embeddable layout
      Scripts/python.exe    # Windows venv layout
      …
    workers/
      gsplat/               # always staged from repo workers/gsplat
        examples/           # gsplat simple_trainer.py + datasets/ (wheel omits these)
    mcp/
      round3dsplat_mcp.py   # live-status MCP (HTTP then live_status.json)
  runtime_state/            # created at runtime by the GUI
    live_status.json        # atomic snapshot (~1–2 Hz)
```

## Live status (Milestone 11)

While `Round3DSplat.exe` is running:

| Surface | Detail |
| --- | --- |
| HTTP | `127.0.0.1:47321` — `GET /health`, `/status`, `/logs?tail=100` (`ROUND3DSPLAT_STATUS_PORT`; fail-soft if busy / set `0` to disable) |
| On-disk | `<exe_dir>/runtime_state/live_status.json` (temp + rename) |
| Job log | `<project_root>/jobs/<job_id>/job.log` (stderr tee alongside `worker.log`) |
| MCP | `runtime/mcp/round3dsplat_mcp.py` — tools `get_status`, `get_logs`, `get_active_job`, `get_crop_obb`, `get_last_error` (HTTP first, JSON fallback) |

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

`-PythonJunction` junctions `runtime/python` to `-PythonDir` instead of copying (faster local smoke; zip still works but prefer a real copy for redistribution).

Output defaults to `dist/Round3DSplat-win64/` plus `dist/Round3DSplat-win64.zip`.

`-SkipBuild` restages from an existing `target/release` without rebuilding.

## Runtime discovery order

Implemented in `splat-core` (`RuntimePaths::discover`):

1. **CLI / explicit** — e.g. `--python`
2. **Env overrides** — `ROUND3DSPLAT_FFMPEG`, `ROUND3DSPLAT_COLMAP`, `ROUND3DSPLAT_PYTHON`, `ROUND3DSPLAT_GSPLAT_WORKER`
3. **Beside the exe** — `<exe_dir>/runtime/…` (and a few exe-adjacent fallbacks)
4. **`PATH`** — ffmpeg / COLMAP only (Python never uses bare `PATH`)

Python portable candidates include:

- `runtime/python/python.exe`
- `runtime/python/Scripts/python.exe` (Windows venv staged as `runtime/python/`)
- `runtime/python/bin/python3`
- `runtime/.venv/Scripts/python.exe`

Worker candidates:

- `runtime/workers/gsplat`
- `workers/gsplat` (next to the exe)

## Filling `runtime/`

| Slot | Source on this host (examples) |
| --- | --- |
| ffmpeg | Any static Windows build → `runtime/ffmpeg.exe` (+ sibling DLLs when present) |
| COLMAP | CUDA COLMAP 4.x → `runtime/bin/colmap.exe` **and** sibling `*.dll` from the same `bin/` (packager copies them) |
| Python | A venv / embeddable with PyTorch cu128 + gsplat (sm_120) → `runtime/python/` |
| Worker | Always staged by the packager from `workers/gsplat` |
| gsplat examples | Vendored `workers/gsplat/examples/` (`simple_trainer.py`, `datasets/`, …). Override with `-GsplatExamples <gsplat-repo>/examples`. `GSPLAT_SIMPLE_TRAINER` is optional when the bundle is present. |

GPU training still requires NVIDIA driver + CUDA-compatible torch. Desktop GUI enables GPU by default; CLI still uses the usual `ROUND3DSPLAT_ALLOW_GPU=1` / `--allow-gpu` opt-in. Dry-run works with any Python that can import the worker’s stdlib deps. The trainer preflight auto-discovers `examples/simple_trainer.py` beside the worker before requiring `GSPLAT_SIMPLE_TRAINER`.

A full CUDA+torch tree is often **several GB**; accept occasional rebuilds when bumping torch/gsplat. See [`windows-mvp-train.md`](windows-mvp-train.md) for the BYO 5090 stack.

## Verify

```powershell
cd dist\Round3DSplat-win64
.\splat-cli.exe pipeline --help
$env:ROUND3DSPLAT_SMOKE = "1"
.\Round3DSplat.exe
```

With tools populated, a dry-run pipeline should resolve Python from `runtime/python` without setting `ROUND3DSPLAT_PYTHON`.
