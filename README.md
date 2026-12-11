# Round3DSplat

Local high-quality Gaussian splat creator for object-scale scenes (roughly car-size or smaller).

Rust owns the egui app, job orchestration, and wgpu viewer. Training Quality uses an isolated **gsplat** (Python/CUDA) worker; **Brush** is the Fast native fallback. CUDA stays out of the UI process.

License: **Apache-2.0**.

## Workspace crates

| Crate | Role |
| --- | --- |
| `splat-app` | egui / eframe desktop shell |
| `splat-core` | Project model, presets, paths |
| `splat-jobs` | Job queue + JSONL worker protocol types |
| `splat-viewer` | In-app splat viewer stub (`wgpu-3dgs-viewer` later) |
| `splat-media` | Video/still ingest + ffmpeg frame extract (stub) |
| `splat-export` | PLY / SOG / SPZ export helpers (stub) |

Worker protocol: [`docs/worker-protocol.md`](docs/worker-protocol.md).

## Prerequisites

- **Rust** stable (edition 2021), with a working linker
- **GPU training** (later): NVIDIA driver + CUDA 12.8-compatible stack, PyTorch cu128 with `sm_120` for RTX 50-series, gsplat built for that arch — not required to open the UI

The repo pins Rust **1.88.0** via [`rust-toolchain.toml`](rust-toolchain.toml). `rustup` installs it automatically.

Smoke check (opens the window for one frame, then exits):

```bash
ROUND3DSPLAT_SMOKE=1 cargo run -p splat-app
```

### Windows 11

1. Install [Rustup](https://rustup.rs/) (`x86_64-pc-windows-msvc`).
2. Install **Visual Studio 2022 Build Tools** with the “Desktop development with C++” workload (MSVC + Windows SDK).
3. From a Developer / PowerShell prompt in this repo:

```bat
cargo build -p splat-app
cargo run -p splat-app
```

Optional later: CUDA Toolkit 12.8 matching your PyTorch build, and COLMAP with `-DCMAKE_CUDA_ARCHITECTURES=120` for SfM.

### Linux / macOS (dev UI)

```bash
cargo run -p splat-app
```

On Linux you need a working display (X11 or Wayland) and egui/eframe system libs, e.g. Debian/Ubuntu: `libxkbcommon-x11-0` (plus a GPU/display stack).

## Status

Scaffold only: empty egui window, crate graph, and worker protocol stubs. Pipeline (ffmpeg → COLMAP → gsplat/Brush → PLY) is not wired yet.
