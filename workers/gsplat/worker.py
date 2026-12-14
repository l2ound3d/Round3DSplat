#!/usr/bin/env python3
"""Round3DSplat gsplat worker — JSONL protocol on stdout.

Emits WorkerEvent lines compatible with `splat-jobs::protocol` /
`docs/worker-protocol.md`.

Dry-run (default unless --allow-gpu and config.allow_gpu): no CUDA / gsplat
import required; writes a tiny placeholder PLY and synthetic progress.

Real train (Windows 5090): see docs/windows-mvp-train.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any


PROTOCOL_VERSION = 1

# Ensure sibling modules (box_constrain.py) import when this file is loaded via
# importlib in unit tests or spawned with a different cwd.
_WORKER_DIR = Path(__file__).resolve().parent
if str(_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKER_DIR))

# gsplat pip wheel omits examples/; portable builds ship them under
# workers/gsplat/examples/ (or runtime/gsplat_examples/). Env override still wins.
_SIMPLE_TRAINER_SETUP = (
    "gsplat examples/simple_trainer.py was not found. "
    "Expected workers/gsplat/examples/simple_trainer.py beside this worker "
    "(portable runtime) or set GSPLAT_SIMPLE_TRAINER to a cloned "
    "nerfstudio-project/gsplat examples/simple_trainer.py "
    "(see docs/windows-mvp-train.md)."
)


def _prepend_path_dir(directory: str) -> None:
    """Put ``directory`` at the front of ``PATH`` (move if already present)."""
    if not directory:
        return
    path = os.environ.get("PATH", "")
    parts = [p for p in (path.split(os.pathsep) if path else []) if p and p != directory]
    os.environ["PATH"] = directory + (os.pathsep + os.pathsep.join(parts) if parts else "")


def ensure_venv_scripts_on_path() -> None:
    """Prepend this interpreter's Scripts/bin so tools like ninja are found.

    Calling ``python.exe`` without activating the venv leaves ``Scripts`` off
    PATH; torch JIT then fails with ``Ninja is required`` even when the
    ``ninja`` wheel is installed beside the interpreter.
    """
    scripts = Path(sys.executable).resolve().parent
    if os.name != "nt":
        # POSIX venvs: ninja often lands in the same bin/ as python.
        pass
    # gsplat JIT needs ``nvcc``; CUDA_HOME alone is not enough if bin/ is off PATH.
    # Prepend CUDA first, then Scripts, so Scripts stays at the front.
    cuda_root = ""
    for key in ("CUDA_HOME", "CUDA_PATH"):
        cuda_root = os.environ.get(key, "").strip().strip('"')
        if cuda_root:
            break
    if not cuda_root and os.name == "nt":
        # Agent shells sometimes omit User env; probe the usual Toolkit install.
        for ver in ("v12.8", "v12.6", "v12.4", "v12.1"):
            candidate = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA") / ver
            if (candidate / "bin" / "nvcc.exe").is_file():
                cuda_root = str(candidate)
                os.environ.setdefault("CUDA_HOME", cuda_root)
                os.environ.setdefault("CUDA_PATH", cuda_root)
                break
    if cuda_root:
        _prepend_path_dir(str(Path(cuda_root) / "bin"))
    _prepend_path_dir(str(scripts))


def configure_utf8() -> None:
    """Best-effort UTF-8 stdout/stderr on Windows consoles."""
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    ensure_venv_scripts_on_path()
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001 — console may not support reconfigure
                pass


def emit(event: dict[str, Any]) -> None:
    """Write one JSONL event to stdout and flush."""
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def emit_hello(worker: str = "gsplat") -> None:
    emit(
        {
            "type": "hello",
            "protocol_version": PROTOCOL_VERSION,
            "worker": worker,
            "pid": os.getpid(),
        }
    )


def emit_progress(
    *,
    fraction: float | None = None,
    iter_: int | None = None,
    max_iter: int | None = None,
    loss: float | None = None,
    psnr: float | None = None,
    message: str | None = None,
) -> None:
    payload: dict[str, Any] = {"type": "progress"}
    if fraction is not None:
        payload["fraction"] = fraction
    if iter_ is not None:
        payload["iter"] = iter_
    if max_iter is not None:
        payload["max_iter"] = max_iter
    if loss is not None:
        payload["loss"] = loss
    if psnr is not None:
        payload["psnr"] = psnr
    if message is not None:
        payload["message"] = message
    emit(payload)


def parse_simple_trainer_progress(
    chunk: str,
    *,
    max_iter: int | None = None,
) -> dict[str, Any] | None:
    """Parse one simple_trainer / tqdm / eval chunk into progress fields.

    Handles both ``\\n`` and ``\\r`` delimited tqdm updates. Returns None when the
    chunk carries no usable iter/loss/PSNR signal.
    """
    import re

    text = chunk.strip()
    if not text:
        return None

    out: dict[str, Any] = {"message": text[:200]}

    # Eval line: "PSNR: 28.123, SSIM: ..."
    m_psnr = re.search(r"PSNR:\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if m_psnr:
        out["psnr"] = float(m_psnr.group(1))

    # Train desc: "loss=0.123| sh degree=0|"
    m_loss = re.search(r"loss=([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if m_loss:
        out["loss"] = float(m_loss.group(1))

    # tqdm counter: "13500/30000" (prefer the last match — postfix style)
    m_frac = None
    for m in re.finditer(r"(\d+)\s*/\s*(\d+)", text):
        m_frac = m
    if m_frac is not None:
        cur = int(m_frac.group(1))
        total = int(m_frac.group(2))
        if total > 0:
            out["iter"] = cur
            out["max_iter"] = total
            out["fraction"] = min(1.0, cur / total)
    else:
        # "Step: 6999" or bare "step 1234"
        m_step = re.search(r"(?:Step:\s*|step\s+)(\d+)", text, flags=re.IGNORECASE)
        if m_step is not None:
            cur = int(m_step.group(1))
            out["iter"] = cur
            if max_iter and max_iter > 0:
                out["max_iter"] = max_iter
                out["fraction"] = min(1.0, cur / max_iter)
        else:
            m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
            if m_pct is not None and max_iter and max_iter > 0:
                frac = min(1.0, float(m_pct.group(1)) / 100.0)
                out["fraction"] = frac
                out["max_iter"] = max_iter
                out["iter"] = int(round(frac * max_iter))

    # PSNR is only set from real eval lines above — UI estimates ~PSNR from loss.
    useful = any(k in out for k in ("iter", "fraction", "loss", "psnr"))
    return out if useful else None


def iter_cr_lf_chunks(stream: Any):
    """Yield trainer output chunks split on either ``\\r`` or ``\\n``."""
    buf = ""
    while True:
        block = stream.read(4096)
        if not block:
            if buf.strip():
                yield buf
            break
        buf += block
        while True:
            i_r = buf.find("\r")
            i_n = buf.find("\n")
            if i_r < 0 and i_n < 0:
                break
            if i_r < 0:
                i = i_n
            elif i_n < 0:
                i = i_r
            else:
                i = min(i_r, i_n)
            yield buf[:i]
            j = i + 1
            while j < len(buf) and buf[j] in "\r\n":
                j += 1
            buf = buf[j:]


def emit_done(success: bool, outputs: list[str] | None = None, message: str | None = None) -> None:
    payload: dict[str, Any] = {"type": "done", "success": success}
    if outputs:
        payload["outputs"] = outputs
    if message:
        payload["message"] = message
    emit(payload)


def emit_error(message: str, retriable: bool = False) -> None:
    emit({"type": "error", "message": message, "retriable": retriable})


def write_placeholder_ply(path: Path, note: str) -> None:
    """Minimal ASCII PLY so downstream path plumbing can be tested without GPU."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = f"""ply
format ascii 1.0
comment Round3DSplat dry-run placeholder ({note})
element vertex 1
property float x
property float y
property float z
end_header
0 0 0
"""
    path.write_text(body, encoding="utf-8")


def dry_run_train(config: dict[str, Any], job_dir: Path) -> Path:
    from live_preview import (
        cleanup_live_preview,
        live_preview_enabled,
        resolve_live_preview_path,
        should_write_preview,
        write_placeholder_live_preview,
        emit_preview_ready,
    )

    settings = config.get("settings") or {}
    max_steps = int(settings.get("max_steps") or 30_000)
    result = Path(config["result_ply"])
    preview_on = live_preview_enabled(config)
    preview_path = resolve_live_preview_path(job_dir) if preview_on else None
    last_step: int | None = None
    last_wall: float | None = None
    # Include an early step in the first-snap window so dry-run exercises preview_ready.
    early = min(420, max(1, max_steps // 8))
    steps = sorted(
        {0, early, max(1, max_steps // 4), max(1, max_steps // 2), max_steps}
    )
    for i, step in enumerate(steps):
        emit_progress(
            fraction=step / max_steps,
            iter_=step,
            max_iter=max_steps,
            loss=0.1 / (i + 1),
            message="dry-run",
        )
        time.sleep(0.01)
        progress_path = job_dir / "progress.json"
        progress_path.write_text(
            json.dumps({"iter": step, "max_iter": max_steps, "dry_run": True}),
            encoding="utf-8",
        )
        if preview_path is not None and should_write_preview(
            step, last_step=last_step, last_wall=last_wall, now=time.time()
        ):
            write_placeholder_live_preview(preview_path, note="dry-run live preview")
            emit_preview_ready(preview_path, iter_=step)
            last_step = step
            last_wall = time.time()
    write_placeholder_ply(result, note="no GPU")
    if preview_path is not None:
        cleanup_live_preview(preview_path)
    return result


def strategy_subcommand(settings: dict[str, Any]) -> str:
    """Map config strategy → simple_trainer subcommand (default|mcmc only)."""
    raw = settings.get("strategy", "mcmc")
    if isinstance(raw, dict):
        raw = raw.get("name") or raw.get("type") or "mcmc"
    name = str(raw).strip().lower()
    if name in ("absgrad", "default"):
        return "default"
    if name == "mcmc":
        return "mcmc"
    raise RuntimeError(
        f"unsupported gsplat strategy {raw!r}; expected mcmc or absgrad "
        "(mapped to simple_trainer subcommands mcmc|default)"
    )


def _simple_trainer_candidates() -> list[Path]:
    """Search order: env → beside worker.py → portable runtime → gsplat checkout."""
    candidates: list[Path] = []
    env = os.environ.get("GSPLAT_SIMPLE_TRAINER", "").strip()
    if env:
        candidates.append(Path(env))

    # Bundled with Round3DSplat worker (repo + portable dist).
    candidates.append(_WORKER_DIR / "examples" / "simple_trainer.py")

    # Alternate portable slot: runtime/gsplat_examples/simple_trainer.py
    # worker lives at <runtime>/workers/gsplat/worker.py
    runtime_root = _WORKER_DIR.parent.parent
    candidates.append(runtime_root / "gsplat_examples" / "simple_trainer.py")
    candidates.append(runtime_root / "workers" / "gsplat" / "examples" / "simple_trainer.py")

    # Beside the Round3DSplat exe when launched from a portable folder.
    exe = os.environ.get("ROUND3DSPLAT_EXE_DIR", "").strip()
    if exe:
        exe_dir = Path(exe)
        candidates.append(exe_dir / "runtime" / "workers" / "gsplat" / "examples" / "simple_trainer.py")
        candidates.append(exe_dir / "runtime" / "gsplat_examples" / "simple_trainer.py")
        candidates.append(exe_dir / "workers" / "gsplat" / "examples" / "simple_trainer.py")

    # Dev: gsplat source checkout next to the installed package.
    try:
        import gsplat

        gsplat_root = Path(gsplat.__file__).resolve().parent
        candidates.append(gsplat_root.parent / "examples" / "simple_trainer.py")
    except Exception:
        pass

    # Relative to the Python used for training (runtime/python/…).
    try:
        py = Path(sys.executable).resolve()
        for root in (py.parent, py.parent.parent, py.parent.parent.parent):
            candidates.append(root / "workers" / "gsplat" / "examples" / "simple_trainer.py")
            candidates.append(root / "gsplat_examples" / "simple_trainer.py")
            candidates.append(
                root / "runtime" / "workers" / "gsplat" / "examples" / "simple_trainer.py"
            )
            candidates.append(root / "runtime" / "gsplat_examples" / "simple_trainer.py")
    except Exception:
        pass

    return candidates


def find_simple_trainer() -> Path:
    """Locate examples/simple_trainer.py (wheel omits it; portable bundle includes it)."""
    seen: set[str] = set()
    for cand in _simple_trainer_candidates():
        try:
            resolved = cand.expanduser().resolve()
        except OSError:
            continue
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        if resolved.is_file():
            return resolved
    raise RuntimeError(_SIMPLE_TRAINER_SETUP)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


_ALLOWED_DATA_FACTORS = frozenset({1, 2, 4})


def resolve_data_factor(settings: dict[str, Any] | None) -> int:
    """Pick gsplat ``--data_factor`` from env override, then job settings.

    Allowed values: 1, 2, 4. ``ROUND3DSPLAT_DATA_FACTOR`` wins when set.
    """
    settings = settings or {}
    raw = settings.get("data_factor", 1)
    if raw is None:
        raw = 1
    default = int(raw)
    factor = _env_int("ROUND3DSPLAT_DATA_FACTOR", default)
    if factor not in _ALLOWED_DATA_FACTORS:
        raise ValueError(
            f"invalid data_factor {factor}; expected one of {sorted(_ALLOWED_DATA_FACTORS)}"
        )
    return factor


def ensure_colmap_txt_sparse(data_dir: Path) -> Path:
    """Make COLMAP sparse model readable by legacy gsplat `pycolmap.SceneManager`.

    COLMAP 4.x writes `rigs.bin` / `frames.bin` and a binary layout the pinned
    rmbrualla/pycolmap SceneManager cannot parse. Prefer TXT cameras/images/points3D
    under `sparse/0`, removing conflicting `.bin` files so the TXT path is used.
    """
    data_dir = Path(data_dir)
    sparse = data_dir / "sparse"
    sparse0 = sparse / "0"
    if not sparse0.is_dir():
        sparse0.mkdir(parents=True, exist_ok=True)
        # Undistorter may drop model files directly in sparse/.
        for name in (
            "cameras.bin",
            "images.bin",
            "points3D.bin",
            "cameras.txt",
            "images.txt",
            "points3D.txt",
            "frames.bin",
            "rigs.bin",
            "frames.txt",
            "rigs.txt",
        ):
            src = sparse / name
            if src.is_file():
                src.replace(sparse0 / name)

    txt_ok = all((sparse0 / f).is_file() for f in ("cameras.txt", "images.txt", "points3D.txt"))
    if not txt_ok:
        colmap = os.environ.get("ROUND3DSPLAT_COLMAP", "").strip() or "colmap"
        import subprocess

        cmd = [
            colmap,
            "model_converter",
            "--input_path",
            str(sparse0),
            "--output_path",
            str(sparse0),
            "--output_type",
            "TXT",
        ]
        run_kw: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            # Avoid flashing a console window when the GUI/CLI hosts the worker.
            run_kw["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
        proc = subprocess.run(cmd, **run_kw)
        if proc.returncode != 0:
            raise RuntimeError(
                "COLMAP model_converter to TXT failed "
                f"(exit {proc.returncode}): {proc.stderr or proc.stdout}"
            )

    # Legacy SceneManager prefers .bin; COLMAP 4 bins are incompatible — drop them.
    for name in ("cameras.bin", "images.bin", "points3D.bin", "frames.bin", "rigs.bin"):
        bin_path = sparse0 / name
        if bin_path.is_file():
            bin_path.unlink()
    return sparse0


def ensure_downsampled_images(data_dir: Path, factor: int) -> None:
    """Create `images_{factor}/` when gsplat Parser expects a factor suffix."""
    if factor <= 1:
        return
    data_dir = Path(data_dir)
    src = data_dir / "images"
    dst = data_dir / f"images_{factor}"
    if not src.is_dir():
        raise RuntimeError(f"missing images dir for downsample: {src}")
    if dst.is_dir() and any(dst.iterdir()):
        return
    from PIL import Image

    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
            continue
        im = Image.open(path)
        w, h = im.size
        out = im.resize((max(1, w // factor), max(1, h // factor)), Image.Resampling.LANCZOS)
        out.save(dst / path.name)


def _final_step_ply_name(max_steps: int) -> str:
    """simple_trainer writes `point_cloud_{step}.ply` at step == max_steps - 1."""
    return f"point_cloud_{max_steps - 1}.ply"


def _ply_written_after(path: Path, train_start: float) -> bool:
    """True if PLY mtime is from this run (1s slack for coarse FS timestamps)."""
    try:
        return path.stat().st_mtime + 1.0 >= train_start
    except OSError:
        return False


def select_train_ply(
    output_dir: Path,
    *,
    max_steps: int,
    train_start: float,
    exit_code: int,
) -> Path:
    """Pick the PLY to export after simple_trainer exits.

    Exit 0: newest ``*.ply`` written during this run.
    Nonzero: only accept the final-step PLY (`point_cloud_{max_steps-1}.ply`)
    written after ``train_start`` — never a stale artifact from an earlier run.
    """
    written = [
        p
        for p in output_dir.rglob("*.ply")
        if p.is_file() and _ply_written_after(p, train_start)
    ]
    if exit_code == 0:
        if not written:
            raise RuntimeError(f"no PLY produced under {output_dir}")
        return max(written, key=lambda p: p.stat().st_mtime)

    final_name = _final_step_ply_name(max_steps)
    finals = [p for p in written if p.name == final_name]
    if not finals:
        raise RuntimeError(
            f"simple_trainer exited {exit_code}; refusing non-final/stale PLY "
            f"(need {final_name} written after train start under {output_dir})"
        )
    return max(finals, key=lambda p: p.stat().st_mtime)


def _box_trainer_script() -> Path:
    return Path(__file__).resolve().parent / "box_trainer.py"


def find_vcvars64() -> Path | None:
    """Locate VS Build Tools ``vcvars64.bat`` (needed for gsplat CUDA JIT on Windows)."""
    if os.name != "nt":
        return None
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        "Microsoft Visual Studio/Installer/vswhere.exe"
    )
    if vswhere.is_file():
        import subprocess

        try:
            out = subprocess.check_output(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
                encoding="utf-8",
                errors="replace",
            ).strip()
        except Exception:  # noqa: BLE001
            out = ""
        if out:
            candidate = Path(out) / "VC/Auxiliary/Build/vcvars64.bat"
            if candidate.is_file():
                return candidate
    for root in (
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional"),
    ):
        candidate = root / "VC/Auxiliary/Build/vcvars64.bat"
        if candidate.is_file():
            return candidate
    return None


def _popen_trainer(argv: list[str], *, cwd: str, env: dict[str, str]) -> Any:
    """Spawn trainer; on Windows wrap with vcvars64 so JIT can find ``cl.exe``."""
    import subprocess

    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
        vcvars = find_vcvars64()
        if vcvars is not None:
            # ``call vcvars64.bat && python …`` so INCLUDE/LIB/PATH match a VS prompt.
            # Use shell=True so `call` is interpreted by cmd (list argv form breaks quoting).
            quoted = subprocess.list2cmdline([sys.executable, *argv])
            cmdline = f'call "{vcvars}" >nul && {quoted}'
            return subprocess.Popen(
                cmdline,
                shell=True,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=creationflags,
            )
    return subprocess.Popen(
        [sys.executable, *argv],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=creationflags,
    )


def prepare_crop_training_dir(
    config: dict[str, Any],
    *,
    data_factor: int,
):
    """Keep original COLMAP tracks for normalization; filter seeds in the trainer."""
    from box_constrain import parse_crop_box

    crop = parse_crop_box(config)
    if crop is None:
        return None
    source = Path(config["data_dir"]).expanduser().resolve()
    emit_progress(message="Preparing box seeds and camera masks...")

    if (source / "sparse").exists() or (source / "images").exists():
        ensure_colmap_txt_sparse(source)
        ensure_downsampled_images(source, data_factor)
        emit(
            {
                "type": "log",
                "level": "info",
                "message": f"Using cameras from {source} for box-only training",
            }
        )
        return source, crop

    # Stub paths (unit tests / dry-run without materialized SfM): keep source dir.
    return source, crop


def _set_crop_env_world(crop_box) -> None:
    """Publish **world-frame** crop OBB for training, preview and export.

    Does **not** set ``ROUND3DSPLAT_CROP_OBB`` (that env armed mid-train prune /
    photometric composite). Preview reads ``ROUND3DSPLAT_CROP_OBB_WORLD`` after
    unnormalizing snapshots into SfM/world.
    """
    flat = ",".join(str(x) for x in crop_box.to_flat9())
    os.environ["ROUND3DSPLAT_CROP_OBB_WORLD"] = flat
    os.environ.pop("ROUND3DSPLAT_CROP_OBB", None)
    os.environ.pop("ROUND3DSPLAT_CROP_AABB", None)



def _want_no_normalize(settings: dict[str, Any] | None = None) -> bool:
    """True when caller opts out of gsplat world-space normalize."""
    raw = (os.environ.get("ROUND3DSPLAT_NO_NORMALIZE") or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if settings is not None and settings.get("normalize_world_space") is False:
        return True
    return False


def _count_train_images(data_dir: Path | None, *, data_factor: int = 1) -> int:
    """Count raster images under `images` / `images_{factor}` (0 if missing)."""
    if data_dir is None:
        return 0
    root = Path(data_dir)
    candidates = []
    if data_factor > 1:
        candidates.append(root / f"images_{data_factor}")
    candidates.append(root / "images")
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
    for folder in candidates:
        if not folder.is_dir():
            continue
        n = 0
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in exts:
                n += 1
        if n:
            return n
    return 0


def _runtime_cache_root() -> Path:
    """Cache root: `<exe_dir>/runtime_state` or `<project_root>/.cache` (never C:\\)."""
    exe = (os.environ.get("ROUND3DSPLAT_EXE_DIR") or "").strip()
    if exe:
        root = Path(exe).expanduser().resolve() / "runtime_state"
    else:
        # workers/gsplat/worker.py → project root = parents[1]
        root = _WORKER_DIR.parent.parent / ".cache"
    resolved = root.resolve()
    if str(resolved).upper().startswith("C:"):
        raise RuntimeError(
            f"refusing C: cache root {resolved}; set ROUND3DSPLAT_EXE_DIR "
            "to a non-C: path or run from a non-C: project checkout"
        )
    return resolved


def build_simple_trainer_argv(config: dict[str, Any], trainer: Path | None = None) -> list[str]:
    """Build argv after the Python interpreter for gsplat simple_trainer.py."""
    from box_constrain import compute_normalize_transform_for_data_dir

    settings = config.get("settings") or {}
    data_dir = Path(config["data_dir"]).expanduser().resolve()
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    cap_max = int(settings.get("cap_max") or 1_000_000)
    max_steps = _env_int("ROUND3DSPLAT_MAX_STEPS", int(settings.get("max_steps") or 20_000))
    data_factor = resolve_data_factor(settings)
    antialiased = bool(settings.get("antialiased", True))
    sub = strategy_subcommand(settings)
    upstream = (trainer if trainer is not None else find_simple_trainer()).expanduser().resolve()
    test_every_env = (os.environ.get("ROUND3DSPLAT_TEST_EVERY") or "").strip()

    crop_box_world = None
    normalize_t = None
    no_normalize = _want_no_normalize(settings)
    train_data_dir = data_dir
    staged = prepare_crop_training_dir(config, data_factor=data_factor)
    if staged is not None:
        # Crop set → still train on full scene; crop is export/preview only.
        train_data_dir, crop_box_world = staged
    elif (data_dir / "sparse").exists() or (data_dir / "images").exists():
        # Non-crop train may convert sparse TXT / downsample in place.
        ensure_colmap_txt_sparse(data_dir)
        ensure_downsampled_images(data_dir, data_factor)

    # Prod: --test_every 10000 only when train set is tiny (<20 imgs).
    # Otherwise keep gsplat's default (8). Env ROUND3DSPLAT_TEST_EVERY always wins.
    # A/B benches must force ROUND3DSPLAT_TEST_EVERY=8 for apples-to-apples PSNR.
    if test_every_env:
        test_every = int(test_every_env)
    else:
        n_images = _count_train_images(train_data_dir, data_factor=data_factor)
        test_every = 10_000 if n_images > 0 and n_images < 20 else 8

    refine_stop = int(0.8 * max_steps)

    # Keep --normalize-world-space ON (Fountain: disabling it cost ~5.6 dB).
    # Save T so export / live preview can unnormalize into SfM/world (crop OBB frame).
    if crop_box_world is not None and not no_normalize:
        try:
            examples_dir = upstream.parent.resolve()
            if str(examples_dir) not in sys.path:
                sys.path.insert(0, str(examples_dir))
            # pycolmap may print diagnostics. stdout belongs to the JSONL protocol.
            with redirect_stdout(sys.stderr):
                normalize_t = compute_normalize_transform_for_data_dir(train_data_dir)
            np_path = output_dir / "normalize_transform.npy"
            output_dir.mkdir(parents=True, exist_ok=True)
            import numpy as np

            np.save(str(np_path), normalize_t)
            os.environ["ROUND3DSPLAT_NORMALIZE_TRANSFORM"] = str(np_path)
            emit(
                {
                    "type": "log",
                    "level": "info",
                    "message": (
                        "normalize-world-space ON; train inside normalized box; "
                        f"saved {np_path.name} for export/preview unnormalize; "
                        f"refine_stop_iter={refine_stop}"
                    ),
                }
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"normalize transform failed ({exc}). "
                "Fix SfM/sparse inputs, or set ROUND3DSPLAT_NO_NORMALIZE=1 / "
                "settings.normalize_world_space=false to train with "
                "--no-normalize-world-space (world-frame crop)."
            ) from exc
    elif crop_box_world is not None and no_normalize:
        normalize_t = None
        os.environ.pop("ROUND3DSPLAT_NORMALIZE_TRANSFORM", None)
        # Drop stale T from a prior normalized run in this output_dir.
        stale = output_dir / "normalize_transform.npy"
        if stale.is_file():
            try:
                stale.unlink()
            except OSError:
                pass
        emit(
            {
                "type": "log",
                "level": "warning",
                "message": (
                    "normalize-world-space OFF (--no-normalize-world-space); "
                    "export/preview use world-frame crop OBB"
                ),
            }
        )
    else:
        os.environ.pop("ROUND3DSPLAT_NORMALIZE_TRANSFORM", None)
        os.environ.pop("ROUND3DSPLAT_CROP_OBB_WORLD", None)
        if no_normalize:
            stale = output_dir / "normalize_transform.npy"
            if stale.is_file():
                try:
                    stale.unlink()
                except OSError:
                    pass

    # box_trainer wrapper: live preview hooks + optional legacy isolation envs.
    # World-frame crop enables constrained training even with live preview off.
    live_preview = bool(config.get("live_preview", True))
    if crop_box_world is not None or live_preview:
        script = _box_trainer_script()
        os.environ["GSPLAT_SIMPLE_TRAINER"] = str(upstream)
        if crop_box_world is not None:
            _set_crop_env_world(crop_box_world)
    else:
        script = upstream

    # Stash for real_train export (world crop + optional T).
    config["_r3d_crop_world"] = crop_box_world
    config["_r3d_normalize_t"] = normalize_t
    # True only when this run saved/used a normalize similarity (never load stale .npy).
    config["_r3d_normalize_active"] = normalize_t is not None

    argv: list[str] = [
        str(script),
        sub,
        "--disable_viewer",
        "--disable_video",
        "--save_ply",
        "--ply_steps",
        str(max_steps),
        "--data_factor",
        str(data_factor),
        "--data_dir",
        str(train_data_dir),
        "--result_dir",
        str(output_dir),
        "--max_steps",
        str(max_steps),
        "--eval_steps",
        str(max_steps),
        "--test_every",
        str(test_every),
        "--strategy.refine-stop-iter",
        str(refine_stop),
    ]
    # cap_max is MCMCStrategy-only (--strategy.cap-max); DefaultStrategy has no cap-max.
    if sub == "mcmc":
        argv.extend(["--strategy.cap-max", str(cap_max)])
    if sub == "default":
        # Absgrad densification lives on DefaultStrategy only.
        argv.append("--strategy.absgrad")
    if antialiased:
        argv.append("--antialiased")
    if no_normalize or (crop_box_world is not None and normalize_t is None):
        argv.append("--no-normalize-world-space")
    return argv


def configure_train_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Ensure Windows JIT/temp dirs live under exe runtime_state or project .cache (never C:)."""
    out = dict(os.environ if env is None else env)
    out.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    out.setdefault("PYTHONUTF8", "1")
    out.setdefault("PYTHONIOENCODING", "utf-8")
    if os.name == "nt":
        local_root = _runtime_cache_root()
        local_root.mkdir(parents=True, exist_ok=True)
        torch_ext = local_root / "torch-extensions"
        # Honor an already-set TORCH_EXTENSIONS_DIR when it is not on C:.
        cur_ext = (out.get("TORCH_EXTENSIONS_DIR") or "").strip()
        if not cur_ext or cur_ext.upper().startswith("C:"):
            torch_ext.mkdir(parents=True, exist_ok=True)
            out["TORCH_EXTENSIONS_DIR"] = str(torch_ext)
        d_tmp = local_root / "tmp"
        d_tmp.mkdir(parents=True, exist_ok=True)
        # Force TEMP/TMP off C: when unset or still pointing at a C: profile temp.
        for key in ("TEMP", "TMP"):
            cur = (out.get(key) or "").strip()
            if not cur or cur.upper().startswith("C:"):
                out[key] = str(d_tmp)
    return out



def real_train(config: dict[str, Any], job_dir: Path | None = None) -> Path:
    """Invoke gsplat training when GPU is allowed.

    Imports torch/gsplat only when called so dry-run works without CUDA.
    """
    from live_preview import cleanup_live_preview, live_preview_enabled, resolve_live_preview_path

    settings = config.get("settings") or {}
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    result_ply = Path(config["result_ply"]).expanduser().resolve()
    # Keep config paths absolute so argv / spawn stay valid after cwd=examples/.
    config = {
        **config,
        "data_dir": str(Path(config["data_dir"]).expanduser().resolve()),
        "output_dir": str(output_dir),
        "result_ply": str(result_ply),
    }
    output_dir.mkdir(parents=True, exist_ok=True)

    preview_on = live_preview_enabled(config)
    preview_path = None
    if preview_on:
        if job_dir is not None:
            preview_path = resolve_live_preview_path(job_dir)
        else:
            preview_path = Path(
                (os.environ.get("ROUND3DSPLAT_LIVE_PREVIEW_PATH") or "").strip()
                or (output_dir.parent / "live_preview.ply")
            ).resolve()

    emit_progress(message="Checking GPU runtime…")
    try:
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - env specific
        raise RuntimeError(
            f"torch not importable for GPU train: {exc}. "
            "Use --dry-run or install cu128 torch + gsplat (see docs/windows-mvp-train.md)."
        ) from exc

    max_steps = _env_int("ROUND3DSPLAT_MAX_STEPS", int(settings.get("max_steps") or 30_000))
    trainer = find_simple_trainer().expanduser().resolve()
    argv = build_simple_trainer_argv(config, trainer=trainer)

    # Stay indeterminate until the first trainer tqdm tick — UI shows staged text.
    emit_progress(message="Starting 3DGS trainer…")
    emit(
        {
            "type": "log",
            "level": "info",
            "message": "running: " + " ".join(argv),
        }
    )

    env = configure_train_env(os.environ.copy())
    if preview_path is not None:
        env["ROUND3DSPLAT_LIVE_PREVIEW"] = "1"
        env["ROUND3DSPLAT_LIVE_PREVIEW_PATH"] = str(preview_path)
    else:
        env["ROUND3DSPLAT_LIVE_PREVIEW"] = "0"
        env.pop("ROUND3DSPLAT_LIVE_PREVIEW_PATH", None)
    # simple_trainer imports `datasets.*` relative to the examples/ directory.
    # When argv[0] is box_trainer, cwd stays examples/; box_trainer is resolved by path.
    examples_dir = trainer.parent.resolve()
    train_start = time.time()
    try:
        proc = _popen_trainer(argv, cwd=str(examples_dir), env=env)
        assert proc.stdout is not None
        trainer_error = None
        for chunk in iter_cr_lf_chunks(proc.stdout):
            if "LNK1104" in chunk and "gsplat_cuda.pyd" in chunk:
                trainer_error = "Cannot link gsplat_cuda.pyd. Close other trainers using this CUDA cache or choose a separate TORCH_EXTENSIONS_DIR."
            if "BoxConstrainError:" in chunk:
                trainer_error = chunk.split("BoxConstrainError:", 1)[1].strip()
            sys.stderr.write(chunk)
            if not chunk.endswith("\n"):
                sys.stderr.write("\n")
            # Re-emit preview_ready JSONL lines from the trainer wrapper.
            for line in chunk.splitlines():
                stripped = line.strip()
                if stripped.startswith("{") and '"preview_ready"' in stripped:
                    try:
                        payload = json.loads(stripped)
                    except json.JSONDecodeError:
                        payload = None
                    if isinstance(payload, dict) and payload.get("type") == "preview_ready":
                        emit(payload)
                        continue
            parsed = parse_simple_trainer_progress(chunk, max_iter=max_steps)
            if not parsed:
                continue
            emit_progress(
                fraction=parsed.get("fraction"),
                iter_=parsed.get("iter"),
                max_iter=parsed.get("max_iter"),
                loss=parsed.get("loss"),
                psnr=parsed.get("psnr"),
                message=parsed.get("message"),
            )
        code = proc.wait()
        if code and trainer_error:
            raise RuntimeError(trainer_error)
        src = select_train_ply(
            output_dir,
            max_steps=max_steps,
            train_start=train_start,
            exit_code=code,
        )
        if code != 0:
            emit(
                {
                    "type": "log",
                    "level": "warning",
                    "message": (
                        f"simple_trainer exited {code}; accepting final-step PLY "
                        f"{src.name} written during this run"
                    ),
                }
            )
        result_ply.parent.mkdir(parents=True, exist_ok=True)
        from box_constrain import (
            DEFAULT_EXPORT_MIN_OPACITY,
            filter_ply_positions_ascii_or_binary,
            parse_crop_box,
            unnormalize_ply_similarity,
        )

        crop = config.get("_r3d_crop_world") or parse_crop_box(config)
        min_opacity = 0.005 if crop is not None else DEFAULT_EXPORT_MIN_OPACITY
        raw_min = (os.environ.get("ROUND3DSPLAT_EXPORT_MIN_OPACITY") or "").strip()
        if raw_min:
            try:
                min_opacity = float(raw_min)
            except ValueError:
                pass  # Keep the job-specific default.

        normalize_t = config.get("_r3d_normalize_t")
        normalize_active = bool(config.get("_r3d_normalize_active", False))
        # Only reload normalize_transform.npy when normalize was active this run —
        # never pick up a stale matrix left by a prior job in output_dir.
        if normalize_t is None and normalize_active:
            np_path = output_dir / "normalize_transform.npy"
            if np_path.is_file():
                import numpy as np

                normalize_t = np.load(str(np_path))
        if not normalize_active:
            normalize_t = None

        export_src = src
        tmp_unnorm = None
        if crop is not None and normalize_t is not None:
            # Trainer wrote normalized-frame PLY; map back to SfM/world so the
            # UI crop OBB and hide-crop match the isolated object.
            tmp_unnorm = output_dir / "point_cloud_unnormalized.ply"
            unnormalize_ply_similarity(src, tmp_unnorm, normalize_t)
            export_src = tmp_unnorm
            emit(
                {
                    "type": "log",
                    "level": "info",
                    "message": "unnormalized train PLY back to SfM/world frame for export",
                }
            )

        if crop is not None:
            flat9 = ",".join(f"{x:.6g}" for x in crop.to_flat9())
            emit(
                {
                    "type": "log",
                    "level": "info",
                    "message": (
                        "export isolate world OBB "
                        f"center={list(map(float, crop.center))} "
                        f"size={list(map(float, crop.size))} "
                        f"rot_deg={list(map(float, crop.rotation_deg))} "
                        f"(flat9={flat9})"
                    ),
                }
            )

            # Training already bounds scales. Keep thin surfaces and the full
            # authored box. Never replace an existing export with an empty PLY.
            with TemporaryDirectory(dir=result_ply.parent) as tmp:
                candidate = Path(tmp) / "box.ply"
                kept, total = filter_ply_positions_ascii_or_binary(
                    export_src, candidate, crop=crop, crop_inset=1.0,
                    reject_giant_scales=False, min_opacity=min_opacity,
                )
                if kept == 0:
                    raise RuntimeError("Empty box export. Expand the box and retry.")
                candidate.replace(result_ply)
            emit(
                {
                    "type": "log",
                    "level": "info",
                    "message": (
                        f"crop OBB final PLY kept {kept}/{total} "
                        f"(min_opacity={min_opacity})"
                    ),
                }
            )
        else:
            try:
                kept, total = filter_ply_positions_ascii_or_binary(
                    export_src,
                    result_ply,
                    crop=None,
                    reject_giant_scales=False,
                    min_opacity=min_opacity,
                )
                emit(
                    {
                        "type": "log",
                        "level": "info",
                        "message": (
                            f"export opacity prune kept {kept}/{total} "
                            f"(min_opacity={min_opacity})"
                        ),
                    }
                )
            except Exception as exc:  # noqa: BLE001 — stub/dry-run PLYs stay byte-copied
                emit(
                    {
                        "type": "log",
                        "level": "warning",
                        "message": f"export opacity prune skipped ({exc}); copying PLY",
                    }
                )
                result_ply.write_bytes(export_src.read_bytes())
        if tmp_unnorm is not None:
            try:
                tmp_unnorm.unlink()
            except OSError:
                pass
        emit_progress(fraction=1.0, iter_=max_steps, max_iter=max_steps, message="export ply")
        return result_ply
    finally:
        if preview_path is not None:
            cleanup_live_preview(preview_path)


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    configure_utf8()
    parser = argparse.ArgumentParser(description="Round3DSplat gsplat JSONL worker")
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip CUDA/gsplat; emit protocol events and a placeholder PLY",
    )
    parser.add_argument(
        "--allow-gpu",
        action="store_true",
        help="Permit real training when config.allow_gpu is also true",
    )
    args = parser.parse_args(argv)

    job_dir: Path = args.job_dir
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        emit_hello("gsplat")
        config = load_config(args.config)
        dry = bool(args.dry_run or config.get("dry_run", True))
        allow = bool(args.allow_gpu or config.get("allow_gpu", False))
        if dry or not allow:
            ply = dry_run_train(config, job_dir)
            emit_done(True, outputs=[str(ply)], message="dry-run complete")
            return 0
        ply = real_train(config, job_dir=job_dir)
        emit_done(True, outputs=[str(ply)], message="train complete")
        return 0
    except Exception as exc:  # noqa: BLE001 — surface to supervisor
        traceback.print_exc(file=sys.stderr)
        try:
            from live_preview import cleanup_live_preview, resolve_live_preview_path

            cleanup_live_preview(resolve_live_preview_path(job_dir))
        except Exception:  # noqa: BLE001
            pass
        emit_error(str(exc), retriable=False)
        emit_done(False, message=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
