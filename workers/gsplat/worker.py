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
from pathlib import Path
from typing import Any


PROTOCOL_VERSION = 1

# gsplat examples/simple_trainer.py is NOT shipped in the pip wheel — clone the
# nerfstudio-project/gsplat repo (or set GSPLAT_SIMPLE_TRAINER) before GPU train.
_SIMPLE_TRAINER_SETUP = (
    "gsplat examples/simple_trainer.py was not found. "
    "The pip wheel does not include examples/. Clone "
    "https://github.com/nerfstudio-project/gsplat and set "
    "GSPLAT_SIMPLE_TRAINER to <repo>/examples/simple_trainer.py "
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
    for key in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(key, "").strip().strip('"')
        if root:
            _prepend_path_dir(str(Path(root) / "bin"))
            break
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
    settings = config.get("settings") or {}
    max_steps = int(settings.get("max_steps") or 30_000)
    result = Path(config["result_ply"])
    steps = [0, max(1, max_steps // 4), max(1, max_steps // 2), max_steps]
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
    write_placeholder_ply(result, note="no GPU")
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


def find_simple_trainer() -> Path:
    """Locate examples/simple_trainer.py (not included in the gsplat pip wheel)."""
    env = os.environ.get("GSPLAT_SIMPLE_TRAINER", "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    try:
        import gsplat

        gsplat_root = Path(gsplat.__file__).resolve().parent
        candidates.append(gsplat_root.parent / "examples" / "simple_trainer.py")
    except Exception:
        pass
    for cand in candidates:
        resolved = cand.expanduser().resolve()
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


def build_simple_trainer_argv(config: dict[str, Any], trainer: Path | None = None) -> list[str]:
    """Build argv after the Python interpreter for gsplat simple_trainer.py."""
    settings = config.get("settings") or {}
    data_dir = Path(config["data_dir"]).expanduser().resolve()
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    cap_max = int(settings.get("cap_max") or 2_000_000)
    max_steps = _env_int("ROUND3DSPLAT_MAX_STEPS", int(settings.get("max_steps") or 30_000))
    data_factor = resolve_data_factor(settings)
    antialiased = bool(settings.get("antialiased", True))
    sub = strategy_subcommand(settings)
    script = (trainer if trainer is not None else find_simple_trainer()).expanduser().resolve()

    # Skip prep when data_dir is a stub (unit tests) or not yet materialized.
    if (data_dir / "sparse").exists() or (data_dir / "images").exists():
        ensure_colmap_txt_sparse(data_dir)
        ensure_downsampled_images(data_dir, data_factor)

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
        str(data_dir),
        "--result_dir",
        str(output_dir),
        "--max_steps",
        str(max_steps),
        "--eval_steps",
        str(max_steps),
        "--test_every",
        "8",
    ]
    # cap_max is MCMCStrategy-only (--strategy.cap-max); DefaultStrategy has no cap-max.
    if sub == "mcmc":
        argv.extend(["--strategy.cap-max", str(cap_max)])
    if sub == "default":
        # Absgrad densification lives on DefaultStrategy only.
        argv.append("--strategy.absgrad")
    if antialiased:
        argv.append("--antialiased")
    return argv


def real_train(config: dict[str, Any]) -> Path:
    """Invoke gsplat training when GPU is allowed.

    Imports torch/gsplat only when called so dry-run works without CUDA.
    """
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

    emit_progress(
        fraction=0.0,
        iter_=0,
        max_iter=max_steps,
        message=f"start {strategy_subcommand(settings)}",
    )
    emit(
        {
            "type": "log",
            "level": "info",
            "message": "running: " + " ".join(argv),
        }
    )

    import subprocess

    env = os.environ.copy()
    env.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    # simple_trainer imports `datasets.*` relative to the examples/ directory.
    examples_dir = trainer.parent.resolve()
    train_start = time.time()
    proc = subprocess.Popen(
        [sys.executable, *argv],
        cwd=str(examples_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert proc.stdout is not None
    for chunk in iter_cr_lf_chunks(proc.stdout):
        sys.stderr.write(chunk)
        if not chunk.endswith("\n"):
            sys.stderr.write("\n")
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
    result_ply.write_bytes(src.read_bytes())
    emit_progress(fraction=1.0, iter_=max_steps, max_iter=max_steps, message="export ply")
    return result_ply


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
        ply = real_train(config)
        emit_done(True, outputs=[str(ply)], message="train complete")
        return 0
    except Exception as exc:  # noqa: BLE001 — surface to supervisor
        traceback.print_exc(file=sys.stderr)
        emit_error(str(exc), retriable=False)
        emit_done(False, message=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
