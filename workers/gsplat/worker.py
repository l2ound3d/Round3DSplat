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


def configure_utf8() -> None:
    """Best-effort UTF-8 stdout/stderr on Windows consoles."""
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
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
    if message is not None:
        payload["message"] = message
    emit(payload)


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
        if cand.is_file():
            return cand
    raise RuntimeError(_SIMPLE_TRAINER_SETUP)


def build_simple_trainer_argv(config: dict[str, Any], trainer: Path | None = None) -> list[str]:
    """Build argv after the Python interpreter for gsplat simple_trainer.py."""
    settings = config.get("settings") or {}
    data_dir = Path(config["data_dir"])
    output_dir = Path(config["output_dir"])
    cap_max = int(settings.get("cap_max") or 2_000_000)
    max_steps = int(settings.get("max_steps") or 30_000)
    antialiased = bool(settings.get("antialiased", True))
    sub = strategy_subcommand(settings)
    script = trainer if trainer is not None else find_simple_trainer()

    argv: list[str] = [
        str(script),
        sub,
        "--disable_viewer",
        "--save_ply",
        "--ply_steps",
        str(max_steps),
        "--data_factor",
        "1",
        "--data_dir",
        str(data_dir),
        "--result_dir",
        str(output_dir),
        "--max_steps",
        str(max_steps),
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
    output_dir = Path(config["output_dir"])
    result_ply = Path(config["result_ply"])
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - env specific
        raise RuntimeError(
            f"torch not importable for GPU train: {exc}. "
            "Use --dry-run or install cu128 torch + gsplat (see docs/windows-mvp-train.md)."
        ) from exc

    max_steps = int(settings.get("max_steps") or 30_000)
    trainer = find_simple_trainer()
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
    proc = subprocess.Popen(
        [sys.executable, *argv],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stderr.write(line)
        if "step" in line.lower() or "iter" in line.lower():
            emit_progress(message=line.strip()[:200])
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"simple_trainer exited {code}")

    candidates = list(output_dir.rglob("*.ply"))
    if not candidates:
        raise RuntimeError(f"no PLY produced under {output_dir}")
    src = max(candidates, key=lambda p: p.stat().st_mtime)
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
