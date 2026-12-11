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
    # Very small point set; not a valid 3DGS train artifact — dry-run only.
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


def real_train(config: dict[str, Any]) -> Path:
    """Invoke gsplat training when GPU is allowed.

    This path intentionally imports torch/gsplat only when called so dry-run
    works on machines without CUDA (including cloud CI).
    """
    settings = config.get("settings") or {}
    data_dir = Path(config["data_dir"])
    output_dir = Path(config["output_dir"])
    result_ply = Path(config["result_ply"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prefer the official examples entrypoint when available on PYTHONPATH /
    # site-packages. Exact Windows command is documented in windows-mvp-train.md.
    try:
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - env specific
        raise RuntimeError(
            f"torch not importable for GPU train: {exc}. "
            "Use --dry-run or install cu128 torch + gsplat (see docs/windows-mvp-train.md)."
        ) from exc

    strategy = settings.get("strategy", "mcmc")
    cap_max = int(settings.get("cap_max") or 2_000_000)
    max_steps = int(settings.get("max_steps") or 30_000)
    antialiased = bool(settings.get("antialiased", True))

    emit_progress(fraction=0.0, iter_=0, max_iter=max_steps, message=f"start {strategy}")

    # Attempt to locate simple_trainer from gsplat examples; if missing, fail clearly.
    trainer = None
    try:
        import runpy
        import gsplat

        gsplat_root = Path(gsplat.__file__).resolve().parent
        candidates = [
            gsplat_root.parent / "examples" / "simple_trainer.py",
            Path(os.environ.get("GSPLAT_SIMPLE_TRAINER", "")),
        ]
        for cand in candidates:
            if cand and cand.is_file():
                trainer = cand
                break
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"gsplat not available: {exc}") from exc

    if trainer is None:
        raise RuntimeError(
            "gsplat examples/simple_trainer.py not found. "
            "Set GSPLAT_SIMPLE_TRAINER to the script path, or run the documented "
            "Windows train command manually (docs/windows-mvp-train.md)."
        )

    # Build argv compatible with gsplat simple_trainer.py (mcmc subcommand).
    argv = [
        str(trainer),
        str(strategy),
        "--data_dir",
        str(data_dir),
        "--result_dir",
        str(output_dir),
        "--max_steps",
        str(max_steps),
        "--cap_max",
        str(cap_max),
    ]
    if antialiased:
        argv.append("--antialiased")

    emit(
        {
            "type": "log",
            "level": "info",
            "message": "running: " + " ".join(argv),
        }
    )

    # runpy does not take argv cleanly for click/tyro CLIs — use subprocess.
    import subprocess

    env = os.environ.copy()
    env.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    proc = subprocess.Popen(
        [sys.executable, *argv],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stderr.write(line)
        # Best-effort iter scrape; UI primarily uses our synthetic updates if none.
        if "step" in line.lower() or "iter" in line.lower():
            emit_progress(message=line.strip()[:200])
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"simple_trainer exited {code}")

    # Common gsplat output locations — copy/link to canonical export path.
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
