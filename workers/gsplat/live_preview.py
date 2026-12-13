#!/usr/bin/env python3
"""Mid-train SH-0 ``live_preview.ply`` helpers (cadence, atomic IO, cleanup).

Used by ``box_trainer`` during real GPU trains and by ``worker.py`` dry-run.
Pure cadence / IO helpers stay importable without torch for unit tests.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Wall-clock interval between SH-0 snapshots after the first snap (lightweight).
LIVE_PREVIEW_INTERVAL_SECS = 20.0
# First snapshot window (trainer step index) — skip early noisy densify churn.
FIRST_SNAP_STEP_MIN = 800
FIRST_SNAP_STEP_MAX = 1200

LIVE_PREVIEW_NAME = "live_preview.ply"
ENV_PATH = "ROUND3DSPLAT_LIVE_PREVIEW_PATH"
ENV_ENABLED = "ROUND3DSPLAT_LIVE_PREVIEW"


def live_preview_enabled(config: dict[str, Any] | None = None) -> bool:
    """True when env or config requests mid-train live preview (default on)."""
    raw = (os.environ.get(ENV_ENABLED) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    if config is not None and "live_preview" in config:
        return bool(config.get("live_preview"))
    return True


def resolve_live_preview_path(
    job_dir: Path | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Absolute path for ``live_preview.ply`` (env override wins)."""
    env = (os.environ.get(ENV_PATH) or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if job_dir is not None:
        return Path(job_dir).expanduser().resolve() / LIVE_PREVIEW_NAME
    if config is not None:
        result = config.get("result_ply")
        if result:
            # Prefer sibling job dir when result lives under export/.
            return Path(result).expanduser().resolve().parent.parent / "jobs"
    raise ValueError("live preview path requires ROUND3DSPLAT_LIVE_PREVIEW_PATH or job_dir")


def should_write_preview(
    step: int,
    *,
    last_step: int | None,
    last_wall: float | None,
    now: float | None = None,
    first_min: int = FIRST_SNAP_STEP_MIN,
    first_max: int = FIRST_SNAP_STEP_MAX,
    interval_secs: float = LIVE_PREVIEW_INTERVAL_SECS,
) -> bool:
    """Cadence gate: first snap in ``[first_min, first_max]``, then ~``interval_secs``.

    ``step`` is the trainer step index (0-based). Returns True when a new
    snapshot should be written. ``last_step`` / ``last_wall`` track the previous
    successful write (None before the first).
    """
    try:
        step_i = int(step)
    except (TypeError, ValueError):
        return False
    if step_i < first_min:
        return False

    wall = time.time() if now is None else float(now)

    if last_step is None or last_wall is None:
        # First snap: fire on the first eligible step in the window (or any later
        # step if we somehow skipped the window).
        return step_i <= first_max or step_i >= first_min

    if step_i == last_step:
        return False
    return (wall - float(last_wall)) >= float(interval_secs)


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Write ``data`` to ``path`` via a same-dir temp file + ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def atomic_replace_file(src: Path, dest: Path) -> Path:
    """Atomically move ``src`` onto ``dest`` (same volume preferred)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(Path(src), dest)
    return dest


def cleanup_live_preview(path: Path | None) -> bool:
    """Delete ``live_preview.ply`` if present. Returns True when a file was removed."""
    if path is None:
        return False
    p = Path(path)
    try:
        p.unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def emit_preview_ready(path: Path, iter_: int | None = None) -> None:
    """Emit a ``preview_ready`` JSONL event on stdout (worker protocol)."""
    payload: dict[str, Any] = {
        "type": "preview_ready",
        "path": str(path),
    }
    if iter_ is not None:
        payload["iter"] = int(iter_)
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def write_placeholder_live_preview(path: Path, *, note: str = "live preview") -> Path:
    """Tiny ASCII PLY for dry-run / tests (no torch)."""
    body = f"""ply
format ascii 1.0
comment Round3DSplat {note}
element vertex 1
property float x
property float y
property float z
end_header
0 0 0
"""
    return atomic_write_bytes(path, body.encode("utf-8"))



def _resolve_normalize_matrix(result_dir: Any = None):
    """Load normalize ``T`` from env path or ``<result_dir>/normalize_transform.npy``."""
    import numpy as np

    env = (os.environ.get("ROUND3DSPLAT_NORMALIZE_TRANSFORM") or "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    if result_dir is not None:
        candidates.append(Path(result_dir) / "normalize_transform.npy")
    for path in candidates:
        try:
            if path.is_file():
                return np.load(str(path))
        except Exception:  # noqa: BLE001
            continue
    return None


def _unnormalize_tensors_if_needed(means, scales, quats, result_dir=None):
    """Apply ``inv(T)`` to Gaussian tensors when a normalize matrix is present."""
    import torch
    import numpy as np

    matrix = _resolve_normalize_matrix(result_dir)
    if matrix is None:
        return means, scales, quats
    try:
        from box_constrain import unnormalize_gaussians
    except Exception:  # noqa: BLE001
        return means, scales, quats

    device = means.device
    dtype = means.dtype
    means_np = means.detach().float().cpu().numpy()
    scales_np = scales.detach().float().cpu().numpy()
    quats_np = quats.detach().float().cpu().numpy()
    means_o, scales_o, quats_o, _ = unnormalize_gaussians(
        means_np, scales_np, quats_np, matrix
    )
    means_t = torch.as_tensor(means_o, device=device, dtype=dtype)
    scales_t = torch.as_tensor(scales_o, device=device, dtype=dtype)
    quats_t = torch.as_tensor(quats_o, device=device, dtype=dtype)
    return means_t, scales_t, quats_t


def _parse_crop_obb_world():
    """Parse ``ROUND3DSPLAT_CROP_OBB_WORLD`` (SfM/world frame) if set."""
    raw = (os.environ.get("ROUND3DSPLAT_CROP_OBB_WORLD") or "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 9:
        return None
    try:
        import numpy as np
        from box_constrain import CropBox

        vals = [float(x) for x in parts]
        return CropBox(
            center=np.asarray(vals[:3], dtype=np.float32),
            size=np.abs(np.asarray(vals[3:6], dtype=np.float32)),
            rotation_deg=np.asarray(vals[6:9], dtype=np.float32),
        )
    except Exception:  # noqa: BLE001
        return None


def _filter_tensors_to_world_obb(means, scales, quats, opacities, sh0, shN):
    """Keep only Gaussians whose means lie inside the world-frame crop OBB.

    Preview aligns with the crop box after unnormalize. Returns the filtered
    tensors unchanged when no world crop env is set or the keep mask is empty
    (avoid writing an empty PLY mid-train).
    """
    import torch

    crop = _parse_crop_obb_world()
    if crop is None:
        return means, scales, quats, opacities, sh0, shN
    try:
        from box_constrain import point_in_obb
    except Exception:  # noqa: BLE001
        return means, scales, quats, opacities, sh0, shN

    means_np = means.detach().float().cpu().numpy()
    keep = point_in_obb(means_np, crop)
    if keep is None or not bool(keep.any()):
        return means, scales, quats, opacities, sh0, shN
    idx = torch.as_tensor(keep, device=means.device, dtype=torch.bool)
    return (
        means[idx],
        scales[idx],
        quats[idx],
        opacities[idx],
        sh0[idx],
        shN[idx],
    )


class LivePreviewTracker:
    """Stateful cadence + optional SH-0 export during training."""

    def __init__(
        self,
        path: Path,
        *,
        interval_secs: float = LIVE_PREVIEW_INTERVAL_SECS,
        first_min: int = FIRST_SNAP_STEP_MIN,
        first_max: int = FIRST_SNAP_STEP_MAX,
    ) -> None:
        self.path = Path(path)
        self.interval_secs = float(interval_secs)
        self.first_min = int(first_min)
        self.first_max = int(first_max)
        self.last_step: int | None = None
        self.last_wall: float | None = None

    def maybe_snapshot(self, runner: Any, step: int, *, now: float | None = None) -> bool:
        """Write SH-0 PLY + emit ``preview_ready`` when cadence allows.

        Returns True when a snapshot was written. Failures are logged to stderr
        and do not raise (training must continue).
        """
        wall = time.time() if now is None else float(now)
        if not should_write_preview(
            step,
            last_step=self.last_step,
            last_wall=self.last_wall,
            now=wall,
            first_min=self.first_min,
            first_max=self.first_max,
            interval_secs=self.interval_secs,
        ):
            return False
        try:
            self._export_sh0(runner, step)
            self.last_step = int(step)
            self.last_wall = wall
            emit_preview_ready(self.path, iter_=int(step))
            return True
        except Exception as exc:  # noqa: BLE001 — preview must not kill train
            sys.stderr.write(f"live_preview snapshot failed at step {step}: {exc}\n")
            return False

    def _export_sh0(self, runner: Any, step: int) -> None:
        """Export means/scales/quats/opacity + SH-0/DC only (empty shN).

        When world-space normalize is active, apply ``inv(T)`` to pos / log-scale /
        quat so the live PLY sits in SfM/world (same frame as the crop OBB).
        When ``ROUND3DSPLAT_CROP_OBB_WORLD`` is set, filter to that OBB so the
        preview matches export-isolated crop framing.
        """
        import torch
        from gsplat import export_splats

        splats = runner.splats
        cfg = runner.cfg
        means = splats["means"]
        scales = splats["scales"]
        quats = splats["quats"]
        opacities = splats["opacities"]

        if getattr(cfg, "app_opt", False) and hasattr(runner, "app_module"):
            from utils import rgb_to_sh  # type: ignore

            rgb = runner.app_module(
                features=splats["features"],
                embed_ids=None,
                dirs=torch.zeros_like(means[None, :, :]),
                sh_degree=0,
            )
            rgb = rgb + splats["colors"]
            rgb = torch.sigmoid(rgb).squeeze(0).unsqueeze(1)
            sh0 = rgb_to_sh(rgb)
        else:
            sh0 = splats["sh0"]

        means_e, scales_e, quats_e = _unnormalize_tensors_if_needed(
            means, scales, quats, getattr(cfg, "result_dir", None)
        )
        shN = torch.empty([sh0.shape[0], 0, 3], device=sh0.device)
        means_e, scales_e, quats_e, opacities, sh0, shN = _filter_tensors_to_world_obb(
            means_e, scales_e, quats_e, opacities, sh0, shN
        )

        tmp = self.path.with_name(self.path.name + f".{os.getpid()}.{step}.tmp")
        try:
            export_splats(
                means=means_e,
                scales=scales_e,
                quats=quats_e,
                opacities=opacities,
                sh0=sh0,
                shN=shN,
                format="ply",
                save_to=str(tmp),
            )
            atomic_replace_file(tmp, self.path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
