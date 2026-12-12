#!/usr/bin/env python3
"""Minimal box-constrained wrapper around gsplat ``simple_trainer.py``.

Does **not** mutate the upstream gsplat checkout/venv. Patches at runtime:
  - per-image 2D loss masks from projected AABB corners
  - periodic opacity kill for Gaussians outside the AABB
  - final PLY filter is applied by ``worker.py`` after this process exits

Invocation mirrors simple_trainer argv; crop comes from
``ROUND3DSPLAT_CROP_AABB=minx,miny,minz,maxx,maxy,maxz``.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def _parse_aabb_env() -> tuple[list[float], list[float]] | None:
    raw = os.environ.get("ROUND3DSPLAT_CROP_AABB", "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 6:
        raise SystemExit(f"ROUND3DSPLAT_CROP_AABB needs 6 floats, got {raw!r}")
    vals = [float(p) for p in parts]
    amin = [min(vals[0], vals[3]), min(vals[1], vals[4]), min(vals[2], vals[5])]
    amax = [max(vals[0], vals[3]), max(vals[1], vals[4]), max(vals[2], vals[5])]
    return amin, amax


def _install_patches(amin: list[float], amax: list[float], prune_every: int) -> None:
    import numpy as np
    import torch

    from box_constrain import (  # type: ignore  # noqa: WPS433 — same workers/gsplat dir
        aabb_mask_from_corners,
        point_in_aabb,
        project_points_cam,
        aabb_corners,
    )

    amin_np = np.asarray(amin, dtype=np.float32)
    amax_np = np.asarray(amax, dtype=np.float32)
    corners = aabb_corners(amin_np, amax_np)

    # Import datasets after examples/ is on sys.path (caller sets this up).
    from datasets.colmap import Dataset  # type: ignore

    _orig_getitem = Dataset.__getitem__

    def _getitem(self, item):  # noqa: ANN001
        data = _orig_getitem(self, item)
        index = int(self.indices[item])
        # camtoworld is c2w; world-to-camera is inverse.
        c2w = np.asarray(self.parser.camtoworlds[index], dtype=np.float64)
        w2c = np.linalg.inv(c2w)
        camera_id = self.parser.camera_ids[index]
        k = np.asarray(self.parser.Ks_dict[camera_id], dtype=np.float64)
        image = data["image"]
        if hasattr(image, "shape"):
            h, w = int(image.shape[0]), int(image.shape[1])
        else:
            h, w = 1, 1
        uv, z = project_points_cam(corners, w2c, k)
        aabb_mask = aabb_mask_from_corners(uv, z, w, h)
        mask_t = torch.from_numpy(aabb_mask).bool()
        if "mask" in data:
            data["mask"] = data["mask"].bool() & mask_t
        else:
            data["mask"] = mask_t
        return data

    Dataset.__getitem__ = _getitem  # type: ignore[method-assign]

    # Patch Runner.train to periodically kill out-of-box Gaussians.
    import simple_trainer as st  # type: ignore

    _orig_train = st.Runner.train

    def _train(self, *args, **kwargs):  # noqa: ANN001
        # Wrap the step loop by injecting a prune after strategy post-backward via
        # a light monkeypatch of tqdm range consumption — hook via strategy callback.
        cfg = self.cfg
        orig_post = None
        strategy = cfg.strategy

        def _prune_outside() -> None:
            means = self.splats["means"].detach()
            if means.numel() == 0:
                return
            pts = means.detach().cpu().numpy()
            inside = point_in_aabb(pts, amin_np, amax_np)
            outside = ~inside
            if not np.any(outside):
                return
            with torch.no_grad():
                # Drive opacity logits strongly negative so Gaussians vanish.
                self.splats["opacities"].data[torch.from_numpy(outside).to(means.device)] = -10.0

        if hasattr(strategy, "step_post_backward"):
            orig_post = strategy.step_post_backward

            def step_post_backward(*a, **kw):  # noqa: ANN001
                ret = orig_post(*a, **kw)
                step = kw.get("step", a[3] if len(a) > 3 else 0)
                try:
                    step_i = int(step)
                except Exception:  # noqa: BLE001
                    step_i = 0
                if prune_every > 0 and step_i > 0 and step_i % prune_every == 0:
                    _prune_outside()
                return ret

            strategy.step_post_backward = step_post_backward  # type: ignore[method-assign]

        try:
            return _orig_train(self, *args, **kwargs)
        finally:
            if orig_post is not None:
                strategy.step_post_backward = orig_post  # type: ignore[method-assign]

    st.Runner.train = _train  # type: ignore[method-assign]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    trainer = os.environ.get("GSPLAT_SIMPLE_TRAINER", "").strip()
    if not trainer:
        raise SystemExit(
            "box_trainer requires GSPLAT_SIMPLE_TRAINER pointing at simple_trainer.py"
        )
    trainer_path = Path(trainer).expanduser().resolve()
    if not trainer_path.is_file():
        raise SystemExit(f"simple_trainer not found: {trainer_path}")

    examples_dir = trainer_path.parent
    # workers/gsplat on path for box_constrain; examples/ for datasets + simple_trainer.
    worker_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(examples_dir))
    sys.path.insert(0, str(worker_dir))

    aabb = _parse_aabb_env()
    prune_every = int(os.environ.get("ROUND3DSPLAT_BOX_PRUNE_EVERY", "500") or "500")
    if aabb is not None:
        _install_patches(aabb[0], aabb[1], prune_every)

    # Emulate ``python simple_trainer.py …``
    sys.argv = [str(trainer_path), *argv]
    runpy.run_path(str(trainer_path), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
