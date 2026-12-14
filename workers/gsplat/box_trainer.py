#!/usr/bin/env python3
"""gsplat ``simple_trainer`` wrapper: live preview + optional legacy box patches.

Does **not** mutate the upstream gsplat checkout/venv. Patches at runtime on the
imported ``simple_trainer`` module (same object the CLI runs), then invokes that
module's entrypoint — **no** ``runpy`` re-exec (which would load a fresh
unpatched ``Runner``).

World-frame boxes restrict initialization, supervision and optimizer updates.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from box_constrain import CropBox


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


def _parse_obb_env() -> CropBox | None:
    raw = os.environ.get("ROUND3DSPLAT_CROP_OBB", "").strip()
    if raw:
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 9:
            raise SystemExit(f"ROUND3DSPLAT_CROP_OBB needs 9 floats, got {raw!r}")
        vals = [float(p) for p in parts]
        import numpy as np

        return CropBox(
            center=np.asarray(vals[:3], dtype=np.float32),
            size=np.abs(np.asarray(vals[3:6], dtype=np.float32)),
            rotation_deg=np.asarray(vals[6:9], dtype=np.float32),
        )
    aabb = _parse_aabb_env()
    if aabb is None:
        return None
    import numpy as np

    return CropBox.from_aabb(
        np.asarray(aabb[0], dtype=np.float32),
        np.asarray(aabb[1], dtype=np.float32),
    )


def prune_outside_aabb(
    splats: Any,
    amin: Any,
    amax: Any,
    *,
    opacity_logit: float = -10.0,
) -> int:
    """AABB prune wrapper (tests); prefer ``prune_outside_obb``."""
    import numpy as np

    return prune_outside_obb(
        splats,
        CropBox.from_aabb(
            np.asarray(amin, dtype=np.float32),
            np.asarray(amax, dtype=np.float32),
        ),
        opacity_logit=opacity_logit,
    )


def prune_outside_obb(
    splats: Any,
    crop: CropBox,
    *,
    opacity_logit: float = -10.0,
) -> int:
    """Set opacity logits of out-of-box Gaussians; return how many were pruned.

    Safe to call with live optimizer state — only mutates opacity Parameter data.
    """
    import torch

    from box_constrain import point_in_obb

    means = splats["means"]
    if means is None or means.numel() == 0:
        return 0
    pts = means.detach().cpu().numpy()
    outside = ~point_in_obb(pts, crop)
    n = int(outside.sum())
    if n == 0:
        return 0
    with torch.no_grad():
        mask = torch.from_numpy(outside).to(device=means.device)
        splats["opacities"].data[mask] = opacity_logit
    return n


def clamp_inbox_scales(
    splats: Any,
    crop: CropBox,
    *,
    frac: float | None = None,
) -> int:
    """Clamp log-scales of Gaussians **inside** ``crop`` to ``log(frac * min_dim)``.

    Prevents in-box streaks while leaving dilated background seeds free to absorb sky.
    Returns how many Gaussians were clamped.
    """
    import math

    from box_constrain import EXTENT_MAX_SCALE_FRAC, point_in_obb

    means = splats.get("means")
    scales = splats.get("scales")
    # Allow unit tests without torch when Parameters are absent.
    if means is None or scales is None:
        return 0
    import numpy as np
    import torch

    if means.numel() == 0:
        return 0
    limit_lin = float((frac if frac is not None else EXTENT_MAX_SCALE_FRAC) * crop.min_extent())
    limit_log = math.log(max(limit_lin, 1e-8))
    pts = means.detach().cpu().numpy()
    inside = point_in_obb(pts, crop)
    n = int(inside.sum())
    if n == 0:
        return 0
    with torch.no_grad():
        mask = torch.from_numpy(np.asarray(inside)).to(device=scales.device)
        # scales are log-space in gsplat ParameterDict
        changed = int(torch.count_nonzero(scales.data[mask] > limit_log).item())
        scales.data[mask] = scales.data[mask].clamp(max=limit_log)
    return changed


def prune_inbox_extent_sheets(
    splats: Any,
    crop: CropBox,
    *,
    opacity_logit: float = -10.0,
    extent_sigma: float = 3.0,
    max_anisotropy: float = 10.0,
    boundary_scale_margin: float = 3.0,
    max_scale_frac: float | None = None,
) -> int:
    """Opacity-kill in-box sheet/curtain Gaussians that fail extent containment.

    Complements ``clamp_inbox_scales``: giants get clamped; needles/sheets that
    still hug faces get opacity-killed so densify+settle cannot revive them as
    glowing wall curtains. Returns how many were pruned.
    """
    from box_constrain import (
        EXTENT_MAX_SCALE_FRAC,
        gaussians_pass_extent_crop_mask,
    )

    means = splats.get("means")
    scales = splats.get("scales")
    opacities = splats.get("opacities")
    if means is None or scales is None or opacities is None or means.numel() == 0:
        return 0
    import numpy as np
    import torch

    pts = means.detach().cpu().numpy()
    scales_lin = np.exp(scales.detach().cpu().numpy().astype(np.float64))
    frac = EXTENT_MAX_SCALE_FRAC if max_scale_frac is None else float(max_scale_frac)
    limit = float(frac * crop.min_extent())
    ok = gaussians_pass_extent_crop_mask(
        pts.astype(np.float32),
        crop,
        scales_linear=scales_lin.astype(np.float32),
        max_scale=limit,
        extent_sigma=float(extent_sigma),
        max_anisotropy=float(max_anisotropy),
        boundary_scale_margin=float(boundary_scale_margin),
        boundary_face_margin=0.0,
    )
    kill = ~ok
    n = int(kill.sum())
    if n == 0:
        return 0
    with torch.no_grad():
        mask = torch.from_numpy(np.asarray(kill)).to(device=opacities.device)
        opacities.data[mask] = opacity_logit
    return n


def install_patches(
    st: ModuleType,
    amin: list[float] | None = None,
    amax: list[float] | None = None,
    prune_every: int = 0,
    *,
    crop: CropBox | None = None,
    apply_image_masks: bool = False,
    composite_outside_bg: bool = False,
    bg_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
    feather_px: float = 8.0,
    photo_inset: float = 0.88,
    mask_mode: str = "hull",
    seed_dilate: float = 3.0,
    clamp_scales: bool = False,
    prune_sheets: bool = False,
) -> Callable[[], None]:
    """Patch ``Runner.train`` (optional dilated prune + photometric GT).

    Defaults are OFF (Option 1: export-only isolation). Legacy mid-train levers
    remain available via env / explicit kwargs for experiments only.

    Returns an uninstall callable for tests.
    """
    import numpy as np

    from box_constrain import PHOTO_OBB_INSET, SEED_DILATE_FACTOR  # noqa: WPS433

    if crop is None:
        if amin is None or amax is None:
            raise TypeError("install_patches requires amin/amax or crop=")
        crop = CropBox.from_aabb(
            np.asarray(amin, dtype=np.float32),
            np.asarray(amax, dtype=np.float32),
        )
    dilate = float(seed_dilate if seed_dilate is not None else SEED_DILATE_FACTOR)
    prune_crop = crop.dilated(dilate) if dilate != 1.0 else crop
    inset = float(photo_inset if photo_inset is not None else PHOTO_OBB_INSET)
    # Photometric / composite box: shrink about center; seeds+export keep ``crop``.
    photo_crop = crop.dilated(inset) if inset != 1.0 else crop
    mode = (mask_mode or "hull").strip().lower()
    if mode not in ("hull", "aabb"):
        mode = "hull"

    from datasets.colmap import Dataset  # type: ignore

    _orig_getitem = Dataset.__getitem__
    patch_getitem = bool(apply_image_masks or composite_outside_bg)
    if patch_getitem:
        from box_constrain import (
            aabb_mask_from_corners,
            composite_image_outside_mask,
            hull_mask_from_corners,
            project_points_cam,
        )

        corners = photo_crop.corners()
        mask_fn = hull_mask_from_corners if mode == "hull" else aabb_mask_from_corners

        def _getitem(self, item):  # noqa: ANN001
            import torch

            data = _orig_getitem(self, item)
            # Train-only: keep val GT pristine for side-by-side eval canvases.
            if getattr(self, "split", "train") != "train":
                return data
            index = int(self.indices[item])
            image = data["image"]
            if hasattr(image, "shape"):
                h, w = int(image.shape[0]), int(image.shape[1])
            else:
                h, w = 1, 1
            # Cache composited GT / ROI mask per (split index, resolution, mode).
            cache = getattr(self, "_r3d_obb_composite_cache", None)
            if cache is None:
                self._r3d_obb_composite_cache = {}
                cache = self._r3d_obb_composite_cache
            cache_key = (
                index,
                h,
                w,
                bool(composite_outside_bg),
                bool(apply_image_masks),
                mode,
                round(inset, 4),
            )
            hit = cache.get(cache_key)
            if hit is not None:
                if "image" in hit:
                    data["image"] = hit["image"].clone()
                if "mask" in hit:
                    data["mask"] = hit["mask"].clone()
                return data

            c2w = np.asarray(self.parser.camtoworlds[index], dtype=np.float64)
            w2c = np.linalg.inv(c2w)
            camera_id = self.parser.camera_ids[index]
            k = np.asarray(self.parser.Ks_dict[camera_id], dtype=np.float64)
            uv, z = project_points_cam(corners, w2c, k)
            roi_mask = mask_fn(uv, z, w, h)
            stored: dict = {}
            if composite_outside_bg and bool(roi_mask.any()) and float(roi_mask.mean()) > 0.02:
                # Image is float HxWx3 in 0–255 (colmap Dataset). Match bg scale.
                img_np = (
                    image.detach().cpu().numpy()
                    if hasattr(image, "detach")
                    else np.asarray(image)
                )
                composited = composite_image_outside_mask(
                    img_np,
                    roi_mask,
                    bg_rgb=bg_rgb,
                    feather_px=float(feather_px),
                )
                img_t = torch.from_numpy(composited).to(
                    dtype=image.dtype if hasattr(image, "dtype") else torch.float32
                )
                data["image"] = img_t
                stored["image"] = img_t.detach().clone()
            if apply_image_masks:
                # Optional hard raster mask (zeros render outside). Prefer
                # composite_outside_bg alone — zeroing render + full SSIM fought
                # curtains poorly historically.
                mask_t = torch.from_numpy(roi_mask).bool()
                if "mask" in data:
                    data["mask"] = data["mask"].bool() & mask_t
                else:
                    data["mask"] = mask_t
                stored["mask"] = data["mask"].detach().clone()
            cache[cache_key] = stored
            return data

        Dataset.__getitem__ = _getitem  # type: ignore[method-assign]

    _orig_train = st.Runner.train

    def _train(self, *args, **kwargs):  # noqa: ANN001
        cfg = self.cfg
        orig_post = None
        strategy = cfg.strategy

        def _box_maintenance(*, settled: bool) -> None:
            # Far floaters outside the dilated box.
            prune_outside_obb(self.splats, prune_crop)
            if clamp_scales:
                clamp_inbox_scales(self.splats, crop)
            if prune_sheets and settled:
                prune_inbox_extent_sheets(self.splats, crop)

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
                    _box_maintenance(settled=False)
                return ret

            strategy.step_post_backward = step_post_backward  # type: ignore[method-assign]

        try:
            return _orig_train(self, *args, **kwargs)
        finally:
            # Note: PLY is already written inside upstream train before this
            # finally runs — sheet prune here cannot affect export. Keep the
            # hook for live in-memory state only when explicitly enabled.
            if prune_sheets or clamp_scales:
                try:
                    _box_maintenance(settled=True)
                except Exception:  # noqa: BLE001
                    pass
            if orig_post is not None:
                strategy.step_post_backward = orig_post  # type: ignore[method-assign]

    st.Runner.train = _train  # type: ignore[method-assign]

    def uninstall() -> None:
        if patch_getitem:
            Dataset.__getitem__ = _orig_getitem  # type: ignore[method-assign]
        st.Runner.train = _orig_train  # type: ignore[method-assign]

    return uninstall


def install_train_speed_patches(st: ModuleType) -> Callable[[], None]:
    """Preload train images into RAM + throttle ``loss.item()`` GPU syncs.

    When preloading is on, force ``DataLoader(num_workers=0)`` so workers do not
    fork after the parent fills the RAM cache (and so ``persistent_workers`` is
    not left True with zero workers).
    """
    from datasets.colmap import Dataset  # type: ignore
    import torch.utils.data as tud

    preload_on = (os.environ.get("ROUND3DSPLAT_PRELOAD_IMAGES") or "1").strip().lower()
    do_preload = preload_on not in ("0", "false", "no", "off")

    # Windows spawn would re-import the unpatched Dataset and bypass ray masks.
    local_loader = do_preload or bool(os.environ.get("ROUND3DSPLAT_CROP_OBB_WORLD"))
    _orig_getitem = Dataset.__getitem__
    _orig_runner_init = st.Runner.__init__
    _orig_dataloader = tud.DataLoader

    def _cached_getitem(self, item):  # noqa: ANN001
        import torch

        cache = getattr(self, "_r3d_image_cache", None)
        if cache is None:
            self._r3d_image_cache = {}
            cache = self._r3d_image_cache
        hit = cache.get(item)
        if hit is not None:
            out = {}
            for k, v in hit.items():
                out[k] = v.clone() if torch.is_tensor(v) else v
            return out
        data = _orig_getitem(self, item)
        # Cache detached tensors; clone on read so train can mutate safely.
        stored = {}
        for k, v in data.items():
            stored[k] = v.detach().clone() if torch.is_tensor(v) else v
        cache[item] = stored
        return data

    Dataset.__getitem__ = _cached_getitem  # type: ignore[method-assign]

    def _dataloader(*args, **kwargs):  # noqa: ANN001
        if local_loader:
            kwargs["num_workers"] = 0
            kwargs["persistent_workers"] = False
        weights = getattr(args[0], "_r3d_weights", None) if args else None
        if weights and min(weights) < max(weights) and kwargs.get("shuffle"):
            kwargs["shuffle"] = False
            kwargs["sampler"] = tud.WeightedRandomSampler(weights, len(weights))
        return _orig_dataloader(*args, **kwargs)

    if local_loader:
        tud.DataLoader = _dataloader  # type: ignore[misc, assignment]

    def _runner_init(self, *args, **kwargs):  # noqa: ANN001
        _orig_runner_init(self, *args, **kwargs)
        if not do_preload:
            return
        try:
            n = len(self.trainset)
            for i in range(n):
                _ = self.trainset[i]
            print(f"[Round3DSplat] preloaded {n} train images into RAM (DataLoader num_workers=0)")
        except Exception as exc:  # noqa: BLE001
            print(f"[Round3DSplat] image preload skipped: {exc}")

    st.Runner.__init__ = _runner_init  # type: ignore[method-assign]

    def uninstall() -> None:
        Dataset.__getitem__ = _orig_getitem  # type: ignore[method-assign]
        st.Runner.__init__ = _orig_runner_init  # type: ignore[method-assign]
        if local_loader:
            tud.DataLoader = _orig_dataloader  # type: ignore[misc, assignment]

    return uninstall


def load_simple_trainer(trainer_path: Path) -> ModuleType:
    """Import ``simple_trainer.py`` as a module (shared object for patches + CLI)."""
    trainer_path = Path(trainer_path).resolve()
    examples_dir = trainer_path.parent
    worker_dir = Path(__file__).resolve().parent
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    if str(worker_dir) not in sys.path:
        sys.path.insert(0, str(worker_dir))

    name = "simple_trainer"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, trainer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load simple_trainer from {trainer_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def invoke_simple_trainer_cli(st: ModuleType, argv: list[str]) -> None:
    """Run the gsplat 1.5.3 ``simple_trainer`` ``__main__`` path on ``st``.

    Uses the already-imported module so ``install_patches`` on ``st.Runner`` stick.
    """
    import tyro
    from gsplat.distributed import cli
    from gsplat.strategy import DefaultStrategy, MCMCStrategy

    Config = st.Config
    configs = {
        "default": (
            "Gaussian splatting training using densification heuristics from the original paper.",
            Config(strategy=DefaultStrategy(verbose=True)),
        ),
        "mcmc": (
            "Gaussian splatting training using densification from the paper "
            "'3D Gaussian Splatting as Markov Chain Monte Carlo'.",
            Config(
                init_opa=0.5,
                init_scale=0.1,
                opacity_reg=0.01,
                scale_reg=0.01,
                strategy=MCMCStrategy(verbose=True),
            ),
        ),
    }
    old_argv = sys.argv
    sys.argv = ["simple_trainer.py", *argv]
    try:
        cfg = tyro.extras.overridable_config_cli(configs)
        cfg.adjust_steps(cfg.steps_scaler)

        # Match v1.5.3 __main__: bind bilagrid symbols onto ``st`` (Runner globals).
        if getattr(cfg, "use_bilateral_grid", False) or getattr(
            cfg, "use_fused_bilagrid", False
        ):
            if getattr(cfg, "use_fused_bilagrid", False):
                cfg.use_bilateral_grid = True
                from fused_bilagrid import (  # type: ignore
                    BilateralGrid,
                    color_correct,
                    slice,
                    total_variation_loss,
                )
            else:
                cfg.use_bilateral_grid = True
                from lib_bilagrid import (  # type: ignore
                    BilateralGrid,
                    color_correct,
                    slice,
                    total_variation_loss,
                )
            st.BilateralGrid = BilateralGrid
            st.color_correct = color_correct
            st.slice = slice
            st.total_variation_loss = total_variation_loss

        if cfg.compression == "png":
            try:
                import plas  # noqa: F401
                import torchpq  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "To use PNG compression, install torchpq and plas "
                    "(see simple_trainer.py)."
                ) from exc

        if cfg.with_ut:
            assert cfg.with_eval3d, "Training with UT requires setting `with_eval3d` flag."

        cli(st.main, cfg, verbose=True)
    finally:
        sys.argv = old_argv


def install_live_preview_patches(st: ModuleType, path: Path) -> Callable[[], None]:
    """Hook SH-0 ``live_preview.ply`` snapshots into ``Runner.train`` cadence."""
    from live_preview import LivePreviewTracker

    tracker = LivePreviewTracker(Path(path))
    _orig_train = st.Runner.train

    def _train(self, *args, **kwargs):  # noqa: ANN001
        cfg = self.cfg
        strategy = cfg.strategy
        orig_post = None

        if hasattr(strategy, "step_post_backward"):
            orig_post = strategy.step_post_backward

            def step_post_backward(*a, **kw):  # noqa: ANN001
                ret = orig_post(*a, **kw)
                step = kw.get("step", a[3] if len(a) > 3 else 0)
                try:
                    step_i = int(step)
                except Exception:  # noqa: BLE001
                    step_i = 0
                tracker.maybe_snapshot(self, step_i)
                return ret

            strategy.step_post_backward = step_post_backward  # type: ignore[method-assign]

        try:
            return _orig_train(self, *args, **kwargs)
        finally:
            if orig_post is not None:
                strategy.step_post_backward = orig_post  # type: ignore[method-assign]

    st.Runner.train = _train  # type: ignore[method-assign]

    def uninstall() -> None:
        st.Runner.train = _orig_train  # type: ignore[method-assign]

    return uninstall


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    trainer = os.environ.get("GSPLAT_SIMPLE_TRAINER", "").strip()
    if trainer:
        trainer_path = Path(trainer).expanduser().resolve()
    else:
        # Bundled portable layout: workers/gsplat/examples/simple_trainer.py
        trainer_path = Path(__file__).resolve().parent / "examples" / "simple_trainer.py"
    if not trainer_path.is_file():
        raise SystemExit(
            "simple_trainer not found — expected workers/gsplat/examples/simple_trainer.py "
            f"or GSPLAT_SIMPLE_TRAINER (tried {trainer_path})"
        )

    st = load_simple_trainer(trainer_path)
    crop = _parse_obb_env()
    # Legacy options apply only to the separate training-space env.
    prune_every = int(os.environ.get("ROUND3DSPLAT_BOX_PRUNE_EVERY", "0") or "0")

    def _env_flag(name: str, default: bool) -> bool:
        raw = (os.environ.get(name) or "").strip().lower()
        if not raw:
            return default
        return raw not in ("0", "false", "no", "off")

    clamp_scales = _env_flag("ROUND3DSPLAT_BOX_CLAMP_SCALES", False)
    prune_sheets = _env_flag("ROUND3DSPLAT_BOX_PRUNE_SHEETS", False)
    composite_bg = _env_flag("ROUND3DSPLAT_BOX_COMPOSITE_BG", False)
    feather_raw = (os.environ.get("ROUND3DSPLAT_BOX_COMPOSITE_FEATHER") or "8").strip()
    try:
        feather_px = float(feather_raw)
    except ValueError:
        feather_px = 8.0
    inset_raw = (os.environ.get("ROUND3DSPLAT_BOX_PHOTO_INSET") or "").strip()
    try:
        photo_inset = float(inset_raw) if inset_raw else 0.88
    except ValueError:
        photo_inset = 0.88
    mask_mode = (os.environ.get("ROUND3DSPLAT_BOX_MASK_MODE") or "hull").strip().lower()
    uninstallers: list[Callable[[], None]] = []
    if os.environ.get("ROUND3DSPLAT_CROP_OBB_WORLD"):
        from live_preview import _parse_crop_obb_world
        from box_training import install_box_training

        world = _parse_crop_obb_world()
        if world is None:
            raise ValueError("Invalid training box. Refusing to train the full scene.")
        uninstallers.append(install_box_training(st, world))
    uninstallers.append(install_train_speed_patches(st))
    # Install live-preview first (inner train wrap) so crop's outer wrap can
    # chain step_post_backward onto the preview hook rather than replace it.
    preview_path = (os.environ.get("ROUND3DSPLAT_LIVE_PREVIEW_PATH") or "").strip()
    preview_on = (os.environ.get("ROUND3DSPLAT_LIVE_PREVIEW") or "1").strip().lower()
    if preview_path and preview_on not in ("0", "false", "no", "off"):
        uninstallers.append(install_live_preview_patches(st, Path(preview_path)))
    if crop is not None:
        uninstallers.append(
            install_patches(
                st,
                prune_every=prune_every,
                crop=crop,
                composite_outside_bg=composite_bg,
                feather_px=feather_px,
                photo_inset=photo_inset,
                mask_mode=mask_mode,
                clamp_scales=clamp_scales,
                prune_sheets=prune_sheets,
            )
        )
    try:
        invoke_simple_trainer_cli(st, argv)
    finally:
        for uninstall in reversed(uninstallers):
            uninstall()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
