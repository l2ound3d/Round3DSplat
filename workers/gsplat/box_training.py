"""Restrict gsplat initialization, camera rays and optimizer updates to one OBB."""

import copy
import math
import json
from pathlib import Path

import numpy as np

from box_constrain import (
    MIN_SEED_POINTS, BoxConstrainError, point_in_obb, rotation_matrix_ypr, transform_obb,
)


def seed_parser(parser, box):
    """Filter before KNN and optimizer allocation. Preserve COLMAP track indices."""
    keep = point_in_obb(parser.points, box)
    count = int(keep.sum())
    if count < MIN_SEED_POINTS:
        raise BoxConstrainError(
            f"Only {count} sparse points in the box. Expand it to include at least "
            f"{MIN_SEED_POINTS} points or capture more overlapping views."
        )
    print(f"[Round3DSplat] Box seeds: {count}/{len(keep)}", flush=True)
    subset = copy.copy(parser)
    subset.points = parser.points[keep]
    subset.points_rgb = parser.points_rgb[keep]
    return subset


def ray_bounds(box, pose, intrinsics, height, width):
    """Intersect forward camera rays with three pairs of box planes.

    Unlike projecting the eight corners this also handles a camera inside
    the box or a face crossing the near plane.
    """
    axes = rotation_matrix_ypr(*box.rotation_deg)
    origin = (pose[:3, 3] - box.center) @ axes
    rays = axes.T @ pose[:3, :3] @ np.linalg.inv(intrinsics)
    y, x = np.ogrid[:height, :width]
    x, y = x.astype(np.float32) + 0.5, y.astype(np.float32) + 0.5
    near = np.zeros((height, width), dtype=np.float32)
    far = np.full_like(near, np.inf)
    for o, half, (a, b, c) in zip(origin, box.size / 2, rays.astype(np.float32)):
        direction = a * x + b * y + c
        parallel = np.abs(direction) < 1e-10
        direction[parallel] = 1
        lo = np.float32(-half - o) / direction
        hi = np.float32(half - o) / direction
        np.maximum(near, np.minimum(lo, hi), out=near, where=~parallel)
        np.minimum(far, np.maximum(lo, hi), out=far, where=~parallel)
        if abs(o) > half:
            far[parallel] = -1
    return near, far


def ray_mask(box, pose, intrinsics, height, width):
    near, far = ray_bounds(box, pose, intrinsics, height, width)
    return far > near


def depth_mask(near, far, points, pose, intrinsics):
    """Use only visible COLMAP tracks. Leave unknown or ambiguous pixels alone."""
    import cv2

    mask = far > near
    h, w = mask.shape
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    camera = camera[camera[:, 2] > 1e-5]
    uvz = camera @ intrinsics.T
    uv = uvz[:, :2] / uvz[:, 2:]
    valid = ((uv >= 0) & (uv < [w, h])).all(axis=1)
    x, y = uv[valid].astype(int).T
    z = camera[valid, 2]
    # Depth is camera Z, since ray_bounds uses unnormalized K^-1 rays.
    # Keep a tolerance at each face for pose and subpixel uncertainty.
    margin = z * 0.005
    outside = (z > far[y, x] + margin) | (z < near[y, x] - margin)
    if outside.sum() < 3 or (~outside).sum() < 10:
        return mask

    def distance(selected):
        grid = np.ones_like(mask, dtype=np.uint8)
        grid[y[selected], x[selected]] = 0
        return cv2.distanceTransform(grid, cv2.DIST_L2, 5)

    radius = np.clip(min(h, w) * 0.018, 3, 24)
    bad = distance(outside)
    reject = (bad < radius) & (bad + 1 < distance(~outside) * 0.8)
    return mask & ~reject


def image_metrics(image, mask):
    """Compare sharpness and clipping within the selected subject only."""
    import cv2

    gray = cv2.cvtColor(image.astype(np.float32, copy=False), cv2.COLOR_RGB2GRAY)
    area = int(mask.sum())
    if not area:
        return dict(pixels=0, sharpness=0., clipped=0.)
    detail = cv2.Laplacian(gray, cv2.CV_32F)[mask]
    values = gray[mask]
    return dict(pixels=area, sharpness=float(detail.var()),
                clipped=float(((values <= 4) | (values >= 251)).mean()))


def training_plan(rows, seeds, cap):
    # Relative outliers only. Preserve unique views, even if they are softer.
    useful = [r for r in rows if r["pixels"] > 0]
    if not useful:
        raise BoxConstrainError("No training view intersects the selection. Check the box.")
    median = np.median([r["sharpness"] for r in useful])
    for row in rows:
        flags = []
        if not row["pixels"]:
            flags.append("outside box")
        elif row["sharpness"] < 0.2 * median:
            flags.append("soft")
        if row["clipped"] > 0.25:
            flags.append("clipping")
        row["flags"] = flags
        row["weight"] = 0 if not row["pixels"] else (0.5 if flags else 1.0)
    # Do not densify a handful of photos into a million independent splats.
    views = sum(r["weight"] for r in rows)
    budget = max(150_000, int(views * 55_000), seeds * 24)
    return min(cap, max(seeds, budget))


def make_constraint(box, means):
    """Return a GPU-only update that also handles replaced/densified parameters."""
    import torch

    center = means.new_tensor(box.center)
    axes = means.new_tensor(rotation_matrix_ypr(*box.rotation_deg))
    half = means.new_tensor(box.size * 0.49999)
    max_log_scale = math.log(box.export_extent_max_scale())

    @torch.no_grad()
    def constrain(params):
        xyz = params["means"]
        local = (xyz - center) @ axes
        # Reflect escapes, including large MCMC jumps, instead of accumulating
        # a planar sheet at each face. Never perturb an already valid point.
        reflected = half - ((local + half).remainder(4 * half) - 2 * half).abs()
        outside = (local.abs() > half).any(dim=1, keepdim=True)
        xyz.copy_(torch.where(outside, reflected @ axes.T + center, xyz))
        params["scales"].clamp_(max=max_log_scale)

    return constrain


def install_box_training(st, world):
    """Install before image caching, inside the live-preview train wrapper."""
    import torch

    create = st.create_splats_with_optimizers
    getitem = st.Dataset.__getitem__
    train = st.Runner.train

    def create_inside(parser, *args, **kwargs):
        if kwargs.get("init_type", "sfm") != "sfm":
            raise BoxConstrainError("Box training requires SfM initialization.")
        box = transform_obb(world, parser.transform)
        return create(seed_parser(parser, box), *args, **kwargs)

    stats = {}

    def masked_image(dataset, index):
        data = getitem(dataset, index)
        box = transform_obb(world, dataset.parser.transform)
        image = data["image"]
        pose, k = data["camtoworld"].numpy(), data["K"].numpy()
        near, far = ray_bounds(box, pose, k, *image.shape[:2])
        parser = dataset.parser
        name = parser.image_names[dataset.indices[index]]
        tracks = parser.point_indices.get(name, [])
        roi = depth_mask(near, far, parser.points[tracks], pose, k)
        rejected = int((far > near).sum() - roi.sum())
        mask = torch.from_numpy(roi)
        if "mask" in data:
            mask &= data["mask"].bool()
        stats[name] = dict(name=name, rejected=rejected,
                           **image_metrics(image.numpy(), mask.numpy()))
        # gsplat masks the raster; mask the reference too for L1 and SSIM.
        data["mask"] = mask
        data["image"] = image.masked_fill(~mask[..., None], 0)
        return data

    def train_inside(runner, *args, **kwargs):
        box = transform_obb(world, runner.parser.transform)
        constrain = make_constraint(box, runner.splats["means"])
        constrain(runner.splats)
        strategy = runner.cfg.strategy
        ds = runner.trainset
        for i in range(len(ds)):
            if ds.parser.image_names[ds.indices[i]] not in stats:
                ds[i]
        rows = [stats[ds.parser.image_names[i]] for i in ds.indices]
        cap = training_plan(rows, len(runner.splats["means"]), getattr(strategy, "cap_max", 0))
        if cap:
            strategy.cap_max = cap
        ds._r3d_weights = [r["weight"] for r in rows]
        rejected = sum(r["rejected"] for r in rows)
        report = dict(views=rows, rejected=rejected, cap=cap)
        Path(runner.cfg.result_dir, "capture_quality.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Round3DSplat] Depth excluded {rejected} pixels, "
              f"{sum(bool(r['flags']) for r in rows)}/{len(rows)} views flagged, "
              f"cap {cap or 'strategy default'}", flush=True)
        post = strategy.step_post_backward

        def post_inside(*a, **kw):
            result = post(*a, **kw)
            constrain(runner.splats)
            return result

        strategy.step_post_backward = post_inside
        try:
            return train(runner, *args, **kwargs)
        finally:
            strategy.step_post_backward = post

    st.create_splats_with_optimizers = create_inside
    st.Dataset.__getitem__ = masked_image
    st.Runner.train = train_inside

    def uninstall():
        st.create_splats_with_optimizers = create
        st.Dataset.__getitem__ = getitem
        st.Runner.train = train

    return uninstall
