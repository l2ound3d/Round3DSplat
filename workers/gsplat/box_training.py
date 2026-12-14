"""Restrict gsplat initialization, camera rays and optimizer updates to one OBB."""

import copy
import math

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


def ray_mask(box, pose, intrinsics, height, width):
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
    return far > near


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

    def masked_image(dataset, index):
        data = getitem(dataset, index)
        box = transform_obb(world, dataset.parser.transform)
        image = data["image"]
        mask = torch.from_numpy(ray_mask(
            box, data["camtoworld"].numpy(), data["K"].numpy(), *image.shape[:2]
        ))
        if "mask" in data:
            mask &= data["mask"].bool()
        # gsplat masks the raster; mask the reference too for L1 and SSIM.
        data["mask"] = mask
        data["image"] = image.masked_fill(~mask[..., None], 0)
        return data

    def train_inside(runner, *args, **kwargs):
        box = transform_obb(world, runner.parser.transform)
        constrain = make_constraint(box, runner.splats["means"])
        constrain(runner.splats)
        strategy = runner.cfg.strategy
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
