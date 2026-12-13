"""Box-constrained gsplat helpers (seed filter, OBB/AABB→2D masks, PLY prune).

Lives under workers/gsplat so we never mutate the upstream gsplat venv/examples.

Euler convention (matches Rust ``splat_core::crop``):
  rotation_deg = [yaw, pitch, roll] in degrees
  R = Ry(yaw) @ Rx(pitch) @ Rz(roll)   # column vectors: p_world = R @ p_local + c
  containment: abs(R.T @ (p - c)) <= size/2
  rotation [0,0,0] == AABB from center ± size/2
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MIN_SEED_POINTS = 10

# Match Rust ``splat_core::crop::EXTENT_MAX_SCALE_FRAC`` (mid-train prune).
EXTENT_MAX_SCALE_FRAC = 0.08
# Mid-train floater guard (means that sit outside by >3σ·scale).
EXTENT_SIGMA_PAST_OBB = 3.0
# Isolated export (Option 1): train uncropped; prune at export only.
# Locked to Fountain-P11 **T_bal** (user pick): inset 0.80, σ 3.5, aniso 5,
# max-scale frac 0.018, opacity ≥ 0.03, boundary scale 8 / face 0.10.
# No color / lateral subject culls (those hollowed ~20k). Mid-train sheet kills
# and photometric composites stay OFF by default.
EXPORT_EXTENT_SIGMA = 3.5
# Export-only max linear scale vs (inset) OBB.
EXPORT_EXTENT_MAX_SCALE_FRAC = 0.018
# Reject needle/sheet anisotropies that paint white-wall curtains.
EXPORT_MAX_ANISOTROPY = 5.0
# Uniform OBB shrink about center (deep ≤0.70 hollowed; 0.85 left peripheral haze).
EXPORT_CROP_INSET = 0.80
# Reject if distance-to-face < margin * max_scale (boundary scale cull).
EXPORT_BOUNDARY_SCALE_MARGIN = 8.0
# Absolute face keep-out (world units) for wall-hugging sheets.
EXPORT_BOUNDARY_FACE_MARGIN = 0.10
# Dilate seed / background prune box so sky can be absorbed outside the tight crop.
SEED_DILATE_FACTOR = 3.0
# Photometric / composite OBB shrink about center (seeds/export keep full crop).
# Mid of 0.85–0.9 — pulls wall-edge pixels out of the loss ROI.
PHOTO_OBB_INSET = 0.88
# Opacity floor for isolated export (T_bal).
DEFAULT_EXPORT_MIN_OPACITY = 0.03


class BoxConstrainError(RuntimeError):
    """Raised when crop box filtering cannot proceed."""


@dataclass(frozen=True)
class CropBox:
    """Oriented crop box (center, full size, yaw/pitch/roll degrees)."""

    center: np.ndarray
    size: np.ndarray
    rotation_deg: np.ndarray

    @staticmethod
    def from_aabb(amin: np.ndarray, amax: np.ndarray) -> "CropBox":
        lo = np.minimum(np.asarray(amin, dtype=np.float32), np.asarray(amax, dtype=np.float32))
        hi = np.maximum(np.asarray(amin, dtype=np.float32), np.asarray(amax, dtype=np.float32))
        return CropBox(
            center=((lo + hi) * 0.5).astype(np.float32),
            size=(hi - lo).astype(np.float32),
            rotation_deg=np.zeros(3, dtype=np.float32),
        )

    def to_flat9(self) -> list[float]:
        c, s, r = self.center, self.size, self.rotation_deg
        return [
            float(c[0]),
            float(c[1]),
            float(c[2]),
            float(s[0]),
            float(s[1]),
            float(s[2]),
            float(r[0]),
            float(r[1]),
            float(r[2]),
        ]

    def min_extent(self) -> float:
        return float(max(np.min(np.abs(self.size.astype(np.float64))), 1e-6))

    def extent_max_scale(self, frac: float | None = None) -> float:
        """Linear scale ceiling: ``frac * min(sx,sy,sz)`` (default mid-train 0.08)."""
        f = EXTENT_MAX_SCALE_FRAC if frac is None else float(frac)
        return float(f * self.min_extent())

    def export_extent_max_scale(self) -> float:
        """Tighter export ceiling — kills in-box white-sheet giants."""
        return self.extent_max_scale(EXPORT_EXTENT_MAX_SCALE_FRAC)

    def dilated(self, factor: float = SEED_DILATE_FACTOR) -> "CropBox":
        """Uniformly scale full extents about the same center / rotation."""
        f = float(factor)
        return CropBox(
            center=self.center.astype(np.float32).copy(),
            size=(np.abs(self.size.astype(np.float32)) * f).astype(np.float32),
            rotation_deg=self.rotation_deg.astype(np.float32).copy(),
        )


def rotation_matrix_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """R = Ry(yaw) @ Rx(pitch) @ Rz(roll); identical to Rust ``rotation_matrix_ypr``."""
    y, p, r = map(np.deg2rad, (float(yaw_deg), float(pitch_deg), float(roll_deg)))
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    ry = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.asarray([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    rz = np.asarray([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return ry @ rx @ rz


def parse_crop_aabb(config: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (min3, max3) float32 arrays, or None when crop AABB is unset."""
    if not config:
        return None
    raw = config.get("crop_aabb")
    if raw is None:
        return None
    if isinstance(raw, dict):
        amin = np.asarray(raw.get("min"), dtype=np.float32).reshape(3)
        amax = np.asarray(raw.get("max"), dtype=np.float32).reshape(3)
    elif isinstance(raw, (list, tuple)) and len(raw) == 6:
        flat = np.asarray(raw, dtype=np.float32)
        amin, amax = flat[:3], flat[3:]
    else:
        raise BoxConstrainError(f"invalid crop_aabb: {raw!r}")
    lo = np.minimum(amin, amax)
    hi = np.maximum(amin, amax)
    return lo, hi


def parse_crop_obb(config: dict[str, Any] | None) -> CropBox | None:
    """Parse ``crop_obb`` dict or 9-float list; None when unset."""
    if not config:
        return None
    raw = config.get("crop_obb")
    if raw is None:
        return None
    if isinstance(raw, dict):
        center = np.asarray(raw.get("center"), dtype=np.float32).reshape(3)
        size = np.abs(np.asarray(raw.get("size"), dtype=np.float32).reshape(3))
        rot = np.asarray(raw.get("rotation_deg", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(3)
        return CropBox(center=center, size=size, rotation_deg=rot)
    if isinstance(raw, (list, tuple)) and len(raw) == 9:
        flat = np.asarray(raw, dtype=np.float32)
        return CropBox(
            center=flat[:3].copy(),
            size=np.abs(flat[3:6]),
            rotation_deg=flat[6:9].copy(),
        )
    raise BoxConstrainError(f"invalid crop_obb: {raw!r}")


def parse_crop_box(config: dict[str, Any] | None) -> CropBox | None:
    """Prefer ``crop_obb``; fall back to zero-rotation box from ``crop_aabb``."""
    obb = parse_crop_obb(config)
    if obb is not None:
        return obb
    aabb = parse_crop_aabb(config)
    if aabb is None:
        return None
    return CropBox.from_aabb(aabb[0], aabb[1])


def aabb_corners(amin: np.ndarray, amax: np.ndarray) -> np.ndarray:
    """Eight AABB corners as (8, 3)."""
    return CropBox.from_aabb(amin, amax).corners()


def obb_corners(box: CropBox) -> np.ndarray:
    """Eight OBB corners as (8, 3) float64."""
    return box.corners()


# Attach corners helper on CropBox without a circular import.
def _crop_box_corners(self: CropBox) -> np.ndarray:
    r = rotation_matrix_ypr(
        float(self.rotation_deg[0]),
        float(self.rotation_deg[1]),
        float(self.rotation_deg[2]),
    )
    h = np.abs(self.size.astype(np.float64)) * 0.5
    locals_ = np.asarray(
        [
            [-h[0], -h[1], -h[2]],
            [h[0], -h[1], -h[2]],
            [h[0], h[1], -h[2]],
            [-h[0], h[1], -h[2]],
            [-h[0], -h[1], h[2]],
            [h[0], -h[1], h[2]],
            [h[0], h[1], h[2]],
            [-h[0], h[1], h[2]],
        ],
        dtype=np.float64,
    )
    return (locals_ @ r.T) + self.center.astype(np.float64)


CropBox.corners = _crop_box_corners  # type: ignore[attr-defined]


def point_in_aabb(points: np.ndarray, amin: np.ndarray, amax: np.ndarray) -> np.ndarray:
    """Boolean mask for points inside inclusive AABB."""
    return point_in_obb(points, CropBox.from_aabb(amin, amax))


def point_in_obb(points: np.ndarray, box: CropBox) -> np.ndarray:
    """Boolean mask: ``abs(R^T (p - c)) <= size/2`` (inclusive)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    r = rotation_matrix_ypr(
        float(box.rotation_deg[0]),
        float(box.rotation_deg[1]),
        float(box.rotation_deg[2]),
    )
    d = pts - box.center.astype(np.float64)
    local = d @ r  # (R^T d)^T == d^T R  → rows are R^T d
    half = np.abs(box.size.astype(np.float64)) * 0.5
    return np.all(np.abs(local) <= half + 1e-7, axis=1)


def filter_points3d_txt(
    path: Path,
    amin: np.ndarray,
    amax: np.ndarray | None = None,
    *,
    crop: CropBox | None = None,
    min_kept: int = MIN_SEED_POINTS,
) -> tuple[int, int]:
    """Rewrite ``points3D.txt`` keeping only points inside the crop box.

    Pass either ``(amin, amax)`` AABB args or ``crop=CropBox``.
    Returns ``(kept, total)``. Raises if ``kept < min_kept``.
    """
    if crop is None:
        if amax is None:
            raise TypeError("filter_points3d_txt requires amin/amax or crop=")
        crop = CropBox.from_aabb(amin, amax)
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    header: list[str] = []
    kept_lines: list[str] = []
    total = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            header.append(line)
            continue
        parts = stripped.split()
        if len(parts) < 4:
            continue
        total += 1
        xyz = np.asarray([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float32)
        if point_in_obb(xyz, crop)[0]:
            kept_lines.append(line)
    kept = len(kept_lines)
    if kept < min_kept:
        raise BoxConstrainError(
            f"crop box kept {kept} seed points (< {min_kept}) from {path}"
        )
    out = "\n".join(header + kept_lines)
    if out and not out.endswith("\n"):
        out += "\n"
    path.write_text(out, encoding="utf-8")
    return kept, total


def project_points_cam(
    points_world: np.ndarray,
    w2c: np.ndarray,
    k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points with world-to-camera ``w2c`` (4x4) and intrinsics ``K``.

    Returns ``(uv, z)`` where ``uv`` is (N, 2) and ``z`` is camera-forward depth (N,).
    """
    pts = np.asarray(points_world, dtype=np.float64)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    homo = np.concatenate([pts, ones], axis=1)  # (N, 4)
    cam = (w2c @ homo.T).T  # (N, 4)
    xyz = cam[:, :3]
    z = xyz[:, 2]
    # Avoid divide-by-zero for points at/near the camera plane.
    z_safe = np.where(np.abs(z) < 1e-8, np.copysign(1e-8, z + 1e-12), z)
    uvw = (k @ xyz.T).T
    uv = uvw[:, :2] / z_safe[:, None]
    return uv, z


def aabb_mask_from_corners(
    corners_uv: np.ndarray,
    depths: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Fill a boolean HxW mask from projected AABB/OBB corners.

    - All corners behind the camera (look-away): all-False mask.
    - Near-plane straddle: ROI from **in-front** corners only (never all-True —
      a full-image True mask forced sky into the box loss and grew giant streaks).
    - Otherwise: axis-aligned ROI from in-front projected corners.
    """
    h, w = int(height), int(width)
    front = np.asarray(depths) > 1e-4
    n_front = int(np.count_nonzero(front))
    if n_front == 0:
        return np.zeros((h, w), dtype=bool)
    pts = np.asarray(corners_uv)[front]
    if pts.shape[0] < 1:
        return np.zeros((h, w), dtype=bool)
    # Clip to a generous margin so partial visibility still yields a usable ROI.
    xs = np.clip(pts[:, 0], -w, 2 * w)
    ys = np.clip(pts[:, 1], -h, 2 * h)
    x0 = int(np.floor(xs.min()))
    x1 = int(np.ceil(xs.max()))
    y0 = int(np.floor(ys.min()))
    y1 = int(np.ceil(ys.max()))
    x0 = max(0, min(w - 1, x0))
    x1 = max(0, min(w, x1 + 1))
    y0 = max(0, min(h - 1, y0))
    y1 = max(0, min(h, y1 + 1))
    mask = np.zeros((h, w), dtype=bool)
    if x1 <= x0 or y1 <= y0:
        return mask
    mask[y0:y1, x0:x1] = True
    return mask


def _convex_hull_2d(points_xy: np.ndarray) -> np.ndarray:
    """Monotone-chain convex hull. ``points_xy`` (N,2) → hull vertices CCW (K,2)."""
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return pts
    # Unique rows (lex sort then collapse).
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]
    uniq = np.ones(len(pts), dtype=bool)
    uniq[1:] = np.any(pts[1:] != pts[:-1], axis=1)
    pts = pts[uniq]
    if pts.shape[0] <= 2:
        return pts.copy()

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64)


def _fill_convex_hull(
    hull_xy: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Rasterize a CCW convex polygon into an HxW bool mask (clip to frame)."""
    h, w = int(height), int(width)
    mask = np.zeros((h, w), dtype=bool)
    hull = np.asarray(hull_xy, dtype=np.float64).reshape(-1, 2)
    if hull.shape[0] < 3:
        return mask
    xs = np.clip(hull[:, 0], -w, 2 * w)
    ys = np.clip(hull[:, 1], -h, 2 * h)
    x0 = int(max(0, np.floor(xs.min())))
    x1 = int(min(w, np.ceil(xs.max()) + 1))
    y0 = int(max(0, np.floor(ys.min())))
    y1 = int(min(h, np.ceil(ys.max()) + 1))
    if x1 <= x0 or y1 <= y0:
        return mask
    yy, xx = np.mgrid[y0:y1, x0:x1]
    # Point-in-convex: all edge cross products share a sign (CCW → >= 0).
    inside = np.ones(yy.shape, dtype=bool)
    n = hull.shape[0]
    for i in range(n):
        a = hull[i]
        b = hull[(i + 1) % n]
        cross = (b[0] - a[0]) * (yy.astype(np.float64) - a[1]) - (b[1] - a[1]) * (
            xx.astype(np.float64) - a[0]
        )
        inside &= cross >= -1e-6
    mask[y0:y1, x0:x1] = inside
    return mask


def hull_mask_from_corners(
    corners_uv: np.ndarray,
    depths: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Fill HxW mask from the **convex hull** of in-front projected OBB corners.

    Tighter than :func:`aabb_mask_from_corners` — excludes corner triangles of the
    AABB that often cover white-wall pixels and reward edge sheets. Look-away /
    degenerate hulls fall back to the AABB ROI (or empty).
    """
    h, w = int(height), int(width)
    front = np.asarray(depths) > 1e-4
    if int(np.count_nonzero(front)) == 0:
        return np.zeros((h, w), dtype=bool)
    pts = np.asarray(corners_uv, dtype=np.float64)[front]
    if pts.shape[0] < 1:
        return np.zeros((h, w), dtype=bool)
    if pts.shape[0] < 3:
        return aabb_mask_from_corners(corners_uv, depths, width, height)
    hull = _convex_hull_2d(pts)
    if hull.shape[0] < 3:
        return aabb_mask_from_corners(corners_uv, depths, width, height)
    return _fill_convex_hull(hull, width, height)


def soft_inbox_weight(
    mask: np.ndarray,
    feather_px: float = 8.0,
) -> np.ndarray:
    """Float HxW weight in ``[0, 1]``: 1 deep inside ROI, 0 outside, ramp at edge.

    Outside is hard-zero so out-of-box background pixels never supervise the loss.
    A small inward feather avoids a harsh crop edge. Pure numpy (no SciPy/cv2).
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"soft_inbox_weight expects HxW mask, got shape {m.shape}")
    if feather_px <= 0:
        return m.astype(np.float32)
    # Iterated 3×3 erosion count ≈ Chebyshev distance-to-boundary in pixels.
    inside = m.copy()
    dist = np.zeros(m.shape, dtype=np.float32)
    steps = int(min(max(np.ceil(float(feather_px)), 1.0), 64))
    h, w = m.shape
    for i in range(steps):
        if not inside.any():
            break
        dist[inside] = float(i + 1)
        padded = np.pad(inside, 1, mode="constant", constant_values=False)
        eroded = np.ones_like(inside)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                eroded &= padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        inside = eroded
    weight = np.zeros(m.shape, dtype=np.float32)
    weight[m] = np.clip(dist[m] / float(feather_px), 0.0, 1.0)
    return weight


def composite_image_outside_mask(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    bg_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
    feather_px: float = 8.0,
) -> np.ndarray:
    """Composite ``image`` toward ``bg_rgb`` outside the (soft) ROI mask.

    ``image`` is HxWx3 float (0–255 or 0–1 — bg should match the same scale).
    Used on train GT so in-box Gaussians are not rewarded for painting
    out-of-box curtains; render is left untouched so sheets that still spill
    outside pay L1/SSIM against the fixed background.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got shape {img.shape}")
    weight = soft_inbox_weight(mask, feather_px=feather_px)[..., None]
    bg = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    return img * weight + bg * (1.0 - weight)


def build_aabb_image_masks(
    image_names: list[str],
    w2c_mats: list[np.ndarray],
    Ks: list[np.ndarray],
    sizes: list[tuple[int, int]],
    amin: np.ndarray,
    amax: np.ndarray,
) -> dict[str, np.ndarray]:
    """Map image name → HxW bool mask from projected AABB corners."""
    return build_obb_image_masks(
        image_names, w2c_mats, Ks, sizes, CropBox.from_aabb(amin, amax)
    )


def build_obb_image_masks(
    image_names: list[str],
    w2c_mats: list[np.ndarray],
    Ks: list[np.ndarray],
    sizes: list[tuple[int, int]],
    crop: CropBox,
) -> dict[str, np.ndarray]:
    """Map image name → HxW bool mask from projected OBB corners."""
    corners = crop.corners()
    out: dict[str, np.ndarray] = {}
    for name, w2c, k, (width, height) in zip(image_names, w2c_mats, Ks, sizes):
        uv, z = project_points_cam(corners, w2c, k)
        out[name] = aabb_mask_from_corners(uv, z, width, height)
    return out


def gaussian_passes_extent_crop(
    xyz: np.ndarray,
    crop: CropBox,
    *,
    scale_linear: np.ndarray | None = None,
    max_scale: float | None = None,
    extent_sigma: float = EXPORT_EXTENT_SIGMA,
    max_anisotropy: float | None = EXPORT_MAX_ANISOTROPY,
    boundary_scale_margin: float | None = EXPORT_BOUNDARY_SCALE_MARGIN,
    boundary_face_margin: float | None = EXPORT_BOUNDARY_FACE_MARGIN,
) -> bool:
    """Keep Gaussian if inside ``crop`` and not a giant / σ-extent / sheet floater.

    ``extent_sigma`` (default 3) rejects Gaussians whose per-axis
    ``|local| + sigma * scale`` exceeds the OBB half-extent. ``max_anisotropy``
    strips needle/sheet Gaussians. ``boundary_scale_margin`` culls means whose
    distance-to-face is smaller than ``margin * max_scale``.
    ``boundary_face_margin`` is an absolute world-unit keep-out from each face
    (kills wall-hugging vertical curtains regardless of scale).
    """
    if not bool(point_in_obb(xyz, crop)[0]):
        return False
    limit = float(crop.export_extent_max_scale() if max_scale is None else max_scale)
    if scale_linear is None:
        return True
    s = np.asarray(scale_linear, dtype=np.float64).reshape(-1)
    if s.size < 3:
        s = np.resize(s, 3)
    s3 = np.abs(s[:3])
    m = float(np.max(s3)) if s3.size else 0.0
    if m > limit:
        return False
    if max_anisotropy is not None and m > 1e-8:
        amin = float(np.min(s3))
        if amin <= 1e-12 or (m / amin) > float(max_anisotropy):
            return False
    r = rotation_matrix_ypr(
        float(crop.rotation_deg[0]),
        float(crop.rotation_deg[1]),
        float(crop.rotation_deg[2]),
    )
    d = np.asarray(xyz, dtype=np.float64).reshape(3) - crop.center.astype(np.float64)
    local = d @ r
    half = np.abs(crop.size.astype(np.float64)) * 0.5
    sigma = float(extent_sigma)
    # 3σ containment: ellipsoid must stay inside the OBB.
    if np.any(np.abs(local) + sigma * s3 > half + 1e-9):
        return False
    min_face = float(np.min(half - np.abs(local)))
    if boundary_scale_margin is not None and m > 1e-8:
        if min_face < float(boundary_scale_margin) * m:
            return False
    if boundary_face_margin is not None and min_face < float(boundary_face_margin):
        return False
    return True


def gaussians_pass_extent_crop_mask(
    xyz: np.ndarray,
    crop: CropBox,
    *,
    scales_linear: np.ndarray | None = None,
    max_scale: float | None = None,
    extent_sigma: float = EXPORT_EXTENT_SIGMA,
    max_anisotropy: float | None = EXPORT_MAX_ANISOTROPY,
    boundary_scale_margin: float | None = EXPORT_BOUNDARY_SCALE_MARGIN,
    boundary_face_margin: float | None = EXPORT_BOUNDARY_FACE_MARGIN,
) -> np.ndarray:
    """Vectorized :func:`gaussian_passes_extent_crop` → bool mask ``(N,)``."""
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    n = pts.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    inside = point_in_obb(pts, crop)
    if scales_linear is None:
        return inside
    scales = np.asarray(scales_linear, dtype=np.float64).reshape(n, -1)
    if scales.shape[1] < 3:
        pad = np.zeros((n, 3), dtype=np.float64)
        pad[:, : scales.shape[1]] = scales
        scales = pad
    else:
        scales = np.abs(scales[:, :3])
    limit = float(crop.export_extent_max_scale() if max_scale is None else max_scale)
    max_s = np.max(scales, axis=1)
    min_s = np.min(scales, axis=1)
    ok_scale = max_s <= limit
    if max_anisotropy is None:
        ok_aniso = np.ones(n, dtype=bool)
    else:
        ok_aniso = (min_s > 1e-12) & ((max_s / np.maximum(min_s, 1e-12)) <= float(max_anisotropy))
        ok_aniso |= max_s <= 1e-8
    r = rotation_matrix_ypr(
        float(crop.rotation_deg[0]),
        float(crop.rotation_deg[1]),
        float(crop.rotation_deg[2]),
    )
    local = (pts - crop.center.astype(np.float64)) @ r
    half = np.abs(crop.size.astype(np.float64)) * 0.5
    sigma = float(extent_sigma)
    ok_extent = np.all(np.abs(local) + sigma * scales <= half + 1e-9, axis=1)
    min_face = np.min(half - np.abs(local), axis=1)
    if boundary_scale_margin is None:
        ok_boundary = np.ones(n, dtype=bool)
    else:
        ok_boundary = min_face >= (float(boundary_scale_margin) * max_s)
        ok_boundary |= max_s <= 1e-8
    if boundary_face_margin is None:
        ok_face = np.ones(n, dtype=bool)
    else:
        ok_face = min_face >= float(boundary_face_margin)
    return inside & ok_scale & ok_aniso & ok_extent & ok_boundary & ok_face


def filter_ply_positions_ascii_or_binary(
    src: Path,
    dst: Path,
    amin: np.ndarray | None = None,
    amax: np.ndarray | None = None,
    *,
    crop: CropBox | None = None,
    max_scale: float | None = None,
    reject_giant_scales: bool = True,
    min_opacity: float | None = None,
    extent_sigma: float | None = None,
    crop_inset: float | None = None,
    max_anisotropy: float | None = None,
    boundary_scale_margin: float | None = None,
    boundary_face_margin: float | None = None,
) -> tuple[int, int]:
    """Filter a 3DGS PLY by XYZ (+ optional extent max-scale / opacity), writing ``dst``.

    Returns ``(kept, total)``. Pass ``(amin, amax)`` or ``crop=CropBox``.
    When ``scale_0..2`` (log) properties exist and ``reject_giant_scales``,
    Gaussians with ``max(exp(scale)) > EXPORT_EXTENT_MAX_SCALE_FRAC * min_box_dim``
    are dropped, extreme anisotropy (sheets/needles) is stripped, and
    Gaussians whose ``extent_sigma``·σ ellipsoid extends past the OBB are stripped
    (default 3σ), and means closer to a face than
    ``EXPORT_BOUNDARY_SCALE_MARGIN * max_scale`` are culled (edge curtains).
    ``crop_inset`` (default 0.90) uniformly shrinks the export OBB; absolute
    ``EXPORT_BOUNDARY_FACE_MARGIN`` keep-out strips wall-hugging curtains.
    When ``min_opacity`` is set and an ``opacity`` (logit) property exists,
    Gaussians with ``sigmoid(opacity) < min_opacity`` are dropped.
    Pass ``crop=None`` with no amin/amax to opacity-prune only (full scene).

    ``None`` kwargs resolve to the current module export constants at call time
    (not frozen defaults), so callers can tune without reload.
    """
    if min_opacity is None:
        min_opacity = DEFAULT_EXPORT_MIN_OPACITY
    if extent_sigma is None:
        extent_sigma = EXPORT_EXTENT_SIGMA
    if crop_inset is None:
        crop_inset = EXPORT_CROP_INSET
    if max_anisotropy is None:
        max_anisotropy = EXPORT_MAX_ANISOTROPY
    if boundary_scale_margin is None:
        boundary_scale_margin = EXPORT_BOUNDARY_SCALE_MARGIN
    if boundary_face_margin is None:
        boundary_face_margin = EXPORT_BOUNDARY_FACE_MARGIN

    crop_filter = crop
    if crop_filter is None and amin is not None and amax is not None:
        crop_filter = CropBox.from_aabb(amin, amax)
    if crop_filter is not None and crop_inset is not None and float(crop_inset) > 0:
        crop_filter = crop_filter.dilated(float(crop_inset))
    scale_limit = (
        None
        if (not reject_giant_scales or crop_filter is None)
        else float(crop_filter.export_extent_max_scale() if max_scale is None else max_scale)
    )
    opacity_floor = None if min_opacity is None or float(min_opacity) <= 0 else float(min_opacity)
    sigma = float(extent_sigma)
    aniso = max_anisotropy
    bscale = boundary_scale_margin
    bface = boundary_face_margin
    raw = Path(src).read_bytes()
    header_end = raw.find(b"end_header\n")
    if header_end < 0:
        header_end = raw.find(b"end_header\r\n")
        if header_end < 0:
            raise BoxConstrainError(f"PLY missing end_header: {src}")
        header_bytes = raw[: header_end + len(b"end_header\r\n")]
    else:
        header_bytes = raw[: header_end + len(b"end_header\n")]
    header = header_bytes.decode("ascii", errors="replace")
    lines = header.splitlines()
    fmt = "ascii"
    n_vertex = 0
    props: list[tuple[str, str]] = []
    for line in lines:
        if line.startswith("format "):
            fmt = line.split()[1]
        elif line.startswith("element vertex"):
            n_vertex = int(line.split()[-1])
        elif line.startswith("property "):
            parts = line.split()
            props.append((parts[1], parts[2]))

    def prop_index(name: str) -> int | None:
        for i, (_t, n) in enumerate(props):
            if n == name:
                return i
        return None

    def require_prop(name: str) -> int:
        idx = prop_index(name)
        if idx is None:
            raise BoxConstrainError(f"PLY missing property {name}")
        return idx

    ix, iy, iz = require_prop("x"), require_prop("y"), require_prop("z")
    is0, is1, is2 = prop_index("scale_0"), prop_index("scale_1"), prop_index("scale_2")
    iop = prop_index("opacity")
    has_scales = None not in (is0, is1, is2) and scale_limit is not None
    body = raw[len(header_bytes) :]

    kept_records: list[bytes] = []
    total = n_vertex

    def keep_vertex(
        xyz: np.ndarray,
        scales_log: np.ndarray | None,
        opacity_logit: float | None,
    ) -> bool:
        if opacity_floor is not None and opacity_logit is not None:
            # opacity PLY channel is a logit in gsplat exports.
            opa = 1.0 / (1.0 + np.exp(-float(opacity_logit)))
            if opa < opacity_floor:
                return False
        if crop_filter is None:
            return True
        if scales_log is None or scale_limit is None:
            return bool(point_in_obb(xyz, crop_filter)[0])
        lin = np.exp(scales_log.astype(np.float64))
        return gaussian_passes_extent_crop(
            xyz,
            crop_filter,
            scale_linear=lin,
            max_scale=scale_limit,
            extent_sigma=sigma,
            max_anisotropy=aniso,
            boundary_scale_margin=bscale,
            boundary_face_margin=bface,
        )

    if fmt == "ascii":
        text = body.decode("utf-8", errors="replace")
        for line in text.splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < len(props):
                continue
            xyz = np.asarray(
                [float(parts[ix]), float(parts[iy]), float(parts[iz])],
                dtype=np.float32,
            )
            scales_log = None
            if has_scales:
                scales_log = np.asarray(
                    [float(parts[is0]), float(parts[is1]), float(parts[is2])],
                    dtype=np.float32,
                )
            opacity_logit = float(parts[iop]) if iop is not None else None
            if keep_vertex(xyz, scales_log, opacity_logit):
                kept_records.append((line + "\n").encode("utf-8"))
        new_header = []
        for line in lines:
            if line.startswith("element vertex"):
                new_header.append(f"element vertex {len(kept_records)}")
            else:
                new_header.append(line)
        out = ("\n".join(new_header) + "\n").encode("ascii") + b"".join(kept_records)
        Path(dst).write_bytes(out)
        return len(kept_records), total

    if fmt != "binary_little_endian":
        raise BoxConstrainError(f"unsupported PLY format {fmt}")

    sizes = {
        "float": 4,
        "float32": 4,
        "double": 8,
        "float64": 8,
        "uchar": 1,
        "uint8": 1,
        "char": 1,
        "int": 4,
        "int32": 4,
        "uint": 4,
        "uint32": 4,
        "short": 2,
        "ushort": 2,
    }
    stride = 0
    offsets: list[int] = []
    for t, _n in props:
        offsets.append(stride)
        stride += sizes.get(t, 4)

    # Vectorized path when all relevant props are float32 (gsplat export).
    float_props = all(props[i][0] in ("float", "float32") for i in (ix, iy, iz))
    if float_props and n_vertex > 0 and len(body) >= n_vertex * stride:
        raw_f = np.frombuffer(body, dtype="<f4", count=n_vertex * (stride // 4))
        mat = raw_f.reshape(n_vertex, stride // 4)
        xyz = np.stack([mat[:, offsets[ix] // 4], mat[:, offsets[iy] // 4], mat[:, offsets[iz] // 4]], axis=1)
        keep = np.ones(n_vertex, dtype=bool)
        if opacity_floor is not None and iop is not None and props[iop][0] in ("float", "float32"):
            opa = 1.0 / (1.0 + np.exp(-mat[:, offsets[iop] // 4].astype(np.float64)))
            keep &= opa >= opacity_floor
        if crop_filter is not None:
            if has_scales and scale_limit is not None and all(
                props[i][0] in ("float", "float32") for i in (is0, is1, is2)
            ):
                scales_log = np.stack(
                    [
                        mat[:, offsets[is0] // 4],
                        mat[:, offsets[is1] // 4],
                        mat[:, offsets[is2] // 4],
                    ],
                    axis=1,
                )
                scales_lin = np.exp(scales_log.astype(np.float64))
                keep &= gaussians_pass_extent_crop_mask(
                    xyz,
                    crop_filter,
                    scales_linear=scales_lin,
                    max_scale=scale_limit,
                    extent_sigma=sigma,
                    max_anisotropy=aniso,
                    boundary_scale_margin=bscale,
                    boundary_face_margin=bface,
                )
            else:
                keep &= point_in_obb(xyz, crop_filter)
        kept_idx = np.nonzero(keep)[0]
        kept_records = [body[i * stride : (i + 1) * stride] for i in kept_idx]
    else:
        def read_f32(record: bytes, prop_i: int) -> float:
            t = props[prop_i][0]
            off = offsets[prop_i]
            if t in ("float", "float32"):
                return struct.unpack_from("<f", record, off)[0]
            if t in ("double", "float64"):
                return float(struct.unpack_from("<d", record, off)[0])
            raise BoxConstrainError(f"unsupported xyz type {t}")

        for i in range(n_vertex):
            rec = body[i * stride : (i + 1) * stride]
            if len(rec) < stride:
                break
            xyz = np.asarray(
                [read_f32(rec, ix), read_f32(rec, iy), read_f32(rec, iz)],
                dtype=np.float32,
            )
            scales_log = None
            if has_scales:
                scales_log = np.asarray(
                    [read_f32(rec, is0), read_f32(rec, is1), read_f32(rec, is2)],
                    dtype=np.float32,
                )
            opacity_logit = read_f32(rec, iop) if iop is not None else None
            if keep_vertex(xyz, scales_log, opacity_logit):
                kept_records.append(rec)

    new_header = []
    for line in lines:
        if line.startswith("element vertex"):
            new_header.append(f"element vertex {len(kept_records)}")
        else:
            new_header.append(line)
    out = ("\n".join(new_header) + "\n").encode("ascii") + b"".join(kept_records)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_bytes(out)
    return len(kept_records), total


def apply_seed_filter(
    data_dir: Path,
    amin: np.ndarray | None = None,
    amax: np.ndarray | None = None,
    *,
    crop: CropBox | None = None,
    dilate: float = SEED_DILATE_FACTOR,
) -> tuple[int, int]:
    """Filter ``sparse/0/points3D.txt`` by a **dilated** crop box (sky seeds).

    ``dilate=1`` keeps the tight box; default ``3`` expands full extents ~3× so
    background Gaussians can absorb sky during train-in-box.
    """
    if crop is None:
        if amin is None or amax is None:
            raise TypeError("apply_seed_filter requires amin/amax or crop=")
        crop = CropBox.from_aabb(amin, amax)
    seed_crop = crop.dilated(dilate) if dilate and float(dilate) != 1.0 else crop
    data_dir = Path(data_dir)
    candidates = [
        data_dir / "sparse" / "0" / "points3D.txt",
        data_dir / "sparse" / "points3D.txt",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise BoxConstrainError(f"points3D.txt not found under {data_dir}/sparse")
    return filter_points3d_txt(path, amin=np.zeros(3), crop=seed_crop)


def _link_or_copy_dir(src: Path, dst: Path) -> None:
    """Prefer a directory junction/symlink; fall back to copytree."""
    import os
    import shutil
    import subprocess

    src = Path(src).resolve()
    dst = Path(dst)
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == "nt":
            # Junction works without admin; symlink often does not.
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(dst), str(src)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        else:
            os.symlink(src, dst, target_is_directory=True)
    except Exception:  # noqa: BLE001 — fall back to a real copy
        if dst.exists():
            if dst.is_symlink() or dst.is_dir():
                try:
                    dst.unlink()
                except OSError:
                    shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)


def stage_cropped_training_data(
    source_data_dir: Path,
    staged_dir: Path,
    amin: np.ndarray | None = None,
    amax: np.ndarray | None = None,
    *,
    crop: CropBox | None = None,
    ensure_txt_sparse=None,
) -> tuple[Path, int, int]:
    """Stage ``train/data_cropped`` without mutating ``sfm/undistorted``.

    Copies ``sparse/`` (then optional TXT convert on the copy), filters
    ``points3D.txt`` only under ``staged_dir``, and junctions/copies ``images/``.

    Returns ``(staged_dir, kept, total)``.
    """
    import shutil

    if crop is None:
        if amin is None or amax is None:
            raise TypeError("stage_cropped_training_data requires amin/amax or crop=")
        crop = CropBox.from_aabb(amin, amax)

    source_data_dir = Path(source_data_dir).resolve()
    staged_dir = Path(staged_dir)
    if staged_dir.exists():
        shutil.rmtree(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)

    src_sparse = source_data_dir / "sparse"
    if not src_sparse.is_dir():
        raise BoxConstrainError(f"missing sparse under {source_data_dir}")
    shutil.copytree(src_sparse, staged_dir / "sparse")

    src_images = source_data_dir / "images"
    if src_images.is_dir():
        _link_or_copy_dir(src_images, staged_dir / "images")

    # Also stage any existing images_{factor} folders as junctions/copies.
    for child in source_data_dir.iterdir():
        if child.is_dir() and child.name.startswith("images_"):
            _link_or_copy_dir(child, staged_dir / child.name)

    if ensure_txt_sparse is not None:
        ensure_txt_sparse(staged_dir)

    kept, total = apply_seed_filter(staged_dir, crop=crop)
    return staged_dir, kept, total


def similarity_scale(matrix: np.ndarray) -> float:
    """Uniform scale encoded in a similarity / normalize ``T`` (column 0 length)."""
    m = np.asarray(matrix, dtype=np.float64)
    return float(np.linalg.norm(m[:3, 0]))


def ypr_degrees_from_rotation(r: np.ndarray) -> np.ndarray:
    """Extract ``[yaw, pitch, roll]`` degrees from ``R = Ry @ Rx @ Rz``."""
    r = np.asarray(r, dtype=np.float64)
    # Clamp for numerical asin safety.
    sp = float(np.clip(-r[1, 2], -1.0, 1.0))
    pitch = np.arcsin(sp)
    cp = float(np.cos(pitch))
    if abs(cp) < 1e-6:
        # Gimbal lock: fold roll into yaw.
        yaw = np.arctan2(-r[2, 0], r[0, 0])
        roll = 0.0
    else:
        yaw = np.arctan2(r[0, 2], r[2, 2])
        roll = np.arctan2(r[1, 0], r[1, 1])
    return np.rad2deg(np.asarray([yaw, pitch, roll], dtype=np.float64)).astype(np.float32)


def transform_obb(box: CropBox, matrix: np.ndarray) -> CropBox:
    """Map a world-space OBB through gsplat's 4×4 normalize similarity ``T``.

    Center transforms as a point; local axes by the linear part. Uniform scale
    updates full extents; orientation is re-orthonormalized then converted back
    to yaw/pitch/roll degrees (same Euler convention as :func:`rotation_matrix_ypr`).
    """
    t = np.asarray(matrix, dtype=np.float64)
    linear = t[:3, :3]
    translate = t[:3, 3]
    center = box.center.astype(np.float64)
    center_n = linear @ center + translate
    r = rotation_matrix_ypr(
        float(box.rotation_deg[0]),
        float(box.rotation_deg[1]),
        float(box.rotation_deg[2]),
    )
    axes = linear @ r  # columns = transformed local axes
    axis_scales = np.linalg.norm(axes, axis=0)
    axis_scales = np.maximum(axis_scales, 1e-12)
    r_n = axes / axis_scales
    # Orthonormalize / fix chirality (SVD) so YPR extraction stays well-defined.
    if np.linalg.det(r_n) < 0:
        r_n[:, 2] *= -1.0
    u, _, vt = np.linalg.svd(r_n)
    r_n = u @ vt
    if np.linalg.det(r_n) < 0:
        u = u.copy()
        u[:, -1] *= -1.0
        r_n = u @ vt
    size_n = np.abs(box.size.astype(np.float64)) * axis_scales
    return CropBox(
        center=center_n.astype(np.float32),
        size=size_n.astype(np.float32),
        rotation_deg=ypr_degrees_from_rotation(r_n),
    )


def compute_normalize_transform(
    camtoworlds: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Match gsplat ``Parser`` normalize (T1→T2→optional Z flip)."""
    # Import sibling examples/datasets/normalize when available.
    try:
        from datasets.normalize import (  # type: ignore
            align_principal_axes,
            similarity_from_cameras,
            transform_cameras,
            transform_points,
        )
    except ImportError:  # pragma: no cover — path bootstrap
        examples = Path(__file__).resolve().parent / "examples"
        import sys

        if str(examples) not in sys.path:
            sys.path.insert(0, str(examples))
        from datasets.normalize import (  # type: ignore
            align_principal_axes,
            similarity_from_cameras,
            transform_cameras,
            transform_points,
        )

    c2w = np.asarray(camtoworlds, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    t1 = similarity_from_cameras(c2w)
    c2w = transform_cameras(t1, c2w)
    pts = transform_points(t1, pts)
    t2 = align_principal_axes(pts)
    c2w = transform_cameras(t2, c2w)
    pts = transform_points(t2, pts)
    transform = t2 @ t1
    if np.median(pts[:, 2]) > np.mean(pts[:, 2]):
        t3 = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        transform = t3 @ transform
    return transform.astype(np.float64)


def load_colmap_camtoworlds_and_points(
    data_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load camtoworlds + points3D via legacy ``pycolmap.SceneManager`` (Parser parity)."""
    data_dir = Path(data_dir)
    colmap_dir = data_dir / "sparse" / "0"
    if not colmap_dir.is_dir():
        colmap_dir = data_dir / "sparse"
    if not colmap_dir.is_dir():
        raise BoxConstrainError(f"COLMAP sparse missing under {data_dir}")

    # Prefer the same SceneManager gsplat Parser uses.
    try:
        from pycolmap import SceneManager  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise BoxConstrainError(f"pycolmap SceneManager unavailable: {exc}") from exc

    manager = SceneManager(str(colmap_dir))
    manager.load_cameras()
    manager.load_images()
    manager.load_points3D()
    imdata = manager.images
    if not imdata:
        raise BoxConstrainError(f"no COLMAP images in {colmap_dir}")
    bottom = np.array([0.0, 0.0, 0.0, 1.0]).reshape(1, 4)
    w2c_mats = []
    image_names = []
    for k in imdata:
        im = imdata[k]
        rot = im.R()
        trans = im.tvec.reshape(3, 1)
        w2c = np.concatenate([np.concatenate([rot, trans], 1), bottom], axis=0)
        w2c_mats.append(w2c)
        image_names.append(im.name)
    w2c_mats = np.stack(w2c_mats, axis=0)
    camtoworlds = np.linalg.inv(w2c_mats)
    inds = np.argsort(image_names)
    camtoworlds = camtoworlds[inds]
    points = manager.points3D.astype(np.float64)
    if points.size == 0:
        raise BoxConstrainError(f"no points3D in {colmap_dir}")
    return camtoworlds, points


def compute_normalize_transform_for_data_dir(data_dir: Path) -> np.ndarray:
    """Normalize ``T`` for a COLMAP data dir (must match trainer ``Parser``)."""
    cams, points = load_colmap_camtoworlds_and_points(data_dir)
    return compute_normalize_transform(cams, points)


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product; quats are ``(w, x, y, z)``. Supports ``(..., 4)`` batches."""
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def _orthonormalize_rotation(linear: np.ndarray) -> np.ndarray:
    """Polar orthonormalize a 3x3 linear map (proper rotation)."""
    u, _, vt = np.linalg.svd(np.asarray(linear, dtype=np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u = u.copy()
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _wigner_d_element(l: int, mp: int, m: int, cb2: float, sb2: float) -> float:
    from math import factorial

    pref = np.sqrt(
        factorial(l + mp) * factorial(l - mp) * factorial(l + m) * factorial(l - m)
    )
    s = 0.0
    kmin = max(0, m - mp)
    kmax = min(l - mp, l + m)
    for k in range(kmin, kmax + 1):
        den = (
            factorial(l - mp - k)
            * factorial(l + m - k)
            * factorial(k + mp - m)
            * factorial(k)
        )
        term = ((-1) ** (k + mp - m)) / den
        term *= (cb2 ** (2 * l + m - mp - 2 * k)) * (sb2 ** (2 * k + mp - m))
        s += term
    return float(pref * s)


def _wigner_d_matrix(l: int, beta: float) -> np.ndarray:
    """Wigner-d d^l_{m'm}(beta) with rows/cols ordered m=-l..+l."""
    n = 2 * l + 1
    d = np.zeros((n, n), dtype=np.float64)
    cb2 = np.cos(beta / 2.0)
    sb2 = np.sin(beta / 2.0)
    ms = list(range(-l, l + 1))
    for mi, m in enumerate(ms):
        for mj, mp in enumerate(ms):
            d[mj, mi] = _wigner_d_element(l, mp, m, cb2, sb2)
    return d


def _complex_to_real_sh_u(l: int) -> np.ndarray:
    """Unitary map complex SH (m=-l..l) -> real SH (m=-l..l)."""
    n = 2 * l + 1
    u = np.zeros((n, n), dtype=np.complex128)
    mid = l
    u[mid, mid] = 1.0 + 0j
    s2 = 1.0 / np.sqrt(2.0)
    for m in range(1, l + 1):
        i_pos = mid + m
        i_neg = mid - m
        phase = (-1) ** m
        u[i_pos, i_pos] = s2 * phase
        u[i_pos, i_neg] = s2
        u[i_neg, i_pos] = -1j * s2 * phase
        u[i_neg, i_neg] = 1j * s2
    return u


def _real_sh_rotation_matrix(l: int, r: np.ndarray) -> np.ndarray:
    """Real-SH band-l rotation matrix for directions transformed by r."""
    r = np.asarray(r, dtype=np.float64)
    sy = float(np.sqrt(r[0, 2] ** 2 + r[1, 2] ** 2))
    if sy > 1e-8:
        alpha = np.arctan2(r[1, 2], r[0, 2])
        beta = np.arctan2(sy, r[2, 2])
        gamma = np.arctan2(r[2, 1], -r[2, 0])
    else:
        alpha = np.arctan2(-r[0, 1], r[1, 1])
        beta = 0.0 if r[2, 2] > 0 else np.pi
        gamma = 0.0
    ms = np.arange(-l, l + 1, dtype=np.float64)
    dz_a = np.diag(np.exp(-1j * alpha * ms))
    dy = _wigner_d_matrix(l, beta).astype(np.complex128)
    dz_g = np.diag(np.exp(-1j * gamma * ms))
    d_complex = dz_a @ dy @ dz_g
    u = _complex_to_real_sh_u(l)
    r_real = u @ d_complex @ u.conj().T
    return np.real(r_real)


def rotate_sh_rest_bands(
    rest_per_channel: np.ndarray,
    rotation: np.ndarray,
) -> np.ndarray:
    """Rotate Inria 3DGS f_rest bands 1-3 by ``rotation``.

    rest_per_channel is (N, 15) (or (15,)) — one RGB channel's rest
    coeffs (deg1:3 + deg2:5 + deg3:7). For unnormalize, pass ``r_inv`` so
    eval(rotated, r_inv @ d) matches eval(original, d).
    """
    rest = np.asarray(rest_per_channel, dtype=np.float64)
    single = rest.ndim == 1
    if single:
        rest = rest.reshape(1, -1)
    n, k = rest.shape
    out = rest.copy()
    rotation = _orthonormalize_rotation(rotation)

    if k >= 3:
        # Band 1: Inria uses (-y, z, -x)·(c0,c1,c2); XYZ vector v=[-c2,-c0,c1].
        c0, c1, c2 = rest[:, 0], rest[:, 1], rest[:, 2]
        v = np.stack([-c2, -c0, c1], axis=1)
        v2 = (rotation @ v.T).T
        out[:, 0] = -v2[:, 1]
        out[:, 1] = v2[:, 2]
        out[:, 2] = -v2[:, 0]

    if k >= 8:
        # Wigner real-SH matrix is defined so Y(R@d)=R_mat.T@Y(d); coeffs use R_mat.T
        # to match band-1 / Inria eval (rotated at R@d equals original at d).
        r2 = _real_sh_rotation_matrix(2, rotation)
        out[:, 3:8] = (r2.T @ rest[:, 3:8].T).T

    if k >= 15:
        r3 = _real_sh_rotation_matrix(3, rotation)
        out[:, 8:15] = (r3.T @ rest[:, 8:15].T).T

    return out[0] if single else out


def _rotation_to_quat(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> (w, x, y, z) quaternion."""
    r = np.asarray(r, dtype=np.float64)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.asarray([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 0 else np.asarray([1.0, 0.0, 0.0, 0.0])


def unnormalize_gaussians(
    means: np.ndarray,
    scales_log: np.ndarray | None,
    quats: np.ndarray | None,
    matrix: np.ndarray,
    *,
    sh_rest_channel_major: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Apply inv(T) to means / log-scales / quats / optional SH rest.

    sh_rest_channel_major is (N, 45) = [R×15|G×15|B×15] when present.
    Returns updated arrays (SH rest rotated by the inv rotation ``r_inv``).
    """
    t = np.asarray(matrix, dtype=np.float64)
    t_inv = np.linalg.inv(t)
    linear = t_inv[:3, :3]
    translate = t_inv[:3, 3]
    scale = similarity_scale(t)
    inv_scale = 1.0 / max(scale, 1e-12)
    r_inv = _orthonormalize_rotation(linear)
    q_r = _rotation_to_quat(r_inv)
    log_delta = float(np.log(inv_scale))

    means = np.asarray(means, dtype=np.float64).reshape(-1, 3)
    means_out = means @ linear.T + translate

    scales_out = None
    if scales_log is not None:
        scales_out = np.asarray(scales_log, dtype=np.float64).reshape(-1, 3) + log_delta

    quats_out = None
    if quats is not None:
        q = np.asarray(quats, dtype=np.float64).reshape(-1, 4)
        nrm = np.linalg.norm(q, axis=1, keepdims=True)
        nrm = np.maximum(nrm, 1e-12)
        q = q / nrm
        q_r_b = np.broadcast_to(q_r.reshape(1, 4), q.shape)
        q2 = _quat_multiply(q_r_b, q)
        q2 /= np.maximum(np.linalg.norm(q2, axis=1, keepdims=True), 1e-12)
        quats_out = q2

    rest_out = None
    if sh_rest_channel_major is not None:
        rest = np.asarray(sh_rest_channel_major, dtype=np.float64)
        if rest.ndim == 1:
            rest = rest.reshape(1, -1)
        n = rest.shape[0]
        sh_dim = rest.shape[1] // 3
        rest_out = rest.copy()
        for ch in range(3):
            sl = slice(ch * sh_dim, (ch + 1) * sh_dim)
            band = rest[:, sl]
            if sh_dim >= 3:
                tmp = np.zeros((n, 15), dtype=np.float64)
                take = min(sh_dim, 15)
                tmp[:, :take] = band[:, :take]
                # Pass r_inv (not r_inv.T): rotated lobes at r_inv@d match original at d.
                rotated = rotate_sh_rest_bands(tmp, r_inv)
                rest_out[:, sl] = rotated[:, :sh_dim]

    return means_out, scales_out, quats_out, rest_out


def unnormalize_ply_similarity(
    src: Path,
    dst: Path,
    matrix: np.ndarray,
) -> int:
    """Apply inv(T) to PLY means / log-scales / quats / SH bands 1-3.

    Vectorized for binary little-endian gsplat exports. Returns vertex count.
    """
    t = np.asarray(matrix, dtype=np.float64)
    raw = Path(src).read_bytes()
    header_end = raw.find(b"end_header\n")
    header_term = b"end_header\n"
    if header_end < 0:
        header_end = raw.find(b"end_header\r\n")
        header_term = b"end_header\r\n"
        if header_end < 0:
            raise BoxConstrainError(f"PLY missing end_header: {src}")
    header_bytes = raw[: header_end + len(header_term)]
    header = header_bytes.decode("ascii", errors="replace")
    lines = header.splitlines()
    fmt = "ascii"
    n_vertex = 0
    props: list[tuple[str, str]] = []
    for line in lines:
        if line.startswith("format "):
            fmt = line.split()[1]
        elif line.startswith("element vertex"):
            n_vertex = int(line.split()[-1])
        elif line.startswith("property "):
            parts = line.split()
            props.append((parts[1], parts[2]))

    def prop_index(name: str) -> int | None:
        for i, (_t, n) in enumerate(props):
            if n == name:
                return i
        return None

    def require_prop(name: str) -> int:
        idx = prop_index(name)
        if idx is None:
            raise BoxConstrainError(f"PLY missing property {name}")
        return idx

    ix, iy, iz = require_prop("x"), require_prop("y"), require_prop("z")
    iq = [prop_index(f"rot_{i}") for i in range(4)]
    isc = [prop_index(f"scale_{i}") for i in range(3)]
    has_quat = all(i is not None for i in iq)
    has_scales = all(i is not None for i in isc)
    rest_idxs = [prop_index(f"f_rest_{i}") for i in range(45)]
    rest_present = [i for i in rest_idxs if i is not None]
    body = raw[len(header_bytes) :]

    if fmt == "binary_little_endian" and all(p[0] in ("float", "float32") for p in props):
        stride = 4 * len(props)
        if n_vertex <= 0 or len(body) < n_vertex * stride:
            raise BoxConstrainError(f"PLY body too short: {src}")
        mat = np.frombuffer(body, dtype="<f4", count=n_vertex * len(props)).reshape(
            n_vertex, len(props)
        )
        means = np.stack([mat[:, ix], mat[:, iy], mat[:, iz]], axis=1).astype(np.float64)
        scales = (
            np.stack([mat[:, isc[0]], mat[:, isc[1]], mat[:, isc[2]]], axis=1).astype(np.float64)
            if has_scales
            else None
        )
        quats = (
            np.stack([mat[:, iq[0]], mat[:, iq[1]], mat[:, iq[2]], mat[:, iq[3]]], axis=1).astype(
                np.float64
            )
            if has_quat
            else None
        )
        rest = None
        if len(rest_present) >= 9:
            rest = np.stack([mat[:, i] for i in rest_present], axis=1).astype(np.float64)
            if rest.shape[1] < 45:
                pad = np.zeros((n_vertex, 45), dtype=np.float64)
                pad[:, : rest.shape[1]] = rest
                rest = pad
        means_o, scales_o, quats_o, rest_o = unnormalize_gaussians(
            means, scales, quats, t, sh_rest_channel_major=rest
        )
        out = mat.copy()
        out[:, ix] = means_o[:, 0]
        out[:, iy] = means_o[:, 1]
        out[:, iz] = means_o[:, 2]
        if scales_o is not None:
            out[:, isc[0]] = scales_o[:, 0]
            out[:, isc[1]] = scales_o[:, 1]
            out[:, isc[2]] = scales_o[:, 2]
        if quats_o is not None:
            out[:, iq[0]] = quats_o[:, 0]
            out[:, iq[1]] = quats_o[:, 1]
            out[:, iq[2]] = quats_o[:, 2]
            out[:, iq[3]] = quats_o[:, 3]
        if rest_o is not None:
            for j, pi in enumerate(rest_present):
                out[:, pi] = rest_o[:, j]
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(header_bytes + out.astype("<f4", copy=False).tobytes())
        return n_vertex

    if fmt != "ascii":
        raise BoxConstrainError(f"unsupported PLY format {fmt}")
    out_lines: list[str] = []
    for line in body.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < len(props):
            continue
        means = np.asarray([[float(parts[ix]), float(parts[iy]), float(parts[iz])]])
        scales = (
            np.asarray([[float(parts[isc[0]]), float(parts[isc[1]]), float(parts[isc[2]])]])
            if has_scales
            else None
        )
        quats = (
            np.asarray(
                [[float(parts[iq[0]]), float(parts[iq[1]]), float(parts[iq[2]]), float(parts[iq[3]])]]
            )
            if has_quat
            else None
        )
        rest = None
        if len(rest_present) >= 9:
            rest = np.asarray([[float(parts[i]) for i in rest_present]], dtype=np.float64)
            if rest.shape[1] < 45:
                pad = np.zeros((1, 45), dtype=np.float64)
                pad[:, : rest.shape[1]] = rest
                rest = pad
        means_o, scales_o, quats_o, rest_o = unnormalize_gaussians(
            means, scales, quats, t, sh_rest_channel_major=rest
        )
        parts[ix] = f"{means_o[0, 0]:.8g}"
        parts[iy] = f"{means_o[0, 1]:.8g}"
        parts[iz] = f"{means_o[0, 2]:.8g}"
        if scales_o is not None:
            for j, pi in enumerate(isc):
                parts[pi] = f"{scales_o[0, j]:.8g}"
        if quats_o is not None:
            for j, pi in enumerate(iq):
                parts[pi] = f"{quats_o[0, j]:.8g}"
        if rest_o is not None:
            for j, pi in enumerate(rest_present):
                parts[pi] = f"{rest_o[0, j]:.8g}"
        out_lines.append(" ".join(parts))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_bytes(
        header_bytes + ("\n".join(out_lines) + ("\n" if out_lines else "")).encode("utf-8")
    )
    return len(out_lines)
