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

# Match Rust ``splat_core::crop::EXTENT_MAX_SCALE_FRAC``.
EXTENT_MAX_SCALE_FRAC = 0.08
EXTENT_SIGMA_PAST_OBB = 3.0
# Dilate seed / background prune box so sky can be absorbed outside the tight crop.
SEED_DILATE_FACTOR = 3.0
# Default export opacity floor (sigmoid); drops near-transparent floaters.
DEFAULT_EXPORT_MIN_OPACITY = 0.005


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

    def extent_max_scale(self) -> float:
        """Linear scale ceiling: ``0.08 * min(sx,sy,sz)``."""
        return float(EXTENT_MAX_SCALE_FRAC * self.min_extent())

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
) -> bool:
    """Keep Gaussian if inside ``crop`` and not a giant / 3σ-past floater."""
    if not bool(point_in_obb(xyz, crop)[0]):
        return False
    limit = float(crop.extent_max_scale() if max_scale is None else max_scale)
    if scale_linear is None:
        return True
    s = np.asarray(scale_linear, dtype=np.float64).reshape(-1)
    m = float(np.max(s)) if s.size else 0.0
    if m > limit:
        return False
    # 3σ past OBB (mean outside by more than 3*m) — redundant when inside, but
    # guards callers that skip the contains check.
    if m > 1e-12:
        r = rotation_matrix_ypr(
            float(crop.rotation_deg[0]),
            float(crop.rotation_deg[1]),
            float(crop.rotation_deg[2]),
        )
        d = np.asarray(xyz, dtype=np.float64).reshape(3) - crop.center.astype(np.float64)
        local = d @ r
        half = np.abs(crop.size.astype(np.float64)) * 0.5
        excess = np.maximum(np.abs(local) - half, 0.0)
        dist = float(np.linalg.norm(excess))
        if dist > EXTENT_SIGMA_PAST_OBB * m:
            return False
    return True


def filter_ply_positions_ascii_or_binary(
    src: Path,
    dst: Path,
    amin: np.ndarray | None = None,
    amax: np.ndarray | None = None,
    *,
    crop: CropBox | None = None,
    max_scale: float | None = None,
    reject_giant_scales: bool = True,
    min_opacity: float | None = DEFAULT_EXPORT_MIN_OPACITY,
) -> tuple[int, int]:
    """Filter a 3DGS PLY by XYZ (+ optional extent max-scale / opacity), writing ``dst``.

    Returns ``(kept, total)``. Pass ``(amin, amax)`` or ``crop=CropBox``.
    When ``scale_0..2`` (log) properties exist and ``reject_giant_scales``,
    Gaussians with ``max(exp(scale)) > 0.08 * min_box_dim`` are dropped.
    When ``min_opacity`` is set and an ``opacity`` (logit) property exists,
    Gaussians with ``sigmoid(opacity) < min_opacity`` are dropped.
    Pass ``crop=None`` with no amin/amax to opacity-prune only (full scene).
    """
    crop_filter = crop
    if crop_filter is None and amin is not None and amax is not None:
        crop_filter = CropBox.from_aabb(amin, amax)
    scale_limit = (
        None
        if (not reject_giant_scales or crop_filter is None)
        else float(crop_filter.extent_max_scale() if max_scale is None else max_scale)
    )
    opacity_floor = None if min_opacity is None or float(min_opacity) <= 0 else float(min_opacity)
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
            xyz, crop_filter, scale_linear=lin, max_scale=scale_limit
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
    """Hamilton product; quats are ``(w, x, y, z)``."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _rotation_to_quat(r: np.ndarray) -> np.ndarray:
    """Rotation matrix → ``(w, x, y, z)`` quaternion."""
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


def unnormalize_ply_similarity(
    src: Path,
    dst: Path,
    matrix: np.ndarray,
) -> int:
    """Apply ``inv(T)`` to PLY means / log-scales / quats (normalized → world).

    Returns vertex count written. SH coefficients are left as-is (viewer crop /
    isolation only requires matching XYZ frame).
    """
    t = np.asarray(matrix, dtype=np.float64)
    t_inv = np.linalg.inv(t)
    linear = t_inv[:3, :3]
    translate = t_inv[:3, 3]
    scale = similarity_scale(t)  # forward scale; inv scale = 1/s
    inv_scale = 1.0 / max(scale, 1e-12)
    # Prefer polar-style orthonormalization of linear for quat.
    u, _, vt = np.linalg.svd(linear)
    r_inv = u @ vt
    if np.linalg.det(r_inv) < 0:
        u[:, -1] *= -1
        r_inv = u @ vt
    q_r = _rotation_to_quat(r_inv)
    log_scale_delta = float(np.log(inv_scale))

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
    iq0 = prop_index("rot_0")
    iq1 = prop_index("rot_1")
    iq2 = prop_index("rot_2")
    iq3 = prop_index("rot_3")
    is0, is1, is2 = prop_index("scale_0"), prop_index("scale_1"), prop_index("scale_2")
    has_quat = None not in (iq0, iq1, iq2, iq3)
    has_scales = None not in (is0, is1, is2)
    body = raw[len(header_bytes) :]

    if fmt == "ascii":
        out_lines: list[str] = []
        for line in body.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < len(props):
                continue
            xyz = np.asarray(
                [float(parts[ix]), float(parts[iy]), float(parts[iz])],
                dtype=np.float64,
            )
            xyz_n = linear @ xyz + translate
            parts[ix] = f"{xyz_n[0]:.8g}"
            parts[iy] = f"{xyz_n[1]:.8g}"
            parts[iz] = f"{xyz_n[2]:.8g}"
            if has_scales:
                for si in (is0, is1, is2):
                    parts[si] = f"{float(parts[si]) + log_scale_delta:.8g}"
            if has_quat:
                q = np.asarray(
                    [
                        float(parts[iq0]),
                        float(parts[iq1]),
                        float(parts[iq2]),
                        float(parts[iq3]),
                    ],
                    dtype=np.float64,
                )
                qn = np.linalg.norm(q)
                if qn > 0:
                    q = q / qn
                q2 = _quat_multiply(q_r, q)
                q2 /= max(np.linalg.norm(q2), 1e-12)
                parts[iq0] = f"{q2[0]:.8g}"
                parts[iq1] = f"{q2[1]:.8g}"
                parts[iq2] = f"{q2[2]:.8g}"
                parts[iq3] = f"{q2[3]:.8g}"
            out_lines.append(" ".join(parts))
        out = header_bytes + ("\n".join(out_lines) + ("\n" if out_lines else "")).encode(
            "utf-8"
        )
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(out)
        return len(out_lines)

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
    for t_name, _n in props:
        offsets.append(stride)
        stride += sizes.get(t_name, 4)

    def read_f32(record: bytearray, prop_i: int) -> float:
        t_name = props[prop_i][0]
        off = offsets[prop_i]
        if t_name in ("float", "float32"):
            return struct.unpack_from("<f", record, off)[0]
        if t_name in ("double", "float64"):
            return float(struct.unpack_from("<d", record, off)[0])
        raise BoxConstrainError(f"unsupported float type {t_name}")

    def write_f32(record: bytearray, prop_i: int, value: float) -> None:
        t_name = props[prop_i][0]
        off = offsets[prop_i]
        if t_name in ("float", "float32"):
            struct.pack_into("<f", record, off, float(value))
        elif t_name in ("double", "float64"):
            struct.pack_into("<d", record, off, float(value))
        else:
            raise BoxConstrainError(f"unsupported float type {t_name}")

    out_body = bytearray()
    for i in range(n_vertex):
        rec = bytearray(body[i * stride : (i + 1) * stride])
        if len(rec) < stride:
            break
        xyz = np.asarray(
            [read_f32(rec, ix), read_f32(rec, iy), read_f32(rec, iz)],
            dtype=np.float64,
        )
        xyz_n = linear @ xyz + translate
        write_f32(rec, ix, xyz_n[0])
        write_f32(rec, iy, xyz_n[1])
        write_f32(rec, iz, xyz_n[2])
        if has_scales:
            for si in (is0, is1, is2):
                write_f32(rec, si, read_f32(rec, si) + log_scale_delta)
        if has_quat:
            q = np.asarray(
                [
                    read_f32(rec, iq0),
                    read_f32(rec, iq1),
                    read_f32(rec, iq2),
                    read_f32(rec, iq3),
                ],
                dtype=np.float64,
            )
            qn = np.linalg.norm(q)
            if qn > 0:
                q = q / qn
            q2 = _quat_multiply(q_r, q)
            q2 /= max(np.linalg.norm(q2), 1e-12)
            write_f32(rec, iq0, q2[0])
            write_f32(rec, iq1, q2[1])
            write_f32(rec, iq2, q2[2])
            write_f32(rec, iq3, q2[3])
        out_body.extend(rec)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_bytes(header_bytes + bytes(out_body))
    return n_vertex
