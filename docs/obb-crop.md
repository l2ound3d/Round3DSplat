# Oriented crop box (OBB)

Round3DSplat crops with an oriented box authored in the SfM / undistorted frame.

## Parameters

| Field | Meaning |
| --- | --- |
| `center` | Box center `(cx, cy, cz)` |
| `size` | Full extents `(sx, sy, sz)` |
| `rotation_deg` | `[yaw, pitch, roll]` in **degrees** |

## Euler convention

Column-vector world transform:

```text
p_world = R * p_local + center
R = Ry(yaw) * Rx(pitch) * Rz(roll)
```

Right-handed axes; positive angles are counter-clockwise looking along the axis
toward the origin. When `rotation_deg == [0, 0, 0]`, `R = I` and the box equals
the AABB `center ± size/2`.

Containment (inclusive):

```text
abs(R^T * (p - center)) <= size / 2
```

Rust (`splat_core::crop`) and Python (`workers/gsplat/box_constrain.py`) share
this closed form; see `test_obb_parity.py` and the Rust crop unit tests.

## Box training

The preview reconstructs the full sparse scene to estimate cameras and define
the coordinate system. The trainer transforms the authored box using the
parser's normalization matrix. Only sparse points inside it seed the model
and its nearest-neighbor scale estimates. Fewer than ten seeds stops the job.

Each image receives a pixel mask from forward ray intersections with the
rotated box. The mask applies to both reference and rendered colors. After
each optimizer and densification step, escaped centers reflect back inside
the box. Linear scales are capped at 1.8% of the shortest box dimension.
Preview and export return to the original coordinates. Export checks centers
against the full box and drops opacity below 0.005 by default.

The box limits centers. Gaussian tails may cross its faces. A ray passing
through the box can still see a background surface or foreground occluder.
For each observed COLMAP track the trainer compares camera-space depth with
the ray's box entry and exit depths. It masks small neighborhoods around
out-of-range tracks when they are closer in the image than in-box evidence.
It leaves uncertain regions alone, including views with too few tracks.
This sparse depth check cannot segment every object. A tight box and overlapping
views help. Runtime still depends on image resolution and the splat budget.

## CLI

```text
--crop-aabb minx,miny,minz,maxx,maxy,maxz   # legacy AABB
--crop-obb  cx,cy,cz,sx,sy,sz,yaw,pitch,roll
```

Mutually exclusive. The worker config prefers `crop_obb`; zero-rotation boxes
may also emit `crop_aabb` for older tooling.
