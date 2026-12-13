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

## Normalize-world-space (crop trains)

gsplat `--normalize-world-space` stays **on** for crop-box training. The worker
computes the same similarity `T` as gsplat's `Parser`, maps the user world-space
OBB through `transform_obb(box, T)` for mid-train prune, then unnormalizes the
final PLY back to the SfM/undistorted frame before the tight export filter so
the UI crop / hide-crop matches the isolated object.

## CLI

```text
--crop-aabb minx,miny,minz,maxx,maxy,maxz   # legacy AABB
--crop-obb  cx,cy,cz,sx,sy,sz,yaw,pitch,roll
```

Mutually exclusive. The worker config prefers `crop_obb`; zero-rotation boxes
may also emit `crop_aabb` for older tooling.
