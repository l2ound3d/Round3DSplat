#!/usr/bin/env python3
"""Unit tests for box-constrained seed filter / AABB masks / PLY prune helpers."""

from __future__ import annotations

import importlib.util
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

BOX_PATH = Path(__file__).resolve().parent / "box_constrain.py"


def _d_safe_tmp_root() -> Path:
    """Prefer D: scratch so Windows agents never write under C:\\Users\\…\\Temp."""
    for key in ("ROUND3DSPLAT_TEST_TMP", "CARGO_TARGET_DIR"):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            root = Path(raw)
            if key == "CARGO_TARGET_DIR":
                root = root / "test-tmp"
            root.mkdir(parents=True, exist_ok=True)
            return root
    root = Path(r"D:\_CursorProjects\tmp\test-tmp")
    root.mkdir(parents=True, exist_ok=True)
    return root


def d_safe_tempdir(**kwargs):
    """``tempfile.TemporaryDirectory`` rooted under D: when possible."""
    kwargs.setdefault("dir", str(_d_safe_tmp_root()))
    return tempfile.TemporaryDirectory(**kwargs)


def load_box():
    spec = importlib.util.spec_from_file_location("r3d_box_constrain", BOX_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class BoxConstrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.box = load_box()

    def test_parse_crop_aabb_dict_and_flat(self) -> None:
        amin, amax = self.box.parse_crop_aabb(
            {"crop_aabb": {"min": [0.0, -1.0, 2.0], "max": [1.0, 1.0, 3.0]}}
        )
        np.testing.assert_allclose(amin, [0.0, -1.0, 2.0])
        np.testing.assert_allclose(amax, [1.0, 1.0, 3.0])
        amin2, amax2 = self.box.parse_crop_aabb(
            {"crop_aabb": [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]}
        )
        np.testing.assert_allclose(amin2, [-1.0, -1.0, -1.0])
        np.testing.assert_allclose(amax2, [1.0, 1.0, 1.0])
        self.assertIsNone(self.box.parse_crop_aabb({}))

    def test_filter_points3d_keeps_inbox_errors_when_too_few(self) -> None:
        with d_safe_tempdir() as tmp:
            path = Path(tmp) / "points3D.txt"
            lines = ["# header\n"]
            # 12 points: 5 inside unit box, 7 outside
            for i in range(5):
                lines.append(f"{i} {0.1 * i} 0.0 0.0 255 0 0 0.1\n")
            for i in range(7):
                lines.append(f"{100 + i} {10.0 + i} 0.0 0.0 0 255 0 0.1\n")
            path.write_text("".join(lines), encoding="utf-8")
            amin = np.asarray([-1.0, -1.0, -1.0], dtype=np.float32)
            amax = np.asarray([1.0, 1.0, 1.0], dtype=np.float32)
            with self.assertRaises(self.box.BoxConstrainError) as ctx:
                self.box.filter_points3d_txt(path, amin, amax, min_kept=10)
            self.assertIn("kept 5", str(ctx.exception))

            # Enough in-box points
            for i in range(10):
                lines.append(f"{200 + i} 0.2 0.1 {0.05 * i} 0 0 255 0.1\n")
            path.write_text("".join(lines), encoding="utf-8")
            kept, total = self.box.filter_points3d_txt(path, amin, amax, min_kept=10)
            self.assertGreaterEqual(kept, 10)
            self.assertEqual(total, 5 + 7 + 10)
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("10.0", text)

    def test_aabb_mask_look_away_is_empty(self) -> None:
        # All corners behind camera (negative z)
        uv = np.zeros((8, 2), dtype=np.float64)
        depths = np.full(8, -1.0, dtype=np.float64)
        mask = self.box.aabb_mask_from_corners(uv, depths, 64, 48)
        self.assertFalse(bool(mask.any()))

    def test_aabb_mask_near_plane_straddle_uses_front_roi(self) -> None:
        # Mix of in-front and behind → front-corner ROI only (never all-True).
        uv = np.asarray(
            [
                [10.0, 10.0],
                [50.0, 10.0],
                [50.0, 40.0],
                [10.0, 40.0],
                [12.0, 12.0],
                [48.0, 12.0],
                [48.0, 38.0],
                [12.0, 38.0],
            ],
            dtype=np.float64,
        )
        depths = np.asarray([1.0, 1.0, 1.0, 1.0, -0.5, -0.5, -0.5, -0.5], dtype=np.float64)
        mask = self.box.aabb_mask_from_corners(uv, depths, 64, 48)
        self.assertEqual(mask.shape, (48, 64))
        self.assertTrue(bool(mask[20, 30]))
        self.assertFalse(bool(mask[0, 0]))
        self.assertFalse(bool(mask.all()))

    def test_hull_mask_is_tighter_than_aabb(self) -> None:
        # Projected diamond (rotated square) — AABB fills corners hull leaves empty.
        uv = np.asarray(
            [
                [32.0, 8.0],
                [56.0, 24.0],
                [32.0, 40.0],
                [8.0, 24.0],
                [32.0, 8.0],
                [56.0, 24.0],
                [32.0, 40.0],
                [8.0, 24.0],
            ],
            dtype=np.float64,
        )
        depths = np.ones(8, dtype=np.float64)
        aabb = self.box.aabb_mask_from_corners(uv, depths, 64, 48)
        hull = self.box.hull_mask_from_corners(uv, depths, 64, 48)
        self.assertTrue(bool(hull.any()))
        self.assertTrue(bool(aabb.any()))
        # Hull must be a subset of AABB.
        self.assertFalse(bool(np.any(hull & ~aabb)))
        # Corner of AABB (near 8,8) outside diamond hull.
        self.assertTrue(bool(aabb[10, 10]))
        self.assertFalse(bool(hull[10, 10]))
        # Center inside both.
        self.assertTrue(bool(hull[24, 32]))

    def test_hull_mask_look_away_is_empty(self) -> None:
        uv = np.zeros((8, 2), dtype=np.float64)
        depths = np.full(8, -1.0, dtype=np.float64)
        mask = self.box.hull_mask_from_corners(uv, depths, 64, 48)
        self.assertFalse(bool(mask.any()))

    def test_soft_inbox_weight_zero_outside_and_feather(self) -> None:
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:24, 8:24] = True
        hard = self.box.soft_inbox_weight(mask, feather_px=0)
        self.assertTrue(np.allclose(hard, mask.astype(np.float32)))
        soft = self.box.soft_inbox_weight(mask, feather_px=4)
        self.assertEqual(soft.shape, mask.shape)
        self.assertTrue(np.all(soft[~mask] == 0.0))
        self.assertGreater(float(soft[16, 16]), float(soft[8, 16]))
        self.assertLessEqual(float(soft.max()), 1.0 + 1e-5)

    def test_composite_image_outside_mask_fills_bg(self) -> None:
        img = np.full((20, 20, 3), 200.0, dtype=np.float32)
        mask = np.zeros((20, 20), dtype=bool)
        mask[5:15, 5:15] = True
        out = self.box.composite_image_outside_mask(
            img, mask, bg_rgb=(0.0, 0.0, 0.0), feather_px=0
        )
        self.assertTrue(np.allclose(out[~mask], 0.0))
        self.assertTrue(np.allclose(out[mask], 200.0))

    def test_stage_cropped_leaves_source_points3d_byte_identical(self) -> None:
        with d_safe_tempdir() as tmp:
            src = Path(tmp) / "sfm" / "undistorted"
            sparse0 = src / "sparse" / "0"
            sparse0.mkdir(parents=True)
            (src / "images").mkdir()
            lines = ["# pts\n"]
            for i in range(20):
                # 12 inside unit box, 8 outside
                x = 0.05 * i if i < 12 else 10.0 + i
                lines.append(f"{i} {x} 0.0 0.0 255 255 255 0.1\n")
            pts_path = sparse0 / "points3D.txt"
            original = "".join(lines)
            pts_path.write_text(original, encoding="utf-8")
            (sparse0 / "cameras.txt").write_text("#\n", encoding="utf-8")
            (sparse0 / "images.txt").write_text("#\n", encoding="utf-8")
            before = pts_path.read_bytes()

            staged = Path(tmp) / "train" / "data_cropped"
            amin = np.asarray([-1.0, -1.0, -1.0], dtype=np.float32)
            amax = np.asarray([1.0, 1.0, 1.0], dtype=np.float32)
            out_dir, kept, total = self.box.stage_cropped_training_data(
                src, staged, amin, amax
            )
            self.assertEqual(out_dir, staged)
            self.assertEqual(total, 20)
            self.assertEqual(kept, 12)
            # Source sfm/undistorted must remain byte-identical.
            self.assertEqual(pts_path.read_bytes(), before)
            self.assertEqual(pts_path.read_text(encoding="utf-8"), original)
            staged_pts = staged / "sparse" / "0" / "points3D.txt"
            self.assertTrue(staged_pts.is_file())
            staged_text = staged_pts.read_text(encoding="utf-8")
            self.assertNotIn("10.0", staged_text)
            self.assertTrue((staged / "images").exists())

    def test_aabb_mask_projects_roi(self) -> None:
        # Identity K, corners already in pixel space roughly centered
        uv = np.asarray(
            [
                [10.0, 10.0],
                [50.0, 10.0],
                [50.0, 40.0],
                [10.0, 40.0],
                [12.0, 12.0],
                [48.0, 12.0],
                [48.0, 38.0],
                [12.0, 38.0],
            ],
            dtype=np.float64,
        )
        depths = np.ones(8, dtype=np.float64)
        mask = self.box.aabb_mask_from_corners(uv, depths, 64, 48)
        self.assertTrue(bool(mask[20, 30]))
        self.assertFalse(bool(mask[0, 0]))

    def test_project_points_cam_basic(self) -> None:
        w2c = np.eye(4, dtype=np.float64)
        k = np.asarray([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
        pts = np.asarray([[0.0, 0.0, 2.0]], dtype=np.float64)
        uv, z = self.box.project_points_cam(pts, w2c, k)
        self.assertAlmostEqual(float(z[0]), 2.0)
        self.assertAlmostEqual(float(uv[0, 0]), 32.0)
        self.assertAlmostEqual(float(uv[0, 1]), 24.0)

    def test_filter_ply_ascii(self) -> None:
        with d_safe_tempdir() as tmp:
            src = Path(tmp) / "in.ply"
            dst = Path(tmp) / "out.ply"
            src.write_text(
                "\n".join(
                    [
                        "ply",
                        "format ascii 1.0",
                        "element vertex 3",
                        "property float x",
                        "property float y",
                        "property float z",
                        "property float opacity",
                        "end_header",
                        "0.0 0.0 0.0 1.0",
                        "5.0 0.0 0.0 1.0",
                        "0.1 0.1 0.1 0.5",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            amin = np.asarray([-1.0, -1.0, -1.0], dtype=np.float32)
            amax = np.asarray([1.0, 1.0, 1.0], dtype=np.float32)
            kept, total = self.box.filter_ply_positions_ascii_or_binary(
                src, dst, amin, amax
            )
            self.assertEqual(total, 3)
            self.assertEqual(kept, 2)
            text = dst.read_text(encoding="utf-8")
            self.assertIn("element vertex 2", text)
            self.assertNotIn("5.0", text)

    def test_filter_ply_crop_kwarg_omits_amin(self) -> None:
        """Worker path calls filter_ply_positions_ascii_or_binary(src, dst, crop=crop)."""
        with d_safe_tempdir() as tmp:
            src = Path(tmp) / "in.ply"
            dst = Path(tmp) / "out.ply"
            src.write_text(
                "\n".join(
                    [
                        "ply",
                        "format ascii 1.0",
                        "element vertex 3",
                        "property float x",
                        "property float y",
                        "property float z",
                        "property float opacity",
                        "end_header",
                        "0.0 0.0 0.0 1.0",
                        "5.0 0.0 0.0 1.0",
                        "0.1 0.1 0.1 0.5",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            crop = self.box.CropBox.from_aabb(
                np.asarray([-1.0, -1.0, -1.0], dtype=np.float32),
                np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
            )
            kept, total = self.box.filter_ply_positions_ascii_or_binary(
                src, dst, crop=crop
            )
            self.assertEqual(total, 3)
            self.assertEqual(kept, 2)
            self.assertIn("element vertex 2", dst.read_text(encoding="utf-8"))

    def test_filter_ply_rejects_giant_scales(self) -> None:
        """Extent crop drops in-box Gaussians above export max-scale frac."""
        with d_safe_tempdir() as tmp:
            src = Path(tmp) / "in.ply"
            dst = Path(tmp) / "out.ply"
            # Box size 2, inset 0.80 → export limit ≈ 0.018*1.60 ≈ 0.0288;
            # log(0.01) ok, log(1.0) giant.
            import math

            ok = math.log(0.01)
            giant = math.log(1.0)
            src.write_text(
                "\n".join(
                    [
                        "ply",
                        "format ascii 1.0",
                        "element vertex 2",
                        "property float x",
                        "property float y",
                        "property float z",
                        "property float scale_0",
                        "property float scale_1",
                        "property float scale_2",
                        "end_header",
                        f"0.0 0.0 0.0 {ok} {ok} {ok}",
                        f"0.1 0.0 0.0 {giant} {ok} {ok}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            crop = self.box.CropBox.from_aabb(
                np.asarray([-1.0, -1.0, -1.0], dtype=np.float32),
                np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
            )
            kept, total = self.box.filter_ply_positions_ascii_or_binary(
                src, dst, crop=crop
            )
            self.assertEqual(total, 2)
            self.assertEqual(kept, 1)
            text = dst.read_text(encoding="utf-8")
            self.assertIn("element vertex 1", text)
            self.assertIn(f"{ok}", text)
            # Giant log-scale row must be gone (only the small-scale vertex remains).
            self.assertEqual(text.count("\n0."), 1)

    def test_dilated_seed_keeps_near_background(self) -> None:
        crop = self.box.CropBox.from_aabb(
            np.asarray([-1.0, -1.0, -1.0], dtype=np.float32),
            np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
        )
        tight = self.box.point_in_obb(np.asarray([[2.5, 0.0, 0.0]], dtype=np.float32), crop)
        wide = self.box.point_in_obb(
            np.asarray([[2.5, 0.0, 0.0]], dtype=np.float32), crop.dilated(3.0)
        )
        self.assertFalse(bool(tight[0]))
        self.assertTrue(bool(wide[0]))

    def test_extent_max_scale_matches_frac(self) -> None:
        crop = self.box.CropBox.from_aabb(
            np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
            np.asarray([10.0, 4.0, 8.0], dtype=np.float32),
        )
        self.assertAlmostEqual(crop.extent_max_scale(), 0.08 * 4.0)

    def test_transform_obb_uniform_scale_and_translate(self) -> None:
        crop = self.box.CropBox.from_aabb(
            np.asarray([-1.0, -2.0, -3.0], dtype=np.float32),
            np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
        )
        # Uniform scale 2 + translate (1,0,0).
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] *= 2.0
        t[:3, 3] = np.asarray([1.0, 0.0, 0.0])
        out = self.box.transform_obb(crop, t)
        np.testing.assert_allclose(out.center, [1.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(out.size, [4.0, 8.0, 12.0], atol=1e-5)
        # Corners map consistently.
        c0 = crop.corners()
        c1 = out.corners()
        mapped = (c0 @ t[:3, :3].T) + t[:3, 3]
        np.testing.assert_allclose(np.sort(c1, axis=0), np.sort(mapped, axis=0), atol=1e-4)


    def test_transform_obb_rotation(self) -> None:
        """Rotated normalize similarity maps OBB axes through R."""
        crop = self.box.CropBox(
            center=np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            size=np.asarray([2.0, 4.0, 6.0], dtype=np.float32),
            rotation_deg=np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
        )
        # 90 deg about Z: x->y, y->-x
        ang = np.deg2rad(90.0)
        c, s = np.cos(ang), np.sin(ang)
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        t[:3, 3] = np.asarray([10.0, 0.0, 0.0])
        out = self.box.transform_obb(crop, t)
        expected_center = t[:3, :3] @ crop.center.astype(np.float64) + t[:3, 3]
        np.testing.assert_allclose(out.center, expected_center, atol=1e-5)
        np.testing.assert_allclose(out.size, crop.size, atol=1e-4)
        # Corners must map.
        c0 = crop.corners()
        mapped = (c0 @ t[:3, :3].T) + t[:3, 3]
        c1 = out.corners()
        np.testing.assert_allclose(np.sort(c1, axis=0), np.sort(mapped, axis=0), atol=1e-4)

    def test_unnormalize_gaussians_inverse_of_normalize(self) -> None:
        """inv(T) restores means / log-scales after a uniform similarity."""
        rng = np.random.default_rng(0)
        means = rng.normal(size=(8, 3))
        scales = rng.normal(size=(8, 3)) * 0.1
        # Unit quats
        q = rng.normal(size=(8, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] *= 2.5
        t[:3, 3] = np.asarray([1.0, -2.0, 0.5])
        # Apply T then inv(T) via unnormalize (which applies inv).
        means_n = means @ t[:3, :3].T + t[:3, 3]
        scales_n = scales + np.log(2.5)
        # Rotate quats by R of T
        r = t[:3, :3] / 2.5
        # Use unnormalize on normalized values
        means_o, scales_o, quats_o, _ = self.box.unnormalize_gaussians(
            means_n, scales_n, q, t
        )
        np.testing.assert_allclose(means_o, means, atol=1e-6)
        np.testing.assert_allclose(scales_o, scales, atol=1e-6)

    def test_rotate_sh_rest_bands_identity_and_rt(self) -> None:
        """Identity leaves SH rest unchanged; rotated at r_inv@d matches original at d."""
        rng = np.random.default_rng(1)
        rest = rng.normal(size=(5, 15))
        out = self.box.rotate_sh_rest_bands(rest, np.eye(3))
        np.testing.assert_allclose(out, rest, atol=1e-10)

        # Similarity T = uniform scale * R; unnormalize uses r_inv = R^T.
        ang = np.deg2rad(37.0)
        c, s = np.cos(ang), np.sin(ang)
        r = np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        r_inv = r.T
        rotated = self.box.rotate_sh_rest_bands(rest, r_inv)

        # Inria 3DGS real-SH eval for f_rest bands 1–3 (no DC).
        sh_c1 = 0.4886025119029199
        sh_c2 = (
            1.0925484305920792,
            -1.0925484305920792,
            0.31539156525252005,
            -1.0925484305920792,
            0.5462742152960396,
        )
        sh_c3 = (
            -0.5900435899266435,
            2.890611442640554,
            -0.4570457994644658,
            0.3731763325901154,
            -0.4570457994644658,
            1.445305721320277,
            -0.5900435899266435,
        )

        def eval_rest(coeffs: np.ndarray, d: np.ndarray) -> float:
            x, y, z = map(float, d)
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            v = 0.0
            c0, c1, c2 = coeffs[0], coeffs[1], coeffs[2]
            v += sh_c1 * (-c0 * y + c1 * z - c2 * x)
            v += sh_c2[0] * xy * coeffs[3]
            v += sh_c2[1] * yz * coeffs[4]
            v += sh_c2[2] * (2.0 * zz - xx - yy) * coeffs[5]
            v += sh_c2[3] * xz * coeffs[6]
            v += sh_c2[4] * (xx - yy) * coeffs[7]
            v += sh_c3[0] * y * (3.0 * xx - yy) * coeffs[8]
            v += sh_c3[1] * xy * z * coeffs[9]
            v += sh_c3[2] * y * (4.0 * zz - xx - yy) * coeffs[10]
            v += sh_c3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * coeffs[11]
            v += sh_c3[4] * x * (4.0 * zz - xx - yy) * coeffs[12]
            v += sh_c3[5] * z * (xx - yy) * coeffs[13]
            v += sh_c3[6] * x * (xx - 3.0 * yy) * coeffs[14]
            return float(v)

        for i in range(rest.shape[0]):
            for _ in range(12):
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                d_rot = r_inv @ d
                np.testing.assert_allclose(
                    eval_rest(rotated[i], d_rot),
                    eval_rest(rest[i], d),
                    atol=1e-5,
                    rtol=1e-5,
                )

    def test_unnormalize_ply_binary_vectorized(self) -> None:
        """Binary PLY unnormalize maps means by inv(T)."""
        with d_safe_tempdir() as tmp:
            src = Path(tmp) / "in.ply"
            dst = Path(tmp) / "out.ply"
            header = (
                "ply\nformat binary_little_endian 1.0\n"
                "element vertex 2\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
                "end_header\n"
            ).encode("ascii")
            # Two verts: means (1,0,0) and (0,1,0); log-scale 0; quat identity
            rows = np.asarray(
                [
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                ],
                dtype="<f4",
            )
            src.write_bytes(header + rows.tobytes())
            t = np.eye(4, dtype=np.float64)
            t[:3, :3] *= 2.0
            t[0, 3] = 3.0
            n = self.box.unnormalize_ply_similarity(src, dst, t)
            self.assertEqual(n, 2)
            raw = dst.read_bytes()
            body = raw[raw.index(b"end_header\n") + len(b"end_header\n") :]
            out = np.frombuffer(body, dtype="<f4").reshape(2, 10)
            # inv(T): scale 0.5, translate -1.5 on x after scale
            # means_world = means_n @ R^T * s_inv + t_inv
            # For T = [[2,0,0,3],[0,2,0,0],[0,0,2,0],[0,0,0,1]],
            # inv: scale 0.5, translate (-1.5,0,0)
            np.testing.assert_allclose(out[0, :3], [ (1.0 - 3.0) / 2.0, 0.0, 0.0 ], atol=1e-5)
            np.testing.assert_allclose(out[1, :3], [ (0.0 - 3.0) / 2.0, 0.5, 0.0 ], atol=1e-5)
            np.testing.assert_allclose(out[:, 3:6], -np.log(2.0), atol=1e-5)

    def test_ypr_roundtrip_identity(self) -> None:
        r = self.box.rotation_matrix_ypr(25.0, -12.0, 8.0)
        ypr = self.box.ypr_degrees_from_rotation(r)
        r2 = self.box.rotation_matrix_ypr(float(ypr[0]), float(ypr[1]), float(ypr[2]))
        np.testing.assert_allclose(r2, r, atol=1e-5)

    def test_filter_ply_opacity_prune(self) -> None:
        with d_safe_tempdir() as tmp:
            src = Path(tmp) / "in.ply"
            dst = Path(tmp) / "out.ply"
            # logit for ~0.5 and ~0.001
            lines = [
                "ply",
                "format ascii 1.0",
                "element vertex 2",
                "property float x",
                "property float y",
                "property float z",
                "property float opacity",
                "end_header",
                "0 0 0 0.0",
                "0.1 0 0 -7.0",
                "",
            ]
            src.write_text("\n".join(lines), encoding="utf-8")
            kept, total = self.box.filter_ply_positions_ascii_or_binary(
                src,
                dst,
                crop=None,
                reject_giant_scales=False,
                min_opacity=0.005,
            )
            self.assertEqual(total, 2)
            self.assertEqual(kept, 1)

    def test_filter_ply_binary_rejects_giant_scales(self) -> None:
        """Binary little-endian PLY with scale_0..2 drops giants like ASCII."""
        import math

        with d_safe_tempdir() as tmp:
            src = Path(tmp) / "in.ply"
            dst = Path(tmp) / "out.ply"
            ok = math.log(0.01)
            giant = math.log(1.0)
            header = (
                "\n".join(
                    [
                        "ply",
                        "format binary_little_endian 1.0",
                        "element vertex 2",
                        "property float x",
                        "property float y",
                        "property float z",
                        "property float scale_0",
                        "property float scale_1",
                        "property float scale_2",
                        "end_header",
                        "",
                    ]
                )
            ).encode("ascii")
            # Two vertices: small-scale kept, giant rejected (both inside unit box).
            body = b"".join(
                [
                    struct.pack("<6f", 0.0, 0.0, 0.0, ok, ok, ok),
                    struct.pack("<6f", 0.1, 0.0, 0.0, giant, ok, ok),
                ]
            )
            src.write_bytes(header + body)
            crop = self.box.CropBox.from_aabb(
                np.asarray([-1.0, -1.0, -1.0], dtype=np.float32),
                np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
            )
            kept, total = self.box.filter_ply_positions_ascii_or_binary(
                src, dst, crop=crop
            )
            self.assertEqual(total, 2)
            self.assertEqual(kept, 1)
            out = dst.read_bytes()
            self.assertIn(b"element vertex 1", out)
            # Surviving record is the small-scale vertex only (6 floats).
            self.assertEqual(len(out) - out.find(b"end_header\n") - len(b"end_header\n"), 24)


if __name__ == "__main__":
    unittest.main()
