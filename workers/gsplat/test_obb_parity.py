#!/usr/bin/env python3
"""Parity fixtures shared with Rust ``splat_core::crop`` rotation / containment."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np

BOX_PATH = Path(__file__).resolve().parent / "box_constrain.py"


def load_box():
    spec = importlib.util.spec_from_file_location("r3d_box_constrain_parity", BOX_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class ObbParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.box = load_box()

    def test_identity_matrix(self) -> None:
        r = self.box.rotation_matrix_ypr(0.0, 0.0, 0.0)
        np.testing.assert_allclose(r, np.eye(3), atol=1e-6)

    def test_yaw_90_fixture(self) -> None:
        r = self.box.rotation_matrix_ypr(90.0, 0.0, 0.0)
        expected = np.asarray(
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64
        )
        np.testing.assert_allclose(r, expected, atol=1e-5)

    def test_compound_fixture(self) -> None:
        r = self.box.rotation_matrix_ypr(30.0, -15.0, 45.0)
        expected = np.asarray(
            [
                [0.52086608, -0.70387879, 0.48296291],
                [0.68301270, 0.68301270, 0.25881905],
                [-0.51204704, 0.19505974, 0.83651630],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(r, expected, atol=1e-5)

    def test_zero_rotation_matches_aabb(self) -> None:
        amin = np.asarray([-2.0, -3.0, -1.0], dtype=np.float32)
        amax = np.asarray([2.0, 3.0, 1.0], dtype=np.float32)
        crop = self.box.CropBox.from_aabb(amin, amax)
        pts = np.asarray(
            [[0.0, 0.0, 0.0], [1.9, 2.9, 0.9], [2.1, 0.0, 0.0], [0.0, -3.1, 0.0]],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(
            self.box.point_in_obb(pts, crop),
            self.box.point_in_aabb(pts, amin, amax),
        )

    def test_rotated_containment(self) -> None:
        crop = self.box.CropBox(
            center=np.zeros(3, dtype=np.float32),
            size=np.asarray([2.0, 2.0, 2.0], dtype=np.float32),
            rotation_deg=np.asarray([45.0, 0.0, 0.0], dtype=np.float32),
        )
        self.assertTrue(self.box.point_in_obb(np.zeros(3), crop)[0])
        self.assertFalse(self.box.point_in_obb(np.asarray([1.5, 0.0, 0.0]), crop)[0])
        local = np.asarray(
            [math.cos(math.radians(45)) * 0.9, 0.0, -math.sin(math.radians(45)) * 0.9]
        )
        self.assertTrue(self.box.point_in_obb(local, crop)[0])

    def test_parse_crop_obb_prefers_over_aabb(self) -> None:
        crop = self.box.parse_crop_box(
            {
                "crop_aabb": {"min": [-1, -1, -1], "max": [1, 1, 1]},
                "crop_obb": {
                    "center": [0, 0, 0],
                    "size": [4, 4, 4],
                    "rotation_deg": [10, 0, 0],
                },
            }
        )
        assert crop is not None
        np.testing.assert_allclose(crop.size, [4, 4, 4])
        np.testing.assert_allclose(crop.rotation_deg, [10, 0, 0])


if __name__ == "__main__":
    unittest.main()
