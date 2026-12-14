#!/usr/bin/env python3
"""Unit tests for box_trainer entrypoint + periodic out-of-box prune."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

BT_PATH = Path(__file__).resolve().parent / "box_trainer.py"


def load_box_trainer():
    worker_dir = str(BT_PATH.parent)
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)
    spec = importlib.util.spec_from_file_location("r3d_box_trainer", BT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class BoxTrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bt = load_box_trainer()

    def test_depth_exclusion_respects_occlusion_and_unknown_regions(self):
        import numpy as np
        from box_training import depth_mask

        near = np.ones((50, 50))
        far = near * 3
        inside = [[x * 2, 20, 2] for x in range(10, 22)]
        outside = [[x * 4, 40, 4] for x in [21, 32, 33]] + [[2, 5, 0.5]]
        mask = depth_mask(near, far, np.array(inside + outside), np.eye(4), np.eye(3))
        self.assertTrue(mask[10, 21])  # overlapping good track
        self.assertFalse(mask[10, 32])  # behind
        self.assertFalse(mask[10, 4])  # in front
        self.assertTrue(mask[40, 40])  # no depth evidence
        self.assertTrue(depth_mask(near, far, np.empty((0, 3)), np.eye(4), np.eye(3)).all())

    def test_training_plan_limits_sparse_views_and_weights_quality(self):
        from box_training import training_plan, BoxConstrainError
        rows = [dict(pixels=100, sharpness=s, clipped=c) for s, c in
                [(50, 0), (52, 0), (1, 0), (55, 0.5)]]
        rows.append(dict(pixels=0, sharpness=0, clipped=0))
        cap = training_plan(rows, 500, 1000000)
        self.assertEqual(cap, 165000)
        self.assertEqual([r["weight"] for r in rows], [1, 1, 0.5, 0.5, 0])
        self.assertEqual(training_plan(rows, 500, 90000), 90000)
        with self.assertRaises(BoxConstrainError):
            training_plan(rows[-1:], 500, 90000)

    def test_box_seed_selection_precedes_knn_and_preserves_source(self):
        import numpy as np
        from box_constrain import BoxConstrainError, CropBox
        from box_training import seed_parser

        box = CropBox(np.zeros(3), np.array([4, 1, 1]), np.array([90, 0, 0]))
        parser = types.SimpleNamespace(
            points=np.array([[0, 0, 1.5], [1.5, 0, 0]] * 10),
            points_rgb=np.arange(60).reshape(20, 3),
        )
        subset = seed_parser(parser, box)
        self.assertEqual(len(parser.points), 20)
        np.testing.assert_array_equal(subset.points_rgb, parser.points_rgb[::2])
        with self.assertRaisesRegex(BoxConstrainError, "Expand"):
            seed_parser(parser, box.dilated(0.1))

    def test_camera_mask_rejects_missed_and_backward_rays(self):
        import numpy as np
        from box_constrain import CropBox
        from box_training import ray_mask

        k = np.array([[1, 0, 1.5], [0, 1, 1.5], [0, 0, 1.]])
        box = CropBox(np.array([0., 0., 3.]), np.ones(3), np.zeros(3))
        camera = np.eye(4)
        expected = np.zeros((3, 3), dtype=bool)
        expected[1, 1] = True
        np.testing.assert_array_equal(ray_mask(box, camera, k, 3, 3), expected)
        camera[2, 3] = 3
        self.assertTrue(ray_mask(box, camera, k, 3, 3).all())
        camera[2, 3] = 5
        self.assertFalse(ray_mask(box, camera, k, 3, 3).any())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_constrain_densified_parameters_in_rotated_box(self):
        import numpy as np
        import torch
        from box_constrain import CropBox, point_in_obb
        from box_training import make_constraint

        box = CropBox(np.ones(3), np.array([4, 1, 2]), np.array([33, -9, 12]))
        original = torch.ones(1, 3)
        constrain = make_constraint(box, original)
        means = torch.cat([original, torch.randn(200, 3) * 100])
        params = {"means": means, "scales": torch.zeros_like(means)}
        constrain(params)
        self.assertTrue(point_in_obb(means.numpy(), box).all())
        self.assertTrue(torch.equal(means[:1], original))
        self.assertLessEqual(float(params["scales"].exp().max()), 0.018001)

    def test_source_does_not_use_runpy(self) -> None:
        src = BT_PATH.read_text(encoding="utf-8")
        self.assertNotIn("import runpy", src)
        self.assertNotIn("runpy.run_path", src)
        self.assertIn("invoke_simple_trainer_cli", src)
        self.assertIn("load_simple_trainer", src)

    def test_periodic_prune_hook_runs_on_schedule(self) -> None:
        """Patched step_post_backward invokes prune every N steps."""
        amin = [-1.0, -1.0, -1.0]
        amax = [1.0, 1.0, 1.0]
        prune_calls: list[int] = []

        class FakeStrategy:
            def step_post_backward(self, *a, **kw):  # noqa: ANN001
                return "post"

        class FakeCfg:
            def __init__(self) -> None:
                self.strategy = FakeStrategy()

        class FakeRunner:
            def __init__(self) -> None:
                self.cfg = FakeCfg()
                self.splats = {"means": None, "opacities": None}

            def train(self, *a, **kw):  # noqa: ANN001
                for step in (100, 500, 999, 1000, 1500):
                    self.cfg.strategy.step_post_backward(self, None, None, step)
                return "ok"

        st = types.ModuleType("fake_simple_trainer")
        st.Runner = FakeRunner

        datasets_mod = types.ModuleType("datasets")
        colmap_mod = types.ModuleType("datasets.colmap")

        class Dataset:
            def __getitem__(self, item):  # noqa: ANN001
                return {}

        colmap_mod.Dataset = Dataset
        with mock.patch.dict(
            sys.modules,
            {"datasets": datasets_mod, "datasets.colmap": colmap_mod},
        ):
            uninstall = self.bt.install_patches(st, amin, amax, prune_every=500)
            try:

                def counting_prune(*a, **kw):  # noqa: ANN001
                    prune_calls.append(1)
                    return 0

                with mock.patch.object(self.bt, "prune_outside_obb", side_effect=counting_prune):
                    with mock.patch.object(self.bt, "clamp_inbox_scales", return_value=0):
                        with mock.patch.object(
                            self.bt, "prune_inbox_extent_sheets", return_value=0
                        ):
                            result = st.Runner.train(FakeRunner())
                            self.assertEqual(result, "ok")
            finally:
                uninstall()

        # Steps 500, 1000, 1500 → 3 periodic prunes (100 and 999 skipped).
        # End finally does not call prune_outside when clamp/sheets are off.
        self.assertEqual(len(prune_calls), 3)

    def test_clamp_inbox_scales_rejects_giants(self) -> None:
        try:
            import math

            import numpy as np
            import torch
        except ImportError:  # pragma: no cover
            self.skipTest("torch not installed")

        from box_constrain import CropBox

        means = torch.nn.Parameter(
            torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [10.0, 0.0, 0.0],
                ],
                dtype=torch.float32,
            )
        )
        # Box size 2 → limit log(0.16); start with linear scale 1.0 (log 0).
        scales = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.float32))
        splats = {
            "means": means,
            "scales": scales,
            "opacities": torch.nn.Parameter(torch.zeros(2)),
        }
        crop = CropBox.from_aabb(
            np.asarray([-1.0, -1.0, -1.0], dtype=np.float32),
            np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
        )
        n = self.bt.clamp_inbox_scales(splats, crop)
        self.assertGreaterEqual(n, 1)
        limit = math.log(0.08 * 2.0)
        self.assertTrue(torch.all(scales.data[0] <= limit + 1e-5))
        # Outside-box Gaussian left untouched.
        self.assertTrue(torch.allclose(scales.data[1], torch.zeros(3)))

    def test_prune_outside_aabb_optimizer_state_ok(self) -> None:
        try:
            import torch
        except ImportError:  # pragma: no cover — CI may lack torch
            self.skipTest("torch not installed")

        means = torch.nn.Parameter(
            torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [10.0, 0.0, 0.0],
                    [0.5, 0.0, 0.0],
                    [20.0, 0.0, 0.0],
                ],
                dtype=torch.float32,
            )
        )
        opacities = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        splats = {"means": means, "opacities": opacities}
        opt = torch.optim.Adam([means, opacities], lr=1e-3)
        loss = (opacities**2).sum() + (means**2).sum()
        loss.backward()
        opt.step()
        opt.zero_grad()
        state_before = {id(p): set(opt.state[p].keys()) for p in opt.param_groups[0]["params"]}
        param_ids_before = [id(p) for p in opt.param_groups[0]["params"]]

        n = self.bt.prune_outside_aabb(
            splats, [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], opacity_logit=-10.0
        )
        self.assertEqual(n, 2)
        self.assertTrue(torch.all(opacities.data[[1, 3]] == -10.0))
        self.assertTrue(torch.all(opacities.data[[0, 2]] == 0.0))
        self.assertEqual([id(p) for p in opt.param_groups[0]["params"]], param_ids_before)
        for p in opt.param_groups[0]["params"]:
            self.assertEqual(set(opt.state[p].keys()), state_before[id(p)])


if __name__ == "__main__":
    unittest.main()
