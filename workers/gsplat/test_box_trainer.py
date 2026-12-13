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

                with mock.patch.object(self.bt, "prune_outside_aabb", side_effect=counting_prune):
                    result = st.Runner.train(FakeRunner())
                    self.assertEqual(result, "ok")
            finally:
                uninstall()

        # Steps 500, 1000, 1500 → 3 prune calls (100 and 999 skipped).
        self.assertEqual(len(prune_calls), 3)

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
