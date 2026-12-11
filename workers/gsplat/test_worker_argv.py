#!/usr/bin/env python3
"""Unit tests for gsplat worker argv construction (mocked subprocess)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


WORKER_PATH = Path(__file__).resolve().parent / "worker.py"


def load_worker():
    spec = importlib.util.spec_from_file_location("r3d_gsplat_worker", WORKER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class BuildArgvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.worker = load_worker()

    def _config(
        self,
        strategy: str,
        *,
        data_dir: str = r"D:\captures\demo\sfm\undistorted",
        output_dir: str = r"D:\captures\demo\train",
        result_ply: str = r"D:\captures\demo\export\point_cloud.ply",
        cap_max: int = 2_000_000,
        max_steps: int = 30_000,
    ) -> dict:
        return {
            "data_dir": data_dir,
            "output_dir": output_dir,
            "result_ply": result_ply,
            "settings": {
                "strategy": strategy,
                "cap_max": cap_max,
                "max_steps": max_steps,
                "antialiased": True,
            },
        }

    def test_mcmc_cli_args(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")
        argv = self.worker.build_simple_trainer_argv(self._config("mcmc"), trainer=trainer)
        self.assertEqual(argv[0], str(trainer))
        self.assertEqual(argv[1], "mcmc")
        self.assertIn("--disable_viewer", argv)
        self.assertIn("--save_ply", argv)
        self.assertEqual(argv[argv.index("--ply_steps") + 1], "30000")
        self.assertEqual(argv[argv.index("--strategy.cap-max") + 1], "2000000")
        self.assertNotIn("--cap_max", argv)
        self.assertEqual(argv[argv.index("--data_factor") + 1], "1")
        self.assertNotIn("--strategy.absgrad", argv)
        self.assertIn("--antialiased", argv)

    def test_absgrad_maps_to_default_subcommand(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")
        argv = self.worker.build_simple_trainer_argv(
            self._config("absgrad", cap_max=500_000, max_steps=10_000),
            trainer=trainer,
        )
        self.assertEqual(argv[1], "default")
        self.assertIn("--strategy.absgrad", argv)
        self.assertEqual(argv[argv.index("--strategy.cap-max") + 1], "500000")
        self.assertEqual(argv[argv.index("--ply_steps") + 1], "10000")
        self.assertEqual(argv[argv.index("--data_factor") + 1], "1")
        self.assertIn("--disable_viewer", argv)
        self.assertIn("--save_ply", argv)
        self.assertNotIn("--cap_max", argv)

    def test_missing_trainer_message(self) -> None:
        with mock.patch.dict("os.environ", {"GSPLAT_SIMPLE_TRAINER": ""}, clear=False):
            with mock.patch.dict(sys.modules, {"gsplat": mock.MagicMock(__file__="/site/gsplat/__init__.py")}):
                with self.assertRaises(RuntimeError) as ctx:
                    self.worker.find_simple_trainer()
        msg = str(ctx.exception)
        self.assertIn("pip wheel", msg)
        self.assertIn("GSPLAT_SIMPLE_TRAINER", msg)

    def test_real_train_subprocess_utf8_and_mcmc_argv(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")

        class FakeStdout:
            def __iter__(self):
                return iter(["step 1\n"])

        class FakeProc:
            def __init__(self):
                self.stdout = FakeStdout()

            def wait(self):
                return 0

        captured: dict = {}

        def fake_popen(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return FakeProc()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "train"
            out.mkdir()
            ply_src = out / "point_cloud_30000.ply"
            ply_src.write_text("ply\n", encoding="utf-8")
            result = tmp_path / "export" / "point_cloud.ply"
            config = self._config(
                "mcmc",
                data_dir=str(tmp_path / "undistorted"),
                output_dir=str(out),
                result_ply=str(result),
            )

            with (
                mock.patch.object(self.worker, "find_simple_trainer", return_value=trainer),
                mock.patch.dict(sys.modules, {"torch": mock.MagicMock()}),
                mock.patch("subprocess.Popen", side_effect=fake_popen),
                mock.patch.object(self.worker, "emit"),
                mock.patch.object(self.worker, "emit_progress"),
            ):
                got = self.worker.real_train(config)

            self.assertTrue(got.is_file())
            self.assertEqual(captured["kwargs"].get("encoding"), "utf-8")
            self.assertEqual(captured["kwargs"].get("errors"), "replace")
            env = captured["kwargs"].get("env") or {}
            self.assertEqual(env.get("PYTHONUTF8"), "1")
            argv = captured["args"][0]
            self.assertEqual(argv[2], "mcmc")
            self.assertIn("--strategy.cap-max", argv)
            self.assertIn("--disable_viewer", argv)
            self.assertIn("--save_ply", argv)
            self.assertNotIn("--cap_max", argv)

    def test_real_train_absgrad_argv(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")

        class FakeProc:
            def __init__(self):
                self.stdout = iter([])

            def wait(self):
                return 0

        captured: dict = {}

        def fake_popen(*args, **kwargs):
            captured["args"] = args
            return FakeProc()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "train"
            out.mkdir()
            (out / "out.ply").write_text("ply\n", encoding="utf-8")
            config = self._config(
                "absgrad",
                data_dir=str(tmp_path / "undistorted"),
                output_dir=str(out),
                result_ply=str(tmp_path / "export" / "point_cloud.ply"),
                cap_max=500_000,
                max_steps=10_000,
            )
            with (
                mock.patch.object(self.worker, "find_simple_trainer", return_value=trainer),
                mock.patch.dict(sys.modules, {"torch": mock.MagicMock()}),
                mock.patch("subprocess.Popen", side_effect=fake_popen),
                mock.patch.object(self.worker, "emit"),
                mock.patch.object(self.worker, "emit_progress"),
            ):
                self.worker.real_train(config)

        argv = captured["args"][0]
        self.assertEqual(argv[2], "default")
        self.assertIn("--strategy.absgrad", argv)
        self.assertEqual(argv[argv.index("--strategy.cap-max") + 1], "500000")


if __name__ == "__main__":
    unittest.main()
