#!/usr/bin/env python3
"""Unit tests for gsplat worker argv construction (mocked subprocess)."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock



def _d_safe_tmp_root() -> Path:
    for key in ("ROUND3DSPLAT_TEST_TMP", "CARGO_TARGET_DIR"):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            root = Path(raw)
            if key == "CARGO_TARGET_DIR":
                root = root / "test-tmp"
            if os.name == "nt" and str(root).upper().startswith("C:"):
                continue
            root.mkdir(parents=True, exist_ok=True)
            return root
    root = Path(r"D:\_CursorProjects\tmp\test-tmp")
    root.mkdir(parents=True, exist_ok=True)
    return root


def d_safe_tempdir(**kwargs):
    kwargs.setdefault("dir", str(_d_safe_tmp_root()))
    return tempfile.TemporaryDirectory(**kwargs)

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
        data_factor: int = 1,
        live_preview: bool = False,
    ) -> dict:
        return {
            "data_dir": data_dir,
            "output_dir": output_dir,
            "result_ply": result_ply,
            "live_preview": live_preview,
            "settings": {
                "strategy": strategy,
                "cap_max": cap_max,
                "max_steps": max_steps,
                "antialiased": True,
                "data_factor": data_factor,
            },
        }

    def test_live_preview_selects_box_trainer_without_crop(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")
        with mock.patch.dict(os.environ, {"ROUND3DSPLAT_DATA_FACTOR": ""}, clear=False):
            argv = self.worker.build_simple_trainer_argv(
                self._config("mcmc", live_preview=True), trainer=trainer
            )
        self.assertTrue(str(argv[0]).endswith("box_trainer.py"), argv[0])
        self.assertEqual(argv[1], "mcmc")

    def test_mcmc_cli_args(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")
        with mock.patch.dict(os.environ, {"ROUND3DSPLAT_DATA_FACTOR": ""}, clear=False):
            argv = self.worker.build_simple_trainer_argv(self._config("mcmc"), trainer=trainer)
        self.assertEqual(argv[0], str(trainer.expanduser().resolve()))
        self.assertEqual(argv[1], "mcmc")
        self.assertIn("--disable_viewer", argv)
        self.assertIn("--disable_video", argv)
        self.assertIn("--save_ply", argv)
        self.assertEqual(argv[argv.index("--ply_steps") + 1], "30000")
        self.assertEqual(argv[argv.index("--strategy.cap-max") + 1], "2000000")
        self.assertNotIn("--cap_max", argv)
        self.assertEqual(argv[argv.index("--data_factor") + 1], "1")
        self.assertNotIn("--strategy.absgrad", argv)
        self.assertIn("--antialiased", argv)
        # Paths must be absolute so cwd=examples/ spawn cannot break them.
        self.assertTrue(Path(argv[argv.index("--data_dir") + 1]).is_absolute())
        self.assertTrue(Path(argv[argv.index("--result_dir") + 1]).is_absolute())

    def test_absgrad_maps_to_default_subcommand(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")
        with mock.patch.dict(os.environ, {"ROUND3DSPLAT_DATA_FACTOR": ""}, clear=False):
            argv = self.worker.build_simple_trainer_argv(
                self._config("absgrad", cap_max=500_000, max_steps=10_000, data_factor=2),
                trainer=trainer,
            )
        self.assertEqual(argv[1], "default")
        self.assertIn("--strategy.absgrad", argv)
        self.assertNotIn("--strategy.cap-max", argv)
        self.assertEqual(argv[argv.index("--ply_steps") + 1], "10000")
        self.assertEqual(argv[argv.index("--data_factor") + 1], "2")
        self.assertIn("--disable_viewer", argv)
        self.assertIn("--disable_video", argv)
        self.assertIn("--save_ply", argv)
        self.assertNotIn("--cap_max", argv)

    def test_data_factor_from_settings(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")
        with mock.patch.dict(os.environ, {"ROUND3DSPLAT_DATA_FACTOR": ""}, clear=False):
            argv = self.worker.build_simple_trainer_argv(
                self._config("mcmc", data_factor=4),
                trainer=trainer,
            )
        self.assertEqual(argv[argv.index("--data_factor") + 1], "4")

    def test_data_factor_env_overrides_settings(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")
        with mock.patch.dict(os.environ, {"ROUND3DSPLAT_DATA_FACTOR": "2"}, clear=False):
            argv = self.worker.build_simple_trainer_argv(
                self._config("mcmc", data_factor=1),
                trainer=trainer,
            )
        self.assertEqual(argv[argv.index("--data_factor") + 1], "2")

    def test_data_factor_rejects_invalid(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self.worker.resolve_data_factor({"data_factor": 3})
        self.assertIn("invalid data_factor", str(ctx.exception))

    def test_data_factor_none_falls_back_to_one(self) -> None:
        with mock.patch.dict(os.environ, {"ROUND3DSPLAT_DATA_FACTOR": ""}, clear=False):
            self.assertEqual(self.worker.resolve_data_factor({"data_factor": None}), 1)
            self.assertEqual(self.worker.resolve_data_factor({}), 1)

    def test_crop_aabb_selects_box_trainer_script(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")
        with d_safe_tempdir() as tmp:
            root = Path(tmp)
            data = root / "sfm" / "undistorted"
            out = root / "train"
            out.mkdir(parents=True)
            sparse0 = data / "sparse" / "0"
            sparse0.mkdir(parents=True)
            # Enough seed points inside the box for the filter + some outside.
            lines = ["# pts\n"]
            for i in range(12):
                lines.append(f"{i} {0.01 * i} 0.0 0.0 255 255 255 0.1\n")
            for i in range(5):
                lines.append(f"{100 + i} {10.0 + i} 0.0 0.0 0 0 0 0.1\n")
            pts = sparse0 / "points3D.txt"
            original_bytes = "".join(lines).encode("utf-8")
            pts.write_bytes(original_bytes)
            (sparse0 / "cameras.txt").write_text("#\n", encoding="utf-8")
            (sparse0 / "images.txt").write_text("#\n", encoding="utf-8")
            (data / "images").mkdir()
            cfg = self._config("mcmc", data_dir=str(data), output_dir=str(out))
            cfg["crop_aabb"] = {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}
            import numpy as np

            eye = np.eye(4, dtype=np.float64)
            with (
                mock.patch.dict(
                    os.environ,
                    {"ROUND3DSPLAT_DATA_FACTOR": "", "ROUND3DSPLAT_TEST_EVERY": ""},
                    clear=False,
                ),
                mock.patch.object(self.worker, "emit"),
                mock.patch.object(self.worker, "ensure_downsampled_images"),
                mock.patch(
                    "box_constrain.compute_normalize_transform_for_data_dir",
                    return_value=eye,
                ),
            ):
                # 11 fake images → prod default test_every=10000 for <20 imgs.
                img_dir = data / "images"
                for i in range(11):
                    (img_dir / f"img{i:02d}.jpg").write_bytes(b"x")
                argv = self.worker.build_simple_trainer_argv(cfg, trainer=trainer)
                # Env is restored when patch.dict exits — assert inside the block.
                self.assertEqual(
                    os.environ.get("GSPLAT_SIMPLE_TRAINER"),
                    str(trainer.resolve()),
                )
                # Option 1: world crop for preview/export only — no mid-train OBB env.
                self.assertIn("ROUND3DSPLAT_CROP_OBB_WORLD", os.environ)
                self.assertNotIn("ROUND3DSPLAT_CROP_OBB", os.environ)
                self.assertNotIn("ROUND3DSPLAT_CROP_AABB", os.environ)
            self.assertTrue(argv[0].endswith("box_trainer.py"))
            # M15: keep normalize-world-space ON; train uncropped; isolate at export.
            self.assertNotIn("--no-normalize-world-space", argv)
            self.assertEqual(argv[argv.index("--test_every") + 1], "10000")
            # Default _config max_steps=30_000 → refine_stop = int(0.8 * 30000) = 24000.
            self.assertEqual(argv[argv.index("--strategy.refine-stop-iter") + 1], "24000")
            self.assertTrue((out / "normalize_transform.npy").is_file())
            train_data = Path(argv[argv.index("--data_dir") + 1])
            # Train on full scene — no seed-filtered data_cropped staging.
            self.assertEqual(train_data, data.resolve())
            self.assertFalse((out / "data_cropped").exists())
            # Original sfm/undistorted points3D must stay byte-identical.
            self.assertEqual(pts.read_bytes(), original_bytes)

    def test_finds_bundled_examples_without_env(self) -> None:
        """Portable / in-tree workers/gsplat/examples/ must win without GSPLAT_SIMPLE_TRAINER."""
        with mock.patch.dict("os.environ", {"GSPLAT_SIMPLE_TRAINER": ""}, clear=False):
            path = self.worker.find_simple_trainer()
        self.assertEqual(path.name, "simple_trainer.py")
        self.assertTrue(path.is_file())
        self.assertEqual(path.parent.name, "examples")

    def test_missing_trainer_message(self) -> None:
        with mock.patch.dict("os.environ", {"GSPLAT_SIMPLE_TRAINER": ""}, clear=False):
            with mock.patch.object(
                self.worker, "_simple_trainer_candidates", return_value=[]
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    self.worker.find_simple_trainer()
        msg = str(ctx.exception)
        self.assertIn("examples/simple_trainer.py", msg)
        self.assertIn("GSPLAT_SIMPLE_TRAINER", msg)

    def test_real_train_subprocess_utf8_and_mcmc_argv(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")

        class FakeStdout:
            def __init__(self, text: str = "step 1\n"):
                self._data = text
                self._i = 0

            def read(self, n: int = -1) -> str:
                if self._i >= len(self._data):
                    return ""
                if n is None or n < 0:
                    chunk = self._data[self._i :]
                    self._i = len(self._data)
                    return chunk
                chunk = self._data[self._i : self._i + n]
                self._i += len(chunk)
                return chunk

        class FakeProc:
            def __init__(self, out_dir: Path):
                self.stdout = FakeStdout()
                self._out_dir = out_dir

            def wait(self):
                # Write after train_start so mtime gate accepts the artifact.
                (self._out_dir / "point_cloud_29999.ply").write_text("ply\n", encoding="utf-8")
                return 0

        captured: dict = {}

        with d_safe_tempdir() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "train"
            out.mkdir()
            result = tmp_path / "export" / "point_cloud.ply"
            config = self._config(
                "mcmc",
                data_dir=str(tmp_path / "undistorted"),
                output_dir=str(out),
                result_ply=str(result),
            )

            def fake_popen(*args, **kwargs):
                captured["args"] = args
                captured["kwargs"] = kwargs
                return FakeProc(out)

            with (
                mock.patch.object(self.worker, "find_simple_trainer", return_value=trainer),
                mock.patch.object(self.worker, "find_vcvars64", return_value=None),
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
            self.assertIn("--disable_video", argv)
            self.assertIn("--save_ply", argv)
            self.assertNotIn("--cap_max", argv)
            self.assertTrue(Path(argv[argv.index("--data_dir") + 1]).is_absolute())
            self.assertTrue(Path(argv[argv.index("--result_dir") + 1]).is_absolute())
            env = captured["kwargs"].get("env") or {}
            if os.name == "nt":
                ext = str(env.get("TORCH_EXTENSIONS_DIR") or "")
                self.assertTrue(ext, "TORCH_EXTENSIONS_DIR must be set")
                self.assertFalse(ext.upper().startswith("C:"))
                self.assertTrue(ext.replace("/", "\\").endswith("torch-extensions"))
                temp = str(env.get("TEMP") or "")
                self.assertTrue(temp, "TEMP must be set")
                self.assertFalse(temp.upper().startswith("C:"))

    def test_configure_train_env_windows_torch_ext(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-only TORCH_EXTENSIONS_DIR policy")
        env = self.worker.configure_train_env(
            {"TEMP": r"C:\Users\someone\AppData\Local\Temp", "TMP": r"C:\Temp"}
        )
        cache = self.worker._runtime_cache_root()
        self.assertEqual(env["TORCH_EXTENSIONS_DIR"], str(cache / "torch-extensions"))
        self.assertEqual(Path(env["TEMP"]).resolve(), (cache / "tmp").resolve())
        self.assertEqual(Path(env["TMP"]).resolve(), (cache / "tmp").resolve())
        self.assertFalse(str(Path(env["TEMP"]).resolve()).upper().startswith("C:"))

    def test_real_train_absgrad_argv(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")

        class FakeStdout:
            def read(self, n: int = -1) -> str:
                return ""

        class FakeProc:
            def __init__(self, out_dir: Path):
                self.stdout = FakeStdout()
                self._out_dir = out_dir

            def wait(self):
                (self._out_dir / "point_cloud_9999.ply").write_text("ply\n", encoding="utf-8")
                return 0

        captured: dict = {}

        with d_safe_tempdir() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "train"
            out.mkdir()
            config = self._config(
                "absgrad",
                data_dir=str(tmp_path / "undistorted"),
                output_dir=str(out),
                result_ply=str(tmp_path / "export" / "point_cloud.ply"),
                cap_max=500_000,
                max_steps=10_000,
            )

            def fake_popen(*args, **kwargs):
                captured["args"] = args
                return FakeProc(out)

            with (
                mock.patch.object(self.worker, "find_simple_trainer", return_value=trainer),
                mock.patch.object(self.worker, "find_vcvars64", return_value=None),
                mock.patch.dict(sys.modules, {"torch": mock.MagicMock()}),
                mock.patch("subprocess.Popen", side_effect=fake_popen),
                mock.patch.object(self.worker, "emit"),
                mock.patch.object(self.worker, "emit_progress"),
            ):
                self.worker.real_train(config)

        argv = captured["args"][0]
        self.assertEqual(argv[2], "default")
        self.assertIn("--strategy.absgrad", argv)
        self.assertIn("--disable_video", argv)
        self.assertNotIn("--strategy.cap-max", argv)

    def test_nonzero_exit_requires_final_step_ply(self) -> None:
        trainer = Path("/repo/examples/simple_trainer.py")

        class FakeStdout:
            def read(self, n: int = -1) -> str:
                return ""

        class FakeProc:
            def __init__(self):
                self.stdout = FakeStdout()

            def wait(self):
                return 1

        with d_safe_tempdir() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "train"
            out.mkdir()
            # Stale mid-run PLY must not count as success on nonzero exit.
            (out / "point_cloud_1000.ply").write_text("ply\n", encoding="utf-8")
            config = self._config(
                "mcmc",
                data_dir=str(tmp_path / "undistorted"),
                output_dir=str(out),
                result_ply=str(tmp_path / "export" / "point_cloud.ply"),
                max_steps=30_000,
            )
            with (
                mock.patch.object(self.worker, "find_simple_trainer", return_value=trainer),
                mock.patch.object(self.worker, "find_vcvars64", return_value=None),
                mock.patch.dict(sys.modules, {"torch": mock.MagicMock()}),
                mock.patch("subprocess.Popen", return_value=FakeProc()),
                mock.patch.object(self.worker, "emit"),
                mock.patch.object(self.worker, "emit_progress"),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    self.worker.real_train(config)
            self.assertIn("exited 1", str(ctx.exception))
            self.assertIn("point_cloud_29999.ply", str(ctx.exception))


class ProgressParseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.worker = load_worker()

    def test_tqdm_cr_chunk_with_loss_and_fraction(self) -> None:
        chunk = "loss=0.042| sh degree=0|:  45%|████| 13500/30000 [01:23<01:45, 98.12it/s]"
        parsed = self.worker.parse_simple_trainer_progress(chunk, max_iter=30_000)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["iter"], 13500)
        self.assertEqual(parsed["max_iter"], 30000)
        self.assertAlmostEqual(parsed["fraction"], 0.45, places=5)
        self.assertAlmostEqual(parsed["loss"], 0.042, places=5)
        self.assertNotIn("psnr", parsed)  # eval-only; UI shows ~PSNR from loss

    def test_eval_psnr_line(self) -> None:
        chunk = "PSNR: 28.125, SSIM: 0.9123, LPIPS: 0.045"
        parsed = self.worker.parse_simple_trainer_progress(chunk, max_iter=30_000)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertAlmostEqual(parsed["psnr"], 28.125, places=5)

    def test_step_line_uses_max_iter(self) -> None:
        parsed = self.worker.parse_simple_trainer_progress("Step: 6999 {'mem': 1.2}", max_iter=30_000)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["iter"], 6999)
        self.assertEqual(parsed["max_iter"], 30000)
        self.assertAlmostEqual(parsed["fraction"], 6999 / 30000, places=5)

    def test_iter_cr_lf_chunks_splits_carriage_return(self) -> None:
        class FakeStream:
            def __init__(self):
                self._parts = ["loss=0.1| 10/100\r", "loss=0.05| 50/100\n", ""]
                self._i = 0

            def read(self, n: int = -1) -> str:
                if self._i >= len(self._parts):
                    return ""
                part = self._parts[self._i]
                self._i += 1
                return part

        chunks = list(self.worker.iter_cr_lf_chunks(FakeStream()))
        self.assertEqual(len(chunks), 2)
        self.assertIn("10/100", chunks[0])
        self.assertIn("50/100", chunks[1])


class PathBootstrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.worker = load_worker()

    def test_ensure_venv_scripts_on_path_prepends_scripts(self) -> None:
        scripts = str(Path(sys.executable).resolve().parent)
        with mock.patch.dict(
            os.environ,
            {"PATH": "C:\\other", "CUDA_HOME": "", "CUDA_PATH": ""},
            clear=False,
        ):
            self.worker.ensure_venv_scripts_on_path()
            parts = os.environ["PATH"].split(os.pathsep)
            self.assertEqual(parts[0], scripts)

    def test_ensure_venv_scripts_on_path_prepends_cuda_bin(self) -> None:
        scripts = str(Path(sys.executable).resolve().parent)
        # Use a POSIX-style CUDA_HOME so PATH splitting stays portable on Linux CI
        # (a Windows ``C:\...`` value would split on ``:`` under os.pathsep).
        cuda_home = "/usr/local/cuda-12.8"
        with mock.patch.dict(
            os.environ,
            {
                "PATH": "C:\\other" if os.name == "nt" else "/other",
                "CUDA_HOME": cuda_home,
                "CUDA_PATH": "",
            },
            clear=False,
        ):
            self.worker.ensure_venv_scripts_on_path()
            parts = os.environ["PATH"].split(os.pathsep)
            self.assertEqual(parts[0], scripts)
            self.assertEqual(parts[1], str(Path(cuda_home) / "bin"))


if __name__ == "__main__":
    unittest.main()

