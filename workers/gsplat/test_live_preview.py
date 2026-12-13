#!/usr/bin/env python3
"""Unit tests for live_preview cadence / atomic write / cleanup."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

LIVE_PATH = Path(__file__).resolve().parent / "live_preview.py"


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


def load_live():
    spec = importlib.util.spec_from_file_location("r3d_live_preview", LIVE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class LivePreviewCadenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lp = load_live()

    def test_no_snap_before_first_window(self) -> None:
        self.assertFalse(
            self.lp.should_write_preview(100, last_step=None, last_wall=None, now=0.0)
        )
        self.assertFalse(
            self.lp.should_write_preview(799, last_step=None, last_wall=None, now=0.0)
        )

    def test_first_snap_in_window(self) -> None:
        self.assertTrue(
            self.lp.should_write_preview(800, last_step=None, last_wall=None, now=1.0)
        )
        self.assertTrue(
            self.lp.should_write_preview(1000, last_step=None, last_wall=None, now=1.0)
        )
        self.assertTrue(
            self.lp.should_write_preview(1200, last_step=None, last_wall=None, now=1.0)
        )

    def test_first_snap_after_missed_window(self) -> None:
        self.assertTrue(
            self.lp.should_write_preview(1500, last_step=None, last_wall=None, now=2.0)
        )

    def test_interval_gate_after_first(self) -> None:
        self.assertFalse(
            self.lp.should_write_preview(
                1600,
                last_step=1000,
                last_wall=10.0,
                now=15.0,
                interval_secs=10.0,
            )
        )
        self.assertTrue(
            self.lp.should_write_preview(
                1600,
                last_step=1000,
                last_wall=10.0,
                now=20.0,
                interval_secs=10.0,
            )
        )

    def test_same_step_not_repeated(self) -> None:
        self.assertFalse(
            self.lp.should_write_preview(
                1000, last_step=1000, last_wall=10.0, now=100.0, interval_secs=10.0
            )
        )


class LivePreviewIoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lp = load_live()

    def test_atomic_write_and_cleanup(self) -> None:
        with d_safe_tempdir(prefix="live-prev-") as tmp:
            root = Path(tmp)
            # Never land on C:\ for Windows agents.
            if os.name == "nt":
                self.assertFalse(str(root).upper().startswith("C:"), root)
            dest = root / "live_preview.ply"
            out = self.lp.atomic_write_bytes(dest, b"ply\nformat ascii 1.0\n")
            self.assertEqual(out, dest)
            self.assertTrue(dest.is_file())
            self.assertEqual(dest.read_bytes(), b"ply\nformat ascii 1.0\n")
            # No leftover temps.
            leftovers = list(root.glob("*.tmp"))
            self.assertEqual(leftovers, [])
            self.assertTrue(self.lp.cleanup_live_preview(dest))
            self.assertFalse(dest.exists())
            self.assertFalse(self.lp.cleanup_live_preview(dest))

    def test_atomic_replace_overwrites_in_place(self) -> None:
        with d_safe_tempdir(prefix="live-repl-") as tmp:
            root = Path(tmp)
            dest = root / "live_preview.ply"
            dest.write_bytes(b"old")
            src = root / "next.tmp"
            src.write_bytes(b"new-bytes")
            self.lp.atomic_replace_file(src, dest)
            self.assertEqual(dest.read_bytes(), b"new-bytes")
            self.assertFalse(src.exists())

    def test_placeholder_write(self) -> None:
        with d_safe_tempdir(prefix="live-ph-") as tmp:
            dest = Path(tmp) / "live_preview.ply"
            self.lp.write_placeholder_live_preview(dest, note="unit")
            text = dest.read_text(encoding="utf-8")
            self.assertIn("ply", text)
            self.assertIn("unit", text)


class LivePreviewEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lp = load_live()

    def test_emit_preview_ready_jsonl(self) -> None:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            self.lp.emit_preview_ready(Path("live_preview.ply"), iter_=420)
        line = buf.getvalue().strip()
        compact = line.replace(" ", "")
        self.assertIn('"type":"preview_ready"', compact)
        self.assertIn('"iter":420', compact)
        self.assertIn("live_preview.ply", line)


if __name__ == "__main__":
    unittest.main()
