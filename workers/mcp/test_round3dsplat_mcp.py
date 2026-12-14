#!/usr/bin/env python3
"""Unit tests for Round3DSplat MCP live-status helpers (HTTP + file fallback)."""

from __future__ import annotations

import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import round3dsplat_mcp as mcp  # noqa: E402


def _test_tmp_root() -> Path:
    """Never C:\\ — prefer CARGO_TARGET_DIR/test-tmp or D:\\_CursorProjects\\tmp."""
    cargo = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if cargo:
        p = Path(cargo) / "test-tmp" / "mcp"
        if not str(p).lower().startswith("c:"):
            p.mkdir(parents=True, exist_ok=True)
            return p
    root = Path(r"D:\_CursorProjects\tmp") / "test-tmp" / "mcp"
    # Linux CI fallback when D: is absent.
    if os.name != "nt":
        root = Path(os.environ.get("TMPDIR") or "/tmp") / "r3d-mcp-test-tmp"
    root.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        assert not str(root).lower().startswith("c:"), root
    return root


SAMPLE_STATUS = {
    "schema_version": 1,
    "updated_at_unix_ms": 1,
    "input_path": r"D:\media\clip.mp4",
    "project_root": r"D:\out\proj",
    "ply_path": r"D:\out\proj\export\point_cloud.ply",
    "job_id": "train-1",
    "stage": "Training",
    "progress": 0.25,
    "iter": 100,
    "max_iter": 400,
    "psnr": 28.5,
    "loss": 0.02,
    "elapsed_secs": 12.5,
    "running": True,
    "last_error": None,
    "crop_kept": 10,
    "crop_total": 100,
    "crop_enabled": True,
    "crop_obb": {
        "center": [0.0, 1.0, 0.0],
        "size": [2.0, 2.0, 2.0],
        "rotation_deg": [0.0, 10.0, 0.0],
    },
    "gizmo_mode": "resize",
    "fps": 60.0,
}


class _StatusHandler(BaseHTTPRequestHandler):
    status_payload = SAMPLE_STATUS
    log_lines = ["a", "b", "c"]

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/health"):
            body = b'{"ok":true}'
        elif self.path.startswith("/status"):
            body = json.dumps(self.status_payload).encode("utf-8")
        elif self.path.startswith("/logs"):
            body = json.dumps({"lines": self.log_lines, "tail": 100}).encode("utf-8")
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_server() -> tuple[HTTPServer, str]:
    server = HTTPServer(("127.0.0.1", 0), _StatusHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


class McpLiveStatusTests(unittest.TestCase):
    def test_status_base_url_uses_status_port_env(self):
        with mock.patch.dict(os.environ, {"ROUND3DSPLAT_STATUS_PORT": "48111"}, clear=False):
            self.assertEqual(mcp.status_port(), 48111)
            self.assertEqual(mcp.status_base_url(), "http://127.0.0.1:48111")

    def test_fetch_status_prefers_http(self):
        server, base = _start_server()
        try:
            data, source = mcp.fetch_status(base_url=base, timeout=1.0)
            self.assertEqual(source, "http")
            self.assertEqual(data["stage"], "Training")
            self.assertEqual(data["job_id"], "train-1")
        finally:
            server.shutdown()
            server.server_close()

    def test_fetch_status_falls_back_to_file(self):
        root = _test_tmp_root() / f"status-file-{os.getpid()}"
        root.mkdir(parents=True, exist_ok=True)
        path = root / "live_status.json"
        path.write_text(json.dumps(SAMPLE_STATUS), encoding="utf-8")
        try:
            data, source = mcp.fetch_status(
                base_url="http://127.0.0.1:1",
                json_path=path,
                timeout=0.15,
            )
            self.assertEqual(source, "file")
            self.assertEqual(data["iter"], 100)
            self.assertEqual(data["crop_kept"], 10)
        finally:
            path.unlink(missing_ok=True)

    def test_fetch_logs_http(self):
        server, base = _start_server()
        try:
            data, source = mcp.fetch_logs(tail=2, base_url=base, timeout=1.0)
            self.assertEqual(source, "http")
            self.assertEqual(data["lines"], ["a", "b", "c"])
        finally:
            server.shutdown()
            server.server_close()

    def test_fetch_logs_offline_reads_job_log(self):
        root = _test_tmp_root() / f"offline-logs-{os.getpid()}"
        proj = root / "proj"
        job_id = "train-42"
        log_dir = proj / "jobs" / job_id
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "job.log").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
        status = dict(SAMPLE_STATUS)
        status["project_root"] = str(proj)
        status["job_id"] = job_id
        status_path = root / "live_status.json"
        status_path.write_text(json.dumps(status), encoding="utf-8")
        try:
            data, source = mcp.fetch_logs(
                tail=2,
                base_url="http://127.0.0.1:1",
                json_path=status_path,
                timeout=0.15,
            )
            self.assertEqual(source, "file")
            self.assertEqual(data["lines"], ["beta", "gamma"])
            self.assertEqual(data["job_id"], job_id)
            self.assertTrue(str(data["job_log"]).endswith(f"jobs{os.sep}{job_id}{os.sep}job.log") or data[
                "job_log"
            ].endswith(f"jobs/{job_id}/job.log"))
        finally:
            pass

    def test_tool_extractors(self):
        job = mcp.active_job_from_status(SAMPLE_STATUS)
        self.assertTrue(job["running"])
        self.assertEqual(job["iter"], 100)
        crop = mcp.crop_obb_from_status(SAMPLE_STATUS)
        self.assertEqual(crop["kept"], 10)
        self.assertEqual(crop["obb"]["rotation_deg"][1], 10.0)
        err = mcp.last_error_from_status(SAMPLE_STATUS)
        self.assertIsNone(err["last_error"])

    def test_call_tool_get_status_file_fallback(self):
        root = _test_tmp_root() / f"tool-fallback-{os.getpid()}"
        root.mkdir(parents=True, exist_ok=True)
        path = root / "live_status.json"
        payload = dict(SAMPLE_STATUS)
        payload["last_error"] = "boom"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with mock.patch.dict(
            os.environ,
            {
                "ROUND3DSPLAT_LIVE_STATUS_JSON": str(path),
                "ROUND3DSPLAT_STATUS_PORT": "1",
            },
            clear=False,
        ):
            with mock.patch.object(mcp, "status_base_url", return_value="http://127.0.0.1:1"):
                with mock.patch.object(mcp, "HTTP_TIMEOUT_S", 0.15):
                    out = mcp.call_tool("get_status")
                    self.assertEqual(out["_source"], "file")
                    self.assertEqual(out["last_error"], "boom")
                    err = mcp.call_tool("get_last_error")
                    self.assertEqual(err["last_error"], "boom")
                    job = mcp.call_tool("get_active_job")
                    self.assertEqual(job["stage"], "Training")
                    crop = mcp.call_tool("get_crop_obb")
                    self.assertEqual(crop["total"], 100)

    def test_handle_rpc_tools_list_and_call(self):
        listed = mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = {t["name"] for t in listed["result"]["tools"]}
        self.assertEqual(
            names,
            {"get_status", "get_logs", "get_active_job", "get_crop_obb", "get_last_error"},
        )
        with mock.patch.object(mcp, "fetch_status", return_value=(SAMPLE_STATUS, "file")):
            resp = mcp.handle_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "get_active_job", "arguments": {}},
                }
            )
            self.assertFalse(resp["result"]["isError"])
            text = resp["result"]["content"][0]["text"]
            self.assertIn("Training", text)


if __name__ == "__main__":
    unittest.main()
