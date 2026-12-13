#!/usr/bin/env python3
"""Round3DSplat live-status MCP server (stdio JSON-RPC).

Tools (HTTP first, then ``<exe_dir>/runtime_state/live_status.json`` fallback):
  - get_status
  - get_logs
  - get_active_job
  - get_crop_obb
  - get_last_error

Default status URL: ``http://127.0.0.1:47321`` (``ROUND3DSPLAT_STATUS_PORT``).
Optional ``ROUND3DSPLAT_LIVE_STATUS_JSON`` overrides the on-disk fallback path.
Optional ``ROUND3DSPLAT_EXE_DIR`` selects ``<exe_dir>/runtime_state/live_status.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_PORT = 47321
HTTP_TIMEOUT_S = 0.35
PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "round3dsplat"
SERVER_VERSION = "0.1.0"

TOOLS = [
    {
        "name": "get_status",
        "description": "Full live status snapshot (scene paths, job, crop, gizmo, FPS).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_logs",
        "description": "Recent status log lines (ring buffer / HTTP /logs).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tail": {
                    "type": "integer",
                    "description": "Number of trailing lines (default 100).",
                    "minimum": 1,
                    "maximum": 1000,
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_active_job",
        "description": "Active job stage/progress/iter/psnr/loss/elapsed/running.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_crop_obb",
        "description": "Crop OBB pose plus kept/total counts.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_last_error",
        "description": "Last pipeline/UI error string, if any.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


def status_port() -> int:
    raw = os.environ.get("ROUND3DSPLAT_STATUS_PORT", "").strip()
    if not raw:
        return DEFAULT_PORT
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_PORT


def status_base_url(port: int | None = None) -> str:
    p = status_port() if port is None else port
    return f"http://127.0.0.1:{p}"


def live_status_json_path() -> Path | None:
    override = os.environ.get("ROUND3DSPLAT_LIVE_STATUS_JSON", "").strip()
    if override:
        return Path(override)
    exe_dir = os.environ.get("ROUND3DSPLAT_EXE_DIR", "").strip()
    if exe_dir:
        return Path(exe_dir) / "runtime_state" / "live_status.json"
    # Portable layout: MCP staged at runtime/mcp/ → exe_dir is parent of runtime/
    here = Path(__file__).resolve()
    # .../runtime/mcp/round3dsplat_mcp.py → exe_dir = runtime.parent
    if here.parent.name == "mcp" and here.parent.parent.name == "runtime":
        return here.parent.parent.parent / "runtime_state" / "live_status.json"
    return None


def http_get_json(url: str, timeout: float = HTTP_TIMEOUT_S) -> Any:
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 — loopback only
        body = resp.read().decode("utf-8")
    return json.loads(body)


def read_live_status_file(path: Path | None = None) -> dict[str, Any]:
    p = path if path is not None else live_status_json_path()
    if p is None:
        raise FileNotFoundError("live_status.json path unknown (set ROUND3DSPLAT_LIVE_STATUS_JSON)")
    text = p.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("live_status.json is not an object")
    return data


def fetch_status(
    *,
    base_url: str | None = None,
    json_path: Path | None = None,
    timeout: float = HTTP_TIMEOUT_S,
) -> tuple[dict[str, Any], str]:
    """Return (status_dict, source) where source is ``http`` or ``file``."""
    url = (base_url or status_base_url()).rstrip("/") + "/status"
    try:
        data = http_get_json(url, timeout=timeout)
        if isinstance(data, dict):
            return data, "http"
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError):
        pass
    data = read_live_status_file(json_path)
    return data, "file"


def job_log_path_from_status(status: dict[str, Any]) -> Path | None:
    root = status.get("project_root")
    job_id = status.get("job_id")
    if not root or not job_id:
        return None
    return Path(str(root)) / "jobs" / str(job_id) / "job.log"


def tail_file_lines(path: Path, n: int) -> list[str]:
    """Return the last ``n`` lines of a text file (stdlib, small files OK)."""
    if n <= 0 or not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if not lines:
        return []
    return lines[-n:]


def fetch_logs(
    tail: int = 100,
    *,
    base_url: str | None = None,
    json_path: Path | None = None,
    timeout: float = HTTP_TIMEOUT_S,
) -> tuple[dict[str, Any], str]:
    url = (base_url or status_base_url()).rstrip("/") + f"/logs?tail={int(tail)}"
    try:
        data = http_get_json(url, timeout=timeout)
        if isinstance(data, dict):
            return data, "http"
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError):
        pass
    # Offline: live_status.json → project_root/jobs/<job_id>/job.log tail.
    status, _status_source = fetch_status(base_url=base_url, json_path=json_path, timeout=timeout)
    log_path = job_log_path_from_status(status)
    lines = tail_file_lines(log_path, int(tail)) if log_path is not None else []
    return {
        "lines": lines,
        "tail": int(tail),
        "job_id": status.get("job_id"),
        "project_root": status.get("project_root"),
        "job_log": str(log_path) if log_path is not None else None,
    }, "file"


def active_job_from_status(status: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": status.get("job_id"),
        "stage": status.get("stage"),
        "progress": status.get("progress"),
        "iter": status.get("iter"),
        "max_iter": status.get("max_iter"),
        "psnr": status.get("psnr"),
        "loss": status.get("loss"),
        "elapsed_secs": status.get("elapsed_secs"),
        "running": status.get("running"),
    }


def crop_obb_from_status(status: dict[str, Any]) -> dict[str, Any]:
    return {
        "kept": status.get("crop_kept"),
        "total": status.get("crop_total"),
        "enabled": status.get("crop_enabled"),
        "obb": status.get("crop_obb"),
    }


def last_error_from_status(status: dict[str, Any]) -> dict[str, Any]:
    return {"last_error": status.get("last_error")}


def call_tool(name: str, arguments: dict[str, Any] | None = None) -> Any:
    arguments = arguments or {}
    if name == "get_status":
        data, source = fetch_status()
        data = dict(data)
        data["_source"] = source
        return data
    if name == "get_logs":
        tail = int(arguments.get("tail", 100))
        data, source = fetch_logs(tail=tail)
        data = dict(data)
        data["_source"] = source
        return data
    if name == "get_active_job":
        data, source = fetch_status()
        out = active_job_from_status(data)
        out["_source"] = source
        return out
    if name == "get_crop_obb":
        data, source = fetch_status()
        out = crop_obb_from_status(data)
        out["_source"] = source
        return out
    if name == "get_last_error":
        data, source = fetch_status()
        out = last_error_from_status(data)
        out["_source"] = source
        return out
    raise ValueError(f"unknown tool: {name}")


def _result_content(payload: Any) -> dict[str, Any]:
    text = json.dumps(payload, indent=2, sort_keys=True)
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _error_content(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


def handle_rpc(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one MCP JSON-RPC message; return a response dict or None (notifications)."""
    if msg.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": msg.get("id"),
            "error": {"code": -32600, "message": "invalid jsonrpc"},
        }
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications have no id.
    if msg_id is None and method in ("notifications/initialized", "initialized"):
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method in ("tools/list", "tools/listChanged"):
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        try:
            payload = call_tool(str(name), arguments if isinstance(arguments, dict) else {})
            return {"jsonrpc": "2.0", "id": msg_id, "result": _result_content(payload)}
        except Exception as exc:  # noqa: BLE001 — surface to MCP client
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": _error_content(f"{type(exc).__name__}: {exc}"),
            }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }


def serve_stdio() -> int:
    """MCP stdio loop: one JSON object per line (newline-delimited)."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_rpc(msg if isinstance(msg, dict) else {})
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round3DSplat live-status MCP server")
    parser.add_argument(
        "--stdio",
        action="store_true",
        default=True,
        help="Serve MCP over stdio (default)",
    )
    parser.add_argument(
        "--print-status",
        action="store_true",
        help="Fetch status once (HTTP then file) and print JSON, then exit",
    )
    args = parser.parse_args(argv)
    if args.print_status:
        data, source = fetch_status()
        data = dict(data)
        data["_source"] = source
        json.dump(data, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
