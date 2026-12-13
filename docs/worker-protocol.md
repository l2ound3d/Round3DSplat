# Worker protocol (Rust ↔ Python gsplat)

Contract between the Round3DSplat **Rust supervisor** (`splat-jobs`) and the future **Python/CUDA gsplat** worker process. Brush may reuse the same event shapes on stdout.

**Status:** live for MVP. Rust types in `splat-jobs::protocol`; Python emitter in `workers/gsplat/worker.py` (supports `--dry-run` without GPU).

## Design rules

- CUDA / PyTorch stay **out of the UI process**.
- One heavy GPU job at a time (supervisor GPU lock — later).
- Progress is **JSONL on stdout**; free-form logs on stderr.
- Artifacts and optional `progress.json` / preview images live under the **job directory** on disk.
- Cancel = kill the **entire worker process tree**; leave partial checkpoints.

## Process model

```text
splat-app / splat-jobs
    │  spawn
    ▼
python workers/gsplat/worker.py --job-dir <path> --config <config.json> [--dry-run]
    │  stdout: JSONL WorkerEvent lines
    │  stderr: human logs
    │  job-dir/: inputs, outputs, progress.json, preview_*.jpg
    ▼
exit code 0 → success; non-zero → failure (also emit Error / Done events)
```

## Protocol version

`PROTOCOL_VERSION = 1` (see `WorkerHello.protocol_version`).

## JSONL events (`WorkerEvent`)

Each stdout line is one JSON object with a `type` discriminant.

| `type` | Fields | Meaning |
| --- | --- | --- |
| `hello` | `protocol_version`, `worker`, `pid?` | First line after start |
| `progress` | `fraction?`, `iter?`, `max_iter?`, `loss?`, `eta_secs?`, `message?` | UI progress |
| `preview` | `path`, `iter?` | Relative or absolute path to JPEG/PNG under job dir |
| `preview_ready` | `path`, `iter?` | Mid-train SH-0 `live_preview.ply` under job dir (atomic overwrite) |
| `log` | `level`, `message` | Structured log (optional; stderr still OK) |
| `done` | `success`, `outputs[]?`, `message?` | Terminal success/fail summary |
| `error` | `message`, `retriable?` | Fatal or soft error before `done` |
| *(other / missing)* | mapped to `Unknown` | Forward-compatible; do **not** fail the stream |

### Examples

```json
{"type":"hello","protocol_version":1,"worker":"gsplat","pid":4242}
{"type":"progress","fraction":0.1,"iter":3000,"max_iter":30000,"loss":0.05,"eta_secs":600.0,"message":"mcmc"}
{"type":"preview","path":"preview_0003000.jpg","iter":3000}
{"type":"preview_ready","path":"live_preview.ply","iter":420}
{"type":"done","success":true,"outputs":["point_cloud.ply"],"message":"complete"}
```

Live preview (Inspector toggle, default on): first SH-0 snap around step 300–500, then ~10s wall-clock; file is `jobs/<id>/live_preview.ply` (atomic replace). Deleted on train complete/cancel.

## Supervisor → worker (stdin, future)

JSONL commands (optional for MVP; cancel may be OS signal / process-tree kill only):

| `type` | Meaning |
| --- | --- |
| `cancel` | Cooperative shutdown |
| `snapshot_preview` | Write a preview ASAP |

## Cancel / process-tree kill (Windows)

Python gsplat workers often spawn CUDA child processes. Killing only the parent leaves orphans holding the GPU.

On **Windows**, the supervisor must tear down the **whole tree**:

1. **Preferred:** create the worker inside a [Job Object](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects) with `KILL_ON_JOB_CLOSE` (or equivalent) so closing/terminating the job kills all assigned children.
2. **Fallback:** `taskkill /PID <root_pid> /T /F` (`/T` = tree kill).

Unix supervisors should use a process group / `kill(-pgid, SIGKILL)` analog. Always leave partial checkpoints on disk after cancel.

## Job directory layout (sketch)

```text
jobs/<job-id>/
  config.yaml          # trainer flags / paths
  progress.json        # optional last WorkerProgress mirror
  live_preview.ply     # mid-train SH-0 viewport snapshot (optional)
  preview_*.jpg
  ckpt/                # checkpoints
  point_cloud.ply      # primary output
```

## Parsing

Use `splat_jobs::parse_event_line` for one line:

- **Blank / whitespace-only** → `ParsedLine::Blank` (skip; not an error).
- **Known `type`** → typed `WorkerEvent` variant.
- **Unknown or missing `type`** → `WorkerEvent::Unknown` (keep reading the stream).
- **Invalid JSON** → parse error; log a warning and keep reading until process exit.
