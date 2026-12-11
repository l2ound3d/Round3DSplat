# Worker protocol (Rust ↔ Python gsplat)

Contract between the Round3DSplat **Rust supervisor** (`splat-jobs`) and the future **Python/CUDA gsplat** worker process. Brush may reuse the same event shapes on stdout.

**Status:** stub types only — no live worker yet. Rust types live in `splat-jobs::protocol`.

## Design rules

- CUDA / PyTorch stay **out of the UI process**.
- One heavy GPU job at a time (supervisor GPU lock — later).
- Progress is **JSONL on stdout**; free-form logs on stderr.
- Artifacts and optional `progress.json` / preview images live under the **job directory** on disk.
- Cancel = kill the worker process tree; leave partial checkpoints.

## Process model

```text
splat-app / splat-jobs
    │  spawn
    ▼
python -m splat_worker --job-dir <path> --config <config.yaml>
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
| `log` | `level`, `message` | Structured log (optional; stderr still OK) |
| `done` | `success`, `outputs[]?`, `message?` | Terminal success/fail summary |
| `error` | `message`, `retriable?` | Fatal or soft error before `done` |

### Examples

```json
{"type":"hello","protocol_version":1,"worker":"gsplat","pid":4242}
{"type":"progress","fraction":0.1,"iter":3000,"max_iter":30000,"loss":0.05,"eta_secs":600.0,"message":"mcmc"}
{"type":"preview","path":"preview_0003000.jpg","iter":3000}
{"type":"done","success":true,"outputs":["point_cloud.ply"],"message":"complete"}
```

## Supervisor → worker (stdin, future)

JSONL commands (optional for MVP; cancel may be OS signal only):

| `type` | Meaning |
| --- | --- |
| `cancel` | Cooperative shutdown |
| `snapshot_preview` | Write a preview ASAP |

## Job directory layout (sketch)

```text
jobs/<job-id>/
  config.yaml          # trainer flags / paths
  progress.json        # optional last WorkerProgress mirror
  preview_*.jpg
  ckpt/                # checkpoints
  point_cloud.ply      # primary output
```

## Parsing

Use `splat_jobs::parse_event_line` for one line. Ignore blank lines; treat invalid JSON as a log warning and keep reading until process exit.
