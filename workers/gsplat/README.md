# gsplat worker

Python process supervised by `splat-jobs`. Speaks JSONL on stdout (`docs/worker-protocol.md`).

## Dry-run (no GPU)

```bash
python workers/gsplat/worker.py \
  --job-dir /tmp/job \
  --config /tmp/job/config.json \
  --dry-run
```

## Real train

Requires `ROUND3DSPLAT_ALLOW_GPU=1`, `--allow-gpu`, and a working torch/gsplat stack.
Full Windows 11 + RTX 5090 command: [`docs/windows-mvp-train.md`](../../docs/windows-mvp-train.md).
