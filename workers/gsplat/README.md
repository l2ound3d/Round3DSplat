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

Requires `ROUND3DSPLAT_ALLOW_GPU=1`, `--allow-gpu`, torch/gsplat, and
`GSPLAT_SIMPLE_TRAINER` pointing at a cloned `examples/simple_trainer.py`
(not shipped in the pip wheel).

Full Windows 11 + RTX 5090 command: [`docs/windows-mvp-train.md`](../../docs/windows-mvp-train.md).

## Unit tests

```bash
python workers/gsplat/test_worker_argv.py
```
