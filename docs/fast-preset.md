# Fast preset

## Verified backend: gsplat absgrad

The **Fast** UI preset still labels the project trainer as `BrushFast`, but the MVP
pipeline that actually runs today uses the **gsplat** worker with the **absgrad**
strategy (`TrainSettings::fast_gsplat`):

| Knob | Value |
| --- | --- |
| Strategy | `default` + `--strategy.absgrad` |
| `max_steps` | 10k |
| `data_factor` | **2** (half-res; override with `--data-factor` / UI / `ROUND3DSPLAT_DATA_FACTOR`) |
| Antialiased | on |

(`cap_max` applies to MCMC only — DefaultStrategy/absgrad does not take `--strategy.cap-max`.
Quality defaults to `data_factor=2` (M15); allowed values are `1` / `2` / `4`.)

That path is Apache-2.0, shares the same worker protocol as Quality (MCMC), and is
what dry-run / GPU Fast jobs exercise in CI and on the 5090 host.

## Brush v0.3 probe friction

Brush remains the intended native Fast trainer for live preview, but the v0.3
Windows probe hit a hard UX issue: when the GUI launches child processes with a
hidden console (`CREATE_NO_WINDOW`), Brush can **exit silently** with no useful
stdout/stderr for the supervisor to surface. That made spawn + health checks
unreliable for the MVP jobs path.

Until Brush spawn is re-probed with a visible console (or Brush grows a quiet
JSONL/status channel), Round3DSplat keeps:

- **Label:** `TrainerKind::BrushFast` / preset name “Fast”
- **Execution:** gsplat absgrad via `workers/gsplat`

See also `crates/splat-core/src/presets.rs` documentation strings and
`docs/windows-mvp-train.md`.
