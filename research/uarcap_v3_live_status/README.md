# UARCap V3.0 Live Status

Automatically generated from the authoritative runtime state on the server:
`TASK_DAG_LIVE.json`, `DAG_EVENTS.jsonl`, `HEARTBEAT.json`, and the completed
run directories (`runs/<task_id>/generated_captions.json`,
`METRICS_SPLITS.json`, `RUN_RECEIPT.json`).

- Generated (UTC): `2026-12-12T00:42:15.680152+00:00`
- Frozen protocol: `3.0.0-frozen-20261206`
- Frozen code commit: `29ec97deb49b3c355c80f11ad2577b68957b7358`
- Collector: `automation/live_status_collect.py` (CPU only, no model/API calls)
- Renderer: `automation/live_status_render.py`
- Public artifacts: compressed per-task predictions, split metrics and receipts
  under `public_artifacts/`; every file is indexed with its SHA-256.

The reports distinguish verified results, running work, pending work, blocked work and
engineering failures. Nothing in this directory is inferred from GPU utilization alone.
