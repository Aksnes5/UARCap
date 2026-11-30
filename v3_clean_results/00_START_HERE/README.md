# UARCap V3 Clean results delivery

Source code commit: `ebf6cdb9dcda19564da90ab79b12781aa448b97f`
Frozen manifest SHA-256: `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`
Completion: `COMPLETE_FORMAL_RESULTS`
Predictions: 9,077 Qwen + 9,077 Video-LLaMA + 4,239 no-video diagnostics = **22,393**.

- `01_RESULTS/` — final JSON/Markdown evaluation and results table.
- `02_PREDICTIONS/` — raw Qwen, Video-LLaMA, and no-video diagnostic predictions with receipts.
- `03_RUNTIME_RECEIPTS/` — frozen manifest, gates, runner state, logs, systemd units.
- `04_RAW_SESSIONS/` — latest server-side raw Claude session snapshot.
- `05_INTEGRITY/` — SHA-256 and file manifests.
- `06_LAPTOP_HANDOFF/` — laptop instructions.

No GPU inference is required on the laptop. Do not modify raw predictions.
