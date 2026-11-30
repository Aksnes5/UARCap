# Laptop handoff — V3 Clean

1. Clone/download the `antigravity/uarcap-v3-clean-results-delivery` branch.
2. Verify `05_INTEGRITY/SHA256SUMS.txt`.
3. Read `01_RESULTS/FINAL_RESULTS_TABLE.md` and `01_RESULTS/eval_clean_combined/`.
4. Recompute CPU-only checks from `02_PREDICTIONS/` if desired.
5. Use only these clean results for the paper; do not use legacy V3 leaked predictions.
6. Do not load large models or run GPU inference on the laptop.
7. If a genuine bug requires re-inference, write a separate server request for user authorization.

Raw session: `04_RAW_SESSIONS/current_session.jsonl` (63,095,475 bytes; no high-confidence
secret pattern detected in the snapshot). Source commit and frozen manifest are recorded
in `03_RUNTIME_RECEIPTS/`.
