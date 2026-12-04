# UARCap Package 2 — READY_FOR_FORMAL Acceptance Report

Generated (UTC): 2026-12-03T18:30Z
Pinned commit: `5abffdc85b48ced8c19c66408a5b3f8b20ccfc5a`
Deploy HEAD: `5abffdc85b48ced8c19c66408a5b3f8b20ccfc5a` (verified)
Runtime: `/home/bn/uarcap_pkg2_runtime`

## Verdict

**READY_FOR_FORMAL** — both technical gates PASS on the pinned commit, all seven
real-GPU smoke tasks completed with 0 errors and 0 retries, GPU released.

Formal execution has **NOT** started. `AUTHOR_FORMAL_APPROVAL.json` has **NOT** been
written. No mock result was substituted and no gate was lowered.

## Gate receipts

| Gate | Status | SHA in receipt | Receipt SHA-256 |
|---|---|---|---|
| Preflight | PASS | `5abffdc8…c5a` | `4955aaf616781c60e5819c473deca74cd44241111fde437022e3352a3e43bfbf` |
| GPU smoke | PASS (`REAL_GPU_SMOKE_GATE`, `is_synthetic_mock=false`) | `5abffdc8…c5a` | `4dd1973b63f6a21ea36b3e44078b00e1ad60238a1015a048cd985921566b7bd6` |
| PKG2_SHA256SUMS | 50/50 files OK | — | `279b7d0bf289a95b392cd5a7f81fec4d481bbaca7be2a93b613aa82d4b849ada` |

Preflight also verified: 6 historical asset SHA-256 values, Java 21, PTBTokenizer +
CIDEr, GPU, ≥20 GB disk, all five model paths, and the frozen EREAL manifests.

## Smoke results (real GPU, RTX A6000)

| Task | Status | Rows | Parse fail | Errors | Elapsed | Peak VRAM |
|---|---|---|---|---|---|---|
| G1 T7V1 | COMPLETED | 8 captions | — | — | 31.8 s | — |
| G1 T1V7 | COMPLETED | 8 captions | — | — | 22.7 s | — |
| E-Real Qwen3.5-9B | COMPLETED | 180/180 | 0 | 0 | 96.1 s | 42,626 MiB |
| E-Real Mistral-3.2-24B-FP8 | COMPLETED | 180/180 | 0 | 0 | 216.2 s | 41,530 MiB |
| E-Real Video-LLaMA / EVCap-7B | COMPLETED | 180/180 | 0 | 0 | 133.6 s | 16,286 MiB |
| E-Real Qwen3.5-27B-FP8 | COMPLETED | 180/180 | 0 | 0 | 312.1 s | 43,096 MiB |
| E-Real Qwen3.8-27B-FP8 | COMPLETED | 180/180 | 0 | 0 | 293.1 s | 43,096 MiB |

- Valid MCQ parse rate: **1.0** for all five models (gate threshold 0.98)
- Both G1 arms produced 8/8 non-empty captions
- Queue status: `COMPLETED`, retries: 0
- Smoke wall time: 2026-12-03T18:08:12Z → 18:26:38Z (~18.4 min)
- GPU after completion: 0% util, 2 MiB used (released)

## Formal readiness checks

- Isolated dependency path `/home/bn/uarcap_pkg2_runtime/deps` (pycocoevalcap from the
  frozen `lj/EVCapCode/evaluation` tree + no-op `ipdb` shim) verified importable by both
  `frozen200` (modern) and `videollama2` interpreters, **including inside systemd**.
- Formal runner unit installed with `PYTHONPATH` drop-in confirmed via
  `systemctl --user show`.
- Formal watchdog unit installed; its timer is **disabled** until formal authorization.
- Smoke nightly watchdog timer active every 30 min, independent of any agent session
  (`Linger=yes`).
- Test suite on BN: **17 passed, 1 skipped** (skip is the Windows-only hard-block test).
- Resume mechanism verified in source: COMPLETED/FAILED tasks are skipped; an interrupted
  RUNNING task re-runs while E-Real child scripts reuse already-written rows.
- GitHub delivery path verified via SSH over port 443.
- All receipts carry the pinned commit SHA; stale/mock receipts cannot authorize formal
  (enforced by `enforce_formal_gates`).

## Deviations / notes for the author

1. `pycocoevalcap` was absent from both BN Python environments, so preflight initially
   failed `PTB_CIDER_JAVA_GATE_FAILED`. It was provisioned **without modifying the repo or
   conda environments**, via an isolated runtime dependency directory linked to the frozen
   EVCap evaluation implementation. `ipdb` is a no-op shim (debugger only; not on the
   scoring path).
2. The 30-min formal watchdog was enabled briefly during chain verification and then
   disabled; the smoke watchdog remains active.
3. Estimated formal budget remains the frozen ~7.21 GPU-hours (plus validation/recovery).

## Awaiting author

To start formal execution, the author must explicitly approve the pinned SHA. Only then
will `/home/bn/uarcap_pkg2_runtime/gates/AUTHOR_FORMAL_APPROVAL.json` be written, the
formal watchdog timer enabled, and `uarcap-pkg2-runner.service` started.
