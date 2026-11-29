# Video-LLaMA second-model technical pilot

**Status: OPTION-TEXT INTERFACE PASSED THE 100-ITEM PILOT; FORMAL FULL RUN COMPLETED.**

- Model: `videollama_evcap_frozen_v08` (EVCap checkpoint + Video-LLaMA 7B Q-Former + Vicuna-7B-v1.3). See `V3_VIDEOLLAMA_MODEL_IDENTITY.md`.
- Pilot: first 100 items selected by lowest `item_id`, five conditions (A0/NEU/NEG/POS_EXTERNAL/POS_ORACLE_SELF), no evidence video.
- Fresh option-text pilot: **423 / 423 rows, 0 errors, 0 parse failures**, all five conditions. Runtime 594 s; peak VRAM 16,552 MiB.
- Outputs: `outputs/videollama_smoke_optiontext_100/predictions.jsonl` and `run_receipt.json`.
- Scoring interface: conditional mean log-probability of the complete option text after the frozen vision-language prefix. It does not parse free-form captions and does not use a letter-token prior. Every row records all four option scores.
- The earlier forced-letter pilot is preserved as a failed interface (`outputs/videollama_smoke_100_forced/`); it selected A for 41/41 rows and is not used as evidence.

## Pilot outcome (descriptive only)

| Condition | n | Correct | Accuracy |
|---|---:|---:|---:|
| A0 | 100 | 55 | 0.55 |
| NEU | 100 | 55 | 0.55 |
| NEG | 100 | 50 | 0.50 |
| POS_EXTERNAL | 23 | 14 | 0.608696 |
| POS_ORACLE_SELF | 100 | 58 | 0.58 |

Selected letters varied across A/B/C/D, so the interface is not A-collapsed. These pilot numbers are not a formal cross-model claim; the fixed 2,783-item full run is the formal test.

## Full run

- Fixed item order: manifest `item_id` order, `--limit 2783`; no result-based selection.
- Conditions: A0, NEU, NEG, POS_EXTERNAL, POS_ORACLE_SELF.
- Expected rows: 11,860 condition rows (2,783 items; POS_EXTERNAL exists only for the frozen 728-item subset).
- Output: `outputs/videollama_optiontext_full/`.
- The same official-answer evaluator as Qwen is used after the run; missing/error rows remain in the denominator.

## Full result (completed)

- Receipt: `COMPLETED`, 11,860 / 11,860 rows, 0 errors, 0 parse failures.
- Runtime: 15,966 s; peak VRAM 16,668 MiB.
- Official-answer accuracy:

| Condition | n | Correct | Accuracy |
|---|---:|---:|---:|
| A0 | 2,783 | 1,291 | 46.39% |
| NEU | 2,783 | 1,286 | 46.21% |
| NEG | 2,783 | 1,233 | 44.30% |
| POS_EXTERNAL | 728 | 327 | 44.92% |
| POS_ORACLE_SELF | 2,783 | 1,406 | 50.52% |

- NEG − A0: −0.020841 (95% source-cluster CI [−0.027887, −0.013372]; exact McNemar p = 1.34e−8; Holm p = 5.35e−8).
- POS_EXTERNAL − A0: +0.021978 (Holm p = 0.00463) on the 728-item subset.
- This is a second architecture on the same official task, not a second independent dataset. The number is not directly comparable to Qwen's 98.6% ceiling; absolute accuracy differs by model and interface.
