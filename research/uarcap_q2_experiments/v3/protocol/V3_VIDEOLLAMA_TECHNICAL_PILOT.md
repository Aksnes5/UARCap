# Video-LLaMA second-model technical pilot

**Status: OPTION-TEXT INTERFACE PASSED THE 100-ITEM PILOT; FORMAL FULL RUN IN PROGRESS.**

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

The full result must not be reported as complete until `run_receipt.json` says `COMPLETED` and the evaluator has read the full prediction file.
