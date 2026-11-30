# SERVER_COMPUTE_COST_ESTIMATE.md — Empirical BN Server Compute Cost Model

All estimates below are derived **strictly from observed BN server `run_receipt.json` measurements** on the target RTX A6000 48GB GPU (`GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d`) rather than rough 2–5h guesses.

---

## 1. Observed Empirical Benchmarks (from Archived BN `run_receipt.json`s)

| Historical BN Run | Receipt Source | Tasks | Elapsed (s) | Elapsed | Peak VRAM | Derived Throughput & Cold-Start |
|---|---|---:|---:|---:|---:|---|
| `smoke_vidhalluc_qwen` | `v3/outputs/smoke_vidhalluc_qwen/run_receipt.json` | 12 (3 clips) | `62.6 s` | `1.0 min` | `42,322 MiB` | Cold-start vLLM FP8 load + warmup ≈ **`54 s`** |
| `vidhalluc_qwen_full` | `v3/outputs/vidhalluc_qwen_full/run_receipt.json` | 12,046 (2,679 clips) | `8,666.0 s` | `2.41 h` | `46,376 MiB` | Steady-state ≈ **`0.715 s/task`** (`83.9 tasks/min`) |
| `smoke_text_only` | `v3/outputs/smoke_text_only/run_receipt.json` | 50 | `122.9 s` | `2.0 min` | `41,790 MiB` | Cold-start text-only vLLM load ≈ **`119 s`** |
| `text_only_full` | `v3/outputs/text_only_full/run_receipt.json` | 4,239 | `443.2 s` | `7.4 min` | `45,760 MiB` | Steady-state ≈ **`0.0765 s/task`** (`784 tasks/min`) |
| `videollama_smoke_optiontext_100` | `v3/outputs/videollama_smoke_optiontext_100/run_receipt.json` | 423 (100 items) | `594.0 s` | `9.9 min` | `16,552 MiB` | Linear fit cold-start load ≈ **`25.5 s`** |
| `videollama_optiontext_full` | `v3/outputs/videollama_optiontext_full/run_receipt.json` | 11,860 (2,783 items) | `15,966.1 s` | `4.44 h` | `16,668 MiB` | Steady-state ≈ **`1.344 s/task`** (`44.6 tasks/min`, 4 option forwards/task) |
| `v3_capst_local_full` (EXCLUDED) | `v3/state/V3_RUNNER_STATE.json` | 6,360 rows | `10,535.3 s` | `2.93 h` | — | **SAVED (`0 h`)** — excluded from default rerun |

### Interface Compute Notes for `v3_clean`
- **Qwen3.8-27B-FP8**: Identical 16-frame multimodal vLLM pipeline (`0.715 s/task`, `+54 s` load). Dropping `POS_ORACLE_SELF` reduces tasks from `12,046` to **`9,077`** (`2,783 × 3 + 728`).
- **Video-LLaMA/EVCap**: Same 4 option-text forward passes per task (`~1.344 s/task` conservative upper bound; clean prompt is ~10 tokens longer than legacy, negligible vs 64 visual query tokens + 16-frame EVA-CLIP-G encoding, AND `run_vidhalluc_mcq_videollama_clean.py` caches decoded/preprocessed tensors per `query_clip` [2,679 decodes vs legacy 11,860], expected to run ~10–20% faster than the conservative bound!).
- **Retry / recovery buffer**: Add **+10%** wall-clock allowance for cooperative GPU lock wait or resumable restart overhead.

---

## 2. Task-Level Cost Breakdown (Clean Minimal Protocol)

| Category | Task ID | Model | Exact Tasks | Nominal Time | With +10% Buffer | Peak VRAM |
|---|---|---|---:|---:|---:|---:|
| **Mandatory Gate** | `v3c_01_leakage_gate` | CPU | 2,783 items | `0.1 min` | `0.1 min` | `0` |
| **Mandatory Gate** | `v3c_02_qwen_smoke_sensitivity` | Qwen3.8-27B | 120 + 30 black = 150 | `2.7 min` | `3.0 min` | `~43 GiB` |
| **Mandatory Gate** | `v3c_03_videollama_smoke_sensitivity` | Video-LLaMA | 120 + 30 black = 150 | `3.8 min` | `4.2 min` | `~17 GiB` |
| **Required Diagnostic** | `v3c_04_text_only_and_evidence_only` | Qwen3.8-27B | `2,783 + 1,456 = 4,239` | `7.4 min` | `8.2 min` | `~46 GiB` |
| **Core + POS_EXT** | `v3c_05_qwen_vidhalluc_clean_full` | Qwen3.8-27B | `2,783×3 + 728 = 9,077` | `109.1 min` (`1.82 h`) | `120.0 min` (`2.00 h`) | `~46 GiB` |
| **Core + POS_EXT (Full)** | `v3c_06_videollama_vidhalluc_clean_full` | Video-LLaMA | `2,783×3 + 728 = 9,077` | `203.8 min` (`3.40 h`) | `224.2 min` (`3.74 h`) | `~17 GiB` |
| **Core + POS_EXT (600-subset alt)** | `v3c_06` with `--only-vl-subset` | Video-LLaMA | `~1,955` (600 items) | `44.2 min` (`0.74 h`) | `48.6 min` (`0.81 h`) | `~17 GiB` |
| **Auto Evaluation** | `v3c_07_eval_vidhalluc_clean_stats` | CPU | All clean outputs | `0.5 min` | `0.5 min` | `0` |

---

## 3. Tiered Compute Options (Choose Based on GPU Queue Window)

Sample size is **NOT** chosen to chase statistical significance; per Section 13, we preserve the full frozen common sample (`2,783` / `728`) whenever compute cost is reasonable to avoid unnecessary resampling.

| Plan Tier | Included Runs | Nominal GPU Time | With +10% Buffer | Scientific Tradeoff |
|---|---|---:|---:|---|
| **Tier A (RECOMMENDED — Default Queue)** | Smoke gates (2) + `TEXT_ONLY` & `EVIDENCE_ONLY` + Qwen full (`2,783/728`) + Video-LLaMA full (`2,783/728`) | **`5.45 h`** | **`6.00 h`** | **Zero resampling**; exact common denominator (`2,783` & `728`) across both models for full Model × Condition interaction and `POS_EXTERNAL` diff-source (`698`) sensitivity. Single off-peak overnight window. |
| **Tier B (Fast Secondary Subset)** | Smoke gates (2) + `TEXT_ONLY` & `EVIDENCE_ONLY` + Qwen full (`2,783/728`) + Video-LLaMA frozen 600 source-disjoint subset (`--only-vl-subset`) | **`2.79 h`** | **`3.07 h`** | Cuts total GPU time nearly in half while keeping full Qwen `2,783/728` and 600 source-disjoint Video-LLaMA items (already pre-frozen in manifest before any run). Smaller common `POS_EXTERNAL` intersection for Video-LLaMA (~155 items). |
| **Tier C (Core Conflict-Only Minimal)** | Smoke gates (2) + `TEXT_ONLY` (`2,783` only, `--skip-evidence-only`) + Qwen `A0,NEU,NEG` (`8,349`) + Video-LLaMA 600-subset `A0,NEU,NEG` (`1,800`) | **`2.55 h`** | **`2.81 h`** | Answers conflict (`NEG`) question only; drops `POS_EXTERNAL` and `EVIDENCE_ONLY` for only ~15 min savings over Tier B — **not recommended** given tiny marginal cost of `POS_EXTERNAL` (~9 min on Qwen) & `EVIDENCE_ONLY` (~2 min). |

---

## 4. Explicitly Excluded Runs (Zero GPU Time Spent)

1. **`POS_ORACLE_SELF` full rerun**: Excluded (`saves ~1.60 h` across both models); privileged self-label control does not measure external retrieval.
2. **`capst_local_full` rerun**: Excluded (`saves 2.93 h`); legacy CapST formally downgraded to exploratory; traditional CaReBench metrics already corrected on CPU.
3. **CaReBench caption regeneration**: Strictly prohibited (`0 h`); existing 6,000 + 360 captions are uncontaminated and preserved.
4. **32-frame / 64-frame pilots**: Excluded (`0 h`); hardware/architectural limits already documented.
