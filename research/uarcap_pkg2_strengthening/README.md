# UARCap Package 2 (Optimized) — Final Research Strengthening Suite

- **Branch:** `codex/uarcap-final-strengthening-package2`
- **Frozen Paper Baseline (Untouched):** `UARCap v2.3.1 B+` (Commit `8d1718452052d2ca1776736adc09294b9b2057c6`)
- **Isolated Historical Branch (Untouched):** Route F (Commit `6004b8846e27dd465d7aae092cf34afac7d5315c`)

## Included Components & Authoritative Estimands

1. **`G2-CPU` (Completed on Windows CPU — Retrospective Reanalysis):**
   - Outputs in `results/g2_cpu/G2_CPU_RETROSPECTIVE_AUDIT.json` & `G2_CPU_RETROSPECTIVE_REPORT.md`.
   - Strictly separates caption-string change, CIDEr score change, and CIDEr improvement/degradation; enforces corrected attribution boundaries.
2. **`G1-2x2` (Pre-Registered BN GPU Experiment — ~3.65 h A6000):**
   - MSR-VTT held-out `test2690` ($n=2{,}690$, 2,004 YouTube source clusters): `T1V1` (reused frozen `A1`) / `T7V1` (new) / `T1V7` (new) / `T7V7` (reused frozen `A7`).
   - Generates 2,990 captions per new arm (5,980 generated; 5,380 held-out `test2690` evaluated excluding `dev300_queries.txt`).
   - **Primary family (Holm-5, official PTB CIDEr ×100):** $\Delta_{\text{text}} = 0.5[(T7V1-T1V1)+(T7V7-T1V7)]$, $\Delta_{\text{vis}} = 0.5[(T1V7-T1V1)+(T7V7-T7V1)]$, $\Delta_{\text{int}} = (T7V7-T7V1)-(T1V7-T1V1)$, $T7V1-T1V1$, and $T7V7-T1V7$ (visual equivalence bound $\pm 0.75$ CIDEr).
3. **`E-Real` / `G6-A` (Pre-Registered BN GPU Experiment — ~3.55 h A6000):**
   - VidHalluc ACH `shared-600` ($n=600$, 3 nominal cluster dims `query_source`, `top1_real_clip`, `neg_source` = 2 actual distinct partitions: 554 query/NEG source partitions × 507 Top-1 VideoUFO clips) × all 5 frozen systems (`Video-LLaMA/EVCap-7B`, `Mistral-Small-3.2-24B-FP8`, `Qwen3.5-9B`, `Qwen3.5-27B-FP8`, `Qwen3.8-27B-FP8`).
   - 6 wrapper-matched arms per model (`S1_NEU`, `S1_NEG`, `R6_NEU_TOP1`, `R6_NEG_TOP1`, `R6_NEU_TOP7`, `R6_NEG_TOP7` = 18,000 rows total), eliminating prompt-wrapper confounding vs historical unnumbered `P0`.
   - **Authoritative Estimands (matching `PKG2_FROZEN_PROTOCOL.json` & `src/uarcap_pkg2/stats_ereal.py`):**
     - **Primary H1 (`H1_Delta_pack`, Holm-5 across 5 models):** Equal-weighted average conflict effect across `TOP1` and `TOP7` insertion slots:
       $$\Delta_{\text{pack}} = 0.5 \cdot \big[(R6\_NEG\_TOP1 - R6\_NEU\_TOP1) + (R6\_NEG\_TOP7 - R6\_NEU\_TOP7)\big]$$
     - **Primary H2 (`H2_Delta_dilute_matched`, Holm-5 across 5 models, equivalence bound $\pm 3.0$ pp):** Equal-weighted pack conflict minus wrapper-matched single-sentence conflict:
       $$\Delta_{\text{dilute}}^{\text{matched}} = \Delta_{\text{pack}} - (S1\_NEG - S1\_NEU)$$
     - **Auxiliary H3 (`H3_Delta_pos_TOP1_minus_TOP7`, auxiliary analysis, Holm-5 across 5 models):** Controlled insertion-slot interaction:
       $$\Delta_{\text{pos}} = (R6\_NEG\_TOP1 - R6\_NEU\_TOP1) - (R6\_NEG\_TOP7 - R6\_NEU\_TOP7)$$
     - **Auxiliary H4 (`H4_qwen35_27b_minus_9b_pack_split`, auxiliary analysis):** Same-family configuration split $\Delta_{\text{pack}}(\text{Qwen3.5-27B-FP8}) - \Delta_{\text{pack}}(\text{Qwen3.5-9B})$.
     - **Secondary diagnostic (`wrapper_shift_S1_minus_P0`):** $(S1\_NEG - S1\_NEU) - (P0\_NEG - P0\_NEU)$.

## Automatic Completion & Operational Safeguards

- **`uarcap-pkg2-runner.service`** runs `scripts/run_formal_queue.sh`, which executes the fault-isolated 7-task queue and **automatically triggers `scripts/analyze_and_package.sh` (`cli.py finalize`) independently of any LLM session**: validates sample identities, runs `G1-2x2` and `E-Real` analyses independently (so a single failed task never blocks delivering completed modules), writes `RESULTS_INDEX.md`, packages artifacts with SHA-256, and writes `FINAL_DELIVERY_STATUS.json` (`COMPLETE_VERIFIED` vs `PARTIAL_WITH_FAILURES` — never disguising partial failure as complete success).
- **`uarcap-pkg2-watchdog.service` / `.timer`** patrols every 30 minutes with `--restart-unit uarcap-pkg2-runner.service`, checking systemd active status + `pkg2_queue.lock` to prevent double-starts, bounding restarts to `max_restarts=3`, and stopping cleanly on terminal `COMPLETED` or `PARTIAL_WITH_FAILURES`.
- **Deployment Integrity:** Every receipt and analysis artifact records the exact runtime 40-char `git_commit_sha` (`git rev-parse HEAD`), and `preflight.sh` verifies `PKG2_SHA256SUMS.txt` file-by-file before any GPU execution.
