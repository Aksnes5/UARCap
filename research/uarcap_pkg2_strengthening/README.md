# UARCap Package 2 (Optimized) — Final Research Strengthening Suite

- **Branch:** `codex/uarcap-final-strengthening-package2`
- **Frozen Paper Baseline (Untouched):** `UARCap v2.3.1 B+` (Commit `8d1718452052d2ca1776736adc09294b9b2057c6`)
- **Isolated Historical Branch (Untouched):** Route F (Commit `6004b8846e27dd465d7aae092cf34afac7d5315c`)

## Included Components

1. **`G2-CPU` (Completed on Windows CPU — Retrospective Reanalysis):**
   - Outputs in `results/g2_cpu/G2_CPU_RETROSPECTIVE_AUDIT.json` & `G2_CPU_RETROSPECTIVE_REPORT.md`.
   - Strictly separates caption-string change, CIDEr score change, and CIDEr improvement/degradation; enforces corrected attribution boundaries.
2. **`G1-2x2` (Pre-Registered BN GPU Experiment — ~3.65 h A6000):**
   - MSR-VTT held-out `test2690` ($n=2{,}690$, 2,004 YouTube source clusters): `T1V1` (reused frozen `A1`) / `T7V1` (new) / `T1V7` (new) / `T7V7` (reused frozen `A7`).
   - Generates 2,990 captions per new arm (5,980 generated; 5,380 held-out `test2690` evaluated excluding `dev300_queries.txt`).
3. **`E-Real` / `G6-A` (Pre-Registered BN GPU Experiment — ~3.55 h A6000):**
   - VidHalluc ACH `shared-600` ($n=600$, 554 source partitions, 507 Top-1 VideoUFO clips) × all 5 frozen systems (`Video-LLaMA/EVCap-7B`, `Mistral-Small-3.2-24B-FP8`, `Qwen3.5-9B`, `Qwen3.5-27B-FP8`, `Qwen3.8-27B-FP8`).
   - 6 wrapper-matched arms per model (`S1_NEU`, `S1_NEG`, `R6_NEU_TOP1`, `R6_NEG_TOP1`, `R6_NEU_TOP7`, `R6_NEG_TOP7` = 18,000 rows total), including 2 minimal wrapper-matched single-sentence baselines (`S1_NEU`, `S1_NEG`) to eliminate prompt-wrapper confounding vs historical unnumbered `P0`.

## Directory Layout

- `PKG2_FROZEN_PROTOCOL.json` — Frozen scientific protocol, estimands, Holm families, decision & stopping rules.
- `HISTORICAL_ASSET_EQUIVALENCE_AUDIT.md` — 9-point `G1-2x2` equivalence check + `E-Real` prompt-wrapper compatibility audit.
- `LITERATURE_AND_NOVELTY_CHECK.md` — 2024–2026 literature verification for multi-evidence conflict/position & text-vs-visual decoupling.
- `MODEL_AND_DATA_DEPENDENCIES.json` — Exact BN server asset paths, SHA-256 digests, VRAM & time budgets.
- `SERVER_EXECUTION_MINIMAL_PROMPT.md` — Minimal copy-paste execution prompt for BN server.
- `manifests/` — Frozen `EREAL_600_MANIFEST.jsonl`, `EREAL_SMOKE30_MANIFEST.jsonl`, `EREAL_MANIFEST_META.json`, `dev300_queries.txt`, `G1_TEST2690_SPEC.json`.
- `results/g2_cpu/` — Completed retrospective `G2-CPU` audit artifacts.
- `src/uarcap_pkg2/` — Unified Python package (preflight, decoupled resumable queue runner, G1 & E-Real statistical analyzers, 30-min watchdog, leak-free packager).
- `scripts/` & `services/` — Server execution scripts & isolated systemd units (`uarcap-pkg2-*`).
- `tests/` — Pytest unit + CPU mock end-to-end suite (`PKG2_LOCAL_TEST_RECEIPT.json`).
- `dry_run_artifacts/` — CPU mock E2E receipts (prominently watermarked `CPU_MOCK_SYNTHETIC_NOT_FORMAL`).
