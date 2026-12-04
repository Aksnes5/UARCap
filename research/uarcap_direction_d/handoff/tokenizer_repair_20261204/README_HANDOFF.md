# Direction D — Tokenizer / Gate Repair Handoff

State: **BLOCKED_BY_GATE**. No GPU inference was run; no gate was bypassed.
Server: BN Ubuntu, RTX A6000 48 GB. Deployed pinned commit:
`036d846f9d5669e0df44aec8be52e10c28adab9d`.

This bundle contains only CPU-side files and evidence. It contains **no model weights,
no videos, no credentials**. Verify everything with:

```bash
sha256sum -c SHA256SUMS.txt
```

## Why the run is blocked

1. **d7 verifier false-block (diagnosed).** The preflight compares slot-1 similarities
   between `external_test_d7_cap.json` and `external_test_d7_sims.json`. They differ on
   2,990/2,990 rows, but source inspection shows the prompt5 EVCap model never reads the
   cap-embedded similarity array (`self.cap[k][1]`). It uses captions `cap[k][0]`, clip
   ids `cap[k][2]`, and scores `sims_scores[k][0]/[1]`. Cross-file captions match on
   2,990/2,990 rows. See `06_D7_ASSETS/`.
2. **Real-tokenizer length gate fails (design-level).** Track A Vicuna p95 |Δ tail-6
   tokens| = 24 (COH) / 19 (DISP) vs threshold 10; the **pre-rebuild original** manifests
   also fail at 22 / 18 (`03_DIAGNOSTICS/PRE_REBUILD_TOKEN_AUDIT.json`). Track B
   Video-LLaMA p95 25/22, Mistral 11/12, Qwen3.5-9B 10/10. Whole-packet exchange
   preserves token sums, not per-item lengths.

## Contents

- `01_BLOCKER_REPORT/` — updated blocker report with the verifier diagnosis.
- `02_PREFLIGHT/` — full `PREFLIGHT_RECEIPT.json` (includes all token audits).
- `03_DIAGNOSTICS/` — pre-rebuild token audit; Track A YouTube rebuild receipt.
- `04_MANIFESTS_REBUILT/` — rebuilt Track A swap manifests + exchange meta + audits,
  updated manifest SHA sums, original-vs-rebuilt SHA-256 table, and the unified diff
  (`manifests_rebuild_git_diff.patch`, original → rebuilt).
- `05_YOUTUBE_MAP/` — all 2,990 MSR-VTT test videos mapped to their real YouTube source
  id (held-out 2,690 → 2,004 unique sources), plus isolation audit before/after.
- `06_D7_ASSETS/` — frozen d7 cap/sims copies, provenance/hashes/usage analysis,
  full-file alignment statistics.
- `07_TOKENIZERS/` — tokenizer CPU files and configs, environment versions, per-file
  SHA-256, public download sources. Vicuna `tokenizer.model` is intentionally not
  redistributed (license); its expected hash and public source are recorded.
- `08_PROMPT_AND_AUDIT/` — exact EVCap prompt template, rendered samples per arm,
  audit thresholds and model context/visual-token configuration.

## Reconstructing the pre-rebuild manifests

The deployment tree contains the rebuilt Track A manifests (allowed deterministic
rebuild, seed 20261204, Track B untouched). To obtain the pinned-commit originals,
checkout the pinned commit or reverse-apply the unified diff:

```bash
cd research/uarcap_direction_d/manifests
git apply -R ../../handoff/tokenizer_repair_20261204/04_MANIFESTS_REBUILT/manifests_rebuild_git_diff.patch
```

The per-file original/rebuilt SHA-256 values are in
`04_MANIFESTS_REBUILT/ORIGINAL_VS_REBUILT_SHA256.json`.

## Required Windows-side decisions (not made on the server)

1. d7: fix the verifier to check fields actually consumed by EVCap, or regenerate the
   unused cap similarity array. Re-freeze only if data changes.
2. Token matching: implement token-budget-aware donor selection that satisfies YouTube
   isolation and p95 |Δ tokens| ≤ 10 for Track A and all Track B models, then re-freeze
   the 14 manifest checksums and issue a new pinned commit.

Do not start GPU work from this handoff; it is evidence only.
