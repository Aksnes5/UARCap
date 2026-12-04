# UARCap Direction D — Preflight Blocker Report

Generated (UTC): 2026-12-04T06:40Z
Classification: **BLOCKED_BY_GATE**
Pinned commit under test: `036d846f9d5669e0df44aec8be52e10c28adab9d`
Deploy HEAD: `036d846f9d5669e0df44aec8be52e10c28adab9d` (verified)
Runtime: `/home/bn/uarcap_direction_d_runtime`

No GPU inference was started. No mock was substituted. No scientific gate was bypassed.
No frozen scientific file was edited by hand; the only manifest change is the
protocol-permitted deterministic Track A rebuild.

## What passed

- 14/14 `DIRECTION_D_MANIFEST_SHA256SUMS.txt` entries verified before the rebuild.
- All frozen historical assets passed exact SHA-256 checks, including
  `external_test_d7_sims.json` = `3a79cb5e90f2e213752679441defaba62e7d5e1dabc2842ca3a9b3dca2135021`.
- Real tokenizers loaded for Vicuna-7B, Mistral-24B and Qwen3.5-9B.
- Zero prompt truncation; zero cue-lookup failures.
- Disk 1,594 GB free; GPU idle; CPU test suite 27/27 PASS.
- Track A deterministic YouTube rebuild (allowed, pre-inference) succeeded:
  10 → 0 direct query/donor collisions; 564 → 0 cross-block shared YouTube sources;
  seed unchanged 20261204; Track B untouched.
  Old bundle SHA `63262dab…56236` → new `6a61026c…c12aaa`.
  Rebuilt manifests + updated sums + audits are archived in this directory and remain
  uncommitted (no GPU launch was authorized by the failed gate).

## Blocking failures

### B1. `d7_cap` / `d7_sims` slot-1 alignment (2690/2690 held-out rows fail)

`verify_track_a_t1v1_t7v1_nesting` requires the slot-1 caption **and** slot-1 similarity in
`external_test_d7_cap.json` to equal those in `external_test_d7_sims.json`.

Full-file audit (2,990 rows, including dev300):

- caption-list mismatch: **0** (captions are aligned)
- slot-1 similarity mismatch (>1e-6): **2,990 / 2,990**
- |Δ slot-1 sim|: min 0.000135, median **0.158**, max 0.581

Example (`video7010`): cap slot-1 sim `0.4257513…` vs sims file `0.2719727…`.

The pinned d7_sims SHA matches the expected SHA exactly, so this is an internal
inconsistency between two frozen assets, not a download corruption. The preflight
predicate `strict_nesting_verified` is therefore false and blocks the run.

**Needed from Windows:** regenerate/reconcile the two frozen assets so slot-1 sims
are identical (or correct the verifier if the cap-embedded sims are provably unused by
EVCap), then issue a new pinned commit + new expected SHA. This server did not alter
either asset.

**Diagnostic (updated):** source inspection of the frozen prompt5 EVCap model shows the
cap-embedded similarity array is **never read**:

- `models/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py`
  reads `self.cap[k][0]` (captions) and `self.cap[k][2]` (clip ids) only;
- similarity scores come exclusively from `self.sims_scores[k][0]`/`[1]` loaded from
  `external_test_d7_sims.json`.

Cross-file captions match on 2,990/2,990 rows, so the assets are consistent for what the
model actually consumes. B1 therefore appears to be an over-strict **verifier** check on
an unused field, not a data-validity problem. Correcting it is a source change and was
not done on the server.

### B2. Track A real-tokenizer length matching (Vicuna-7B)

Gate: paired `p95 |Δ tokens| <= 10` on the 6-caption block (tail6) and full prompt.
Real tokenizer, zero truncation. Result on 2,690 held-out videos:

| Pair | p95 | mean | share with ≤5 tok Δ |
|---|---:|---:|---:|
| A7_REAL vs A7_SWAP_COH | **24** | 8.89 | 42.4% |
| A7_REAL vs A7_SWAP_DISP | **19** | 7.28 | 47.2% |

Only 23.79% of videos are within ±5 tokens. The whole-packet exchange preserves token
*sums* (per-arm means are equal) but not per-item lengths; the real Vicuna BPE exposes
deltas that the Windows `tiktoken` proxy underestimated.

**Needed from Windows:** token-budget-aware donor selection (jointly satisfying YouTube
isolation and per-item length matching), or an explicit protocol decision to revise the
gate. Both are scientific-design changes and were not attempted on the server.

**Diagnostic (updated):** the same audit run on the **pre-rebuild original manifests**
(from `git show HEAD:...`) also fails: p95 22 (COH) / 18 (DISP), 26.95% within ±5.
So B2 is inherent to the frozen exchange design, not a side effect of the permitted
YouTube rebuild (the rebuild changed p95 22→24 / 18→19 while fixing source isolation).
Receipt: `runtime/diagnostics/PRE_REBUILD_TOKEN_AUDIT.json`.

### B3. Track B real-tokenizer length matching (all 3 models)

Gate: paired `p95 |Δ evidence tokens| <= 10`. All real tokenizers verified, zero
truncation, zero cue-lookup failures.

| Model | p95 (REAL vs COH / DISP) | mean | share ≤5 tok |
|---|---:|---:|---:|
| Video-LLaMA/EVCap-7B | **25 / 22** | 10.03 / 8.73 | 37.3% / 38.3% |
| Mistral-24B | **11 / 12** | 4.42 / 4.32 | 67.0% / 71.5% |
| Qwen3.5-9B | 10 / 10 | 1.90 / 3.27 | 90.7% / 83.8% |

Only 10.33% of items are within the ±5-token strict tolerance across all models.
The gate (`TOKEN_PREFLIGHT_MAX_P95_DIFF = 10`, `protocol.py:64`) is not met by
Video-LLaMA and Mistral.

**Needed from Windows:** same class of fix as B2 (token-budgeted exchange) for the
Track B swap manifests, re-freezing all 14 manifest checksums.

## Reproduction

```bash
cd /home/bn/uarcap_direction_d_deploy/research/uarcap_direction_d
bash scripts/preflight.sh --rebuild-track-a-on-yt-collision
# -> RuntimeError: PREFLIGHT_FAILED
# -> /home/bn/uarcap_direction_d_runtime/gates/PREFLIGHT_RECEIPT.json
```

Key receipt fields: `overall_passed=false`, `d7_cap_sims_alignment.strict_nesting_verified=false`,
`track_a_token_gate_pass=false`, `track_b_token_gate_pass=false`,
`track_a_youtube_isolation.strict_youtube_isolation_passed=true`.

## State left on the server

- `gates/PREFLIGHT_RECEIPT.json` (full evidence)
- `gates/TRACK_A_YT_REBUILD_DIFF_AUDIT.json`
- `blocked_evidence/` (receipt, rebuild audit, rebuilt manifests, updated sums, git diff patch)
- `QUEUE_STATE_FORMAL.json` marked blocked by preflight
- No service runner started, no GPU process, GPU free, `gpu.lock` unlocked
- Deploy tree contains the rebuilt Track A manifests (uncommitted, by design)
