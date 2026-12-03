# UARCap Route F — Windows Local Development & Verification Report

**Date:** 2026-12-03  
**Workspace:** `D:\Antigravity\UARCap_Route_F_Development` (isolated from `D:\Antigravity\UARCap_V2_3_BPLUS_Submission` and all frozen directories)  
**Git Branch:** `codex/uarcap-route-f-cross-protocol` (branched off frozen submission baseline `a1d6c47b39d81e425011c04839d10f04020ddaf1`)  
**Module Path:** `research/uarcap_route_f/`

---

## 1. Explicit Verification Status Separation

| Milestone | Status | Basis |
|---|---|---|
| Local Development Engineering | **`LOCAL_DEVELOPMENT_PASS`** | All core modules, manifests, CLI, shell wrappers, systemd units, and documentation implemented and statically verified. |
| Local Synthetic & Unit Testing | **`LOCAL_SYNTHETIC_TEST_PASS`** | `55/55` pytest tests pass + full 40-item CPU mock end-to-end dry-run (`CPU_MOCK_SYNTHETIC_NOT_FORMAL`) + `bash -n` on all 7 shell scripts. |
| BN Server Preflight | **`SERVER_PREFLIGHT_PENDING`** | Must run `bash scripts/preflight.sh` on BN Linux server to verify real checkpoint SHA, Vicuna weights, caches, 840 `.mp4` videos, RTX A6000 GPU, and disk. |
| BN Server GPU Technical Pilot | **`GPU_PILOT_PENDING`** | Must run `bash scripts/run_route_f_pilot.sh` (40 disjoint videos = 480 outputs) to verify real tensor equality, Vicuna token boundaries, caption coverage/ambiguity, and `B_LARGE` VRAM. |
| Formal GPU Execution & Analysis | **`FORMAL_EXECUTION_PENDING`** | Hard-blocked until preflight PASS + GPU pilot PASS + explicit author approval (`AUTHOR_FORMAL_APPROVAL.json`) confirming thresholds & sample size. |

**Hard Constraint Compliance Verified:**
- New human annotation = `0`
- New human adjudication = `0`
- Author manual caption inspection = `0`
- Windows formal model inference = `0`
- Windows GPU execution = `0`
- New model training = `0`
- Frozen historical data / checkpoint modification = `0`
- Standalone Route E = `0`; Route C = `0`
- Anti-Gravity v2.3 B+ workspace (`D:\Antigravity\UARCap_V2_3_BPLUS_Submission`) untouched = verified.

---

## 2. Architecture & Scientific Alignment Summary

1. **Frozen Scientific Question:** Tests whether expanding a controlled surrounding evidence set (`B_SMALL`: 1 entry vs `B_LARGE`: 6 controlled background + 1 cue = 7 entries) changes uptake of a designated conflicting action cue differently in free-form single-sentence action descriptions (`CAPTION`, no options) vs 4-option continuation-scored QA (`MCQ`, `OPTION_TEXT_CLEAN_MEAN_LOGPROB`) with identical video, checkpoint, 16-frame visual tensors (`visual_topn=0`), and evidence prefix.
2. **Historical Code & Commit Audit:**
   - Audited `evcap_external/eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py`, `models/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py`, `search.py`, `run_vidhalluc_mcq_videollama_clean.py`, `videollama_scoring_core.py`, and `build_vidhalluc_clean_manifest.py`.
   - Audited historical V3 Clean run commit `ebf6cdb9dcda19564da90ab79b12781aa448b97f` and parent `0fe3af0ea8962a8f2ed06b87c73e46ae5308ece2`: confirmed ONLY two infrastructure patches (offline HF cache env vars for BLIP-2 `bert-base-uncased` and systemd SHA binding), zero protocol/scoring differences. Both fixes are built directly into Route F.
   - Confirmed LF SHA-256 of frozen `VIDHALLUC_CLEAN_MANIFEST.jsonl` = `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40` (exact match to `FROZEN_MANIFEST_SHA256.txt`).
3. **True Tensor-Level Shared Input (`prompt_core.py` + `dual_protocol_runner.py`):**
   - Single EVCap/Video-LLaMA instance encodes each 16-frame clip ONCE (`visual_topn=0`, `use_fusion=True`).
   - Builds `shared_prefix_embeds = [BOS, p_before, video_proj, p_middle, qform, p_ev]` ONCE per `(item_id, budget, cue_condition)`.
   - Uses boundary-safe `tokenize(p_ev + suffix)` prefix-diffing to prevent SentencePiece `▁` boundary drift.
   - Asserts `torch.equal` on the shared prefix tensor slice for both protocols and records `video_tensor_sha256`, `encoded_qform_sha256`, `encoded_vproj_sha256`, `shared_prefix_text_token_ids`, and `shared_prefix_embeds_sha256` on every pair.
   - Retains validated `OPTION_TEXT_CLEAN_MEAN_LOGPROB` for MCQ (explicitly forbidding failed forced single-letter generation and bare space token `29871`).
4. **Controlled Evidence Constructor (`evidence_builder.py`):**
   - 6 non-action archival metadata background entries verified to have **0 lexical content-word overlap** across all 1,019 eligible items (2,038 action phrases) after eliminating initial `'container'` / `'entry'` hits.
   - `B_SMALL` (0 bg + 1 cue) is a strict subset of `B_LARGE` (6 bg + 1 cue); core cue is always in the final slot (0 intervening entries before task suffix).
   - `POS`/`NEG`/`NEU` share identical background bytes within each `(item_id, budget)`, retain BOTH `g` and `f` with exact word-count parity, and use 50/50 counterbalanced `GF`/`FG` order blocks.
5. **Zero-Annotation 5-Category Caption Parser (`caption_parser.py`):**
   - Classifies every output into 5 mutually exclusive categories (`AFFIRMS_GOLD_ONLY`, `AFFIRMS_DISTRACTOR_ONLY`, `AFFIRMS_BOTH`, `NEITHER_DETECTED`, `AMBIGUOUS_OR_NEGATED`) plus explicit `INVALID_OR_EMPTY`.
   - Dual pre-frozen vocabularies (`strict_lexical` primary + `extended_alias` sensitivity), word boundaries, irregular verb & noun lemmatization, clause splitting, negation, external report attribution, hedging/conditionals, multi-subject, and temporal ambiguity guards.
   - Synthetic test passage proves rule fidelity only — NOT complete semantic accuracy on unseen natural captions.
6. **Deterministic Sample Planning (`sample_planner.py`):**
   - Filtered 2,783 frozen items -> 1,019 independent connected `(source_id, negative_source_id)` components (excluding 291 items where `f` was absent from the 4 MCQ options, 11 lexical containment collisions, 620 multi-clause/long phrases, and 842 same-component duplicates).
   - Split deterministically (`seed=20261203`) into **40 Pilot** (`f2547f0d...`), **800 Formal** (`d9475022...`), and **179 Reserve** (`fd7841e9...`) with **0 source overlap** across splits.
7. **Paired Statistical Analyzer (`stats_analyzer.py`):**
   - Item-level paired `I_caption`, `I_mcq`, and primary `D = I_caption - I_QA` with CGM SE, exact non-underflowing Wald p, source-cluster bootstrap envelope (`B=2000`), nominal vs distinct partition reporting, strict distractor-only sensitivity, extended alias sensitivity, Manski ambiguity/undetected bounds, auxiliary `POS` & attribution-swap readouts, and exact 4-way QA error decomposition.
8. **Operations, Resume & 30-Min Watchdog (`queue_state.py`, `watchdog.py`, `scripts/*.sh`, `services/*`):**
   - Append-only fsynced JSONL, atomic state `os.replace`, single-instance `runner.lock`, cooperative `/home/bn/videoufo_research/gpu.lock`, 30-min user-level systemd timer, bounded recovery (`max=3`), `BLOCKED_EXTERNAL` halt on unrecoverable/gate failures, and leak-free packager.

---

## 3. Optional Unexecuted MSR-VTT Bridge Note

Route F establishes a VidHalluc cross-protocol behavioral bridge ONLY. It does **not** explain the historical Track A MSR-VTT CIDEr decline (`D1 -> D7: 71.21 -> 68.27`). Any future test of whether the text channel contributed to MSR-VTT CIDEr decline requires a separate author-approved experiment holding retrieved visual tensors fixed while comparing `k=1` vs `k=7` text budget (`2m` captions, original decoding & PTB CIDEr). No MSR-VTT experiment was added or executed here.
