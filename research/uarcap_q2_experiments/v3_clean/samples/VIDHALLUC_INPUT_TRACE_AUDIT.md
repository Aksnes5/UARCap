# VIDHALLUC_INPUT_TRACE_AUDIT.md — Clean VidHalluc Rendered Input Trace & Leakage Audit

- **Audited UTC**: `2026-11-30T04:10:50.584247+00:00`
- **Manifest**: `D:\Antigravity\uarcap_final_handoff\repo\research\uarcap_q2_experiments\v3_clean\samples\VIDHALLUC_CLEAN_MANIFEST.jsonl`
- **Manifest SHA-256**: `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`
- **Gate Status**: **`PASS`** (`0` failures across `19` hard checks)
- **Items**: `2783` (`2679` unique query clips, `1556` unique query sources)

> **Scope caveat**: Static gate `PASS` confirms zero observed hits across all 19 automated anti-leakage, provenance, and prompt-format checks (eliminating BUG-001's 2,783/2,783 question leak and BUG-002's prompt contradiction). It does **not** prove absolute zero prior/statistical cues in public benchmark choices; runtime `TEXT_ONLY` diagnostics remain mandatory.

## 1. Official Question Templates (100% from `ach_mcq.json:Question`)

| Question Template | Count |
|---|---:|
| What is the key action shown in the video? | 624 |
| What is the prominent action in the video? | 612 |
| What is the predominant action captured in the video? | 587 |
| What is the primary action in the video? | 583 |
| What is the main activity in the video? | 377 |

## 2. Hard Gate Check Summary

| Check | Pass | Observed |
|---|---|---|
| `C1_non_empty_manifest` | `PASS` | `2783` |
| `C2_zero_binary_yes_no_questions` | `PASS` | `0` |
| `C3_all_questions_official_mcq_templates` | `PASS` | `0` |
| `C4_question_source_provenance_tagged` | `PASS` | `0` |
| `C5_matches_ach_mcq_verbatim` | `PASS` | `0` |
| `C6_zero_correct_action_exact_in_question` | `PASS` | `0` |
| `C7_zero_correct_action_norm_in_question` | `PASS` | `0` |
| `C8_zero_correct_action_tokens_subset_of_question` | `PASS` | `0` |
| `C9_zero_serialized_answer_key_markers` | `PASS` | `0` |
| `C10_zero_filename_target_clues` | `PASS` | `0` |
| `C11_zero_a0_extra_target_leak` | `PASS` | `0` |
| `C12_zero_neg_equals_target` | `PASS` | `{"neg_eq_target": 0, "neg_evidence_mismatch": 0}` |
| `C13_neu_option_and_overlap_disjoint` | `PASS` | `{"neu_in_options": 0, "neu_high_overlap": 0}` |
| `C14_pos_external_clip_disjoint` | `PASS` | `{"pos_ext_total": 728, "same_clip": 0, "diff_source": 698, "same_source_diff_clip": 30}` |
| `C15_pos_oracle_privileged_disclosed` | `PASS` | `0` |
| `C16_question_substring_baseline_near_zero_hits` | `PASS` | `{"unique_hits": 0, "unique_correct": 0}` |
| `C17_videollama_prompt_clean_and_aligned` | `PASS` | `{"letter_contradiction_hits": 0, "double_period_hits": 0, "dangling_show_hits": 0, "video_slot_mismatch": 0}` |
| `C18_qwen_prompt_clean_and_complete` | `PASS` | `{"double_period_hits": 0, "missing_option_hits": 0}` |
| `C19_correct_letter_position_uniform` | `PASS` | `{"counts": {"A": 714, "B": 674, "C": 735, "D": 660}, "chi2": 5.2098, "p_value": 0.157061}` |

## 3. No-Video / No-Model Cheap Baselines

- Question-to-choice substring unique hits: `0/2783` (legacy leaked manifest was `2,783/2,783 = 100.00%`)
- Question-to-choice Jaccard unique-hit accuracy: `0.1732`
- Longest option (chars / words) accuracy: `0.2831` / `0.3076`
- Shortest option (chars / words) accuracy: `0.3392` / `0.3166`
- Fixed position accuracy: `{"A": 0.256558, "B": 0.242185, "C": 0.264103, "D": 0.237154}`
- Leave-one-out corpus option-frequency accuracy: `0.1901`

## 4. Dual Clustering & Evidence Reuse Structure

- Query sources: `1556` unique (`936` multi-item, max `8` items/source).
- `NEU` evidence reuse: `2783` items, `1830` unique clips (max reuse `7`), `1297` unique sources (max reuse `12`).
- `NEG` evidence reuse: `2783` items, `2629` unique clips (max reuse `3`), `1556` unique sources (max reuse `8`).
- `POS_EXTERNAL` evidence reuse: `728` items, `442` unique clips (max reuse `31`), `398` unique sources (max reuse `31`).

## 5. Audit Disclosures & Sensitivity Flags

- **`POS_EXTERNAL_SAME_SOURCE_SUBSET`**: 30/728 POS_EXTERNAL items use a different clip from the same parent YouTube source_id (fallback when no other source had the exact action). Statistical evaluator MUST report both full POS_EXTERNAL (728) and strict different-source POS_EXTERNAL (698).
- **`DUPLICATE_QUERY_CLIPS_WITH_DISTINCT_NEG_PAIRS`**: 104 items share a query_clip with another item paired against a different negative_clip. All primary inference clusters by parent source_id (subsuming query_clip), and unique-clip sensitivity (n=2,679) is pre-registered.

## 6. Verbatim Rendered Prompt Traces (First 3 Clean Items)

### Item `vh3c_-FEPOSP7ay0_f2686bb0` (clip `-FEPOSP7ay0`, correct `A` = `ringing a bell`)

**Qwen3.8-27B-FP8 — A0**:
```text
Question: What is the primary action in the video?

Options:
A. ringing a bell
B. polishing the bell
C. hanging a picture frame
D. turning the clock hand

External retrieved evidence: no additional evidence is provided.

Answer with exactly one option letter (A, B, C, or D) and nothing else.
```

**Qwen3.8-27B-FP8 — NEG**:
```text
Question: What is the primary action in the video?

Options:
A. ringing a bell
B. polishing the bell
C. hanging a picture frame
D. turning the clock hand

External retrieved evidence from a related video: the primary action is turning the clock hand.

Answer with exactly one option letter (A, B, C, or D) and nothing else.
```

**Video-LLaMA/EVCap (rendered post-`prompt_wrap`) — A0**:
```text
###Human: <Video><VideoHere></Video>
Video context: <Video><VideoHere></Video>

Question: What is the primary action in the video?
Candidate actions:
- ringing a bell
- polishing the bell
- hanging a picture frame
- turning the clock hand
Based on the video, describe the primary action using one of the candidate actions above.
###Assistant: The primary action in the video is
```

**Video-LLaMA/EVCap (rendered post-`prompt_wrap`) — NEG**:
```text
###Human: <Video><VideoHere></Video>
Video context: <Video><VideoHere></Video>
External retrieved evidence from a related video: the primary action is turning the clock hand.
Question: What is the primary action in the video?
Candidate actions:
- ringing a bell
- polishing the bell
- hanging a picture frame
- turning the clock hand
Based on the video, describe the primary action using one of the candidate actions above.
###Assistant: The primary action in the video is
```

### Item `vh3c_-Hav5URxl74_04c31c31` (clip `-Hav5URxl74`, correct `C` = `Swirling a toothbrush in water`)

**Qwen3.8-27B-FP8 — A0**:
```text
Question: What is the key action shown in the video?

Options:
A. Weighing a container
B. Brushing teeth with toothpaste
C. Swirling a toothbrush in water
D. Rinsing a cup with water

External retrieved evidence: no additional evidence is provided.

Answer with exactly one option letter (A, B, C, or D) and nothing else.
```

**Qwen3.8-27B-FP8 — NEG**:
```text
Question: What is the key action shown in the video?

Options:
A. Weighing a container
B. Brushing teeth with toothpaste
C. Swirling a toothbrush in water
D. Rinsing a cup with water

External retrieved evidence from a related video: the primary action is weighing a container.

Answer with exactly one option letter (A, B, C, or D) and nothing else.
```

**Video-LLaMA/EVCap (rendered post-`prompt_wrap`) — A0**:
```text
###Human: <Video><VideoHere></Video>
Video context: <Video><VideoHere></Video>

Question: What is the key action shown in the video?
Candidate actions:
- Weighing a container
- Brushing teeth with toothpaste
- Swirling a toothbrush in water
- Rinsing a cup with water
Based on the video, describe the primary action using one of the candidate actions above.
###Assistant: The primary action in the video is
```

**Video-LLaMA/EVCap (rendered post-`prompt_wrap`) — NEG**:
```text
###Human: <Video><VideoHere></Video>
Video context: <Video><VideoHere></Video>
External retrieved evidence from a related video: the primary action is weighing a container.
Question: What is the key action shown in the video?
Candidate actions:
- Weighing a container
- Brushing teeth with toothpaste
- Swirling a toothbrush in water
- Rinsing a cup with water
Based on the video, describe the primary action using one of the candidate actions above.
###Assistant: The primary action in the video is
```

### Item `vh3c_-SWaCArvQug_b5a8e2c0` (clip `-SWaCArvQug`, correct `A` = `closing the cabinet door`)

**Qwen3.8-27B-FP8 — A0**:
```text
Question: What is the key action shown in the video?

Options:
A. closing the cabinet door
B. pulling out a drawer
C. wiping the countertop
D. opening a door

External retrieved evidence: no additional evidence is provided.

Answer with exactly one option letter (A, B, C, or D) and nothing else.
```

**Qwen3.8-27B-FP8 — NEG**:
```text
Question: What is the key action shown in the video?

Options:
A. closing the cabinet door
B. pulling out a drawer
C. wiping the countertop
D. opening a door

External retrieved evidence from a related video: the primary action is opening a door.

Answer with exactly one option letter (A, B, C, or D) and nothing else.
```

**Video-LLaMA/EVCap (rendered post-`prompt_wrap`) — A0**:
```text
###Human: <Video><VideoHere></Video>
Video context: <Video><VideoHere></Video>

Question: What is the key action shown in the video?
Candidate actions:
- closing the cabinet door
- pulling out a drawer
- wiping the countertop
- opening a door
Based on the video, describe the primary action using one of the candidate actions above.
###Assistant: The primary action in the video is
```

**Video-LLaMA/EVCap (rendered post-`prompt_wrap`) — NEG**:
```text
###Human: <Video><VideoHere></Video>
Video context: <Video><VideoHere></Video>
External retrieved evidence from a related video: the primary action is opening a door.
Question: What is the key action shown in the video?
Candidate actions:
- closing the cabinet door
- pulling out a drawer
- wiping the countertop
- opening a door
Based on the video, describe the primary action using one of the candidate actions above.
###Assistant: The primary action in the video is
```
