# Historical Baseline Reuse & Equivalence Audit — UARCap Direction D

**Purpose:** Document 11-dimension equivalence verification for reusing frozen historical GPU baselines (`Track A: A1 = T1V1, A7-REAL = T7V1`; `Track B: S1_NEU, S1_NEG, R6_NEU_TOP1, R6_NEG_TOP1, R6_NEU_TOP7, R6_NEG_TOP7`) and define the automated server-side same-condition replay gate (`replay_equivalence_gate.py`).

---

## 1. Track A (`MSR-VTT test2690`, `Video-LLaMA/EVCap-7B`) — 11-Dimension Audit

| # | Dimension | Frozen `A1` (`T1V1`) & `A7-REAL` (`T7V1`) | New `A7-SWAP-COH` & `A7-SWAP-DISP` | Verified Locally? | Server Preflight / Replay Gate |
|---|---|---|---|---|---|
| 1 | **Eval script & SHA-256** | `eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py` (`89e12494...ee0c`) | Identical script | YES (SHA pinned) | Checked by `preflight` |
| 2 | **Checkpoint & SHA-256** | `train_evcap_top7_..._prompt5_review.pt` (`a8b5af79...8002`) | Identical checkpoint | YES (SHA pinned) | Checked by `preflight` |
| 3 | **Query frames & YAML** | `test2990_16frames.yaml` (`a2e4d557...4083`), `test_16frames_img_size224.img.tsv` (`ee0a3725...bb7e`) | Identical files | YES (SHA pinned) | Checked by `preflight` |
| 4 | **Slot-1 Strict Nesting** | `external_test_d7_cap.json` (`6238f379...9efe8`): both slice `[:1]` vs `[:7]` in `EVCap.prompt_wrap` L281–288 with **zero runtime re-sorting** | Slot `[0]` (`caps[0]`, `sims[0]`, `clips[0]`) copied byte-identically | **YES (`2,690/2,690` verified)** | Verified by `DATA_MATCHING_AUDIT.json` |
| 5 | **Visual Budget (`V1`)** | `--visual_topn 1` (`fusion_train` L339–355 reads index `0` only) | `--visual_topn 1` AND `clips[1:7]=[[]]*6`, `sims[1:7]=[0.0]*6` | **YES** | Verified in `track_a_adapter.py` |
| 6 | **Prompt Template** | `prompt_evcap_msrvtt_detail_smallcap_prompt5.txt` (`4719acfb80f9`) | Identical file | YES | Verified by `preflight` |
| 7 | **Decoding & RNG** | `beam_width=5`, `bs=1`, `random_seed=42`, `deterministic=True`, `vit_precision=fp16` | Identical CLI argv | YES | Verified by `track_a_adapter.py` |
| 8 | **Tokenizer & Truncation** | Vicuna-7B v1.3 (`prompt_wrap` L290–295 has **no `truncation=True`**) | Identical tokenizer | Proxy verified locally | Real Vicuna tokenizer checked in `preflight` |
| 9 | **PTB CIDEr Scorer** | Official Stanford `PTBTokenizer` + `pycocoevalcap` CIDEr ($\times 100$) | Identical scorer in `stats_track_a.py` | YES | Enforced (`allow_mock_fallback=False`) |
| 10 | **Historical Prediction SHA** | `A1`: `86d336b8...11d6a`; `T7V1`: `25e1767f...4f0f5` (`4,443,083` bytes) | Merged without modification | **YES** | Checked by `preflight` |
| 11 | **Same-Condition Replay Smoke** | Frozen `T7V1` on first `16` held-out videos (`TRACK_A_REPLAY16_VIDEO_IDS.txt`) | Re-run `T7V1` on `16` videos; require `>= 93.75%` exact string match | Logic unit-tested | **HARD BLOCKING GATE (`run-replay-smoke`)** |

---

## 2. Track B (`VidHalluc ACH shared600`, 3 Models) — 11-Dimension Audit

| # | Dimension | Frozen E-Real (`4037461f`) | New `SWAP_COH_*` & `SWAP_DISP_*` | Verified Locally? | Server Gate |
|---|---|---|---|---|---|
| 1 | **Models & Quantization** | `Video-LLaMA-7B`, `Mistral-Small-3.2-24B-FP8`, `Qwen3.5-9B` (BF16) | Identical model dirs & flags | YES | Checked in `track_b_adapter.py` |
| 2 | **Runner Scripts** | Frozen `v3_videollama_script`, `v3_mistral_script`, `v3_qwen_script` | Identical unmodified scripts | YES | Invoked by `track_b_adapter.py` |
| 3 | **Videos & Sampling** | `vidhalluc/videos/ACH`, `--num-frames 16` | Identical | YES | Enforced in argv |
| 4 | **Manifest Items & Options** | `EREAL_600_MANIFEST.jsonl` (`aa1ef490...5797c`): identical `item_id`, `presented_choices`, `correct_presented_letter` | Extended `EREAL_DIRECTION_D_600_MANIFEST.jsonl` preserves all 6 original conditions byte-for-byte | **YES (`600/600` verified)** | Hashed in `DIRECTION_D_MANIFEST_SHA256SUMS.txt` |
| 5 | **Controlled `NEU`/`NEG` Cues** | Exact frozen `The primary action in a related video is <action>.` | Byte-identical cues at slots `[1]` (`TOP1`) and `[7]` (`TOP7`) | **YES** | Unit-tested in `test_block_exchange_and_invariants.py` |
| 6 | **Numbered Wrapper** | `External retrieved evidence (Top-7; texts only):\n[1]...\n[7]...` | Byte-identical wrapper | **YES** | Unit-tested |
| 7 | **Context & Truncation** | `--max-model-len 32768` (Mistral/Qwen); no prompt truncation in Video-LLaMA | Identical (`<400` tokens/prompt) | Proxy verified | Real 3-tokenizer `preflight` requires `0` truncated rows |
| 8 | **Historical Prediction SHA** | `videollama`: `ae2c0b86...8de6a`; `mistral`: `04e77af1...6c00`; `qwen35_9b`: `c3a75e74...fe70` | Merged without modification (`3,600` frozen + `4,800` new = `8,400`/model) | **YES** | Checked by `preflight` |
| 9 | **Same-Condition Replay Smoke** | `EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl` (`20` items × `{S1_NEG, R6_NEG_TOP1}` = `40` rows/model) | Require `>= 95.0%` exact answer match & `>= 98.0%` parse rate per model | Logic unit-tested | **HARD BLOCKING GATE (`run-replay-smoke`)** |

---

## 3. Automated Hard-Stop Policy

If `preflight` or `run-replay-smoke` detects **any** SHA-256 mismatch, real-tokenizer truncation, Track A YouTube source collision, or replay drift below threshold, `QUEUE_STATE_FORMAL.json` transitions immediately to `BLOCKED_BY_GATE` and **zero formal GPU tasks execute**. No silent fallback, model substitution, precision reduction, or protocol adjustment is permitted on the server.
