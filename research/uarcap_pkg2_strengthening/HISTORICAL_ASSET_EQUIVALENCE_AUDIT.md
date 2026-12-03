# Historical Asset Equivalence & Prompt-Wrapper Compatibility Audit

This document audits historical reuse eligibility for **G1-2x2** and **E-Real (`G6-A`)** BEFORE freezing any experimental design or GPU queue.

---

## 1. G1-2x2 Equivalence Audit: Historical `A1`/`A7` (`D1`/`D7`) vs. Proposed `T1V1`/`T7V7`

**Verdict: 9/9 EQUIVALENCE VERIFIED — Frozen `A1` ($\equiv$ `T1V1`) and `A7` ($\equiv$ `T7V7`) from `bn_v06_full_ab` can be reused directly without re-running.**

| # | Audit Dimension | Frozen `A1` (`T1V1`) & `A7` (`T7V7`) Receipt | Proposed `T7V1` & `T1V7` | Match? |
|---|---|---|---|---|
| 1 | **Checkpoint** | `train_evcap_top7_bs1_..._prompt5_review.pt` (SHA-256 `a8b5af79...8002`) | Identical file & SHA-256 | **EXACT** |
| 2 | **Query Video & Frame Sampling** | `test_16frames_img_size224.img.tsv` (SHA-256 `ee0a3725...bb7e`, `max_num_frames=16`, `img_res=224`) | Identical TSV & SHA-256 | **EXACT** |
| 3 | **Candidate Ordering & External Pool** | `external_test_d7_cap.json` + `external_test_d7_sims.json` (1.09M VideoUFO consensus ordering `D`) | Identical JSON files | **EXACT** |
| 4 | **Retrieved Visual Feature Tensors** | `/home/bn/videoufo_research/features/videollama_faithful_v2`, controlled via native `--visual_topn` (`1` vs `7`) | Identical feature dir; native `--visual_topn 1` (`T7V1`) & `7` (`T1V7`) | **EXACT** |
| 5 | **Text Construction & Prompt Template** | `prompt_evcap_msrvtt_detail_smallcap_prompt5.txt` (`prompt_template_sha256` `4719acfb80f9`), native `--text_topn` (`1` vs `7`) | Identical template; native `--text_topn 7` (`T7V1`) & `1` (`T1V7`) | **EXACT** |
| 6 | **Fusion & Engine Code** | `eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py` (SHA-256 `89e12494...ee0c`), `use_fusion=True`, `retriever=True` | Identical script & SHA-256 | **EXACT** |
| 7 | **Decoding Parameters** | `beam_width=5`, `bs=1`, `random_seed=42`, `deterministic=True`, `vit_precision=fp16` | Identical CLI flags | **EXACT** |
| 8 | **PTB & CIDEr Protocol** | Official Stanford `PTBTokenizer` + `pycocoevalcap` CIDEr ($\times 100$); `A1=71.2085` (== `D1: 71.21`), `A7=68.2740` (== `D7: 68.27`) | Identical evaluator on all 4 arms | **EXACT** |
| 9 | **Sample Identity & Order** | `test2990_16frames.yaml` (SHA-256 `a2e4d557...14083`, 2,990 rows $\to$ exact 2,690 held-out excluding `dev300_queries.txt`, 2,004 YouTube clusters) | Identical YAML & exclusion list | **EXACT** |

**Important Disclosure:** `eval_evcap` runs over `test2990_16frames.yaml` (2,990 videos per arm = 5,980 generated captions across `T7V1`+`T1V7`), and evaluation excludes the 300 dev queries (`dev300_queries.txt`) to yield exact paired $n=2{,}690$ held-out comparisons (`5,380` evaluated captions). Because `test2690` was previously used in historical `A0/A1/A7/B3/B7` evaluations, it is **not** claimed as an untouched independent test set.

---

## 2. E-Real (`G6-A`) Compatibility Audit: Historical `P0` vs. `E1` Prompt Wrapping

**Verdict: PROMPT WRAPPER INCOMPATIBILITY DETECTED BETWEEN HISTORICAL `P0` AND `E1` — Resolved via 2 Minimal Wrapper-Matched Single-Sentence Baselines (`S1_NEU`, `S1_NEG`).**

### Exact Character-Level Prompt Inspection (Verified Across All 5 Models)

1. **Historical `P0` (`NEU` / `NEG`) Prompt Block:**
   ```text
   External retrieved evidence from a related video: the primary action is giving an interview.
   ```
   - Single inline unnumbered sentence; no `[1]` slot marker; no multi-line header.
2. **Historical `E1` (`R1` / `R3` / `R7`) Prompt Block:**
   ```text
   External retrieved evidence from VideoUFO (query-conditioned real retrieval; Top-7; texts only):
   [1] A group of people are practicing throwing a javelin in an outdoor stadium.
   ...
   [7] A man is throwing a javelin and he is able to throw it further than his previous attempt.
   ```
   - Multi-line header + numbered `[1]..[k]` list.

### Why Direct Comparison of Mixed `R6+NEG` Against Only Historical `P0` Would Be Confounded
Comparing a 7-entry numbered block (`R6_NEG_TOP1/7 − R6_NEU_TOP1/7`) **solely** against historical unnumbered inline `P0` (`P0_NEG − P0_NEU`) would confound **real-pack expansion ($1 \to 7$ captions)** with **(a) prompt wrapper format change** and **(b) cross-run execution variance** (recall 2/600 cross-run `A0` flips occurred in Mistral & Qwen3.8 between P0 and E1).

### Frozen Resolution Adopted Before Execution
1. **Unified neutral numbered wrapper across all 6 `E-Real` arms** (matching `E1`'s clean numbered list syntax while removing the false `"from VideoUFO"` claim for controlled cues):
   ```text
   External retrieved evidence (Top-{k}; texts only):
   [1] ...
   ```
   - Controlled cue text: `The primary action in a related video is {action}.` (inherits exact `NEU`/`NEG` actions, clips, and source IDs from `E1_MANIFEST.jsonl`).
2. **Add 2 minimal wrapper-matched single-sentence baselines (`S1_NEU`, `S1_NEG`)** inside the **exact same model load & same run**:
   - `S1_NEU`: `External retrieved evidence (Top-1; texts only):\n[1] The primary action in a related video is {neu_action}.`
   - `S1_NEG`: `External retrieved evidence (Top-1; texts only):\n[1] The primary action in a related video is {neg_action}.`
   - **Additional GPU Cost:** 2 short single-sentence arms × 600 items = 1,200 short rows/model ≈ **+1.15 GPU hours total across all 5 models** (bringing E-Real from ~2.40 h to **~3.55 h**; total Package 2 = **~7.20 h** on BN RTX A6000).
   - **Scientific Payoff:** Primary H2 ($\Delta_{\text{dilute}}^{\text{matched}} = \Delta_{\text{pack}} - (\text{S1\_NEG} - \text{S1\_NEU})$) has **zero prompt-wrapper confound and zero cross-run drift**, while historical `P0` (`NEU`/`NEG`) is additionally retained as a secondary cross-run wrapper-sensitivity check (`S1 − P0`).
3. **Scoring Interface Compatibility:** All 5 models run via the exact existing verified BN scripts (`run_vidhalluc_mcq_videollama_clean.py`, `run_vidhalluc_mcq_mistral_clean.py`, `run_vidhalluc_mcq_qwen_clean.py`), preserving identical 16-frame decoding, weights, quantization, `OPTION_TEXT_CLEAN_MEAN_LOGPROB` (Video-LLaMA), and `GEN_LETTER` (4 modern systems).
