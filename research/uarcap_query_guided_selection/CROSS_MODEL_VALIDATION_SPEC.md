# Cross-Model, Cross-Dataset, Mechanism & Factuality Validation Spec (P6, P7, P8, P9)

## 1. P6 — Full Visual+Text Fusion Migration (12 Runs, Gate-Controlled)

### Critical Engineering Bug Discovered & Fixed (`DecoupledFusionAdapter`)
Direct inspection of `evcap_external/models/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py` (lines 339–383) revealed that `EVCap.fusion_train()` looks up external visual feature weights via exact string match:
```python
caption in self.sims_scores[image_id][0]
```
where `caption` is fetched from `self.cap[image_id][0]`. Passing QFES-filtered text into `ext_path` breaks string matching on 100% of modified captions and silently collapses `fused_external` to `torch.zeros([32, 768])` — creating a catastrophic confound where text filtering secretly zeroes out external visual retrieval!

### Solution Without Editing Original Author Source
`DecoupledFusionAdapter` (`src/uarcap_qfes/fusion_and_cross_dataset.py`) dynamically wraps the loaded model instance:
1. During `fusion_train(...)`: pins `model.cap` and `model.sims_scores` to the **unmodified Original visual asset maps**.
2. During `prompt_wrap(...)`: switches `model.cap` strictly to the **selected text arm** (`original`, `f5_qfes_joint`, or `f2a_random_span_seedA`).
3. **SP08 Preflight Gate**: Asserts complete visual lookup resolution and `max_abs_diff == 0.0` on `[B, 32, 768]` `fused_external` tensors before launching any of the 12 formal runs (`{msrvtt_orig, videoufo_full} × {k=5, 7} × {original, f5_qfes_joint, f2a_random_span_seedA}`).

## 2. P7 — MSVD Cross-Dataset Validation (14 Runs, Authentic `top3` Anchor)

- **Historical Audit Continuity**: `reports/msvd_existing_data_audit.md` and `reports/msvd_checkpoint_split_audit.md` confirm MSVD comprises `1,200` train / `100` val / `670` test videos and the authentic paper checkpoint is `train_evcap_top3_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_msvd.pt` (trained at **`k = 3`**, paper CIDEr `158.32`).
- **Hard Authenticity Guard (`validate_msvd_authentic_config`)**:
  - Verifies `"msvd"` in checkpoint filename and enforces `trained_budget_k = 3 ∈ eval_budgets`.
  - **Strictly forbids** substituting an MSR-VTT checkpoint if MSVD assets are absent (`BLOCKED_BY_ASSET`).
- **Zero-Tuning Transfer Matrix (14 runs)**:
  - Databases: `msvd_orig` and `videoufo_full`.
  - Original scaling across `k ∈ {3, 1, 5}` (6 runs).
  - Zero-tuning QFES transfer (`f5_qfes_joint` and `f2a_random_span_seedA` at `k ∈ {3, 5}`, freezing MSR-VTT `dev300` hyperparameters with zero MSVD tuning, 8 runs), wrapped with `DecoupledFusionAdapter`.

## 3. P8 — Relevance × Consensus × Redundancy Mechanism Control (20 Runs, QFES-Independent)

### P8-A: Relevance × Redundancy Control (12 Runs)
- Reuses Direction D REAL-DISP constrained subset optimization (`build_p8a_relevance_redundancy_subset`) keeping the slot-0 anchor fixed while optimizing pairwise Jaccard + `0.5 ×` TF-IDF cosine under similarity and token-length penalties (`high_rel_low_red`, `high_rel_high_red`, `qfes_matched_low_red` across `{msrvtt_orig, videoufo_full} × {k=5, 7}`).

### P8-B: 4-State Relevance × Cross-Caption Consensus Conflict (8 Runs)
- Stratifies Top-20 candidates into `HH`, `HL`, `LH`, `LL` quadrants across `{msrvtt_orig, videoufo_full}` at `k = 5`.
- **Mandatory Automated Downgrade Rule (`build_p8b_four_state_conflict_packs`)**: Audits token spread (`<= 10%`) and state coverage (`>= 70%`) across all 4 states. If natural candidates cannot maintain covariate balance, automatically labels output `"interpretation_level": "OBSERVATIONAL_STRATIFIED_ANALYSIS"` (`downgraded_to_observational=True`).
- **Strict Interpretation Guard**: NEVER claim strict orthogonal factorial causation from natural stratification, and NEVER label low X-CLIP similarity as factual error.

## 4. P9 — VidHalluc ACH-MCQ Independent Ground-Truth Factuality (6 Runs, Cross-Task)

- **Why P9 Exists**: Reference-based captioning metrics (CIDEr/BLEU/METEOR/ROUGE-L/SPICE) do NOT measure factual accuracy. VidHalluc ACH-MCQ (`shared600`) provides official ground-truth action-conflict MCQ labels.
- **Frozen Representative Matrix**: 2 representative modern VLMs (`Mistral-Small-3.2-24B-Instruct-2506-FP8` and `Qwen3.5-9B`) $\times$ 3 new evidence arms (`f5_qfes_span`, `f2a_random_span`, `a3_joint_adaptive`) = **6 runs** (each covering 4 cue conditions `NEU/NEG × TOP1/TOP7` = `2,400` predictions/arm), directly comparable against frozen historical Direction D Track B results without modifying official labels or adding human annotation.
- **Mandatory Cross-Task Disclaimer**: P9 results measure ground-truth action-conflict robustness on representative VLMs as **cross-task generalization** and MUST NOT be directly equated with EVCap captioning factual accuracy.
