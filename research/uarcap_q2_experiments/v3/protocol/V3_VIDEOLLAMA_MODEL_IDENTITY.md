# V3 second-model identity

## Actual model system

- Adapter identity: `videollama_evcap_frozen_v08`
- Vision encoder: EVA-CLIP ViT-G/14, `eva_clip_g`, from the frozen EVCap reproduction checkout.
- Video branch: Video-LLaMA 7B Q-Former (`baseline_2_7B_Pretrained.pth`) with the EVCap cross-gating fusion head.
- Language backbone: Vicuna-7B-v1.3 (`lmsys/vicuna-7b-v1.3` local directory).
- EVCap checkpoint:
  `train_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_review.pt`
  SHA-256 `a8b5af79d55a2c7e684771475d645be6373208bdaae5a4211bee556581eb8002`.
- Exact paths are recorded in `run_vidhalluc_mcq_videollama.py` and in each `run_receipt.json`.
- Inference input: 16 uniformly sampled frames, 224x224 center crop, ImageNet normalization.
- Evidence condition: official-action **text evidence only**; no evidence video is loaded. `POS_ORACLE_SELF` is an oracle positive control, not external retrieval.

This is the existing frozen BN model, not a newly downloaded model. No new weights were added.

## Status

The model identity is verified from the frozen source and checkpoint paths. A 100-item technical pilot is required before the formal 11,860-condition run. If the pilot shows the model cannot produce valid closed-form option answers, the second-model result is reported as unavailable rather than fabricated.
