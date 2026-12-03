# UARCap Route F — BN Server Preflight Checklist

**Status:** `SERVER_PREFLIGHT_PENDING` (Must be executed and verified on BN Linux server; NEVER assumed from Windows development host.)

## 1. Historical Asset Inventory to Verify on BN Server

| # | Asset | Historical Receipt Path | Verification Criterion |
|---|---|---|---|
| 1 | **Python Environment** | `/home/bn/anaconda3/envs/videollama2/bin/python` | Executable; imports `torch`, `transformers`, `cv2`, `PIL`, `einops`, `numpy`, `scipy`. |
| 2 | **EVCap Working Dir** | `/home/bn/uar_v06_runtime/evcap_work` | Directory exists; contains `models/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py`, `search.py`, and `prompts/prompt_evcap_msrvtt_detail_smallcap_prompt5.txt`. |
| 3 | **Frozen EVCap Checkpoint** | `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/EVCapCode/outputs/train_evcap_msrvtt_quality_text/train_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_review.pt` | File exists AND streaming SHA-256 == `a8b5af79d55a2c7e684771475d645be6373208bdaae5a4211bee556581eb8002`. |
| 4 | **Vicuna-7B-v1.3 Weights** | `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/models/vicuna-7b-v1.3` | Directory exists and contains tokenizer + weights. |
| 5 | **Offline Torch & HF Caches** | `torch_cache` and `hf_cache` under `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/` | Both directories exist (`bert-base-uncased` cached offline per commit `0fe3af0` fix). |
| 6 | **Historical Video Features Dir** | `/home/bn/videoufo_research/features/videollama_faithful_v2` | Directory exists (passed to EVCap init; `visual_topn=0` ensures zero external video features are fused). |
| 7 | **VidHalluc ACH Videos** | `/home/bn/uarcap_q2_runtime/data/vidhalluc/videos/ACH` | 100% of `query_clip.mp4` files present for all `40` pilot items and `800` formal items (`0` missing). |
| 8 | **VidHalluc Official `ach_mcq.json`** | `/home/bn/uarcap_q2_runtime/data/vidhalluc/ach_mcq.json` | File exists and readable. |
| 9 | **Frozen V3 Clean Manifest** | `/home/bn/uarcap_q2_v3_clean_deploy/research/uarcap_q2_experiments/v3_clean/samples/VIDHALLUC_CLEAN_MANIFEST.jsonl` | File exists AND LF SHA-256 == `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`. |
| 10 | **GPU & Cooperative Lock** | `GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d` (RTX A6000 48 GB), `/home/bn/videoufo_research/gpu.lock` | `nvidia-smi` succeeds; no active foreign GPU compute jobs before starting (NEVER kill foreign jobs). |
| 11 | **Disk Space** | `/home/bn/uarcap_route_f_runtime` | At least `20.0 GB` free. |
| 12 | **Isolated Systemd Units** | `~/.config/systemd/user/` | User-level only; verify no conflict with `uarcap-v3-clean-runner.service`, network watchdog, ToDesk, Sunlogin, or Legal RAG. |

## 2. Historical Source Commit Audit Note

- Historical V3 Clean actual GPU execution ran at commit `ebf6cdb9dcda19564da90ab79b12781aa448b97f` (with parent `0fe3af0ea8962a8f2ed06b87c73e46ae5308ece2`).
- Local git diff verification confirmed ONLY two infrastructure patches between `7240eb4` and `ebf6cdb`:
  1. `0fe3af0`: exporting `HUGGINGFACE_HUB_CACHE` and `TRANSFORMERS_CACHE` to `/media/bn/.../repro_evcap/hf_cache` so offline BLIP-2 Q-Former loads `bert-base-uncased` cleanly.
  2. `ebf6cdb`: binding `--expected-source-sha` and `--expected-manifest-sha` into systemd unit templates.
- Both infrastructure fixes are incorporated directly into `dual_protocol_runner.py` and `scripts/*.sh`.

## 3. Preflight Pass Command

```bash
cd /home/bn/uarcap_route_f_deploy/research/uarcap_route_f
bash scripts/preflight.sh
cat /home/bn/uarcap_route_f_runtime/gates/PREFLIGHT_RECEIPT.json
```

**Gate Rule:** If `PREFLIGHT_RECEIPT.json` reports `"status": "BLOCKED_EXTERNAL"`, STOP immediately and report `blocking_reasons` to the author. Do NOT download weights, modify frozen assets, or alter sample definitions.
