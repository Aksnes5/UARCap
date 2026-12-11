# P9 VidHalluc `shared600` Asset Recovery & Factuality Evaluation Report (Work Package C)

## 1. Exact Frozen Provenance Recovered (No Random Re-Sampling!)
- **Verified Frozen Source**: `research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl` (present in GitHub branch `bn/uarcap-direction-d-formal-results-20261204` AND on server at `/home/bn/uarcap_direction_d_deploy/research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl`).
- **Verified SHA256**: `f9bb0a7b0a97e512fbdbe7f6c328a4477a939aff25f93b060222ac943c3ea720` (exact match verified locally!).
- **Contents**: 600 frozen ACH-MCQ items (`v3_clean_post_audit_revised`), 598 unique `query_clip` videos (`manifests/shared600_clip_ids.txt`, SHA `6bec19c7...`), verbatim `ach_mcq.json:Question` & official GT answers (0 GT alignment errors), deterministic per-item option shuffling (`presented_choices` / `correct_presented_letter`), and 6 real retrieved VideoUFO captions (`ereal_meta.r6_real_captions`).
- **Reusable Historical Baselines (Zero Extra GPU)**: `/home/bn/uarcap_pkg2_runtime/formal/ereal_{mistral,qwen35_9b}/predictions.jsonl` already contain `A0` and `R6_NEU_TOP7`/`R6_NEG_TOP7` (`REAL_original`) predictions on the exact same 600 items.

## 2. Root Cause of Server P9 Block: 7 `server_paths.json` Path Mismatches + 5 CLI/Schema Bugs (BUG-A07)
| Key | Wrong V3 `server_paths.json` | Verified Actual Server Path (Direction D) |
|---|---|---|
| `python_bin_modern_vlm` | `/home/bn/anaconda3/envs/vllm_modern/bin/python` | `/home/bn/frozen200_venv_20261108/bin/python` |
| `vidhalluc_ach_mcq_json` | `/home/bn/uarcap_q2_runtime/vidhalluc/ach_mcq_shared600.json` | Generate via `recover_shared600.py` & cross-check `/home/bn/uarcap_q2_runtime/data/vidhalluc/ach_mcq.json` |
| `vidhalluc_base_manifest` | `/home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json` | Generate via `recover_shared600.py` from `EREAL_DIRECTION_D_600_MANIFEST.jsonl` |
| `v3_mistral_script` | `/home/bn/uarcap_v3_clean_runtime/scripts/eval_mistral_vidhalluc.py` | `/home/bn/uarcap_q2_v3_clean_deploy/research/uarcap_q2_experiments/v3_clean/scripts/run_vidhalluc_mcq_mistral_clean.py` |
| `v3_qwen_script` | `/home/bn/uarcap_v3_clean_runtime/scripts/eval_qwen_vidhalluc.py` | `/home/bn/uarcap_q2_v3_clean_deploy/research/uarcap_q2_experiments/v3_clean/scripts/run_vidhalluc_mcq_qwen_clean.py` |
| `mistral_model_path` | `/media/bn/.../models/Mistral-Small-3.2-24B-Instruct-2506-FP8` | `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Jnh_rag/models/Mistral-Small-3.2-24B-Instruct-2506-FP8` |
| `qwen35_9b_model_path` | `/media/bn/.../models/Qwen3.5-9B` | `/home/bn/uarcap_q2_runtime/models/Qwen3.5-9B` |

## 3. Executable Server Recovery Pipeline
1. **CPU (<3s)**: `python -m uarcap_v3_offline_tools.p9_vidhalluc.recover_shared600 --source-jsonl /home/bn/uarcap_direction_d_deploy/research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl --out-dir /home/bn/uarcap_q2_runtime/vidhalluc --official-ach-mcq /home/bn/uarcap_q2_runtime/data/vidhalluc/ach_mcq.json`
2. **GPU (~3 min)**: `python -m uarcap_v3_offline_tools.p9_vidhalluc.extract_vidhalluc_xclip_features --clip-ids /home/bn/uarcap_q2_runtime/vidhalluc/shared600_clip_ids.txt --out-dir /home/bn/uarcap_q2_runtime/vidhalluc`
3. **Diagnostics**: `evaluate_vidhalluc_diagnostics.py` provides strict MCQ parsing, invalid-output tracking, chi-square A/B/C/D option-position bias checks, and historical SHA verification.
