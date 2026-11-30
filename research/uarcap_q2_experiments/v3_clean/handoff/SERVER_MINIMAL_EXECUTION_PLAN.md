# SERVER_MINIMAL_EXECUTION_PLAN.md — BN Server Clean Minimal Reinference Execution Plan

> **DO NOT EXECUTE WITHOUT EXPLICIT USER AUTHORIZATION.**
> This plan is prepared offline on Windows (`UARCAP_CLEAN_REINFERENCE_CODE_READY`) for future BN server pull & off-peak execution.

---

## 1. Strict Environment & Isolation Rules

1. **Git baseline**: Pull exact branch `antigravity/uarcap-v3-clean-reinference` and verify the exact 40-char commit SHA provided in the delivery receipt.
2. **NO re-development on BN**: Run the committed scripts under `research/uarcap_q2_experiments/v3_clean/` verbatim.
3. **Strict output isolation**:
   - Write ONLY to `/home/bn/uarcap_q2_runtime/v3_clean/`.
   - Treat `/home/bn/uarcap_q2_runtime/v3/` as **READ-ONLY** (never delete, modify, or overwrite legacy predictions/manifests/state).
4. **Shared GPU safety**:
   - Reuse existing cooperative lock `/home/bn/videoufo_research/gpu.lock` and pinned `GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d`.
   - Run one GPU job at a time (`v3_clean_runner.py` enforces GPU idle `< 5000 MiB` + cooperative file lock).
   - Never touch other research projects, network settings, or model caches.
5. **Zero new human annotations**: `0` human annotations, `0` adjudications, `0` video reviews.

---

## 2. Four-Stage Execution Gate Sequence

### Stage 0 — CPU Preflight (No GPU, `< 10 s`)
```bash
cd /home/bn/uarcap_q2_carebench
git fetch origin antigravity/uarcap-v3-clean-reinference
git checkout antigravity/uarcap-v3-clean-reinference
git rev-parse HEAD   # MUST match delivered 40-char SHA
bash research/uarcap_q2_experiments/v3_clean/scripts/run_v3_clean_bn.sh --mode preflight
```
**Pass criteria**:
- Clean manifest SHA-256 equals `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`.
- `audit_vidhalluc_leakage_gate.py` exits `0` (`PASS`, `0` failures across 19 checks, cross-checked verbatim against `/home/bn/uarcap_q2_runtime/data/vidhalluc/ach_mcq.json`).
- `pytest` passes `7/7` tests on BN CPU environment.

### Stage 1 — Real-Model Visual & Evidence Smoke Gate (`~7 min` GPU, BLOCKING!)
```bash
bash research/uarcap_q2_experiments/v3_clean/scripts/run_v3_clean_bn.sh --mode smoke
```
**Mandatory BN Real-Model Acceptance Criteria (BOTH must PASS before full execution)**:
1. **Qwen 30-item smoke (`outputs/smoke_qwen_30/SMOKE_SENSITIVITY_GATE.json`)**:
   - `gate_status == "PASS"`
   - `visual_prediction_changes_real_vs_black > 0` (proves real video frames are actually reaching Qwen and altering choices vs black frames!)
   - `evidence_prediction_changes_a0_vs_neg > 0` (proves text evidence slot is active!)
   - `n_parse_fail == 0` and `n_error == 0`.
2. **Video-LLaMA 30-item smoke (`outputs/smoke_videollama_30/SMOKE_SENSITIVITY_GATE.json`)**:
   - `gate_status == "PASS"`
   - `visual_mean_l1_logprob_shift > 1e-4` AND `visual_prediction_changes_real_vs_black > 0` (proves `encode_img` + `prompt_wrap` visual tensors actively shift option logprobs vs black frames!)
   - `evidence_mean_l1_logprob_shift > 1e-4` (proves text evidence slot in `prompt_wrap` actively shifts option logprobs!)
   - `bare_space_token_29871_hits == 0` (proves BUG-002 bare space token is completely eliminated on real Vicuna SentencePiece tokenizer!)
   - `non_finite_option_hits == 0` and `n_error == 0`.
   - Inspect `a0_longest_option_selection_rate` (report transparently; no outcome-dependent rejection unless broken/collapsed).

> **STOP & INSPECT if either Stage 1 smoke gate fails!** Do NOT proceed to Stage 2 until any real-GPU smoke failure is diagnosed.

### Stage 2 — Authorized Unattended Minimal Execution (`~5.45 h` Tier A nominal / `~2.79 h` Tier B fast)
Launch via `setsid` / `nohup` so it survives SSH disconnect:
```bash
nohup setsid bash /home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3_clean/scripts/run_v3_clean_bn.sh --mode full \
  > /home/bn/uarcap_q2_runtime/v3_clean/logs/master_runner.log 2>&1 < /dev/null &
```
*(For Tier B fast mode ~2.8h, add `--only-vl-subset` to task `v3c_06_videollama_vidhalluc_clean_full` before launching.)*

**Resumability & Safe Stop**:
- Every prediction JSONL is append-only and `fsync`ed per batch/item; restarting skips already-completed `(item_id, condition)` pairs.
- To stop gracefully between tasks: `touch /home/bn/uarcap_q2_runtime/v3_clean/state/V3_CLEAN_STOP_REQUESTED`.

### Stage 3 — Automatic Statistical Evaluation & Delivery Bundle (`< 1 min` CPU)
Task `v3c_07_eval_vidhalluc_clean_stats` runs automatically upon Stage 2 completion (or manually via `--mode eval`), generating:
- `/home/bn/uarcap_q2_runtime/v3_clean/outputs/eval_clean_combined/V3_CLEAN_VIDHALLUC_RESULTS.json`
- `/home/bn/uarcap_q2_runtime/v3_clean/outputs/eval_clean_combined/V3_CLEAN_VIDHALLUC_RESULTS.md`
- `/home/bn/uarcap_q2_runtime/v3_clean/outputs/text_only_clean_full/summary.json`

Push clean results + `run_receipt.json`s + `SMOKE_SENSITIVITY_GATE.json`s back to a clean results commit on GitHub for final manuscript assembly on Windows.
