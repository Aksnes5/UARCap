# SERVER_MINIMAL_EXECUTION_PLAN.md — BN Server Safe Worktree & Systemd Tier A Execution Plan (v2)

> **DO NOT EXECUTE WITHOUT EXPLICIT USER AUTHORIZATION.**
> Prepared and CPU-tested offline on Windows (`UARCAP_CLEAN_REINFERENCE_DEPLOYMENT_READY`). Systemd user units are packaged for BN deployment but have **NOT** been installed on BN yet.

---

## 1. Strict Safety, Isolation & Version-Binding Rules

1. **NO `git reset --hard` on `/home/bn/uarcap_q2_carebench`**:
   - First inspect `git -C /home/bn/uarcap_q2_carebench status`, active processes, and legacy `uarcap-v3-*` user units.
   - Deploy from an isolated detached Git worktree: `/home/bn/uarcap_q2_v3_clean_deploy` pinned to the exact verified 40-char commit SHA.
2. **Strict runtime isolation**:
   - Write ONLY under `/home/bn/uarcap_q2_runtime/v3_clean/`.
   - Keep `/home/bn/uarcap_q2_runtime/v3/` strictly **READ-ONLY** (never delete or modify legacy files/logs).
3. **Zero interference with host/co-tenant infrastructure**:
   - User-level systemd ONLY (`~/.config/systemd/user/`, `Linger=yes`); zero `sudo`/root edits.
   - Never touch SSH, network, ToDesk, Sunlogin, Wi-Fi watchdog, or Legal RAG.
   - Reuse existing cooperative GPU lock `/home/bn/videoufo_research/gpu.lock` (`GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d`).
   - 100% offline execution after initial worktree checkout (no live GitHub dependency during runs).
4. **Full Version Binding**:
   - `run_v3_clean_bn.sh` requires `--expected-sha <40-char-sha>` and writes `V3_CLEAN_DEPLOYMENT_BINDING.json` binding `source_git_sha`, `manifest_sha256` (`de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`), and `queue_sha256`.
   - Runner & evaluator refuse cross-version artifact reuse.

---

## 2. Tier A Scope (`22,393` Formal + Diagnostic Predictions)

- `v3c_04_text_only_and_evidence_only`: `4,239` Qwen no-video diagnostic rows (`~7.4 min`)
- `v3c_05_qwen_vidhalluc_clean_full`: `9,077` Qwen formal rows (`A0/NEU/NEG/POS_EXTERNAL`, `~1.82 h`)
- `v3c_06_videollama_vidhalluc_clean_full`: `9,077` Video-LLaMA formal rows (`A0/NEU/NEG/POS_EXTERNAL`, `~3.40 h`)
- `v3c_07_eval_vidhalluc_clean_stats`: Combined formal + interaction + integrated no-video diagnostic evaluation (CPU `< 1 min`, supports `--allow-partial` if any upstream fails permanently after exhausting retries)
- Total nominal GPU time: **`~5.45 h`** (`~6.00 h` with +10% buffer).

---

## 3. Four-Stage Execution Sequence

1. **Stage 0 — Isolated Worktree & CPU Preflight**:
   - `git worktree add --detach /home/bn/uarcap_q2_v3_clean_deploy <EXACT_40_CHAR_SHA>`
   - `run_v3_clean_bn.sh --mode preflight --expected-sha <EXACT_40_CHAR_SHA>` (exact SHA check, manifest SHA-256 check, 19-check leakage gate, legacy service check, 13/13 pytest).
2. **Stage 1 — Real-Model Technical Smoke Gate (`~7 min` GPU, BLOCKING)**:
   - `run_v3_clean_bn.sh --mode smoke --expected-sha <EXACT_40_CHAR_SHA>`
   - Verifies **technical interface checks ONLY** (non-degenerate frames attached, Video-LLaMA visual embedding L2 diff `> 1e-4`, continuous logit shift `> 1e-5`, zero `29871`, zero non-finite/runtime errors, valid parse rate). Scientific flip counts are reported non-blockingly.
3. **Stage 2 — User-Level Systemd Runner + 30-Minute Maintenance Timer**:
   - `run_v3_clean_bn.sh --mode full --expected-sha <EXACT_40_CHAR_SHA>` (verifies both smoke gates passed and legacy V3 scheduler is inactive, then installs & starts `uarcap-v3-clean-runner.service` and `uarcap-v3-clean-maintenance.timer`).
   - Every 30 minutes, `v3_clean_maintenance.py` patrols heartbeat/PID liveness, GPU lock state, append-only row progress, bounded exponential-backoff retry recovery, and blocked-dependency propagation without ever killing a GPU job.
4. **Stage 3 — Automatic Combined Evaluation & Final Audit**:
   - Task `v3c_07_eval_vidhalluc_clean_stats` runs automatically upon upstream terminal completion, validating all `22,393` expected keys against frozen manifest denominators and outputting `V3_CLEAN_VIDHALLUC_RESULTS.{json,md}`.
