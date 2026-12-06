#!/usr/bin/env python3
"""Generate all frozen planning artifacts on Windows ultrabook and run full local verification."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_120h.asset_reuse import write_asset_reuse_manifest
from uarcap_120h.atomic_io import atomic_write_text, utc_now_iso
from uarcap_120h.constants import CONFIGS_DIR
from uarcap_120h.dag_builder import write_frozen_planning_artifacts
from uarcap_120h.preflight import run_preflight


def main() -> int:
    # 1. Generate frozen JSON artifacts
    reuse_manifest = write_asset_reuse_manifest(
        out_path=PKG_ROOT / "ASSET_REUSE_MANIFEST.json",
        server_paths_json=CONFIGS_DIR / "server_paths.json",
        repo_root=REPO_ROOT,
    )
    matrix_doc, dag_doc, budget_doc = write_frozen_planning_artifacts(
        out_dir=PKG_ROOT,
        repo_root=REPO_ROOT,
        configs_dir=CONFIGS_DIR,
    )
    preflight_dry = run_preflight(
        mode="local_dry_run",
        repo_root=REPO_ROOT,
        server_paths_path=CONFIGS_DIR / "server_paths.json",
    )

    # 2. Run pytest suite using writable temp root on repo drive
    import shutil
    basetemp = PKG_ROOT / ".pytest_tmp_run"
    if basetemp.exists():
        shutil.rmtree(basetemp, ignore_errors=True)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", f"--basetemp={basetemp}", str(PKG_ROOT / "tests")],
        cwd=str(PKG_ROOT),
        capture_output=True,
        text=True,
    )
    shutil.rmtree(basetemp, ignore_errors=True)
    passed_pytest = proc.returncode == 0

    # 3. Write LOCAL_TEST_REPORT.md with exact observed test output
    leak_audit = preflight_dry["legacy_10k_clip_leakage_audit"].get("audit", {})
    md = f"""# Local Verification & Unit Test Report (Windows Ultrabook)

- **Generated UTC**: `{utc_now_iso()}`
- **Execution Environment**: Windows ultrabook (CPU-only offline development; zero GPU inference executed)
- **Pytest Exit Code**: `{proc.returncode}` (`{"PASS" if passed_pytest else "FAIL"}`)

> **Scientific Integrity Notice**: All tests below verify software logic, mathematical exactness, synthetic retrieval/ranking/filtering invariants, DAG crash recovery, non-leakage constraints, and frozen repository manifests on CPU. Items requiring real Ubuntu server GPU checkpoints, spaCy `en_core_web_lg`, Vicuna tokenizer, X-CLIP weights, or VideoUFO dense `.npy` embeddings are explicitly marked **`SERVER_PREFLIGHT_REQUIRED`** and are NOT claimed as completed real experiments.

## 1. Frozen Planning Artifact Generation Summary

- `ASSET_REUSE_MANIFEST.json`: `{reuse_manifest["n_reusable_verified_locally"]}/8` baseline predictions verified locally (2,990 exact IDs, non-empty, LF SHA-256 matches `original_paper_faithful_baseline/MANIFEST.json`).
- `FROZEN_EXPERIMENT_MATRIX.json`:
  - Main pool formal configs: `{matrix_doc["counts"]["main_pool_total_eval_configs"]}` (`{matrix_doc["counts"]["p0_reused_verified"]}` reused `SKIPPED_VALIDATED` + `{matrix_doc["counts"]["main_pool_new_gpu_eval_runs"]}` new GPU runs: P0=`{matrix_doc["counts"]["p0_new_gpu_runs"]}`, P1 D/CF=`{matrix_doc["counts"]["p1_new_d_cf_runs"]}`, P1 k=0=`{matrix_doc["counts"]["p1_zero_retrieval_runs"]}`, P2=`{matrix_doc["counts"]["p2_formal_runs"]}`, P3=`{matrix_doc["counts"]["p3_independent_chain_runs"]}`).
  - Pre-frozen Reserve pool: Reserve A=`{matrix_doc["counts"]["reserve_a_runs"]}`, Reserve B=`{matrix_doc["counts"]["reserve_b_runs"]}`, Reserve C=conditional MSVD authentic Text-only gate.
- `TASK_DAG.json`: `{dag_doc["n_tasks_total"]}` total DAG nodes (`{dag_doc["n_main_tasks"]}` main + `{dag_doc["n_reserve_tasks"]}` reserve).
- `GPU_BUDGET_ESTIMATE.json`: Main pool nominal estimate `{budget_doc["main_pool_breakdown"]["total_main_est_gpu_hours"]}` GPU hours (sensitivity `{budget_doc["sensitivity_scenarios_main_pool_gpu_hours"]["fast_1.05h_per_eval"]}`h at 1.05h/run to `{budget_doc["sensitivity_scenarios_main_pool_gpu_hours"]["conservative_1.45h_per_eval"]}`h at 1.45h/run).

## 2. Historical Repo Risks Quantified Locally

1. **Legacy `retrieve_nested.py` Out-of-Manifest `clip_id` Leakage (Confirmed on Real Committed Asset)**:
   - Audited `research/original_paper_faithful_baseline/evidence/retrieval_validation/external_test_10k_top20.json` against `manifests/clips_10k.tsv`:
   - `leaked_entries={leak_audit.get("leaked_entries")}/{leak_audit.get("total_entries")}`, `leaked_clips={leak_audit.get("leaked_clips")}/{leak_audit.get("total_clips")}`.
   - Fixed in `src/uarcap_120h/retrieval_nested_fixed.py` with mandatory post-retrieval strict membership audit (`leaked_entries == 0`, `leaked_clips == 0`).
2. **Legacy `eval_textonly_original.py` Inference Mode & Key-Loading Audit**:
   - `{preflight_dry["eval_script_mode_audit"]["finding"]}`
3. **Legacy `queue_textonly_v2.sh` False `QUEUE_V2_DONE` Risk**:
   - Replaced by `DAGOrchestrator` with 7 explicit states and terminal verdicts (`ALL_COMPLETE_VERIFIED`, `COMPLETE_WITH_DEPENDENCY_BLOCKS`, `PARTIAL_COMPLETE_WITH_FAILURES`).

## 3. Items Explicitly Marked `SERVER_PREFLIGHT_REQUIRED`

- Original `train_evcap_top7_bs1_prompt.pt` SHA-256, `missing_keys`/`unexpected_keys` logging, and 30-video `eval()` vs `train()` parity probe.
- 30-video Sharded Checkpoint Invariance Gate (`SHARD_INVARIANCE_PASS` required before enabling mid-run sharded resume).
- `videoufo_brief_text_fp16.npy` exact duplicate-caption embedding equivalence verification across all 1,091,712 VideoUFO rows.
- Authentic raw un-reranked MSR-VTT Top-20 provenance check (`msrvtt_train_allGT_avg_frames_xclip_retrieve_20_captions_no_duplicate_sim_scores_with_video_ids.json`).
- Server `spacy` (`en_core_web_lg`) + original `SimpleTokenizer` exact match check against frozen MSR-VTT `video0/video7010/video7011` phrase-ROUGE scores.
- P2 `dev300` real X-CLIP span scoring stability check and finite-grid parameter freeze prior to any `test2690` evaluation.
- Reserve C authentic MSVD Text-only checkpoint verification (strictly forbidding MSR-VTT checkpoint substitution).
- Real GPU execution of all pending inference tasks and real `pycocoevalcap` CIDEr/BLEU/METEOR/ROUGE-L scoring.

## 4. Exact Pytest Output

```text
{proc.stdout.strip()}
{proc.stderr.strip()}
```
"""
    atomic_write_text(PKG_ROOT / "LOCAL_TEST_REPORT.md", md)
    print(f"LOCAL_VERIFICATION_DONE exit_code={proc.returncode}")
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
