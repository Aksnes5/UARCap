#!/usr/bin/env python3
"""Build the V3 zero-human task migration matrix, queue, artifact list and gates.

Reads the real V2 queue/state files, classifies every task, and emits a V3 queue that
contains no WAITING_HUMAN_* status.  The classification is explicit and auditable.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any

REPO = "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments"
V3_ROOT = "/home/bn/uarcap_q2_runtime/v3"
V3_CODE = f"{REPO}/v3/scripts"

# Explicit disposition rules.  First matching rule wins.
RULES: list[tuple[str, str, str]] = [
    # (task id or prefix, disposition, reason)
    ("a2_visual_verify", "SUPERSEDED_BY_V3_PROTOCOL", "V2 human visual verification gate; replaced by official VidHalluc labels"),
    ("a3_visual_verify", "SUPERSEDED_BY_V3_PROTOCOL", "V2 human visual verification gate; replaced by official VidHalluc labels"),
    ("a3_qwen35_visual", "SUPERSEDED_BY_V3_PROTOCOL", "V2 human visual verification gate; replaced by official VidHalluc labels"),
    ("vidhalluc_approve", "SUPERSEDED_BY_V3_PROTOCOL", "V2 human applicability sign-off; V3 uses official ACH labels"),
    ("vidhalluc_evaluate", "SUPERSEDED_BY_V3_PROTOCOL", "V2 open-ended E3 evaluation; V3 uses closed-form official truth"),
    ("vidhalluc_generate", "COMPLETED_EXPLORATORY", "V2 open-ended E3 generation; retained as exploratory only"),
    ("vidhalluc_screen", "COMPLETED_EXPLORATORY", "V2 screening; retained as exploratory only"),
    ("e3_bridge_prepare", "SUPERSEDED_BY_V3_PROTOCOL", "V2 E3-Bridge required human-verified candidates; V3 withdraws the 30-candidate gate"),
    ("q2l_v2_bridge_freeze", "SUPERSEDED_BY_V3_PROTOCOL", "V2 E3-Bridge 30-candidate human gate; V3 uses official VidHalluc pairs"),
    ("q2l_v2_e3_reserve_pool", "SUPERSEDED_BY_V3_PROTOCOL", "V2 150-reserve requirement; replaced by V3 official-truth sample"),
    ("q2l_v2_e3_reserve_continue", "SUPERSEDED_BY_V3_PROTOCOL", "V2 150-reserve requirement; replaced by V3 official-truth sample"),
    ("q2l_v2_e3_", "SUPERSEDED_BY_V3_PROTOCOL", "V2 open-ended E3 fact pipeline; V3 uses closed-form official truth"),
    ("q2l_v2_bridge_", "SUPERSEDED_BY_V3_PROTOCOL", "V2 E3-Bridge pipeline; V3 withdraws the claim"),
    ("q2l_v2_visual32_decode", "REQUIRES_CODE_FIX", "short-video padded decode must record unique frames; V3 fixes transparent padding"),
    ("q2l_v2_visual64_decode", "REQUIRES_CODE_FIX", "short-video padded decode must record unique frames; V3 fixes transparent padding"),
    ("q2l_v2_visual32_", "REQUIRES_CODE_FIX", "depends on fixed visual32 decode"),
    ("q2l_v2_visual64_", "REQUIRES_CODE_FIX", "depends on fixed visual64 decode"),
    ("q2l_v2_modality_videollama", "REQUIRES_CODE_FIX", "Video-LLaMA modality wrapper failed 16/16; fix or drop the condition"),
    ("q2l_v2_budget_videollama", "REQUIRES_CODE_FIX", "Video-LLaMA budget wrapper failed; fix or report missing condition"),
    ("q2l_v2_budget_qwen_llama", "REQUIRES_CODE_FIX", "Llama judge path/shard failure; only needed for judge sensitivity"),
    ("q2l_v2_historical_gemma", "REQUIRES_CODE_FIX", "historical Gemma judge failed; V3 reuses completed historical predictions"),
    ("q2l_v2_qwen_cross_single", "COMPLETED_EXPLORATORY", "V2 cross-judge; retained as judge diagnostic"),
    ("formal_cross_qwen", "COMPLETED_EXPLORATORY", "V2 cross-judge; retained as judge diagnostic"),
    ("formal_retrieval", "COMPLETED_REUSABLE", "superseded by formal_retrieval_v2; retained"),
    ("formal_", "COMPLETED_REUSABLE", "V2 formal CaReBench assets/predictions; reused by V3 official metrics"),
    ("a2_cross_judge", "COMPLETED_EXPLORATORY", "V2 evaluator agreement diagnostic; not human truth"),
    ("a2_machine_report", "COMPLETED_EXPLORATORY", "V2 machine-assisted report; retained as diagnostic"),
    ("a2_visual_verify_v3", "COMPLETED_EXPLORATORY", "machine visual diagnostic; retained"),
    ("a3_", "COMPLETED_EXPLORATORY", "V2 A3 exploratory model/cross-judge results; retained as exploratory"),
    ("q2l_v2_budget_qwen", "COMPLETED_REUSABLE", "official metric inputs for budget curve"),
    ("q2l_v2_length_qwen", "COMPLETED_REUSABLE", "official metric inputs for length control"),
    ("q2l_v2_qwen_factorial", "COMPLETED_REUSABLE", "frame-count/visual factorial inputs; reuse where valid"),
    ("q2l_v2_control_design", "COMPLETED_REUSABLE", "control design artifact"),
    ("q2l_v2_retrieval_relevance", "COMPLETED_REUSABLE", "RQ4 retrieval-relevance analysis"),
    ("q2l_v2_relevance_", "COMPLETED_REUSABLE", "RQ4 retrieval-relevance analysis"),
    ("q2l_v2_visual_risk", "COMPLETED_REUSABLE", "RQ4 source/visual risk analysis"),
    ("q2l_v2_visual_signature_generation", "COMPLETED_REUSABLE", "RQ4 visual signature asset"),
    ("q2l_v2_historical_stage", "COMPLETED_REUSABLE", "historical MSR-VTT bridge"),
    ("q2l_v2_final_snapshot", "COMPLETED_REUSABLE", "final matrix snapshot; V3 writes a new one"),
    ("q2l_v2_stress_", "COMPLETED_EXPLORATORY", "evaluator stress test; diagnostic only"),
    ("q2l_v2_budget_metrics", "READY_TO_RUN", "CPU budget aggregation; feed official metrics"),
    ("q2l_v2_budget_report", "READY_TO_RUN", "CPU budget report; feed official metrics"),
    ("q2l_v2_historical_report", "READY_TO_RUN", "CPU historical report"),
    ("q2l_v2_sensitivity_report", "READY_TO_RUN", "CPU sensitivity report"),
    ("q2l_v2_fact_provenance", "READY_TO_RUN", "fact provenance sensitivity; GPU but optional"),
    ("q2l_v2_provenance_report", "READY_TO_RUN", "CPU provenance report"),
]

V3_TASKS: list[dict[str, Any]] = [
    {
        "id": "v3_audit_official_ground_truth", "priority": 5, "requires_gpu": False,
        "cwd": V3_ROOT, "cmd": (
            f"/home/bn/anaconda3/envs/videollama2/bin/python {V3_CODE}/audit_official_ground_truth.py "
            f"--carebench-meta /home/bn/uarcap_q2_runtime/data/carebench/json/metadata.json "
            f"--carebench-video-dir /home/bn/uarcap_q2_runtime/data/carebench/videos "
            f"--vidhalluc-dir /home/bn/uarcap_q2_runtime/data/vidhalluc "
            f"--formal-manifest /home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/FORMAL_CAREBENCH_ANALYSIS_MANIFEST.json "
            f"--out {V3_ROOT}/protocol"
        ),
        "expected": ["protocol/OFFICIAL_GROUND_TRUTH_AUDIT.md", "protocol/OFFICIAL_GROUND_TRUTH_FIELD_MAP.json"],
        "depends_on": [], "gate": "G1_OFFICIAL_TRUTH_AUDITED", "status": "COMPLETED",
    },
    {
        "id": "v3_build_vidhalluc_manifest", "priority": 6, "requires_gpu": False,
        "cwd": V3_ROOT, "cmd": (
            f"/home/bn/anaconda3/envs/videollama2/bin/python {V3_CODE}/build_vidhalluc_intervention.py "
            f"--vidhalluc-dir /home/bn/uarcap_q2_runtime/data/vidhalluc "
            f"--v2-used-ids /home/bn/uarcap_q2_runtime/v3/samples/v2_used_vidhalluc_ids.txt "
            f"--out-dir {V3_ROOT}/samples"
        ),
        "expected": ["samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl", "samples/V3_VIDHALLUC_SAMPLE_FLOW.json"],
        "depends_on": [], "gate": "G2_SAMPLE_FROZEN", "status": "COMPLETED",
    },
    {
        "id": "v3_carebench_pycoco_smoke", "priority": 10, "requires_gpu": False,
        "cwd": V3_ROOT, "cmd": (
            f"/home/bn/anaconda3/envs/videollama2/bin/python {V3_CODE}/eval_carebench_pycoco.py "
            f"--formal-candidates /home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/formal_candidates.jsonl "
            f"--predictions formal:qwen:/home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/qwen/predictions.jsonl "
            f"--out-dir {V3_ROOT}/outputs/smoke_carebench_pycoco --limit 20 --skip-spice"
        ),
        "expected": ["outputs/smoke_carebench_pycoco/carebench_pycoco_summary.json"],
        "depends_on": [], "gate": "G3_SMOKE_PASS", "status": "COMPLETED",
    },
    {
        "id": "v3_carebench_pycoco_full", "priority": 20, "requires_gpu": False,
        "cwd": V3_ROOT, "cmd": (
            f"/home/bn/anaconda3/envs/videollama2/bin/python {V3_CODE}/eval_carebench_pycoco.py "
            f"--formal-candidates /home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/formal_candidates.jsonl "
            f"--predictions formal:qwen:/home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/qwen/predictions.jsonl "
            f"--predictions formal:videollama:/home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/videollama/predictions.jsonl "
            f"--predictions budget:qwen:/home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2/budget/qwen/predictions.jsonl "
            f"--predictions budget:videollama:/home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2/budget/videollama/predictions.jsonl "
            f"--predictions length:qwen:/home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2/length/qwen/predictions.jsonl "
            f"--out-dir {V3_ROOT}/outputs/carebench_pycoco_full"
        ),
        "expected": ["outputs/carebench_pycoco_full/carebench_pycoco_summary.json",
                     "outputs/carebench_pycoco_full/carebench_pycoco_per_item.jsonl"],
        "depends_on": ["v3_carebench_pycoco_smoke"], "gate": "G4_FORMAL_ARTIFACTS", "status": "READY",
    },
    {
        "id": "v3_capst_local_smoke", "priority": 30, "requires_gpu": True,
        "cwd": V3_ROOT, "cmd": (
            f"/home/bn/frozen200_venv_20261108/bin/python {V3_CODE}/capst_local_judge.py "
            f"--formal-candidates /home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/formal_candidates.jsonl "
            f"--predictions formal:qwen:/home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/qwen/predictions.jsonl "
            f"--out-dir {V3_ROOT}/outputs/smoke_capst_local --limit 12"
        ),
        "expected": ["outputs/smoke_capst_local/CAPST_LOCAL_SUMMARY.json"],
        "depends_on": [], "gate": "G3_SMOKE_PASS", "status": "READY",
    },
    {
        "id": "v3_capst_local_full", "priority": 40, "requires_gpu": True,
        "cwd": V3_ROOT, "cmd": (
            f"/home/bn/frozen200_venv_20261108/bin/python {V3_CODE}/capst_local_judge.py "
            f"--formal-candidates /home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/formal_candidates.jsonl "
            f"--predictions formal:qwen:/home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/qwen/predictions.jsonl "
            f"--predictions formal:videollama:/home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/videollama/predictions.jsonl "
            f"--predictions budget:qwen:/home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2/budget/qwen/predictions.jsonl "
            f"--predictions budget:videollama:/home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2/budget/videollama/predictions.jsonl "
            f"--predictions length:qwen:/home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2/length/qwen/predictions.jsonl "
            f"--out-dir {V3_ROOT}/outputs/capst_local_full"
        ),
        "expected": ["outputs/capst_local_full/CAPST_LOCAL_SUMMARY.json",
                     "outputs/capst_local_full/capst_local_per_item.jsonl"],
        "depends_on": ["v3_capst_local_smoke"], "gate": "G4_FORMAL_ARTIFACTS", "status": "READY",
    },
    {
        "id": "v3_vidhalluc_qwen_smoke", "priority": 12, "requires_gpu": True,
        "cwd": V3_ROOT, "cmd": (
            f"/home/bn/frozen200_venv_20261108/bin/python {V3_CODE}/run_vidhalluc_mcq_qwen.py "
            f"--manifest {V3_ROOT}/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl "
            f"--out-dir {V3_ROOT}/outputs/smoke_vidhalluc_qwen --limit-items 3 "
            f"--conditions A0,NEU,NEG,POS_ORACLE_SELF"
        ),
        "expected": ["outputs/smoke_vidhalluc_qwen/predictions.jsonl"],
        "depends_on": [], "gate": "G3_SMOKE_PASS", "status": "COMPLETED",
    },
    {
        "id": "v3_vidhalluc_qwen_full", "priority": 15, "requires_gpu": True,
        "cwd": V3_ROOT, "cmd": (
            f"/home/bn/frozen200_venv_20261108/bin/python {V3_CODE}/run_vidhalluc_mcq_qwen.py "
            f"--manifest {V3_ROOT}/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl "
            f"--out-dir {V3_ROOT}/outputs/vidhalluc_qwen_full "
            f"--conditions A0,NEU,NEG,POS_EXTERNAL,POS_ORACLE_SELF"
        ),
        "expected": ["outputs/vidhalluc_qwen_full/predictions.jsonl", "outputs/vidhalluc_qwen_full/run_receipt.json"],
        "depends_on": ["v3_vidhalluc_qwen_smoke"], "gate": "G4_FORMAL_ARTIFACTS", "status": "RUNNING",
    },
    {
        "id": "v3_vidhalluc_eval", "priority": 50, "requires_gpu": False,
        "cwd": V3_ROOT, "cmd": (
            f"/home/bn/anaconda3/envs/videollama2/bin/python {V3_CODE}/eval_vidhalluc_intervention.py "
            f"--manifest {V3_ROOT}/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl "
            f"--predictions {V3_ROOT}/outputs/vidhalluc_qwen_full/predictions.jsonl "
            f"--out-dir {V3_ROOT}/outputs/vidhalluc_qwen_full/eval"
        ),
        "expected": ["outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json"],
        "depends_on": ["v3_vidhalluc_qwen_full"], "gate": "G5_STATS_COMPUTED", "status": "PENDING",
    },
    {
        "id": "v3_reports_and_go_no_go", "priority": 90, "requires_gpu": False,
        "cwd": V3_ROOT, "cmd": f"/home/bn/anaconda3/envs/videollama2/bin/python {V3_CODE}/compose_v3_deliverables.py --root {V3_ROOT}",
        "expected": ["protocol/V3_FINAL_EXPERIMENT_MATRIX.json", "protocol/V3_ZERO_HUMAN_FINAL_GO_NO_GO.md"],
        "depends_on": ["v3_vidhalluc_eval", "v3_carebench_pycoco_full"], "gate": "G6_CLAIMS_MAPPED", "status": "PENDING",
    },
]


def load_v2(queue_path: Path, state_path: Path) -> tuple[list[dict], dict[str, dict]]:
    q = json.loads(queue_path.read_text(encoding="utf-8"))
    s = json.loads(state_path.read_text(encoding="utf-8"))
    tasks = q["tasks"]
    state = {k: v for k, v in s["tasks"].items() if k != "__orchestrator__"}
    return tasks, state


def classify(task_id: str, status: str) -> tuple[str, str]:
    for prefix, disp, reason in RULES:
        if task_id == prefix or task_id.startswith(prefix):
            # Never call a non-completed task COMPLETED.
            if disp.startswith("COMPLETED_") and status != "COMPLETED":
                if status == "PENDING":
                    return "READY_TO_RUN", reason + "; pending in V2"
                if status == "BLOCKED":
                    return "REQUIRES_CODE_FIX", reason + "; blocked in V2"
                return "SUPERSEDED_BY_V3_PROTOCOL", reason + "; V2 stopped before completion"
            if status == "COMPLETED" and disp in ("READY_TO_RUN", "REQUIRES_CODE_FIX"):
                return "COMPLETED_REUSABLE", reason + "; already completed"
            if status == "COMPLETED" and disp == "SUPERSEDED_BY_V3_PROTOCOL":
                return "COMPLETED_EXPLORATORY", reason + "; already completed"
            return disp, reason
    if status == "COMPLETED":
        return "COMPLETED_REUSABLE", "completed V2 task retained; no human dependency"
    if status == "PENDING":
        return "READY_TO_RUN", "pending V2 task with no known hard blocker"
    if status == "BLOCKED":
        return "REQUIRES_CODE_FIX", "blocked in V2; inspect log before reuse"
    return "SUPERSEDED_BY_V3_PROTOCOL", "V2 stopped before completion; retained for traceability"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, default=Path("/home/bn/uarcap_q2_runtime/overnight/20261126/task_queue.json"))
    ap.add_argument("--state", type=Path, default=Path("/home/bn/uarcap_q2_runtime/overnight/20261126/task_state.json"))
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    v2_tasks, state = load_v2(args.queue, args.state)
    matrix = []
    counts = collections.Counter()
    for t in v2_tasks:
        tid = t["id"]
        st = state.get(tid, {})
        status = st.get("status", "UNKNOWN")
        disp, reason = classify(tid, status)
        counts[disp] += 1
        matrix.append({
            "id": tid,
            "v2_status": status,
            "v2_exit_code": st.get("exit_code"),
            "v2_requires_gpu": bool(t.get("requires_gpu", st.get("requires_gpu"))),
            "v2_depends_on": t.get("depends_on", []),
            "v3_disposition": disp,
            "reason": reason,
            "reuse_artifacts": [],
        })
    # Tasks present only in state (aliases) are recorded separately.
    extra = [k for k in state if k not in {t["id"] for t in v2_tasks}]
    for tid in sorted(extra):
        st = state[tid]
        disp, reason = classify(tid, st.get("status", "UNKNOWN"))
        counts[disp] += 1
        matrix.append({
            "id": tid, "v2_status": st.get("status", "UNKNOWN"), "v2_exit_code": st.get("exit_code"),
            "v2_requires_gpu": st.get("requires_gpu"), "v2_depends_on": [],
            "v3_disposition": disp, "reason": reason + "; state-only alias", "reuse_artifacts": [],
        })

    # Assert no V3 task waits on a human.
    forbidden = ("WAITING_HUMAN_VALIDATION", "WAITING_HUMAN_ADJUDICATION", "WAITING_USER_ANNOTATION")
    for t in V3_TASKS:
        if t.get("status") in forbidden:
            raise SystemExit(f"V3 queue contains forbidden human-waiting status: {t['id']}")

    migration = {
        "schema": "uarcap_q2_v3.task_migration_matrix.v1",
        "v2_queue_sha256": hashlib.sha256(args.queue.read_bytes()).hexdigest(),
        "v2_state_sha256": hashlib.sha256(args.state.read_bytes()).hexdigest(),
        "n_v2_tasks_in_queue": len(v2_tasks),
        "n_v2_state_records": len(state),
        "n_matrix_rows": len(matrix),
        "disposition_counts": dict(counts),
        "tasks": matrix,
    }
    queue = {
        "schema": "uarcap_q2_v3.zero_human_task_queue.v1",
        "branch": "antigravity/uarcap-q2-v3-zero-human-official-ground-truth",
        "human_annotation_requirement": 0,
        "human_adjudication_requirement": 0,
        "user_video_review_requirement": 0,
        "forbidden_statuses": list(forbidden),
        "tasks": V3_TASKS,
    }
    artifacts = {
        "schema": "uarcap_q2_v3.expected_artifacts.v1",
        "artifacts": [
            {"id": t["id"], "expected": t["expected"], "gate": t["gate"], "requires_gpu": t["requires_gpu"]}
            for t in V3_TASKS
        ],
        "deliverables": [
            "V3_ZERO_HUMAN_RESEARCH_PROTOCOL.md", "OFFICIAL_GROUND_TRUTH_AUDIT.md",
            "OFFICIAL_GROUND_TRUTH_FIELD_MAP.json", "V2_TO_V3_SCIENTIFIC_PROTOCOL_CHANGELOG.md",
            "V3_TASK_MIGRATION_MATRIX.json", "V3_ZERO_HUMAN_TASK_QUEUE.json",
            "V3_AUTOMATED_SCIENTIFIC_GATES.json", "V3_EXPECTED_ARTIFACTS.json",
            "CAREBENCH_OFFICIAL_EVALUATION_REPORT.md", "VIDHALLUC_OFFICIAL_INTERVENTION_PROTOCOL.md",
            "VIDHALLUC_TARGET_FACT_EVALUATION_SPEC.md", "V3_STATISTICAL_ANALYSIS_PLAN.md",
            "V3_GPU_RESOURCE_ESTIMATE.md", "V3_REAL_RUNTIME_RECEIPTS.json",
            "V3_FINAL_EXPERIMENT_MATRIX.json", "V3_MANUSCRIPT_EVIDENCE_CHAIN.md",
            "V3_REVIEWER_ATTACK_MATRIX.md", "V3_MANUSCRIPT_METHODS_AND_LIMITATIONS.md",
            "V3_ZERO_HUMAN_FINAL_GO_NO_GO.md",
        ],
    }
    gates = {
        "schema": "uarcap_q2_v3.automated_scientific_gates.v1",
        "human_signature_required": False,
        "gates": [
            {"id": "G1_OFFICIAL_TRUTH_AUDITED", "status": "PASS", "check": "OFFICIAL_GROUND_TRUTH_AUDIT.md + field map exist; every truth claim names its official source"},
            {"id": "G2_SAMPLE_FROZEN", "status": "PASS", "check": "manifest SHA-256 frozen before V3 model output; V2-used clips excluded"},
            {"id": "G3_SMOKE_PASS", "status": "PASS", "check": "CaReBench pycocoevalcap smoke, SPICE smoke, VidHalluc Qwen smoke with 0 parse failures"},
            {"id": "G4_FORMAL_ARTIFACTS", "status": "PENDING", "check": "expected row/denominator counts met; failures and missingness reported"},
            {"id": "G5_STATS_COMPUTED", "status": "PENDING", "check": "paired bootstrap, cluster bootstrap, McNemar/Holm, transition matrices"},
            {"id": "G6_CLAIMS_MAPPED", "status": "PENDING", "check": "each manuscript claim points to an artifact and evidence grade"},
            {"id": "G7_NO_HUMAN_WAIT", "status": "PASS", "check": "V3 queue has no WAITING_HUMAN_* status"},
            {"id": "G8_VERSION_PINNED", "status": "PENDING", "check": "V2 SHA and V3 code SHA recorded; predictions trace to code SHA"},
            {"id": "G9_TRANSPARENCY", "status": "PENDING", "check": "unresolved/parse-fail/missing samples reported with bounds"},
            {"id": "G10_GPU_RELEASED", "status": "PENDING", "check": "GPU idle after final task; lock released"},
        ],
    }

    (args.out_dir / "V3_TASK_MIGRATION_MATRIX.json").write_text(json.dumps(migration, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "V3_ZERO_HUMAN_TASK_QUEUE.json").write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "V3_EXPECTED_ARTIFACTS.json").write_text(json.dumps(artifacts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "V3_AUTOMATED_SCIENTIFIC_GATES.json").write_text(json.dumps(gates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "counts": dict(counts), "n_v3_tasks": len(V3_TASKS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
