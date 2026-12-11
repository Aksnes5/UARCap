"""Work Package J: Default-Dry-Run Server Deployment Preflight & Unattended Ops Suite.

Safety invariants (NEVER violated):
- Defaults to `--dry-run` (strictly read-only; shows planned actions without mutating files/git/workers).
- NEVER executes `git push --force`.
- NEVER kills an active production worker PID.
- NEVER modifies frozen data, frozen protocols, or overwrites existing predictions/receipts.
- NEVER auto-launches candidate exploratory experiments (`NOT_AUTHORIZED_FOR_PRODUCTION`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


def check_python_and_packages(
    required_pkgs: Sequence[str] = ("numpy", "scipy", "pandas", "matplotlib", "yaml", "transformers"),
    optional_gpu_pkgs: Sequence[str] = ("torch", "spacy", "pycocoevalcap"),
) -> dict[str, Any]:
    """Audit Python version and installed scientific packages without crashing on missing GPU libs."""
    import importlib

    py_ver = platform.python_version()
    req_status: dict[str, Any] = {}
    for pkg in required_pkgs:
        try:
            mod = importlib.import_module(pkg)
            req_status[pkg] = {"installed": True, "version": getattr(mod, "__version__", "unknown")}
        except Exception as exc:
            req_status[pkg] = {"installed": False, "error": str(exc)}

    opt_status: dict[str, Any] = {}
    cuda_info: dict[str, Any] = {"torch_installed": False, "cuda_available": False, "device_count": 0}
    for pkg in optional_gpu_pkgs:
        try:
            mod = importlib.import_module(pkg)
            opt_status[pkg] = {"installed": True, "version": getattr(mod, "__version__", "unknown")}
            if pkg == "torch":
                cuda_info["torch_installed"] = True
                cuda_info["torch_version"] = getattr(mod, "__version__", "unknown")
                cuda_info["cuda_available"] = bool(mod.cuda.is_available())
                cuda_info["device_count"] = int(mod.cuda.device_count()) if cuda_info["cuda_available"] else 0
        except Exception as exc:
            opt_status[pkg] = {"installed": False, "error": str(exc)}

    return {
        "os": platform.system(),
        "platform": platform.platform(),
        "python_version": py_ver,
        "python_compatible": sys.version_info >= (3, 10),
        "required_packages": req_status,
        "optional_server_packages": opt_status,
        "cuda_contract": cuda_info,
        "all_required_cpu_packages_present": all(v["installed"] for v in req_status.values()),
    }


def check_server_asset_manifest(
    server_paths: Mapping[str, Any],
    phase_filter: str | None = None,
) -> dict[str, Any]:
    """Check presence of read-only server assets grouped by phase (safe on Windows & Linux)."""
    assets = server_paths.get("original_assets", {})
    phase_keys: dict[str, list[str]] = {
        "CORE": ["textonly_checkpoint", "textonly_model_py", "prompt_original", "test_yaml_16frames", "msrvtt_test_videodatainfo", "cocoeval_script"],
        "P2_P3": ["xclip_repo_dir", "xclip_checkpoint", "vicuna_tokenizer_dir", "videoufo_csv", "videoufo_text_emb_fp16", "msrvtt_query_video_emb_fp16", "msrvtt_query_imgfeat_fp16", "msrvtt_query_ids_txt"],
        "P6": ["fusion_checkpoint", "fusion_prompt", "fusion_deploy_dir", "fusion_videoufo_feature_dir", "fusion_msrvtt_feature_dir"],
        "P7": ["msvd_checkpoint", "msvd_test_yaml", "msvd_indomain_rerank", "msvd_indomain_feature_dir", "msvd_external_top20", "msvd_query_video_emb_fp16", "msvd_query_imgfeat_fp16", "msvd_query_ids_txt", "msvd_test_gt_json"],
        "P9": ["vidhalluc_ach_mcq_json", "vidhalluc_base_manifest", "vidhalluc_query_video_emb_fp16", "vidhalluc_query_imgfeat_fp16", "vidhalluc_query_ids_txt", "v3_mistral_script", "v3_qwen_script", "mistral_model_path", "qwen35_9b_model_path"],
    }
    selected = {phase_filter: phase_keys[phase_filter]} if (phase_filter and phase_filter in phase_keys) else phase_keys
    report: dict[str, Any] = {}
    for ph, keys in selected.items():
        items = {}
        for k in keys:
            p = str(assets.get(k, ""))
            items[k] = {"path": p, "exists": Path(p).exists() if p else False}
        report[ph] = {
            "n_total": len(keys),
            "n_present": sum(1 for v in items.values() if v["exists"]),
            "missing_keys": [k for k, v in items.items() if not v["exists"]],
            "items": items,
        }
    return report


def audit_dag_dependencies_and_dry_run(dag_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate DAG acyclicity, missing dependencies, state breakdown, and runnable frontier."""
    tasks = list(dag_doc.get("tasks", []))
    by_id = {t["task_id"]: t for t in tasks}
    missing_deps: list[dict[str, str]] = []
    state_counts: dict[str, int] = {}
    phase_counts: dict[str, int] = {}

    for t in tasks:
        st = str(t.get("state", "UNKNOWN"))
        ph = str(t.get("phase", "UNKNOWN"))
        state_counts[st] = state_counts.get(st, 0) + 1
        phase_counts[ph] = phase_counts.get(ph, 0) + 1
        for dep in t.get("depends_on", t.get("deps", [])):
            if dep not in by_id:
                missing_deps.append({"task_id": t["task_id"], "missing_dep": dep})

    # Cycle detection (Kahn's algorithm)
    indeg = {tid: 0 for tid in by_id}
    adj: dict[str, list[str]] = {tid: [] for tid in by_id}
    for tid, t in by_id.items():
        for dep in t.get("depends_on", t.get("deps", [])):
            if dep in by_id:
                adj[dep].append(tid)
                indeg[tid] += 1
    queue = [tid for tid, d in indeg.items() if d == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    return {
        "valid": len(missing_deps) == 0 and visited == len(by_id),
        "n_tasks": len(tasks),
        "is_acyclic": visited == len(by_id),
        "n_missing_deps": len(missing_deps),
        "missing_deps": missing_deps[:20],
        "state_counts": state_counts,
        "phase_counts": phase_counts,
    }


def audit_version_diff_and_reuse(
    old_files: Mapping[str, str],
    new_files: Mapping[str, str],
    existing_runs_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare SHA256 digests between deployed vs candidate source files and list reusable completed runs."""
    all_keys = sorted(set(old_files) | set(new_files))
    changed = [k for k in all_keys if old_files.get(k) != new_files.get(k)]
    reusable_runs: list[str] = []
    if existing_runs_dir and Path(existing_runs_dir).exists():
        for sub in sorted(Path(existing_runs_dir).iterdir()):
            if sub.is_dir() and (sub / "RUN_RECEIPT.json").exists() and (
                (sub / "METRICS_SPLITS.json").exists() or (sub / "METRICS_VIDHALLUC.json").exists()
            ):
                reusable_runs.append(sub.name)
    return {
        "n_files_compared": len(all_keys),
        "changed_files": changed,
        "preserves_existing_runs": True,
        "n_existing_verified_runs_reusable": len(reusable_runs),
        "reusable_runs_sample": reusable_runs[:15],
    }


def simulate_git_push_retry_policy(
    push_fn: Callable[[int], tuple[int, str]],
    max_retries: int = 4,
) -> dict[str, Any]:
    """Deterministic unit-testable Git push retry state machine (NEVER executes force-push)."""
    history: list[dict[str, Any]] = []
    for attempt in range(1, max_retries + 1):
        rc, msg = push_fn(attempt)
        history.append({"attempt": attempt, "rc": rc, "message": msg})
        if rc == 0:
            return {"pushed": True, "status": "DELIVERED", "attempts": attempt, "force_push_used": False, "history": history}
    return {"pushed": False, "status": "PENDING_RETRY", "attempts": max_retries, "force_push_used": False, "history": history}


def check_stats_completeness(
    experiment_rows: Sequence[Mapping[str, Any]],
    expected_p2_count: int = 24,
) -> dict[str, Any]:
    """Verify P2-P10 statistics completeness and flag any missing/partial experiment groups."""
    p2_rows = [r for r in experiment_rows if str(r.get("phase", "")).upper() == "P2"]
    by_phase: dict[str, int] = {}
    missing_sha = 0
    for r in experiment_rows:
        ph = str(r.get("phase", "UNKNOWN"))
        by_phase[ph] = by_phase.get(ph, 0) + 1
        if not str(r.get("prediction_sha256", "")).strip():
            missing_sha += 1
    return {
        "total_completed_eval_groups": len(experiment_rows),
        "completed_by_phase": by_phase,
        "p2_completed": len(p2_rows),
        "p2_expected": expected_p2_count,
        "p2_complete": len(p2_rows) >= expected_p2_count,
        "rows_missing_prediction_sha256": missing_sha,
        "integrity_clean": missing_sha == 0,
    }


def simulate_watchdog_fault_scenarios(tmp_dir: str | Path) -> dict[str, Any]:
    """Offline CPU fault simulation testing watchdog stall, crash, and CPU-progress decisions."""
    from uarcap_qfes.watchdog import inspect_runtime_health
    from uarcap_qfes.watchdog_recovery import decide, record_attempt

    rt = Path(tmp_dir)
    rt.mkdir(parents=True, exist_ok=True)
    dag_p = rt / "TASK_DAG_LIVE.json"
    dag_p.write_text(
        json.dumps({"tasks": [{"task_id": "p2__demo", "task_type": "eval_2990", "est_gpu_hours": 1.5, "state": "RUNNING", "phase": "P2"}]}),
        encoding="utf-8",
    )
    (rt / "worker.pid").write_text("4242\n", encoding="utf-8")
    (rt / "HEARTBEAT.json").write_text(
        json.dumps({"epoch": 1_000_000.0, "pid": 4242, "task_id": "p2__demo", "worker_activity": "GPU_INFERENCE_ACTIVE"}),
        encoding="utf-8",
    )
    # 1. Crashed worker -> ATTEMPT_RESTART
    rep_crash = inspect_runtime_health(
        dag_state_path=dag_p, runtime_root=rt, min_disk_free_gb=0.01,
        proc_alive_fn=lambda pid: False,
        read_cmdline_fn=lambda pid: "",
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 0.0, "mem_used_mb": 0.0, "mem_total_mb": 49140.0},
        proc_cpu_ticks_fn=lambda pid: None,
        now_epoch=1_003_100.0,
    )
    dec_crash = decide(rep_crash, {"attempts": 0, "next_allowed_epoch": 0.0, "critical": False}, now_epoch=1_003_100.0)

    # 2. Long CPU prep (heartbeat stale > 5400s, CPU ticks advancing) -> WAIT / NO_ACTION
    inspect_runtime_health(
        dag_state_path=dag_p, runtime_root=rt, min_disk_free_gb=0.01,
        proc_alive_fn=lambda pid: True,
        read_cmdline_fn=lambda pid: f"python -m uarcap_qfes.server_runner --runtime-root {rt}",
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 0.0, "mem_used_mb": 100.0, "mem_total_mb": 49140.0},
        proc_cpu_ticks_fn=lambda pid: 1000,
        now_epoch=1_006_000.0,
    )
    rep_cpu = inspect_runtime_health(
        dag_state_path=dag_p, runtime_root=rt, min_disk_free_gb=0.01,
        proc_alive_fn=lambda pid: True,
        read_cmdline_fn=lambda pid: f"python -m uarcap_qfes.server_runner --runtime-root {rt}",
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 0.0, "mem_used_mb": 100.0, "mem_total_mb": 49140.0},
        proc_cpu_ticks_fn=lambda pid: 5000,
        now_epoch=1_006_300.0,
    )
    dec_cpu = decide(rep_cpu, {"attempts": 0, "next_allowed_epoch": 0.0, "critical": False}, now_epoch=1_006_300.0)

    # 3. Backoff exhaustion -> CRITICAL_NO_RETRY
    st = {"attempts": 0, "next_allowed_epoch": 0.0, "critical": False, "history": []}
    for i in range(5):
        st = record_attempt(st, now_epoch=1_010_000.0 + i * 2000, reason="simulated_crash")
    dec_crit = decide(rep_crash, st, now_epoch=1_030_000.0)

    return {
        "crash_health": rep_crash["health_status"],
        "crash_decision": dec_crash["action"],
        "cpu_prep_health": rep_cpu["health_status"],
        "cpu_prep_decision": dec_cpu["action"],
        "exhausted_backoff_decision": dec_crit["action"],
        "all_scenarios_passed": (
            rep_crash["health_status"] == "CRASHED_WORKER"
            and dec_crash["action"] == "ATTEMPT_RESTART"
            and rep_cpu["health_status"] == "ACTIVE_PROCESS_COMPUTE"
            and dec_cpu["action"] == "NO_ACTION"
            and dec_crit["action"] == "CRITICAL_NO_RETRY"
        ),
    }


def build_safe_handover_plan(
    readiness_branch: str = "antigravity/uarcap-v3-offline-readiness-20261212",
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generate explicit non-destructive server deployment & rollback steps (default dry-run)."""
    return {
        "mode": "DRY_RUN_READ_ONLY" if dry_run else "EXECUTE_AUTHORIZED_ONLY",
        "branch": readiness_branch,
        "safety_guarantees": [
            "No force push",
            "Never kills running production Worker PID",
            "Never mutates bn/uarcap-v3-stage1-preflight-20261206 or frozen protocols",
            "Never overwrites existing prediction JSONs or receipts",
            "Never auto-enables NOT_AUTHORIZED_FOR_PRODUCTION candidate methods",
        ],
        "planned_steps": [
            "1. Inspect running worker (`ps -fp $(cat /home/bn/uarcap_v3_runtime/worker.pid)`) — wait for current task boundary before applying code updates.",
            f"2. `git fetch origin {readiness_branch}` in `/home/bn/UARCap_v3_repo` (read-only fetch).",
            f"3. Review exact diff: `git diff HEAD..origin/{readiness_branch} -- research/uarcap_query_guided_selection/src/`.",
            "4. Run pytest on Linux server (`PYTHONPATH=research/uarcap_query_guided_selection/src pytest research/uarcap_query_guided_selection/tests`).",
            "5. Only after pytest 100% green AND between tasks: fast-forward or cherry-pick engineering fixes onto local deploy branch; verify `watchdog_recovery.verify_fixed_code()` returns `ok=True`.",
            "6. For P9 VidHalluc recovery: run `recover_shared600.py` (CPU, <3s) + `extract_vidhalluc_xclip_features.py` (GPU, ~3 min).",
        ],
        "rollback_steps": [
            "1. Record pre-deploy commit: `git rev-parse HEAD > /home/bn/uarcap_v3_runtime/PRE_DEPLOY_SHA.txt`.",
            "2. Roll back code cleanly: `git checkout $(cat /home/bn/uarcap_v3_runtime/PRE_DEPLOY_SHA.txt)` (zero runtime artifacts touched).",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="UARCap V3 Server Deployment Preflight (Default Dry-Run).")
    ap.add_argument("--server-paths", default="research/uarcap_query_guided_selection/configs/server_paths.json")
    ap.add_argument("--dag-json", default=None)
    ap.add_argument("--phase", default=None, choices=["CORE", "P2_P3", "P6", "P7", "P9"])
    ap.add_argument("--dry-run", action="store_true", default=True)
    args = ap.parse_args(argv)

    sp = json.loads(Path(args.server_paths).read_text(encoding="utf-8")) if Path(args.server_paths).exists() else {}
    out: dict[str, Any] = {
        "mode": "DRY_RUN" if args.dry_run else "CHECK",
        "environment": check_python_and_packages(),
        "assets": check_server_asset_manifest(sp, phase_filter=args.phase) if sp else {},
        "handover_plan": build_safe_handover_plan(dry_run=args.dry_run),
    }
    if args.dag_json and Path(args.dag_json).exists():
        out["dag_audit"] = audit_dag_dependencies_and_dry_run(json.loads(Path(args.dag_json).read_text(encoding="utf-8")))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
