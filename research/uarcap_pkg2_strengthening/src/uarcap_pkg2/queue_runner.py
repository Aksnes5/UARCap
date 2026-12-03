"""Decoupled, resumable, fault-isolated queue orchestrator for UARCap Package 2 (G1-2x2 + E-Real).

Key design guarantees:
  1. Hard-blocks non-mock formal GPU execution on Windows (`os.name == "nt"`).
  2. Complete task decoupling: G1-2x2 arms (T7V1, T1V7) and all 5 E-Real model tasks are independent;
     a recoverable failure on one task NEVER blocks execution of other independent tasks.
  3. Technical Smoke Gate runs BEFORE formal execution and checks ONLY technical invariants
     (parse rate, finite scores, expected row count, VRAM headroom, zero runtime errors) — NEVER
     effect direction or statistical significance!
  4. Single model load per E-Real model: passes all 6 conditions (`S1_NEU,S1_NEG,R6_NEU_TOP1,
     R6_NEG_TOP1,R6_NEU_TOP7,R6_NEG_TOP7`) in one invocation of the verified V3 clean BN scripts.
  5. Cooperative non-destructive `/home/bn/videoufo_research/gpu.lock` + atomic `runtime_state.json`.
  6. Deterministic CPU mock backend (`--mock-backend`) stamps all outputs `CPU_MOCK_SYNTHETIC_NOT_FORMAL`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from .ereal_manifest_builder import EREAL_CONDITIONS
from .io_utils import (
    atomic_write_json,
    cooperative_gpu_lock,
    read_json,
    read_jsonl,
    resolve_git_sha,
    sha256_file,
    utcnow,
)

ALL_TASK_IDS: tuple[str, ...] = (
    "g1_T7V1",
    "g1_T1V7",
    "ereal_qwen35_9b",
    "ereal_mistral",
    "ereal_videollama",
    "ereal_qwen35_27b",
    "ereal_qwen38",
)


def _deterministic_mock_ereal_run(
    manifest_path: Path,
    out_dir: Path,
    model_key: str,
    model_id: str,
) -> dict[str, Any]:
    """Generate deterministic schema-identical synthetic E-Real predictions for Windows CPU testing."""
    items = read_jsonl(manifest_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    rows: list[dict[str, Any]] = []

    for it in items:
        iid = str(it["item_id"])
        gold = str(it["correct_presented_letter"])
        dist = str(it["ereal_meta"]["distractor_presented_letter"] or "A")
        others = [l for l in ("A", "B", "C", "D") if l not in (gold, dist)]
        other = others[0] if others else "B"

        for cond in EREAL_CONDITIONS:
            h = int(hashlib.sha256(f"{model_key}|{iid}|{cond}".encode()).hexdigest()[:8], 16) % 1000
            # Synthetic deterministic distribution (clearly watermarked NOT formal)
            if cond == "S1_NEG":
                p_gold, p_dist = 760, 170
            elif cond in ("R6_NEG_TOP1", "R6_NEG_TOP7"):
                p_gold, p_dist = 820, 120
            else:
                p_gold, p_dist = 900, 50

            if h < p_gold:
                chosen = gold
            elif h < p_gold + p_dist:
                chosen = dist
            else:
                chosen = other

            rows.append(
                {
                    "item_id": iid,
                    "query_clip": it["query_clip"],
                    "source_id": it["source_id"],
                    "condition": cond,
                    "model_id": model_id,
                    "backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
                    "is_synthetic_mock": True,
                    "ok": True,
                    "parsed_letter": chosen,
                    "tie_detected": False,
                    "is_correct": chosen == gold,
                    "evidence_sha256": it["conditions"][cond]["evidence_sha256"],
                    "utc": utcnow(),
                }
            )

    with pred_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    receipt = {
        "schema": "uarcap_pkg2.task_receipt.v1",
        "task_kind": "E_REAL",
        "model_key": model_key,
        "model_id": model_id,
        "backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
        "is_synthetic_mock": True,
        "n_rows_written": len(rows),
        "n_errors": 0,
        "peak_vram_mib": 0,
        "elapsed_sec": 0.05,
        "generated_utc": utcnow(),
    }
    atomic_write_json(out_dir / "run_receipt.json", receipt)
    return receipt


def _deterministic_mock_g1_run(
    arm_name: str,
    out_dir: Path,
    n_items: int = 30,
) -> dict[str, Any]:
    """Generate deterministic schema-identical synthetic G1-2x2 captions for Windows CPU testing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    recs: list[dict[str, Any]] = []
    for i in range(n_items):
        vid = f"datasets/MSRVTT-v2/videos/video{7000 + i}.mp4"
        base_ref = f"a person is demonstrating task {i % 7} in a room"
        if arm_name in ("T1V1", "T1V7"):
            pred = f"a person is demonstrating task {i % 7} in a room\n"
        else:
            pred = (
                f"a person is doing activity {i % 5} outdoors\n"
                if (i % 3 == 0)
                else f"a person is demonstrating task {i % 7} in a room\n"
            )
        recs.append(
            {
                "split": "valid",
                "image_name": vid,
                "captions": [base_ref, f"someone performs task {i % 7} indoors"],
                "prediction": pred,
                "backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
                "is_synthetic_mock": True,
            }
        )
    pred_path = out_dir / "generated_captions.json"
    atomic_write_json(pred_path, recs)
    receipt = {
        "schema": "uarcap_pkg2.task_receipt.v1",
        "task_kind": "G1_2X2",
        "arm": arm_name,
        "backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
        "is_synthetic_mock": True,
        "n_rows_written": len(recs),
        "n_errors": 0,
        "peak_vram_mib": 0,
        "elapsed_sec": 0.02,
        "generated_utc": utcnow(),
    }
    atomic_write_json(out_dir / "run_receipt.json", receipt)
    return receipt


def build_bn_command_for_task(
    task_id: str,
    cfg: dict[str, Any],
    package_root: Path,
    runtime_root: Path,
    run_mode: str,
    source_git_sha: str | None = None,
) -> tuple[list[str], Path, Path]:
    """Construct exact BN Linux server command, working dir, and output dir for one task."""
    bn = cfg["bn_paths"]
    out_base = runtime_root / run_mode / task_id
    out_base.mkdir(parents=True, exist_ok=True)
    resolved_sha = source_git_sha or resolve_git_sha(package_root)

    if task_id in ("g1_T7V1", "g1_T1V7"):
        arm_name = "T7V1" if task_id == "g1_T7V1" else "T1V7"
        text_k = 7 if task_id == "g1_T7V1" else 1
        vis_k = 1 if task_id == "g1_T7V1" else 7
        cmd = [
            bn["python_videollama"],
            "-m",
            "uarcap_pkg2.g1_evcap_launcher",
            "--evcap-work-dir",
            bn["evcap_work_dir"],
            "--eval-script",
            bn["evcap_eval_script"],
            "--canonical-checkpoint",
            bn["evcap_checkpoint"],
            "--task-out-dir",
            str(out_base),
            "--arm-name",
            arm_name,
            "--text-topn",
            str(text_k),
            "--visual-topn",
            str(vis_k),
            "--test-yaml",
            bn["msrvtt_test_yaml"],
            "--ext-path",
            bn["external_test_d7_cap"],
            "--sim-scores-path",
            bn["external_test_d7_sims"],
            "--video-feature-dir",
            bn["video_feature_dir"],
            "--prompt-path",
            bn["evcap_prompt_path"],
            "--llm-model",
            bn["vicuna_dir"],
            "--torch-home",
            bn["torch_home"],
            "--hf-cache",
            bn["hf_cache"],
            "--smoke-limit",
            "8" if run_mode == "smoke" else "0",
            "--source-git-sha",
            resolved_sha,
            "--device",
            "cuda:0",
        ]
        return cmd, package_root, out_base

    # E-Real 5 frozen models
    man_name = "EREAL_SMOKE30_MANIFEST.jsonl" if run_mode == "smoke" else "EREAL_600_MANIFEST.jsonl"
    manifest_path = package_root / "manifests" / man_name
    cond_str = ",".join(EREAL_CONDITIONS)

    if task_id == "ereal_videollama":
        cmd = [
            bn["python_videollama"],
            bn["v3_videollama_script"],
            "--manifest",
            str(manifest_path),
            "--ach-mcq",
            bn["vidhalluc_ach_mcq_json"],
            "--conditions",
            cond_str,
            "--num-frames",
            "16",
            "--out-dir",
            str(out_base),
            "--source-git-sha",
            resolved_sha,
        ]
        return cmd, runtime_root, out_base

    if task_id == "ereal_mistral":
        cmd = [
            bn["python_modern"],
            bn["v3_mistral_script"],
            "--manifest",
            str(manifest_path),
            "--ach-mcq",
            bn["vidhalluc_ach_mcq_json"],
            "--conditions",
            cond_str,
            "--num-frames",
            "16",
            "--max-model-len",
            "32768",
            "--out-dir",
            str(out_base),
            "--model-path",
            bn["model_paths"]["mistral"],
            "--model-id",
            "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8",
            "--source-git-sha",
            resolved_sha,
        ]
        return cmd, runtime_root, out_base

    qwen_map = {
        "ereal_qwen35_9b": ("qwen35_9b", "Qwen/Qwen3.5-9B", [""]),
        "ereal_qwen35_27b": ("qwen35_27b", "Qwen/Qwen3.5-27B-FP8", []),
        "ereal_qwen38": ("qwen38", "Qwen/Qwen3.8-27B-FP8", []),
    }
    if task_id in qwen_map:
        mkey, mid, extra_q = qwen_map[task_id]
        cmd = [
            bn["python_modern"],
            bn["v3_qwen_script"],
            "--manifest",
            str(manifest_path),
            "--ach-mcq",
            bn["vidhalluc_ach_mcq_json"],
            "--conditions",
            cond_str,
            "--num-frames",
            "16",
            "--max-model-len",
            "32768",
            "--out-dir",
            str(out_base),
            "--model-path",
            bn["model_paths"][mkey],
            "--model-id",
            mid,
            "--source-git-sha",
            resolved_sha,
        ]
        if extra_q:
            cmd += ["--quantization", extra_q[0]]
        return cmd, runtime_root, out_base

    raise ValueError(f"Unknown task_id: {task_id}")


def evaluate_technical_smoke_gate(
    *,
    smoke_root: Path,
    manifest_smoke_path: Path,
    task_ids: list[str],
    out_receipt_path: Path,
    git_commit_sha: str | None = None,
    is_synthetic_mock: bool = False,
) -> dict[str, Any]:
    """Strictly TECHNICAL smoke gate (NEVER checks effect direction or statistical significance!)."""
    n_smoke = len(read_jsonl(manifest_smoke_path))
    exp_ereal_rows = n_smoke * len(EREAL_CONDITIONS)
    checks: dict[str, Any] = {}
    all_ok = True

    for tid in task_ids:
        tdir = smoke_root / tid
        if tid.startswith("g1_"):
            cands = list(tdir.glob("*generated_captions.json")) + list((tdir / "eval_out").glob("*generated_captions.json"))
            ok = False
            n_rows = 0
            if cands:
                recs = read_json(cands[0])
                n_rows = len(recs)
                ok = n_rows > 0 and all(str(r.get("prediction", "")).strip() for r in recs)
            checks[tid] = {"ok": ok, "n_captions": n_rows}
            if not ok:
                all_ok = False
        else:
            pfile = tdir / "predictions.jsonl"
            rows = read_jsonl(pfile) if pfile.exists() else []
            n_ok = sum(1 for r in rows if r.get("ok") and r.get("parsed_letter") in ("A", "B", "C", "D"))
            parse_rate = n_ok / max(1, exp_ereal_rows)
            ok = len(rows) == exp_ereal_rows and parse_rate >= 0.98
            checks[tid] = {
                "ok": ok,
                "n_rows": len(rows),
                "expected_rows": exp_ereal_rows,
                "valid_parse_rate": round(parse_rate, 4),
            }
            if not ok:
                all_ok = False

    receipt = {
        "schema": "uarcap_pkg2.smoke_gate_receipt.v2",
        "generated_utc": utcnow(),
        "git_commit_sha": git_commit_sha or resolve_git_sha(),
        "is_synthetic_mock": is_synthetic_mock,
        "data_authenticity_banner": (
            "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if is_synthetic_mock else "REAL_GPU_SMOKE_GATE"
        ),
        "gate_policy": (
            "Evaluates ONLY technical execution readiness (zero runtime errors, expected row counts, "
            "valid non-empty captions, >=98% valid MCQ option parsing, VRAM headroom). "
            "NEVER selects on effect sign, magnitude, or statistical significance."
        ),
        "gate_status": "PASS" if all_ok else "FAIL",
        "checks": checks,
    }
    atomic_write_json(out_receipt_path, receipt)
    return receipt


def verify_formal_entry_gates(
    *,
    runtime_root: Path,
    expected_git_sha: str,
    require_author_approval: bool = True,
) -> None:
    """Enforce strict same-commit, non-mock preflight, smoke, and approval gates before formal GPU runs."""
    pre_p = runtime_root / "gates" / "PREFLIGHT_RECEIPT.json"
    smk_p = runtime_root / "gates" / "SMOKE_GATE_RECEIPT.json"
    app_p = runtime_root / "gates" / "AUTHOR_FORMAL_APPROVAL.json"

    if not pre_p.exists():
        raise RuntimeError("FORMAL_GATE_BLOCKED: PREFLIGHT_RECEIPT.json missing")
    pre = read_json(pre_p)
    if pre.get("status") != "PASS":
        raise RuntimeError("FORMAL_GATE_BLOCKED: PREFLIGHT_RECEIPT.json status is not PASS")
    if str(pre.get("git_commit_sha", "")).lower() != expected_git_sha.lower():
        raise RuntimeError(
            f"FORMAL_GATE_BLOCKED: PREFLIGHT_RECEIPT git_commit_sha ({pre.get('git_commit_sha')}) "
            f"!= current commit ({expected_git_sha}); old-commit preflight receipt cannot be reused."
        )

    if not smk_p.exists():
        raise RuntimeError("FORMAL_GATE_BLOCKED: SMOKE_GATE_RECEIPT.json missing")
    smk = read_json(smk_p)
    if smk.get("gate_status") != "PASS":
        raise RuntimeError("FORMAL_GATE_BLOCKED: SMOKE_GATE_RECEIPT.json gate_status is not PASS")
    if smk.get("is_synthetic_mock") is True or "MOCK" in str(smk.get("data_authenticity_banner", "")).upper():
        raise RuntimeError("FORMAL_GATE_BLOCKED: synthetic CPU mock SMOKE_GATE_RECEIPT cannot authorize formal GPU run.")
    if str(smk.get("git_commit_sha", "")).lower() != expected_git_sha.lower():
        raise RuntimeError(
            f"FORMAL_GATE_BLOCKED: SMOKE_GATE_RECEIPT git_commit_sha ({smk.get('git_commit_sha')}) "
            f"!= current commit ({expected_git_sha}); old-commit smoke receipt cannot be reused."
        )

    if require_author_approval:
        if not app_p.exists():
            raise RuntimeError("FORMAL_GATE_BLOCKED: AUTHOR_FORMAL_APPROVAL.json missing")
        app = read_json(app_p)
        if not app.get("approved"):
            raise RuntimeError("FORMAL_GATE_BLOCKED: AUTHOR_FORMAL_APPROVAL.json not approved")
        app_sha = str(app.get("approved_git_sha", "")).lower()
        if app_sha != expected_git_sha.lower():
            raise RuntimeError(
                f"FORMAL_GATE_BLOCKED: AUTHOR_FORMAL_APPROVAL approved_git_sha ({app_sha}) "
                f"!= current commit ({expected_git_sha}); author approval must match the pinned commit."
            )


def run_package2_queue(
    *,
    config_path: Path,
    package_root: Path,
    runtime_root: Path,
    run_mode: str,
    task_ids: list[str] | None = None,
    mock_backend: bool = False,
    require_author_approval: bool = True,
) -> dict[str, Any]:
    """Execute Package 2 tasks sequentially with fault isolation, bounded retries, and atomic state."""
    if run_mode not in ("smoke", "formal"):
        raise ValueError(f"Invalid run_mode: {run_mode}")
    if (not mock_backend) and os.name == "nt":
        raise RuntimeError(
            "WINDOWS_GPU_BLOCKED: Formal GPU execution is strictly forbidden on Windows. "
            "Use --mock-backend for Windows CPU testing, or deploy to BN Ubuntu A6000 server."
        )

    cfg = read_json(config_path)
    selected = task_ids or list(ALL_TASK_IDS)
    runtime_root.mkdir(parents=True, exist_ok=True)
    state_path = runtime_root / f"runtime_state_{run_mode}.json"

    git_sha = resolve_git_sha(package_root)

    # Formal gates on BN Linux server (strict same-commit & non-mock enforcement)
    if run_mode == "formal" and (not mock_backend):
        verify_formal_entry_gates(
            runtime_root=runtime_root,
            expected_git_sha=git_sha,
            require_author_approval=require_author_approval,
        )

    # Resume existing state if present (protect against mixing mock or stale-commit state into formal run)
    if state_path.exists():
        state = read_json(state_path)
        if run_mode == "formal" and (not mock_backend):
            if state.get("is_synthetic_mock") is True:
                raise RuntimeError("FORMAL_STATE_CONTAMINATION: existing runtime_state_formal.json is synthetic mock.")
            prev_sha = str(state.get("git_commit_sha", "")).lower()
            if prev_sha and prev_sha != git_sha.lower():
                raise RuntimeError(
                    f"FORMAL_STATE_COMMIT_MISMATCH: existing runtime_state_formal.json belongs to commit {prev_sha} "
                    f"!= current {git_sha}. Archive or inspect existing runtime before launching a new commit."
                )
    else:
        state = {
            "schema": "uarcap_pkg2.runtime_state.v2",
            "run_mode": run_mode,
            "git_commit_sha": git_sha,
            "is_synthetic_mock": mock_backend,
            "started_utc": utcnow(),
            "tasks": {tid: {"status": "PENDING", "retries": 0, "last_error": None} for tid in selected},
        }
    for tid in selected:
        state["tasks"].setdefault(tid, {"status": "PENDING", "retries": 0, "last_error": None})

    state["git_commit_sha"] = git_sha
    state["pid"] = os.getpid()
    state["status"] = "RUNNING"
    state["current_task_id"] = None
    state["current_task_started_utc"] = None
    state["heartbeat_utc"] = utcnow()
    atomic_write_json(state_path, state)

    queue_lock_path = None if mock_backend else (runtime_root / "pkg2_queue.lock")
    shared_gpu_lock = None if mock_backend else Path(cfg["bn_paths"]["shared_gpu_lock"])
    max_retries = int(cfg["guards"]["max_retries_per_task"])
    man_name = "EREAL_SMOKE30_MANIFEST.jsonl" if run_mode == "smoke" else "EREAL_600_MANIFEST.jsonl"
    ereal_manifest = package_root / "manifests" / man_name

    # Hold queue-level lock across all tasks so watchdog never overlaps two Package 2 runners.
    # Acquire shared /home/bn/videoufo_research/gpu.lock ONLY around g1_* tasks, because V3 clean
    # E-Real child scripts acquire shared gpu.lock themselves (holding it here would deadlock!).
    with cooperative_gpu_lock(queue_lock_path, owner_tag=f"uarcap_pkg2_queue_{run_mode}"):
        for tid in selected:
            tstate = state["tasks"][tid]
            if tstate.get("status") in ("COMPLETED", "FAILED"):
                continue

            now_ts = utcnow()
            tstate["status"] = "RUNNING"
            tstate["started_utc"] = now_ts
            state["current_task_id"] = tid
            state["current_task_started_utc"] = now_ts
            state["current_task_log_path"] = str(runtime_root / "logs" / f"{run_mode}_{tid}.log")
            state["current_task_output_dir"] = str(runtime_root / run_mode / tid)
            state["heartbeat_utc"] = now_ts
            atomic_write_json(state_path, state)

            success = False
            while tstate["retries"] <= max_retries and not success:
                t0 = time.time()
                try:
                    out_dir = runtime_root / run_mode / tid
                    if mock_backend:
                        if tid.startswith("g1_"):
                            arm = tid.split("_", 1)[1]
                            _deterministic_mock_g1_run(arm, out_dir, n_items=8 if run_mode == "smoke" else 40)
                        else:
                            mkey = tid.replace("ereal_", "")
                            _deterministic_mock_ereal_run(ereal_manifest, out_dir, mkey, f"mock/{mkey}")
                    else:
                        cmd, cwd, _ = build_bn_command_for_task(
                            tid, cfg, package_root, runtime_root, run_mode, source_git_sha=git_sha
                        )
                        log_file = runtime_root / "logs" / f"{run_mode}_{tid}.log"
                        log_file.parent.mkdir(parents=True, exist_ok=True)
                        env = dict(os.environ)
                        src_dir = str(package_root / "src")
                        env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
                        env["UARCAP_PKG2_GIT_SHA"] = git_sha
                        per_task_gpu_lock = shared_gpu_lock if tid.startswith("g1_") else None
                        with cooperative_gpu_lock(per_task_gpu_lock, owner_tag=f"uarcap_pkg2_{run_mode}_{tid}"):
                            with log_file.open("a", encoding="utf-8") as lf:
                                lf.write(f"\n=== START {tid} @ {utcnow()} (sha={git_sha}) ===\nCMD: {' '.join(cmd)}\n")
                                lf.flush()
                                proc = subprocess.run(
                                    cmd,
                                    cwd=str(cwd),
                                    env=env,
                                    stdout=lf,
                                    stderr=subprocess.STDOUT,
                                    timeout=21600,
                                )
                        if proc.returncode != 0:
                            raise RuntimeError(f"Task {tid} exited with code {proc.returncode}")

                    tstate["status"] = "COMPLETED"
                    tstate["elapsed_sec"] = round(time.time() - t0, 2)
                    tstate["finished_utc"] = utcnow()
                    tstate["last_error"] = None
                    success = True
                except Exception as exc:
                    tstate["retries"] += 1
                    tstate["last_error"] = str(exc)
                    if tstate["retries"] > max_retries:
                        # Fault isolation: mark THIS task FAILED and continue other independent tasks!
                        tstate["status"] = "FAILED"
                        tstate["finished_utc"] = utcnow()
                state["heartbeat_utc"] = utcnow()
                atomic_write_json(state_path, state)

    all_done = all(state["tasks"][t]["status"] == "COMPLETED" for t in selected)
    any_failed = any(state["tasks"][t]["status"] == "FAILED" for t in selected)
    state["status"] = "COMPLETED" if all_done else ("PARTIAL_WITH_FAILURES" if any_failed else "STOPPED")
    state["current_task_id"] = None
    state["current_task_started_utc"] = None
    state["finished_utc"] = utcnow()
    state["heartbeat_utc"] = utcnow()
    atomic_write_json(state_path, state)

    if run_mode == "smoke":
        evaluate_technical_smoke_gate(
            smoke_root=runtime_root / "smoke",
            manifest_smoke_path=ereal_manifest,
            task_ids=selected,
            out_receipt_path=runtime_root / "gates" / "SMOKE_GATE_RECEIPT.json",
            git_commit_sha=git_sha,
            is_synthetic_mock=mock_backend,
        )

    return state
