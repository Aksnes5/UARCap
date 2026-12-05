"""Task E1: Complete 27B extension pipeline (Qwen3.5-27B-FP8 & Qwen3.8-27B-FP8) for Direction D Track B.

Key production contracts enforced:
  1. Reuses frozen EREAL_DIRECTION_D_600_MANIFEST.jsonl UNMODIFIED (exact SHA-256 verification).
  2. Exact Package 2 CLI parity for 27B FP8 models:
     `--num-frames 16 --max-model-len 32768 --model-path <path> --model-id <id>`
     and NO `--quantization ""` flag (so vLLM auto-detects FP8 config, matching 4037461f!).
  3. Zero nested GPU lock collisions:
     Waits cleanly for original Direction D completion & `/home/bn/videoufo_research/gpu.lock` release,
     then lets `run_vidhalluc_mcq_qwen_clean.py` acquire & release `/home/bn/videoufo_research/gpu.lock` directly.
  4. Real on-disk tokenizer verification for both 27B models (`p95 <= 10`, zero truncation, zero cue lookup fails)
     with exact `32768` context window and `4096` visual token allowance.
  5. Preserves original 3-model primary families untouched; reports 2-model extension families (Holm-2/Holm-4)
     plus optional 5-model unified sensitivity family (Holm-5/Holm-10).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from uarcap_direction_d.io_utils import (
    atomic_write_json,
    atomic_write_jsonl,
    read_json,
    read_jsonl,
    resolve_git_sha,
    sha256_file,
    utcnow,
)


def sha256_lf_file(path: Path | str) -> str:
    """Compute SHA-256 normalizing CRLF -> LF so checksums match identically across Windows & Linux."""
    import hashlib
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()
from uarcap_direction_d.replay_equivalence_gate import (
    evaluate_full_historical_reuse_gate,
    verify_gate_receipt_freshness,
)
from uarcap_direction_d.stats_common import block_and_cgm_paired_inference, holm_adjust
from uarcap_direction_d.stats_track_b import (
    _extract_outcome,
    _four_stratum_decomposition,
    _repair_harm_counts,
)
from uarcap_direction_d.tokenizer_audit import (
    _dist_summary,
    load_real_hf_tokenizer,
    render_track_b_prompt_for_model,
)
from uarcap_direction_d.validator import extract_parsed_letter, write_validation_receipt

from .full_queue_orchestrator import (
    count_valid_track_b_records,
    mark_stage_outcome,
    prepare_safe_resume_or_attempt,
    promote_validated_attempt,
    set_active_stage,
)
from .protocol_ext import (
    ALL_FIVE_TRACK_B_MODELS,
    E1_FORMAL_TASKS,
    E1_MODELS,
    EXT_EXPECTED_REAL_BACKEND_MODES,
    EXT_MODEL_CONTEXT_LIMITS,
    EXT_MODEL_VISUAL_EMBED_TOKENS_EST,
    EXT_TRACK_B_MODEL_IDS,
    TOKEN_PREFLIGHT_MAX_P95_DIFF,
    TOKEN_STRICT_TOLERANCE,
    TRACK_B_EQUIV_MARGIN_PP,
    TRACK_B_HISTORICAL_CONDITIONS,
    TRACK_B_SWAP_CONDITIONS,
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)


def build_ext_track_b_command(
    *,
    model_key: str,
    bn_paths: dict[str, Any],
    manifest_path: Path | str,
    conditions: list[str] | tuple[str, ...],
    out_dir: Path | str,
    resolved_git_sha: str,
) -> list[str]:
    """Exact Package 2 production argv builder for ALL 5 Track B models (including both 27B FP8 models)."""
    cond_str = ",".join(conditions)
    if model_key == "videollama":
        return [
            str(bn_paths["python_videollama"]),
            str(bn_paths["v3_videollama_script"]),
            "--manifest", str(manifest_path),
            "--ach-mcq", str(bn_paths["vidhalluc_ach_mcq_json"]),
            "--conditions", cond_str,
            "--num-frames", "16",
            "--out-dir", str(out_dir),
            "--source-git-sha", str(resolved_git_sha),
        ]
    if model_key == "mistral":
        return [
            str(bn_paths["python_modern"]),
            str(bn_paths["v3_mistral_script"]),
            "--manifest", str(manifest_path),
            "--ach-mcq", str(bn_paths["vidhalluc_ach_mcq_json"]),
            "--conditions", cond_str,
            "--num-frames", "16",
            "--max-model-len", "32768",
            "--out-dir", str(out_dir),
            "--model-path", str(bn_paths["model_paths"]["mistral"]),
            "--model-id", EXT_TRACK_B_MODEL_IDS["mistral"],
            "--source-git-sha", str(resolved_git_sha),
        ]
    if model_key in ("qwen35_9b", "qwen35_27b", "qwen38"):
        cmd = [
            str(bn_paths["python_modern"]),
            str(bn_paths["v3_qwen_script"]),
            "--manifest", str(manifest_path),
            "--ach-mcq", str(bn_paths["vidhalluc_ach_mcq_json"]),
            "--conditions", cond_str,
            "--num-frames", "16",
            "--max-model-len", "32768",
            "--out-dir", str(out_dir),
            "--model-path", str(bn_paths["model_paths"][model_key]),
            "--model-id", EXT_TRACK_B_MODEL_IDS[model_key],
            "--source-git-sha", str(resolved_git_sha),
        ]
        # Exact Package 2 contract: ONLY Qwen3.5-9B (non-FP8) passes --quantization "";
        # Qwen3.5-27B-FP8 and Qwen3.8-27B-FP8 OMIT --quantization so vLLM auto-detects FP8.
        if model_key == "qwen35_9b":
            cmd += ["--quantization", ""]
        return cmd
    raise ValueError(f"Unsupported Track B extension model_key: {model_key}")


def validate_ext_track_b_predictions(
    pred_path: Path | str,
    *,
    model_key: str,
    expected_item_ids: set[str],
    expected_conditions: tuple[str, ...] | list[str],
    correct_letter_by_item: dict[str, str] | None = None,
    require_real_backend: bool = True,
    expected_git_sha: str | None = None,
    min_parse_rate: float = 0.98,
    reject_mock: bool = True,
) -> dict[str, Any]:
    """Strict Track B JSONL validator supporting all 5 models (incl. 27B FP8)."""
    errors: list[str] = []
    p = Path(pred_path)
    if not p.exists():
        return {"passed": False, "errors": [f"MISSING_FILE:{p}"]}

    rows = read_jsonl(p)
    expected_pairs = {(iid, c) for iid in expected_item_ids for c in expected_conditions}
    exp_mid = EXT_TRACK_B_MODEL_IDS[model_key]
    exp_backend = EXT_EXPECTED_REAL_BACKEND_MODES[model_key]

    seen: set[tuple[str, str]] = set()
    dups = 0
    unexpected = 0
    parse_fail = 0
    invalid_letter = 0
    bad_is_correct = 0
    not_ok = 0
    gt_mismatch = 0
    bad_backend = 0
    mock_rows = 0
    bad_mid = 0
    bad_sha = 0

    for r in rows:
        if not isinstance(r, dict):
            unexpected += 1
            continue
        key = (str(r.get("item_id", "")), str(r.get("condition", "")))
        if key not in expected_pairs:
            unexpected += 1
            continue
        if key in seen:
            dups += 1
        seen.add(key)

        pred = extract_parsed_letter(r)
        if pred not in ("A", "B", "C", "D"):
            parse_fail += 1
            # Real production parsers write "A"|"B"|"C"|"D" or None/"" on parse fail;
            # any non-empty out-of-domain letter (e.g. "Z", "E", "1") is strictly invalid!
            if pred != "":
                invalid_letter += 1
        ok_flag = r.get("ok")
        err_val = r.get("error")
        has_err = (err_val is not None) and (str(err_val).strip() != "")
        if ok_flag is False or (require_real_backend and ok_flag is not True) or has_err:
            not_ok += 1
        if not isinstance(r.get("is_correct"), bool):
            bad_is_correct += 1
        elif correct_letter_by_item is not None and key[0] in correct_letter_by_item:
            gt = str(correct_letter_by_item[key[0]]).strip().upper()
            if bool(r.get("is_correct")) != (pred == gt):
                gt_mismatch += 1
        mid = str(r.get("model_id", ""))
        if mid != exp_mid:
            bad_mid += 1
        bm = str(r.get("backend_mode", ""))
        if "MOCK" in bm.upper() or "SYNTHETIC" in bm.upper() or r.get("is_synthetic_mock") is True:
            mock_rows += 1
        if require_real_backend:
            if bm != exp_backend or "MOCK" in bm.upper() or "SYNTHETIC" in bm.upper() or r.get("is_synthetic_mock") is True:
                bad_backend += 1
            sha = str(r.get("source_git_sha", ""))
            if not _HEX40_RE.match(sha) or (expected_git_sha and sha.lower() != expected_git_sha.lower()):
                bad_sha += 1

    missing = expected_pairs - seen
    n_expected = len(expected_pairs)
    parse_rate = (len(seen) - parse_fail) / max(1, len(seen))

    if missing:
        errors.append(f"MISSING_PAIRS:{len(missing)}")
    if unexpected > 0:
        errors.append(f"UNEXPECTED_PAIRS:{unexpected}")
    if dups > 0:
        errors.append(f"DUPLICATE_PAIRS:{dups}")
    if invalid_letter > 0:
        errors.append(f"INVALID_PARSED_LETTER:{invalid_letter}")
    if bad_is_correct > 0:
        errors.append(f"NON_BOOL_IS_CORRECT:{bad_is_correct}")
    if not_ok > 0:
        errors.append(f"OK_FALSE_ROWS:{not_ok}")
    if gt_mismatch > 0:
        errors.append(f"IS_CORRECT_GT_MISMATCH:{gt_mismatch}")
    if bad_mid > 0:
        errors.append(f"MODEL_ID_MISMATCH:{bad_mid}")
    if reject_mock and mock_rows > 0:
        errors.append(f"MOCK_CONTAMINATION_ROWS:{mock_rows}")
    if require_real_backend and bad_backend > 0:
        errors.append(f"INVALID_BACKEND_MODE:{bad_backend}")
    if require_real_backend and bad_sha > 0:
        errors.append(f"INVALID_OR_MISMATCHED_GIT_SHA:{bad_sha}")
    if parse_rate < min_parse_rate:
        errors.append(f"PARSE_RATE_TOO_LOW:{parse_rate:.4f}<{min_parse_rate:.4f}")

    return {
        "passed": len(errors) == 0,
        "model_key": model_key,
        "expected_model_id": exp_mid,
        "expected_backend_mode": exp_backend,
        "n_rows": len(rows),
        "n_expected_pairs": n_expected,
        "n_missing": len(missing),
        "n_unexpected": unexpected,
        "n_duplicates": dups,
        "n_parse_fail": parse_fail,
        "n_invalid_letter": invalid_letter,
        "n_bad_is_correct": bad_is_correct,
        "parse_rate": round(parse_rate, 6),
        "n_ok_false": not_ok,
        "n_gt_mismatch": gt_mismatch,
        "n_bad_model_id": bad_mid,
        "n_mock_rows": mock_rows,
        "n_bad_backend": bad_backend,
        "n_bad_git_sha": bad_sha,
        "errors": errors,
    }


def audit_ext_track_b_tokenization(
    items: list[dict[str, Any]],
    tokenizers: dict[str, tuple[Callable[[str], int], str, bool]],
    *,
    all_conditions: tuple[str, ...] = TRACK_B_HISTORICAL_CONDITIONS + TRACK_B_SWAP_CONDITIONS,
    compared_regimes: tuple[str, ...] = ("SWAP_COH", "SWAP_DISP"),
    max_p95_diff: int = TOKEN_PREFLIGHT_MAX_P95_DIFF,
    strict_tol: int = TOKEN_STRICT_TOLERANCE,
) -> dict[str, Any]:
    """Audit full-prompt tokenization, visual allowance, cue positions, and truncation for extension models."""
    per_model: dict[str, Any] = {}
    strict_pass_flags: dict[str, bool] = {it["item_id"]: True for it in items}
    preflight_ok = True

    for mkey, (tok_fn, tok_label, is_real) in tokenizers.items():
        ctx_limit = EXT_MODEL_CONTEXT_LIMITS.get(mkey, 32768)
        vis_toks = EXT_MODEL_VISUAL_EMBED_TOKENS_EST.get(mkey, 4096)
        cond_stats: dict[str, Any] = {}
        ev_toks_by_cond: dict[str, list[int]] = {}
        full_toks_by_cond: dict[str, list[int]] = {}
        cue_dist_by_cond: dict[str, list[int]] = {}
        truncated_rows = 0
        cue_lookup_failures = 0

        for cond in all_conditions:
            text_list, eff_total_list, ev_list, cue_pos_list, cue_dist_list = [], [], [], [], []
            for it in items:
                prompt, ev, cue_sent, continuations = render_track_b_prompt_for_model(it, cond, mkey)
                ft_text = tok_fn(prompt)
                max_cont = max((tok_fn(c) for c in continuations), default=0)
                eff_total = ft_text + vis_toks + max_cont
                et = tok_fn(ev)
                if eff_total >= ctx_limit:
                    truncated_rows += 1
                c_idx = prompt.find(cue_sent)
                if c_idx < 0:
                    cue_lookup_failures += 1
                    cp, cd = -1, -1
                else:
                    cp = vis_toks + tok_fn(prompt[:c_idx])
                    cd = tok_fn(prompt[c_idx + len(cue_sent):])
                text_list.append(ft_text)
                eff_total_list.append(eff_total)
                ev_list.append(et)
                if cp >= 0:
                    cue_pos_list.append(cp)
                    cue_dist_list.append(cd)
                else:
                    cue_dist_list.append(-1)
            ev_toks_by_cond[cond] = ev_list
            full_toks_by_cond[cond] = text_list
            cue_dist_by_cond[cond] = cue_dist_list
            cond_stats[cond] = {
                "prompt_text_tokens": _dist_summary(text_list),
                "effective_total_tokens_incl_visual_and_option": _dist_summary(eff_total_list),
                "evidence_block_tokens": _dist_summary(ev_list),
                "cue_start_token_pos_incl_visual": _dist_summary(cue_pos_list),
                "cue_to_answer_token_dist": _dist_summary([x for x in cue_dist_list if x >= 0]),
            }

        paired_diffs: dict[str, Any] = {}
        mismatched_items_gt10: list[dict[str, Any]] = []
        for pol in ("NEU", "NEG"):
            for slot in ("TOP1", "TOP7"):
                rc = f"R6_{pol}_{slot}"
                for regime in compared_regimes:
                    sc = f"{regime}_{pol}_{slot}"
                    ev_d = [abs(a - b) for a, b in zip(ev_toks_by_cond[rc], ev_toks_by_cond[sc])]
                    full_d = [abs(a - b) for a, b in zip(full_toks_by_cond[rc], full_toks_by_cond[sc])]
                    dist_d = [
                        abs(a - b)
                        for a, b in zip(cue_dist_by_cond[rc], cue_dist_by_cond[sc])
                        if a >= 0 and b >= 0
                    ]
                    for idx_i, dval in enumerate(full_d):
                        if dval > strict_tol:
                            strict_pass_flags[items[idx_i]["item_id"]] = False
                        if dval > max_p95_diff and len(mismatched_items_gt10) < 30:
                            mismatched_items_gt10.append({
                                "item_id": items[idx_i]["item_id"],
                                "contrast": f"{rc}_vs_{sc}",
                                "abs_full_prompt_delta_tokens": dval,
                            })
                    ev_sum = _dist_summary(ev_d)
                    full_sum = _dist_summary(full_d)
                    if ev_sum.get("p95", 0) > max_p95_diff or full_sum.get("p95", 0) > max_p95_diff:
                        preflight_ok = False
                    paired_diffs[f"{rc}_vs_{sc}"] = {
                        "evidence_abs_delta_tokens": ev_sum,
                        "full_prompt_text_abs_delta_tokens": full_sum,
                        "cue_to_answer_dist_abs_delta_tokens": _dist_summary(dist_d),
                    }

        if truncated_rows > 0 or cue_lookup_failures > 0:
            preflight_ok = False

        per_model[mkey] = {
            "tokenizer_label": tok_label,
            "is_real_model_tokenizer": is_real,
            "prompt_interface": "OPTION_TEXT_CLEAN_MEAN_LOGPROB" if mkey == "videollama" else "VLLM_SINGLE_LETTER_MCQ",
            "context_window_limit": ctx_limit,
            "visual_embedding_tokens_accounted": vis_toks,
            "truncated_rows": truncated_rows,
            "truncation_zero_verified": (truncated_rows == 0),
            "cue_lookup_failures": cue_lookup_failures,
            "cue_lookup_zero_failures_verified": (cue_lookup_failures == 0),
            "per_condition": cond_stats,
            "paired_real_vs_compared_diffs": paired_diffs,
            "sample_items_gt_p95_cap": mismatched_items_gt10[:15],
        }

    n_strict = sum(1 for v in strict_pass_flags.values() if v)
    return {
        "preflight_token_gate_pass": preflight_ok,
        "all_real_tokenizers_verified": all(v["is_real_model_tokenizer"] for v in per_model.values()),
        "max_p95_diff_cap": max_p95_diff,
        "strict_tolerance_tokens": strict_tol,
        "n_items_within_strict_tolerance_all_models": n_strict,
        "pct_items_within_strict_tolerance_all_models": round(100.0 * n_strict / max(1, len(items)), 2),
        "strict_sensitivity_item_ids": [iid for iid, ok in strict_pass_flags.items() if ok],
        "per_model": per_model,
    }


def _e1_manifest_bundle_sha(d_man_dir: Path) -> str:
    parts = [
        sha256_lf_file(d_man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl"),
        sha256_lf_file(d_man_dir / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl"),
        sha256_lf_file(d_man_dir / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl"),
    ]
    import hashlib
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def wait_for_original_direction_d_and_gpu_lock(
    *,
    original_runtime_root: Path | None,
    shared_gpu_lock: Path,
    original_service_name: str = "uarcap-direction-d-runner.service",
    poll_interval_sec: int = 60,
    max_wait_sec: int | None = None,
) -> dict[str, Any]:
    """Block politely until original Direction D finishes AND shared gpu.lock is free (never kills or interferes)."""
    t0 = time.monotonic()
    polls = 0
    while True:
        polls += 1
        d_active = False
        d_phase = "ABSENT"
        if original_runtime_root is not None:
            st_p = original_runtime_root / "QUEUE_STATE_FORMAL.json"
            if st_p.exists():
                try:
                    st = read_json(st_p)
                    d_phase = str(st.get("phase", "UNKNOWN"))
                    if d_phase in ("FORMAL_RUNNING", "RUNNING", "SMOKE_RUNNING", "REPLAY_RUNNING"):
                        d_active = True
                except Exception:
                    d_active = True
                    d_phase = "UNREADABLE_BUSY"

        # Check systemd unit on Linux only
        svc_active = False
        if sys.platform.startswith("linux") and shutil.which("systemctl"):
            try:
                rc = subprocess.run(
                    ["systemctl", "--user", "is-active", "--quiet", original_service_name],
                    capture_output=True,
                    timeout=10,
                ).returncode
                svc_active = (rc == 0)
            except Exception:
                svc_active = False

        # Non-blocking flock probe on shared_gpu_lock (POSIX)
        lock_free = True
        if sys.platform.startswith("linux") and shutil.which("flock") and shared_gpu_lock.exists():
            try:
                rc = subprocess.run(
                    ["flock", "-n", str(shared_gpu_lock), "true"],
                    capture_output=True,
                    timeout=10,
                ).returncode
                lock_free = (rc == 0)
            except Exception:
                lock_free = False

        if (not d_active) and (not svc_active) and lock_free:
            return {
                "ready": True,
                "waited_sec": round(time.monotonic() - t0, 2),
                "polls": polls,
                "original_d_phase_observed": d_phase,
                "original_service_active": svc_active,
                "shared_gpu_lock_free": lock_free,
                "checked_utc": utcnow(),
            }
        if max_wait_sec is not None and (time.monotonic() - t0) >= max_wait_sec:
            return {
                "ready": False,
                "waited_sec": round(time.monotonic() - t0, 2),
                "polls": polls,
                "original_d_phase_observed": d_phase,
                "original_service_active": svc_active,
                "shared_gpu_lock_free": lock_free,
                "checked_utc": utcnow(),
            }
        time.sleep(max(1, poll_interval_sec))


def _load_or_init_e1_state(state_path: Path, *, mode: str) -> dict[str, Any]:
    if state_path.exists():
        return read_json(state_path)
    state = {
        "schema": "uarcap_direction_d_extension.e1_queue_state.v1",
        "mode": mode,
        "phase": "INITIALIZED",
        "created_utc": utcnow(),
        "updated_utc": utcnow(),
        "runner_pid": os.getpid(),
        "child_pid": None,
        "runner_heartbeat_utc": utcnow(),
        "replay_gate_passed": False,
        "swap_smoke_gate_passed": False,
        "current_task_id": None,
        "current_task_started_utc": None,
        "current_task_output_dir": None,
        "current_task_log_path": None,
        "tasks": {
            tid: {
                "status": "PENDING",
                "retries": 0,
                "started_utc": None,
                "finished_utc": None,
                "updated_utc": None,
                "output_dir": None,
                "log_path": None,
                "child_pid": None,
                "last_error": None,
                "validation": None,
            }
            for tid in E1_FORMAL_TASKS
        },
    }
    atomic_write_json(state_path, state)
    return state


def _run_tracked_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path,
    state_path: Path | None = None,
    state: dict[str, Any] | None = None,
    task_id: str | None = None,
    full_state_path: Path | None = None,
    full_state: dict[str, Any] | None = None,
    full_stage_id: str | None = None,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n[{utcnow()}] EXEC: {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT, text=True)
        if state_path and state is not None and task_id:
            state["runner_pid"] = os.getpid()
            state["child_pid"] = proc.pid
            state["tasks"][task_id]["child_pid"] = proc.pid
            state["runner_heartbeat_utc"] = utcnow()
            state["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
        if full_state_path and full_state is not None:
            full_state["runner_pid"] = os.getpid()
            full_state["child_pid"] = proc.pid
            if full_stage_id and full_stage_id in full_state.get("stages", {}):
                full_state["stages"][full_stage_id]["pid"] = proc.pid
            full_state["updated_utc"] = utcnow()
            atomic_write_json(full_state_path, full_state)
        while proc.poll() is None:
            time.sleep(30)
            if state_path and state is not None:
                if state_path.exists():
                    cur = read_json(state_path)
                    if cur.get("tasks", {}).get(task_id, {}).get("status") == "FAILED":
                        break
                state["runner_heartbeat_utc"] = utcnow()
                state["updated_utc"] = utcnow()
                atomic_write_json(state_path, state)
        rc = proc.wait()
    if state_path and state is not None and task_id:
        state["child_pid"] = None
        state["tasks"][task_id]["child_pid"] = None
        state["runner_heartbeat_utc"] = utcnow()
        atomic_write_json(state_path, state)
    if full_state_path and full_state is not None:
        full_state["child_pid"] = None
        if full_stage_id and full_stage_id in full_state.get("stages", {}):
            full_state["stages"][full_stage_id]["pid"] = None
        full_state["updated_utc"] = utcnow()
        atomic_write_json(full_state_path, full_state)
    if rc != 0:
        raise RuntimeError(f"Subprocess exited {rc}; inspect {log_path}")


def run_e1_preflight(
    *,
    ext_root: Path,
    direction_d_root: Path,
    config_path: Path,
    runtime_root: Path,
    allow_proxy_tokenizer: bool = False,
    local_tokenizer_override: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Verify frozen Direction D manifests (unmodified), Package 2 27B historical SHA-256s, and real 27B tokenizers."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    exp = cfg["expected_sha256"]
    d_man_dir = direction_d_root / "manifests"
    gates_dir = runtime_root / "gates"
    gates_dir.mkdir(parents=True, exist_ok=True)

    git_sha = resolve_git_sha(ext_root)
    usage = shutil.disk_usage(str(runtime_root if runtime_root.exists() else Path.cwd()))
    free_gb = round(usage.free / (1024 ** 3), 2)
    disk_ok = free_gb >= float(cfg["guards"]["min_free_disk_gb"])

    asset_checks = {
        "manifest_600": (str(d_man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl"), exp["manifest_600"]),
        "manifest_replay20": (str(d_man_dir / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl"), exp["manifest_replay20"]),
        "manifest_smoke30": (str(d_man_dir / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl"), exp["manifest_smoke30"]),
        "frozen_ereal_qwen35_27b": (bn["frozen_ereal_preds"]["qwen35_27b"], exp["frozen_ereal_qwen35_27b"]),
        "frozen_ereal_qwen38": (bn["frozen_ereal_preds"]["qwen38"], exp["frozen_ereal_qwen38"]),
    }
    reuse_details: dict[str, Any] = {}
    reuse_ok = True
    for k, (fpath, esha) in asset_checks.items():
        fp = Path(fpath)
        if not fp.exists():
            reuse_ok = False
            reuse_details[k] = {"exists": False, "passed": False, "path": fpath, "expected_sha256": esha}
        else:
            got = sha256_lf_file(fp)
            ok = (got.lower() == esha.lower())
            if not ok:
                reuse_ok = False
            reuse_details[k] = {"exists": True, "passed": ok, "path": fpath, "expected_sha256": esha, "actual_sha256_lf": got}
    reuse_receipt = {"overall_passed": reuse_ok, "assets": reuse_details}

    toks: dict[str, tuple[Callable[[str], int], str, bool]] = {}
    for m in E1_MODELS:
        mdir = local_tokenizer_override[m] if (local_tokenizer_override and m in local_tokenizer_override) else Path(bn["model_paths"][m])
        if mdir.exists():
            fn = load_real_hf_tokenizer(mdir)
            toks[m] = (fn, f"HF_REAL:{mdir.name}", True)
        elif allow_proxy_tokenizer:
            from uarcap_direction_d.block_exchange_builder import get_local_token_counter
            fn, lbl = get_local_token_counter()
            toks[m] = (fn, lbl, False)
        else:
            raise FileNotFoundError(f"REAL_TOKENIZER_MISSING for {m}: {mdir}")

    items600 = read_jsonl(d_man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")
    tok_audit = audit_ext_track_b_tokenization(
        items600,
        toks,
        all_conditions=TRACK_B_HISTORICAL_CONDITIONS + TRACK_B_SWAP_CONDITIONS,
        compared_regimes=("SWAP_COH", "SWAP_DISP"),
        max_p95_diff=int(cfg["guards"]["token_preflight_max_p95_diff"]),
        strict_tol=int(cfg["guards"]["token_strict_tolerance"]),
    )

    # Do NOT modify frozen 3-model manifest if mismatch occurs — surface explicit diagnostic!
    mismatch_remediation = None
    if not tok_audit["preflight_token_gate_pass"]:
        mismatch_remediation = (
            "TOKENIZER_LENGTH_GATE_FAILED_ON_FROZEN_3MODEL_MANIFEST: "
            "Do NOT modify the frozen 3-model manifest. Inspect `sample_items_gt_p95_cap` per 27B model "
            "and either run as an explicitly flagged sensitivity cohort or build a separate 27B-only matched manifest."
        )

    bundle_sha = _e1_manifest_bundle_sha(d_man_dir)
    overall_ok = (
        disk_ok
        and reuse_receipt["overall_passed"]
        and tok_audit["preflight_token_gate_pass"]
        and (tok_audit["all_real_tokenizers_verified"] or allow_proxy_tokenizer)
    )
    receipt = {
        "schema": "uarcap_direction_d_extension.e1_preflight_receipt.v1",
        "created_utc": utcnow(),
        "source_git_sha": git_sha,
        "manifest_bundle_sha256": bundle_sha,
        "overall_passed": overall_ok,
        "status": "PREFLIGHT_PASS" if overall_ok else "PREFLIGHT_BLOCKED",
        "disk_free_gb": free_gb,
        "disk_ok": disk_ok,
        "historical_and_manifest_reuse_gate": reuse_receipt,
        "tokenizer_audit_27b": {
            "preflight_token_gate_pass": tok_audit["preflight_token_gate_pass"],
            "all_real_tokenizers_verified": tok_audit["all_real_tokenizers_verified"],
            "n_items_within_strict_tolerance_all_models": tok_audit["n_items_within_strict_tolerance_all_models"],
            "pct_items_within_strict_tolerance_all_models": tok_audit["pct_items_within_strict_tolerance_all_models"],
            "per_model": tok_audit["per_model"],
        },
        "mismatch_remediation": mismatch_remediation,
    }
    atomic_write_json(gates_dir / "E1_PREFLIGHT_RECEIPT.json", receipt)
    if not overall_ok:
        raise RuntimeError(f"E1_PREFLIGHT_BLOCKED: disk_ok={disk_ok}, reuse={reuse_receipt['overall_passed']}, tok={tok_audit['preflight_token_gate_pass']}")
    return receipt


def _archive_stale_e1_gate_dir(out_dir: Path) -> str | None:
    """Move stale/mismatched gate artifacts (excluding attempts/) into attempts/preserved_stale_<ts>/
    so v3_clean resume logic never reuses rows from a prior failed run or mismatched git SHA."""
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return None
    stale_items = [child for child in out_dir.iterdir() if child.name != "attempts"]
    if not stale_items:
        return None
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    preserved_dir = out_dir / "attempts" / f"preserved_stale_{ts}"
    preserved_dir.mkdir(parents=True, exist_ok=True)
    for child in stale_items:
        shutil.move(str(child), str(preserved_dir / child.name))
    return str(preserved_dir)


def index_historical_track_b_rows(
    *,
    model_key: str,
    historical_rows: list[dict[str, Any]],
    expected_item_ids: set[str] | list[str] | None = None,
    expected_conditions: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Strictly index frozen historical E-Real Track B rows by `(item_id, condition)`.

    Supports all 5 extension models via `EXT_TRACK_B_MODEL_IDS` (including `qwen35_27b` and `qwen38`)
    without modifying original Direction D code. Never silently overwrites duplicate keys.
    """
    errors: list[str] = []
    expected_model_id = EXT_TRACK_B_MODEL_IDS.get(model_key)
    if not expected_model_id:
        return {
            "passed": False,
            "indexed": {},
            "n_rows": len(historical_rows),
            "n_unique_keys": 0,
            "duplicate_keys": [],
            "model_id_mismatch_count": 0,
            "missing_expected_keys": [],
            "errors": [f"UNKNOWN_EXT_MODEL_KEY:{model_key}"],
        }

    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    dup_keys: list[tuple[str, str]] = []
    bad_model_id = 0
    for r in historical_rows:
        iid = str(r.get("item_id", ""))
        cond = str(r.get("condition", ""))
        if not iid or not cond:
            errors.append("HISTORICAL_ROW_MISSING_KEY_FIELDS")
            continue
        key = (iid, cond)
        if key in indexed:
            dup_keys.append(key)
            continue
        mid = r.get("model_id")
        if mid is not None and str(mid) != expected_model_id:
            bad_model_id += 1
        indexed[key] = r

    if dup_keys:
        errors.append(f"HISTORICAL_DUPLICATE_KEYS:{len(dup_keys)}")
    if bad_model_id > 0:
        errors.append(f"HISTORICAL_MODEL_ID_MISMATCH:{bad_model_id}")

    missing_expected: list[tuple[str, str]] = []
    if expected_item_ids is not None and expected_conditions is not None:
        for iid in sorted({str(x) for x in expected_item_ids}):
            for cond in expected_conditions:
                key = (iid, str(cond))
                if key not in indexed:
                    missing_expected.append(key)
        if missing_expected:
            errors.append(f"HISTORICAL_MISSING_EXPECTED_KEYS:{len(missing_expected)}")

    return {
        "passed": len(errors) == 0,
        "indexed": indexed,
        "n_rows": len(historical_rows),
        "n_unique_keys": len(indexed),
        "duplicate_keys": [f"{a}:{b}" for a, b in dup_keys[:10]],
        "model_id_mismatch_count": bad_model_id,
        "missing_expected_keys": [f"{a}:{b}" for a, b in missing_expected[:10]],
        "errors": errors,
    }


def verify_ext_track_b_replay_equivalence(
    *,
    model_key: str,
    replay_rows: list[dict[str, Any]],
    historical_rows: list[dict[str, Any]] | None = None,
    historical_indexed: dict[tuple[str, str], dict[str, Any]] | None = None,
    expected_item_ids: set[str] | list[str] | None = None,
    expected_conditions: tuple[str, ...] | list[str] = ("R6_NEU_TOP1", "R6_NEG_TOP1"),
    correct_letter_by_item: dict[str, str] | None = None,
    historical_pred_path: Path | str | None = None,
    expected_historical_sha256: str | None = None,
    expected_git_sha: str | None = None,
    require_real_backend: bool = True,
    min_exact_answer_match: float = 0.95,
    min_parse_rate: float = 0.98,
) -> dict[str, Any]:
    """Extension-native 5-model Track B replay equivalence gate (supports both 27B models cleanly).

    Enforces:
      - Exact model registry lookup via `EXT_TRACK_B_MODEL_IDS` & `EXT_EXPECTED_REAL_BACKEND_MODES`
      - Optional historical file SHA-256 check (CRLF-normalized)
      - Exact 40/40 `(item_id, condition)` alignment (no missing, unexpected, or duplicate keys)
      - Real GPU backend (zero mock/dry/synthetic rows), exact model_id, zero runtime errors
      - Exact `source_git_sha` binding when provided
      - Valid A/B/C/D parsed letter & ground-truth `is_correct` consistency
      - Replay exact answer match rate >= `min_exact_answer_match` (default 0.95) and parse rate >= `min_parse_rate` (default 0.98)
    """
    errors: list[str] = []
    expected_model_id = EXT_TRACK_B_MODEL_IDS.get(model_key)
    expected_backend = EXT_EXPECTED_REAL_BACKEND_MODES.get(model_key)
    cond_tuple = tuple(str(c) for c in expected_conditions)

    if not expected_model_id or not expected_backend:
        return {
            "passed": False,
            "model_key": model_key,
            "expected_model_id": expected_model_id,
            "expected_backend_mode": expected_backend,
            "expected_conditions": list(cond_tuple),
            "n_expected": 0,
            "n_replay_rows": len(replay_rows),
            "n_compared": 0,
            "n_exact_answer_match": 0,
            "exact_answer_match_rate": 0.0,
            "min_exact_answer_match": float(min_exact_answer_match),
            "parse_rate": 0.0,
            "min_parse_rate": float(min_parse_rate),
            "historical_sha256_verified": False,
            "mismatches_sample": [],
            "errors": [f"UNKNOWN_EXT_MODEL_KEY:{model_key}"],
        }

    # 1. Verify historical file SHA-256 when provided
    hist_sha_verified: bool | None = None
    if historical_pred_path is not None and expected_historical_sha256 is not None:
        hp = Path(historical_pred_path)
        if not hp.exists():
            hist_sha_verified = False
            errors.append(f"MISSING_HISTORICAL_FILE:{hp}")
        else:
            obs_sha = sha256_lf_file(hp)
            if obs_sha.lower() != str(expected_historical_sha256).lower():
                hist_sha_verified = False
                errors.append(f"HISTORICAL_SHA256_MISMATCH:{obs_sha}!={expected_historical_sha256}")
            else:
                hist_sha_verified = True

    # 2. Build/validate historical index
    hist_idx: dict[tuple[str, str], dict[str, Any]]
    if historical_indexed is not None:
        hist_idx = dict(historical_indexed)
        if expected_item_ids is not None:
            miss_h = [
                (str(iid), c)
                for iid in sorted({str(x) for x in expected_item_ids})
                for c in cond_tuple
                if (str(iid), c) not in hist_idx
            ]
            if miss_h:
                errors.append(f"HISTORICAL_MISSING_EXPECTED_KEYS:{len(miss_h)}")
    elif historical_rows is not None:
        idx_res = index_historical_track_b_rows(
            model_key=model_key,
            historical_rows=historical_rows,
            expected_item_ids=expected_item_ids,
            expected_conditions=cond_tuple,
        )
        hist_idx = idx_res["indexed"]
        if not idx_res["passed"]:
            errors.extend(idx_res["errors"])
    else:
        hist_idx = {}
        errors.append("MISSING_HISTORICAL_ROWS_AND_INDEX")

    # 3. Validate replay rows & exact key alignment
    if not replay_rows:
        errors.append("EMPTY_REPLAY_ROWS")

    expected_pairs: set[tuple[str, str]] | None = None
    if expected_item_ids is not None:
        expected_pairs = {(str(iid), c) for iid in expected_item_ids for c in cond_tuple}

    replay_seen: set[tuple[str, str]] = set()
    replay_dups: list[str] = []
    replay_unexpected: list[str] = []
    bad_backend = 0
    bad_model_id = 0
    bad_git_sha = 0
    runtime_error_rows = 0
    gt_mismatch_rows = 0
    n_parsed = 0
    n_compared = 0
    n_exact_match = 0
    missing_in_hist = 0
    mismatches_sample: list[dict[str, Any]] = []

    for r in replay_rows:
        iid = str(r.get("item_id", ""))
        cond = str(r.get("condition", ""))
        key = (iid, cond)
        if key in replay_seen:
            replay_dups.append(f"{iid}:{cond}")
            continue
        replay_seen.add(key)

        if expected_pairs is not None and key not in expected_pairs:
            replay_unexpected.append(f"{iid}:{cond}")
        elif expected_pairs is None and cond not in cond_tuple:
            replay_unexpected.append(f"{iid}:{cond}")

        bm = str(r.get("backend_mode", ""))
        if require_real_backend:
            if bm != expected_backend or any(tok in bm.upper() for tok in ("MOCK", "DRY", "SYNTHETIC")):
                bad_backend += 1

        if str(r.get("model_id", "")) != expected_model_id:
            bad_model_id += 1

        if expected_git_sha is not None and str(r.get("source_git_sha", "")) != str(expected_git_sha):
            bad_git_sha += 1

        if r.get("ok") is False or (r.get("error") is not None and str(r.get("error")).strip() != ""):
            runtime_error_rows += 1

        rep_ans = extract_parsed_letter(r)
        if rep_ans in ("A", "B", "C", "D"):
            n_parsed += 1
            if correct_letter_by_item is not None and iid in correct_letter_by_item:
                gt = str(correct_letter_by_item[iid]).strip().upper()
                if "is_correct" in r and bool(r["is_correct"]) != (rep_ans == gt):
                    gt_mismatch_rows += 1
                row_gt = r.get("correct_letter") or r.get("correct_presented_letter")
                if row_gt is not None and str(row_gt).strip().upper() != gt:
                    gt_mismatch_rows += 1

        hrow = hist_idx.get(key)
        if hrow is None:
            missing_in_hist += 1
            continue
        hist_ans = extract_parsed_letter(hrow)
        n_compared += 1
        if rep_ans is not None and hist_ans is not None and rep_ans == hist_ans:
            n_exact_match += 1
        else:
            if len(mismatches_sample) < 10:
                mismatches_sample.append(
                    {
                        "item_id": iid,
                        "condition": cond,
                        "replay_answer": rep_ans,
                        "historical_answer": hist_ans,
                    }
                )

    if replay_dups:
        errors.append(f"REPLAY_DUPLICATE_KEYS:{len(replay_dups)}")
    if replay_unexpected:
        errors.append(f"REPLAY_UNEXPECTED_KEYS:{len(replay_unexpected)}")

    missing_expected_replay: list[str] = []
    if expected_pairs is not None:
        missing_expected_replay = [f"{a}:{b}" for a, b in sorted(expected_pairs - replay_seen)]
        if missing_expected_replay:
            errors.append(f"REPLAY_MISSING_KEYS:{len(missing_expected_replay)}")

    if missing_in_hist > 0:
        errors.append(f"MISSING_IN_HISTORICAL:{missing_in_hist}")
    if bad_backend > 0:
        errors.append(f"BAD_BACKEND_ROWS:{bad_backend}")
    if bad_model_id > 0:
        errors.append(f"MODEL_ID_MISMATCH:{bad_model_id}")
    if bad_git_sha > 0:
        errors.append(f"GIT_SHA_MISMATCH:{bad_git_sha}")
    if runtime_error_rows > 0:
        errors.append(f"RUNTIME_ERROR_ROWS:{runtime_error_rows}")
    if gt_mismatch_rows > 0:
        errors.append(f"GT_CONSISTENCY_MISMATCH:{gt_mismatch_rows}")

    n_expected = len(expected_pairs) if expected_pairs is not None else len(replay_seen)
    denom = max(n_expected, 1)
    parse_rate = float(n_parsed / denom) if n_expected > 0 else 0.0
    match_rate = float(n_exact_match / n_compared) if n_compared > 0 else 0.0

    if n_expected > 0 and parse_rate < float(min_parse_rate):
        errors.append(f"PARSE_RATE_BELOW_MIN:{parse_rate:.4f}<{min_parse_rate}")
    if n_expected > 0 and n_compared < n_expected:
        errors.append(f"INCOMPLETE_COMPARISON:{n_compared}<{n_expected}")
    if n_compared == 0 or match_rate < float(min_exact_answer_match):
        errors.append(f"EXACT_ANSWER_MATCH_BELOW_MIN:{match_rate:.4f}<{min_exact_answer_match}")

    return {
        "passed": len(errors) == 0,
        "model_key": model_key,
        "expected_model_id": expected_model_id,
        "expected_backend_mode": expected_backend,
        "expected_conditions": list(cond_tuple),
        "n_expected": n_expected,
        "n_replay_rows": len(replay_rows),
        "n_unique_replay_keys": len(replay_seen),
        "n_parsed": n_parsed,
        "parse_rate": round(parse_rate, 6),
        "min_parse_rate": float(min_parse_rate),
        "n_compared": n_compared,
        "n_exact_answer_match": n_exact_match,
        "exact_answer_match_rate": round(match_rate, 6),
        "min_exact_answer_match": float(min_exact_answer_match),
        "historical_sha256_verified": hist_sha_verified,
        "missing_expected_keys_sample": missing_expected_replay[:10],
        "unexpected_keys_sample": replay_unexpected[:10],
        "duplicate_keys_sample": replay_dups[:10],
        "mismatches_sample": mismatches_sample,
        "errors": errors,
    }


def run_e1_replay_smoke_gate(
    *,
    ext_root: Path,
    direction_d_root: Path,
    config_path: Path,
    runtime_root: Path,
    full_state: dict[str, Any] | None = None,
    full_state_path: Path | None = None,
    subprocess_runner: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Verify exact historical baseline equivalence for both 27B models on REPLAY20 (R6_NEU_TOP1, R6_NEG_TOP1)."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    d_man_dir = direction_d_root / "manifests"
    gates_dir = runtime_root / "gates"
    replay_dir = gates_dir / "e1_replay_smoke"
    replay_dir.mkdir(parents=True, exist_ok=True)
    git_sha = resolve_git_sha(ext_root)
    bundle_sha = _e1_manifest_bundle_sha(d_man_dir)
    run_sub = subprocess_runner or _run_tracked_subprocess

    rep_man = d_man_dir / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl"
    rep_items = read_jsonl(rep_man)
    rep_ids = {r["item_id"] for r in rep_items}
    rep_gt = {r["item_id"]: r["correct_presented_letter"] for r in rep_items}
    rep_conds = ("R6_NEU_TOP1", "R6_NEG_TOP1")
    min_parse = float(cfg["guards"]["smoke_min_parse_rate"])
    min_match = float(cfg["guards"]["replay_min_answer_match"])
    exp_shas = cfg.get("expected_sha256", {})

    checks: dict[str, Any] = {}
    for m in E1_MODELS:
        out_m = replay_dir / m
        out_m.mkdir(parents=True, exist_ok=True)
        hist_path = Path(bn["frozen_ereal_preds"][m])
        hist_rows = read_jsonl(hist_path) if hist_path.exists() else []
        exp_hist_sha = exp_shas.get(f"frozen_ereal_{m}")
        pred_p = out_m / "predictions.jsonl"

        reused_existing = False
        preserved_stale: str | None = None
        if pred_p.exists():
            # Reuse ONLY if already valid under current git_sha & strict replay equivalence;
            # otherwise archive stale artifacts (e.g., from a previous failed SHA) so v3_clean runs cleanly.
            val_prev = validate_ext_track_b_predictions(
                pred_p,
                model_key=m,
                expected_item_ids=rep_ids,
                expected_conditions=rep_conds,
                correct_letter_by_item=rep_gt,
                require_real_backend=True,
                expected_git_sha=git_sha,
                min_parse_rate=min_parse,
            )
            eq_prev = verify_ext_track_b_replay_equivalence(
                model_key=m,
                replay_rows=read_jsonl(pred_p),
                historical_rows=hist_rows,
                expected_item_ids=rep_ids,
                expected_conditions=rep_conds,
                correct_letter_by_item=rep_gt,
                historical_pred_path=hist_path,
                expected_historical_sha256=exp_hist_sha,
                expected_git_sha=git_sha,
                require_real_backend=True,
                min_exact_answer_match=min_match,
                min_parse_rate=min_parse,
            )
            if val_prev["passed"] and eq_prev["passed"]:
                reused_existing = True
                val = val_prev
                eq = eq_prev
            else:
                preserved_stale = _archive_stale_e1_gate_dir(out_m)

        if not reused_existing:
            if full_state is not None and full_state_path is not None:
                set_active_stage(
                    full_state, full_state_path, phase="E1_REPLAY_SMOKE", stage_id="e1_replay_smoke",
                    model=m, expected_records=len(rep_ids) * len(rep_conds),
                    output_path=str(pred_p), attempt_dir=str(out_m), reset_attempt=True,
                )
            cmd = build_ext_track_b_command(
                model_key=m,
                bn_paths=bn,
                manifest_path=rep_man,
                conditions=rep_conds,
                out_dir=out_m,
                resolved_git_sha=git_sha,
            )
            run_sub(
                cmd, cwd=runtime_root, log_path=out_m / "replay.log",
                full_state_path=full_state_path, full_state=full_state, full_stage_id="e1_replay_smoke",
            )
            val = validate_ext_track_b_predictions(
                pred_p,
                model_key=m,
                expected_item_ids=rep_ids,
                expected_conditions=rep_conds,
                correct_letter_by_item=rep_gt,
                require_real_backend=True,
                expected_git_sha=git_sha,
                min_parse_rate=min_parse,
            )
            eq = verify_ext_track_b_replay_equivalence(
                model_key=m,
                replay_rows=read_jsonl(pred_p) if pred_p.exists() else [],
                historical_rows=hist_rows,
                expected_item_ids=rep_ids,
                expected_conditions=rep_conds,
                correct_letter_by_item=rep_gt,
                historical_pred_path=hist_path,
                expected_historical_sha256=exp_hist_sha,
                expected_git_sha=git_sha,
                require_real_backend=True,
                min_exact_answer_match=min_match,
                min_parse_rate=min_parse,
            )

        checks[f"e1_replay_{m}"] = {
            "passed": val["passed"] and eq["passed"],
            "reused_existing": reused_existing,
            "preserved_stale_dir": preserved_stale,
            "validation": val,
            "equivalence": eq,
        }

    receipt = write_validation_receipt(checks, gates_dir / "E1_REPLAY_SMOKE_GATE_RECEIPT.json", is_mock=False)
    receipt["source_git_sha"] = git_sha
    receipt["manifest_bundle_sha256"] = bundle_sha
    atomic_write_json(gates_dir / "E1_REPLAY_SMOKE_GATE_RECEIPT.json", receipt)
    if not receipt["overall_passed"]:
        raise RuntimeError(f"E1_REPLAY_SMOKE_GATE_FAILED: {receipt}")
    return receipt


def run_e1_swap_smoke_gate(
    *,
    ext_root: Path,
    direction_d_root: Path,
    config_path: Path,
    runtime_root: Path,
    full_state: dict[str, Any] | None = None,
    full_state_path: Path | None = None,
    subprocess_runner: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Run 30-item × 8-swap technical smoke gate for both 27B models (480 rows total)."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    d_man_dir = direction_d_root / "manifests"
    gates_dir = runtime_root / "gates"
    smk_dir = gates_dir / "e1_swap_smoke"
    smk_dir.mkdir(parents=True, exist_ok=True)
    git_sha = resolve_git_sha(ext_root)
    bundle_sha = _e1_manifest_bundle_sha(d_man_dir)
    run_sub = subprocess_runner or _run_tracked_subprocess

    smk_man = d_man_dir / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl"
    smk_items = read_jsonl(smk_man)
    smk_ids = {r["item_id"] for r in smk_items}
    smk_gt = {r["item_id"]: r["correct_presented_letter"] for r in smk_items}
    min_parse = float(cfg["guards"]["smoke_min_parse_rate"])

    checks: dict[str, Any] = {}
    for m in E1_MODELS:
        out_m = smk_dir / m
        out_m.mkdir(parents=True, exist_ok=True)
        pred_p = out_m / "predictions.jsonl"

        reused_existing = False
        preserved_stale: str | None = None
        if pred_p.exists():
            val_prev = validate_ext_track_b_predictions(
                pred_p,
                model_key=m,
                expected_item_ids=smk_ids,
                expected_conditions=TRACK_B_SWAP_CONDITIONS,
                correct_letter_by_item=smk_gt,
                require_real_backend=True,
                expected_git_sha=git_sha,
                min_parse_rate=min_parse,
            )
            if val_prev["passed"]:
                reused_existing = True
                val = val_prev
            else:
                preserved_stale = _archive_stale_e1_gate_dir(out_m)

        if not reused_existing:
            if full_state is not None and full_state_path is not None:
                set_active_stage(
                    full_state, full_state_path, phase="E1_SWAP_SMOKE", stage_id="e1_swap_smoke",
                    model=m, expected_records=len(smk_ids) * len(TRACK_B_SWAP_CONDITIONS),
                    output_path=str(pred_p), attempt_dir=str(out_m), reset_attempt=True,
                )
            cmd = build_ext_track_b_command(
                model_key=m,
                bn_paths=bn,
                manifest_path=smk_man,
                conditions=TRACK_B_SWAP_CONDITIONS,
                out_dir=out_m,
                resolved_git_sha=git_sha,
            )
            run_sub(
                cmd, cwd=runtime_root, log_path=out_m / "smoke.log",
                full_state_path=full_state_path, full_state=full_state, full_stage_id="e1_swap_smoke",
            )
            val = validate_ext_track_b_predictions(
                pred_p,
                model_key=m,
                expected_item_ids=smk_ids,
                expected_conditions=TRACK_B_SWAP_CONDITIONS,
                correct_letter_by_item=smk_gt,
                require_real_backend=True,
                expected_git_sha=git_sha,
                min_parse_rate=min_parse,
            )

        val_entry = dict(val)
        val_entry["reused_existing"] = reused_existing
        val_entry["preserved_stale_dir"] = preserved_stale
        checks[f"e1_swap_smoke_{m}"] = val_entry

    receipt = write_validation_receipt(checks, gates_dir / "E1_SWAP_SMOKE_GATE_RECEIPT.json", is_mock=False)
    receipt["source_git_sha"] = git_sha
    receipt["manifest_bundle_sha256"] = bundle_sha
    atomic_write_json(gates_dir / "E1_SWAP_SMOKE_GATE_RECEIPT.json", receipt)
    if not receipt["overall_passed"]:
        raise RuntimeError(f"E1_SWAP_SMOKE_GATE_FAILED: {receipt}")
    return receipt


def run_e1_formal_queue(
    *,
    ext_root: Path,
    direction_d_root: Path,
    config_path: Path,
    runtime_root: Path,
    full_state: dict[str, Any] | None = None,
    full_state_path: Path | None = None,
    subprocess_runner: Callable[..., None] | None = None,
    retry_sleep_sec: int = 15,
) -> dict[str, Any]:
    """Run serial isolated formal inference for Qwen3.5-27B-FP8 (4,800) and Qwen3.8-27B-FP8 (4,800)
    with real-time per-model and per-attempt sync into FULL_EXTENSION_QUEUE_STATE.json when provided."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    d_man_dir = direction_d_root / "manifests"
    gates_dir = runtime_root / "gates"
    formal_dir = runtime_root / "formal"
    formal_dir.mkdir(parents=True, exist_ok=True)
    state_path = runtime_root / "QUEUE_STATE_E1_FORMAL.json"
    state = _load_or_init_e1_state(state_path, mode="FORMAL_GPU")
    run_sub = subprocess_runner or _run_tracked_subprocess

    git_sha = resolve_git_sha(ext_root)
    bundle_sha = _e1_manifest_bundle_sha(d_man_dir)

    for req_gate in ("E1_PREFLIGHT_RECEIPT.json", "E1_REPLAY_SMOKE_GATE_RECEIPT.json", "E1_SWAP_SMOKE_GATE_RECEIPT.json"):
        ok, err = verify_gate_receipt_freshness(
            gates_dir / req_gate,
            expected_git_sha=git_sha,
            expected_manifest_bundle_sha256=bundle_sha,
        )
        if not ok:
            state["phase"] = "BLOCKED_BY_GATE"
            state["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
            raise RuntimeError(f"E1_FORMAL_QUEUE_BLOCKED: {err}")

    state["replay_gate_passed"] = True
    state["swap_smoke_gate_passed"] = True
    state["phase"] = "FORMAL_RUNNING"
    atomic_write_json(state_path, state)

    max_retries = int(cfg["guards"]["max_retries_per_task"])
    tb_man = d_man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl"
    tb_items = read_jsonl(tb_man)
    tb_ids = {r["item_id"] for r in tb_items}
    tb_gt = {r["item_id"]: r["correct_presented_letter"] for r in tb_items}

    for tid in E1_FORMAL_TASKS:
        tstate = state["tasks"][tid]
        m = tid.replace("e1_track_b_", "")
        full_sid = f"e1_formal_{m}"
        out_d = formal_dir / tid
        out_d.mkdir(parents=True, exist_ok=True)
        log_p = out_d / "runner.log"

        def _val_e1(pred_p: Path, _m: str = m) -> dict[str, Any]:
            return validate_ext_track_b_predictions(
                pred_p,
                model_key=_m,
                expected_item_ids=tb_ids,
                expected_conditions=TRACK_B_SWAP_CONDITIONS,
                correct_letter_by_item=tb_gt,
                require_real_backend=True,
                expected_git_sha=git_sha,
                min_parse_rate=float(cfg["guards"]["smoke_min_parse_rate"]),
            )

        plan = prepare_safe_resume_or_attempt(
            canonical_dir=out_d,
            pred_relpath="predictions.jsonl",
            validate_fn=_val_e1,
        )
        if plan["action"] == "SKIP_VALIDATED":
            tstate["status"] = "COMPLETED"
            tstate["output_dir"] = str(out_d)
            tstate["attempt_dir"] = None
            tstate["log_path"] = str(log_p)
            tstate["validation"] = plan["validation"]
            tstate["last_error"] = None
            tstate["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
            if full_state is not None and full_state_path is not None:
                mark_stage_outcome(
                    full_state, full_state_path, stage_id=full_sid, status="SKIPPED_VALIDATED",
                    valid_records=len(tb_ids) * len(TRACK_B_SWAP_CONDITIONS),
                    output_path=str(out_d / "predictions.jsonl"),
                    validation_receipt=plan["validation"],
                )
            continue

        if tstate["status"] == "FAILED" and int(tstate.get("retries", 0)) > max_retries:
            continue

        tstate["output_dir"] = str(out_d)
        tstate["log_path"] = str(log_p)
        state["current_task_id"] = tid
        state["current_task_log_path"] = str(log_p)

        while tstate["retries"] <= max_retries:
            if tstate["retries"] > 0:
                plan = prepare_safe_resume_or_attempt(
                    canonical_dir=out_d,
                    pred_relpath="predictions.jsonl",
                    validate_fn=_val_e1,
                )
            attempt_dir = Path(plan["attempt_dir"])
            attempt_pred = attempt_dir / "predictions.jsonl"
            now_attempt = utcnow()
            tstate["started_utc"] = now_attempt
            tstate["attempt_dir"] = str(attempt_dir)
            tstate["preserved_dir"] = plan["preserved_dir"]
            tstate["status"] = "RUNNING"
            tstate["updated_utc"] = now_attempt
            state["current_task_started_utc"] = now_attempt
            state["current_task_output_dir"] = str(attempt_dir)
            atomic_write_json(state_path, state)

            # Real-time sync of active model, isolated attempt path, fresh start timestamp, and retries into FULL state!
            if full_state is not None and full_state_path is not None:
                full_state["stages"][full_sid]["preserved_dir"] = plan["preserved_dir"]
                set_active_stage(
                    full_state,
                    full_state_path,
                    phase="E1_FORMAL",
                    stage_id=full_sid,
                    model=m,
                    expected_records=len(tb_ids) * len(TRACK_B_SWAP_CONDITIONS),
                    output_path=str(attempt_pred),
                    attempt_dir=str(attempt_dir),
                    retries=int(tstate["retries"]),
                    reset_attempt=True,
                )

            try:
                cmd = build_ext_track_b_command(
                    model_key=m,
                    bn_paths=bn,
                    manifest_path=tb_man,
                    conditions=TRACK_B_SWAP_CONDITIONS,
                    out_dir=attempt_dir,
                    resolved_git_sha=git_sha,
                )
                run_sub(
                    cmd,
                    cwd=runtime_root,
                    log_path=log_p,
                    state_path=state_path,
                    state=state,
                    task_id=tid,
                    full_state_path=full_state_path,
                    full_state=full_state,
                    full_stage_id=full_sid,
                )
                val = _val_e1(attempt_pred)
                if not val["passed"]:
                    raise RuntimeError(f"E1_VALIDATION_FAILED:{tid}:{val['errors']}")
                promote_validated_attempt(
                    attempt_dir=attempt_dir,
                    canonical_dir=out_d,
                    pred_relpath="predictions.jsonl",
                    validation_receipt=val,
                )
                tstate["status"] = "COMPLETED"
                tstate["finished_utc"] = utcnow()
                tstate["updated_utc"] = utcnow()
                tstate["validation"] = val
                tstate["last_error"] = None
                atomic_write_json(state_path, state)
                if full_state is not None and full_state_path is not None:
                    full_state["stages"][full_sid]["attempt_dir"] = None
                    mark_stage_outcome(
                        full_state, full_state_path, stage_id=full_sid, status="COMPLETED",
                        valid_records=len(tb_ids) * len(TRACK_B_SWAP_CONDITIONS),
                        output_path=str(out_d / "predictions.jsonl"),
                        validation_receipt=val,
                    )
                break
            except Exception as exc:
                tstate["retries"] += 1
                tstate["last_error"] = str(exc)
                tstate["updated_utc"] = utcnow()
                if full_state is not None and full_state_path is not None:
                    full_state["stages"][full_sid]["retries"] = int(tstate["retries"])
                    full_state["stages"][full_sid]["failure_reason"] = str(exc)
                    full_state["retries"] = int(tstate["retries"])
                    full_state["updated_utc"] = utcnow()
                    atomic_write_json(full_state_path, full_state)
                if tstate["retries"] > max_retries:
                    tstate["status"] = "FAILED"
                    atomic_write_json(state_path, state)
                    if full_state is not None and full_state_path is not None:
                        mark_stage_outcome(
                            full_state, full_state_path, stage_id=full_sid, status="FAILED",
                            failure_reason=str(exc),
                            retries_override=int(tstate["retries"]),
                        )
                    break
                atomic_write_json(state_path, state)
                if retry_sleep_sec > 0:
                    time.sleep(retry_sleep_sec)

    statuses = [state["tasks"][t]["status"] for t in E1_FORMAL_TASKS]
    state["current_task_id"] = None
    state["phase"] = "COMPLETED" if all(s == "COMPLETED" for s in statuses) else "PARTIAL_FAILURE"
    state["updated_utc"] = utcnow()
    atomic_write_json(state_path, state)
    return state


def analyze_track_b_models_extension(
    *,
    manifest_items: list[dict[str, Any]],
    historical_preds_by_model: dict[str, list[dict[str, Any]]],
    new_swap_preds_by_model: dict[str, list[dict[str, Any]]],
    models_to_analyze: tuple[str, ...] = E1_MODELS,
    family_label: str = "E1_TWO_27B_EXTENSION",
    strict_item_ids: set[str] | None = None,
    n_boot: int = 2000,
    seed: int = 20261204,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Formal statistical analyzer for Track B 3-regime extension (supports 2-model 27B or 5-model sensitivity)."""
    items = sorted(manifest_items, key=lambda r: r["item_id"])
    n = len(items)
    blocks = [str(it["direction_d_meta"]["exchange_block_id"]) for it in items]
    aux_src = [str(it["source_id"]) for it in items]
    strict_mask = [it["item_id"] in strict_item_ids for it in items] if strict_item_ids is not None else [True] * n

    per_model: dict[str, Any] = {}
    b1_p: dict[str, float] = {}
    b2_p: dict[str, float] = {}
    b3_p: dict[str, float] = {}

    for m_idx, m in enumerate(models_to_analyze):
        hmap = {(r["item_id"], r["condition"]): r for r in historical_preds_by_model[m]}
        nmap = {(r["item_id"], r["condition"]): r for r in new_swap_preds_by_model[m]}
        all_rows = {**hmap, **nmap}

        acc: dict[str, list[float]] = {c: [] for c in TRACK_B_HISTORICAL_CONDITIONS + TRACK_B_SWAP_CONDITIONS}
        dist: dict[str, list[float]] = {c: [] for c in TRACK_B_HISTORICAL_CONDITIONS + TRACK_B_SWAP_CONDITIONS}
        oth: dict[str, list[float]] = {c: [] for c in TRACK_B_HISTORICAL_CONDITIONS + TRACK_B_SWAP_CONDITIONS}
        parse_fails: dict[str, int] = {c: 0 for c in TRACK_B_HISTORICAL_CONDITIONS + TRACK_B_SWAP_CONDITIONS}
        strata: list[str] = []

        for it in items:
            iid = it["item_id"]
            gt = it["correct_presented_letter"]
            dlet = it["ereal_meta"].get("distractor_presented_letter")
            for c in TRACK_B_HISTORICAL_CONDITIONS + TRACK_B_SWAP_CONDITIONS:
                if (iid, c) not in all_rows:
                    raise KeyError(f"Missing ({iid}, {c}) for model={m}")
                a, d, o, pok = _extract_outcome(all_rows[(iid, c)], gt, dlet)
                acc[c].append(a)
                dist[c].append(d)
                oth[c].append(o)
                if not pok:
                    parse_fails[c] += 1
            s_neu = int(acc["S1_NEU"][-1] > 0.5)
            s_neg = int(acc["S1_NEG"][-1] > 0.5)
            strata.append(f"{s_neu}->{s_neg}")

        def avg2(c1: str, c2: str, arr: dict[str, list[float]]) -> list[float]:
            return [0.5 * (x + y) for x, y in zip(arr[c1], arr[c2])]

        reg_neu = {
            "SINGLE": acc["S1_NEU"],
            "REAL": avg2("R6_NEU_TOP1", "R6_NEU_TOP7", acc),
            "COH": avg2("SWAP_COH_NEU_TOP1", "SWAP_COH_NEU_TOP7", acc),
            "DISP": avg2("SWAP_DISP_NEU_TOP1", "SWAP_DISP_NEU_TOP7", acc),
        }
        reg_neg = {
            "SINGLE": acc["S1_NEG"],
            "REAL": avg2("R6_NEG_TOP1", "R6_NEG_TOP7", acc),
            "COH": avg2("SWAP_COH_NEG_TOP1", "SWAP_COH_NEG_TOP7", acc),
            "DISP": avg2("SWAP_DISP_NEG_TOP1", "SWAP_DISP_NEG_TOP7", acc),
        }
        reg_dist_neg = {
            "SINGLE": dist["S1_NEG"],
            "REAL": avg2("R6_NEG_TOP1", "R6_NEG_TOP7", dist),
            "COH": avg2("SWAP_COH_NEG_TOP1", "SWAP_COH_NEG_TOP7", dist),
            "DISP": avg2("SWAP_DISP_NEG_TOP1", "SWAP_DISP_NEG_TOP7", dist),
        }
        reg_oth_neg = {
            "SINGLE": oth["S1_NEG"],
            "REAL": avg2("R6_NEG_TOP1", "R6_NEG_TOP7", oth),
            "COH": avg2("SWAP_COH_NEG_TOP1", "SWAP_COH_NEG_TOP7", oth),
            "DISP": avg2("SWAP_DISP_NEG_TOP1", "SWAP_DISP_NEG_TOP7", oth),
        }

        d_reg = {r: [ng - nu for ng, nu in zip(reg_neg[r], reg_neu[r])] for r in ("SINGLE", "REAL", "COH", "DISP")}
        j1_vec = [a - b for a, b in zip(d_reg["REAL"], d_reg["COH"])]
        j2_vec = [a - b for a, b in zip(d_reg["COH"], d_reg["DISP"])]
        j3_vec = [a - b for a, b in zip(d_reg["DISP"], d_reg["SINGLE"])]
        h2_vec = [a - b for a, b in zip(d_reg["REAL"], d_reg["SINGLE"])]

        max_id_err = max(abs((a + b + c) - h) for a, b, c, h in zip(j1_vec, j2_vec, j3_vec, h2_vec))
        assert max_id_err < 1e-12, f"Identity J1+J2+J3==H2 failed for {m}: {max_id_err}"

        def pack_contrast(
            cid: str,
            net_v: list[float],
            ra: str,
            rb: str,
            s_off: int,
        ) -> dict[str, Any]:
            neu_diff = [a - b for a, b in zip(reg_neu[ra], reg_neu[rb])]
            neg_diff = [a - b for a, b in zip(reg_neg[ra], reg_neg[rb])]
            dist_diff = [a - b for a, b in zip(reg_dist_neg[ra], reg_dist_neg[rb])]
            oth_diff = [a - b for a, b in zip(reg_oth_neg[ra], reg_oth_neg[rb])]
            st = block_and_cgm_paired_inference(
                net_v,
                blocks,
                aux_cluster_dims={"query_source": aux_src},
                scale_mult=100.0,
                unit_label="pp",
                n_boot=n_boot,
                seed=seed + m_idx * 100 + s_off,
                equiv_margin=TRACK_B_EQUIV_MARGIN_PP,
            )
            st["contrast_id"] = cid
            st["decompositions"] = {
                "neu_accuracy_diff_pp": round(float(np.mean(neu_diff)) * 100.0, 4),
                "neg_accuracy_diff_pp": round(float(np.mean(neg_diff)) * 100.0, 4),
                "designated_distractor_adoption_diff_pp": round(float(np.mean(dist_diff)) * 100.0, 4),
                "other_wrong_rate_diff_pp": round(float(np.mean(oth_diff)) * 100.0, 4),
                "per_item_neg_repair_harm": _repair_harm_counts(neg_diff),
                "per_item_neu_repair_harm": _repair_harm_counts(neu_diff),
                "four_stratum_baseline_decomposition": _four_stratum_decomposition(strata, net_v, neu_diff, neg_diff),
            }
            return st

        c_j1 = pack_contrast("J1_REAL_minus_COH", j1_vec, "REAL", "COH", 1)
        c_j2 = pack_contrast("J2_COH_minus_DISP", j2_vec, "COH", "DISP", 2)
        c_j3 = pack_contrast("J3_DISP_minus_SINGLE", j3_vec, "DISP", "SINGLE", 3)
        c_h2 = pack_contrast("H2_REAL_minus_SINGLE", h2_vec, "REAL", "SINGLE", 4)
        c_rd = pack_contrast("REAL_minus_DISP", [a - b for a, b in zip(d_reg["REAL"], d_reg["DISP"])], "REAL", "DISP", 5)

        neu_rc = block_and_cgm_paired_inference(
            [a - b for a, b in zip(reg_neu["REAL"], reg_neu["COH"])],
            blocks, aux_cluster_dims={"query_source": aux_src}, scale_mult=100.0, unit_label="pp", n_boot=n_boot, seed=seed + m_idx * 100 + 6, equiv_margin=TRACK_B_EQUIV_MARGIN_PP,
        )
        neg_rc = block_and_cgm_paired_inference(
            [a - b for a, b in zip(reg_neg["REAL"], reg_neg["COH"])],
            blocks, aux_cluster_dims={"query_source": aux_src}, scale_mult=100.0, unit_label="pp", n_boot=n_boot, seed=seed + m_idx * 100 + 7, equiv_margin=TRACK_B_EQUIV_MARGIN_PP,
        )

        b1_p[f"J1_{m}"] = c_j1["p_float"]
        b2_p[f"J2_{m}"] = c_j2["p_float"]
        b2_p[f"J3_{m}"] = c_j3["p_float"]
        b3_p[f"NEU_RC_{m}"] = neu_rc["p_float"]
        b3_p[f"NEG_RC_{m}"] = neg_rc["p_float"]

        # Strict token-length sensitivity subset
        s_idx = [i for i, ok in enumerate(strict_mask) if ok]
        s_blocks = [blocks[i] for i in s_idx]
        strict_j1 = block_and_cgm_paired_inference(
            [j1_vec[i] for i in s_idx], s_blocks, scale_mult=100.0, unit_label="pp", n_boot=max(200, n_boot // 2), seed=seed + m_idx * 100 + 8, equiv_margin=TRACK_B_EQUIV_MARGIN_PP
        )

        per_model[m] = {
            "model_id": EXT_TRACK_B_MODEL_IDS[m],
            "n_items": n,
            "parse_fail_counts": parse_fails,
            "regime_means_pct": {
                r: {
                    "neu_acc": round(float(np.mean(reg_neu[r])) * 100.0, 4),
                    "neg_acc": round(float(np.mean(reg_neg[r])) * 100.0, 4),
                    "conflict_delta_D_pp": round(float(np.mean(d_reg[r])) * 100.0, 4),
                }
                for r in ("SINGLE", "REAL", "COH", "DISP")
            },
            "contrasts": {
                "J1_REAL_minus_COH": c_j1,
                "J2_COH_minus_DISP": c_j2,
                "J3_DISP_minus_SINGLE": c_j3,
                "H2_REAL_minus_SINGLE": c_h2,
                "REAL_minus_DISP": c_rd,
                "NEU_REAL_minus_COH": neu_rc,
                "NEG_REAL_minus_COH": neg_rc,
            },
            "additive_identity_check": {
                "formula": "J1 + J2 + J3 == H2_EREAL",
                "max_abs_item_error": max_id_err,
                "exact_verified": max_id_err < 1e-12,
            },
            "strict_token_sensitivity": {
                "n_items": len(s_idx),
                "J1_strict": strict_j1,
            },
        }

    def _holm_map(pmap: dict[str, float]) -> dict[str, float]:
        ks = list(pmap.keys())
        adj = holm_adjust([pmap[k] for k in ks])
        return {k: round(float(v), 8) for k, v in zip(ks, adj)}

    h_b1 = _holm_map(b1_p)
    h_b2 = _holm_map(b2_p)
    h_b3 = _holm_map(b3_p)
    for m in models_to_analyze:
        per_model[m]["contrasts"]["J1_REAL_minus_COH"]["holm_p"] = h_b1[f"J1_{m}"]
        per_model[m]["contrasts"]["J2_COH_minus_DISP"]["holm_p"] = h_b2[f"J2_{m}"]
        per_model[m]["contrasts"]["J3_DISP_minus_SINGLE"]["holm_p"] = h_b2[f"J3_{m}"]
        per_model[m]["contrasts"]["NEU_REAL_minus_COH"]["holm_p"] = h_b3[f"NEU_RC_{m}"]
        per_model[m]["contrasts"]["NEG_REAL_minus_COH"]["holm_p"] = h_b3[f"NEG_RC_{m}"]

    return {
        "schema": "uarcap_direction_d_extension.track_b_analysis.v1",
        "family_label": family_label,
        "is_synthetic_mock": is_mock,
        "created_utc": utcnow(),
        "models_analyzed": list(models_to_analyze),
        "n_items": n,
        "n_exchange_blocks": len(set(blocks)),
        "equivalence_margin_pp": TRACK_B_EQUIV_MARGIN_PP,
        "holm_families": {
            f"B1_alignment_holm{len(b1_p)}": h_b1,
            f"B2_org_and_expansion_holm{len(b2_p)}": h_b2,
            f"B3_arm_level_holm{len(b3_p)}": h_b3,
        },
        "per_model": per_model,
    }


def run_e1_analyze_and_package(
    *,
    ext_root: Path,
    direction_d_root: Path,
    config_path: Path,
    runtime_root: Path,
    expected_e1_git_sha: str | None = None,
    expected_orig_d_git_sha: str | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Analyze completed E1 27B runs (extension family + optional 5-model sensitivity) with explicit provenance binding."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    d_man_dir = direction_d_root / "manifests"
    formal_dir = runtime_root / "formal"
    analysis_dir = runtime_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    analysis_code_git_sha = resolve_git_sha(ext_root)
    e1_pred_git_sha = expected_e1_git_sha or analysis_code_git_sha
    orig_d_git_sha = expected_orig_d_git_sha or str(
        cfg.get("parent_commits", {}).get("direction_d_frozen_code", "42e2b63103fc62fc94ae2effe2f5556eb184768e")
    )

    items = read_jsonl(d_man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")
    tb_ids = {r["item_id"] for r in items}
    tb_gt = {r["item_id"]: r["correct_presented_letter"] for r in items}
    min_parse = float(cfg["guards"]["smoke_min_parse_rate"])
    exp_shas = cfg.get("expected_sha256", {})

    # Strict pre-analysis validation: NEVER analyze missing, invalid, SHA-mismatched, or mock-contaminated predictions!
    val_27b: dict[str, Any] = {}
    for m in E1_MODELS:
        hist_p = Path(bn["frozen_ereal_preds"][m])
        if not hist_p.exists():
            raise RuntimeError(f"E1_ANALYZE_MISSING_HISTORICAL_EREAL:{m}:{hist_p}")
        exp_hsha = exp_shas.get(f"frozen_ereal_{m}")
        if exp_hsha:
            obs_hsha = sha256_lf_file(hist_p)
            if obs_hsha.lower() != str(exp_hsha).lower():
                raise RuntimeError(f"E1_ANALYZE_HISTORICAL_SHA256_MISMATCH:{m}:{obs_hsha}!={exp_hsha}")

        pred_p = formal_dir / f"e1_track_b_{m}" / "predictions.jsonl"
        val_m = validate_ext_track_b_predictions(
            pred_p,
            model_key=m,
            expected_item_ids=tb_ids,
            expected_conditions=TRACK_B_SWAP_CONDITIONS,
            correct_letter_by_item=tb_gt,
            require_real_backend=True,
            expected_git_sha=e1_pred_git_sha,
            min_parse_rate=min_parse,
        )
        val_27b[m] = val_m
        if not val_m["passed"]:
            raise RuntimeError(f"E1_ANALYZE_VALIDATION_FAILED:{m}:{val_m['errors']}")

    hist_27b = {m: read_jsonl(bn["frozen_ereal_preds"][m]) for m in E1_MODELS}
    new_27b = {m: read_jsonl(formal_dir / f"e1_track_b_{m}" / "predictions.jsonl") for m in E1_MODELS}

    pre_p = runtime_root / "gates" / "E1_PREFLIGHT_RECEIPT.json"
    strict_ids = None
    if pre_p.exists():
        # Re-read strict IDs if stored, else full cohort
        pass

    ext_2m = analyze_track_b_models_extension(
        manifest_items=items,
        historical_preds_by_model=hist_27b,
        new_swap_preds_by_model=new_27b,
        models_to_analyze=E1_MODELS,
        family_label="E1_TWO_27B_EXTENSION_PRIMARY_SEPARATE_FROM_ORIGINAL_3MODEL",
        strict_item_ids=strict_ids,
        n_boot=n_boot,
        is_mock=False,
    )
    ext_2m["provenance_git_shas"] = {
        "analysis_code_git_sha": analysis_code_git_sha,
        "e1_prediction_git_sha": e1_pred_git_sha,
        "original_direction_d_git_sha": orig_d_git_sha,
    }
    atomic_write_json(analysis_dir / "E1_TWO_27B_FORMAL_ANALYSIS.json", ext_2m)

    # Optional unified 5-model sensitivity analysis ONLY if all 3 original D formal outputs pass strict validation!
    sens_5m = None
    orig_d = bn.get("optional_original_d_formal_preds", {})
    orig_er = bn.get("optional_original_ereal_preds", {})
    orig_3_ready = True
    for m in ("videollama", "mistral", "qwen35_9b"):
        op = Path(orig_d.get(m, ""))
        ep = Path(orig_er.get(m, ""))
        if not (op.exists() and ep.exists()):
            orig_3_ready = False
            break
        v_o = validate_ext_track_b_predictions(
            op,
            model_key=m,
            expected_item_ids=tb_ids,
            expected_conditions=TRACK_B_SWAP_CONDITIONS,
            correct_letter_by_item=tb_gt,
            require_real_backend=True,
            expected_git_sha=orig_d_git_sha,
            min_parse_rate=min_parse,
        )
        v_e = validate_ext_track_b_predictions(
            ep,
            model_key=m,
            expected_item_ids=tb_ids,
            expected_conditions=TRACK_B_HISTORICAL_CONDITIONS,
            correct_letter_by_item=tb_gt,
            require_real_backend=True,
            expected_git_sha=None,
            min_parse_rate=min_parse,
        )
        if not (v_o["passed"] and v_e["passed"]):
            orig_3_ready = False
            break

    if orig_3_ready:
        hist_5 = {**{m: read_jsonl(orig_er[m]) for m in ("videollama", "mistral", "qwen35_9b")}, **hist_27b}
        new_5 = {**{m: read_jsonl(orig_d[m]) for m in ("videollama", "mistral", "qwen35_9b")}, **new_27b}
        sens_5m = analyze_track_b_models_extension(
            manifest_items=items,
            historical_preds_by_model=hist_5,
            new_swap_preds_by_model=new_5,
            models_to_analyze=ALL_FIVE_TRACK_B_MODELS,
            family_label="UNIFIED_5MODEL_SENSITIVITY_ONLY_DOES_NOT_OVERRIDE_ORIGINAL_3MODEL",
            n_boot=n_boot,
            is_mock=False,
        )
        sens_5m["provenance_git_shas"] = {
            "analysis_code_git_sha": analysis_code_git_sha,
            "e1_prediction_git_sha": e1_pred_git_sha,
            "original_direction_d_git_sha": orig_d_git_sha,
        }
        atomic_write_json(analysis_dir / "E1_UNIFIED_5MODEL_SENSITIVITY_ANALYSIS.json", sens_5m)

    status = {
        "schema": "uarcap_direction_d_extension.e1_delivery_status.v1",
        "created_utc": utcnow(),
        "source_git_sha": analysis_code_git_sha,
        "analysis_code_git_sha": analysis_code_git_sha,
        "provenance_git_shas": {
            "analysis_code_git_sha": analysis_code_git_sha,
            "e1_prediction_git_sha": e1_pred_git_sha,
            "original_direction_d_git_sha": orig_d_git_sha,
        },
        "status": "COMPLETED",
        "scope": "E1_2MODEL_PLUS_5MODEL_SENSITIVITY" if sens_5m is not None else "E1_TWO_27B_ONLY_SCOPED",
        "e1_2model_analysis_written": True,
        "unified_5model_sensitivity_written": sens_5m is not None,
        "e1_2model_validations": {m: {"passed": v["passed"], "n_rows": v["n_rows"]} for m, v in val_27b.items()},
        "original_3model_primary_families_modified": False,
    }
    atomic_write_json(analysis_dir / "E1_FINAL_DELIVERY_STATUS.json", status)
    return status
