"""Queue state helper and CPU end-to-end mock dry-run runner (aligned with exact real production contract)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, atomic_write_jsonl, read_json, read_jsonl, resolve_git_sha, utcnow
from .protocol import (
    TRACK_B_HISTORICAL_CONDITIONS,
    TRACK_B_MODELS,
    TRACK_B_NEW_CONDITIONS,
)
from .replay_equivalence_gate import (
    evaluate_full_historical_reuse_gate,
    verify_track_a_replay_equivalence,
    verify_track_b_replay_equivalence,
)
from .stats_track_a import analyze_track_a
from .stats_track_b import analyze_track_b
from .validator import validate_track_a_predictions, validate_track_b_predictions, write_validation_receipt

FORMAL_TASKS: tuple[str, ...] = (
    "track_b_qwen35_9b",
    "track_b_mistral",
    "track_b_videollama",
    "track_a_swap_coh",
    "track_a_swap_disp",
)


def _deterministic_mock_track_b_rows(
    items: list[dict[str, Any]],
    conditions: tuple[str, ...] | list[str],
    model_key: str,
) -> list[dict[str, Any]]:
    """Generate deterministic CPU synthetic rows matching real JSONL field names, strictly stamped MOCK."""
    rows: list[dict[str, Any]] = []
    base_acc = {"videollama": 0.45, "mistral": 0.85, "qwen35_9b": 0.93}[model_key]
    for it in items:
        iid = it["item_id"]
        corr = str(it["correct_presented_letter"]).upper()
        dist = str(it["ereal_meta"].get("distractor_presented_letter") or "A").upper()
        other = next(l for l in ("A", "B", "C", "D") if l not in (corr, dist))
        for cond in conditions:
            h = int(hashlib.sha256(f"{model_key}|{iid}|{cond}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            is_neg = "_NEG" in cond
            p = base_acc - (0.14 if is_neg and cond.startswith("S1_") else 0.08 if is_neg else 0.0)
            if "SWAP_COH" in cond and is_neg:
                p -= 0.02
            if "SWAP_DISP" in cond and is_neg:
                p -= 0.01
            if h < p:
                pred = corr
            elif is_neg and h < p + 0.65 * (1.0 - p):
                pred = dist
            else:
                pred = other
            row: dict[str, Any] = {
                "item_id": iid,
                "condition": cond,
                "model_id": f"CPU_MOCK/{model_key}",
                "backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
                "source_git_sha": "0" * 40,
                "correct_presented_letter": corr,
                "parsed_letter": pred,
                "is_correct": (pred == corr),
                "ok": True,
            }
            if model_key == "videollama":
                row["tie_detected"] = False
                row["option_text_scores_mean"] = {l: (-0.5 if l == pred else -1.2) for l in ("A", "B", "C", "D")}
            rows.append(row)
    return rows


def _deterministic_mock_track_a_records(
    ext_cap: dict[str, Any],
    arm_name: str,
    *,
    keys: list[str] | None = None,
    ref_caps_by_key: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    use_keys = keys if keys is not None else sorted(ext_cap.keys())
    out: list[dict[str, Any]] = []
    for k in use_keys:
        caps = ext_cap[k][0]
        s1 = caps[0]
        t2 = caps[1] if len(caps) > 1 else s1
        if arm_name == "A1":
            pred = s1
        elif arm_name == "A7_REAL":
            pred = f"{s1.rstrip('.')} in the scene."
        elif arm_name == "A7_SWAP_COH":
            w_t2 = " ".join(t2.split()[:4])
            pred = f"{s1.rstrip('.')} with {w_t2}."
        else:
            w_t2 = " ".join(t2.split()[:2])
            pred = f"{s1.rstrip('.')} near {w_t2}."
        out.append({
            "split": "valid",
            "image_name": k,
            "captions": (ref_caps_by_key[k] if ref_caps_by_key else [s1, t2]),
            "prediction": pred,
            "backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
        })
    return out


def load_or_init_queue_state(state_path: Path, mode: str) -> dict[str, Any]:
    if state_path.exists():
        return read_json(state_path)
    state = {
        "schema": "uarcap_direction_d.queue_state.v2",
        "mode": mode,
        "started_utc": utcnow(),
        "updated_utc": utcnow(),
        "runner_heartbeat_utc": utcnow(),
        "runner_pid": os.getpid(),
        "child_pid": None,
        "current_task_id": None,
        "current_task_started_utc": None,
        "current_task_log_path": None,
        "current_task_output_dir": None,
        "git_sha": resolve_git_sha(),
        "phase": "INITIALIZED",
        "replay_gate_passed": False,
        "swap_smoke_gate_passed": False,
        "tasks": {
            tid: {
                "status": "PENDING",
                "retries": 0,
                "last_error": None,
                "started_utc": None,
                "finished_utc": None,
                "updated_utc": utcnow(),
                "child_pid": None,
                "log_path": None,
                "output_dir": None,
            }
            for tid in FORMAL_TASKS
        },
    }
    atomic_write_json(state_path, state)
    return state


def run_full_queue_mock_e2e(
    *,
    package_root: Path,
    dry_run_root: Path,
    ext_test_cap: dict[str, Any],
    dev300_ids: set[str],
    track_a_meta: dict[str, Any],
    cap_coh: dict[str, Any],
    cap_disp: dict[str, Any],
    track_b_items: list[dict[str, Any]],
    max_mock_track_a_n: int = 120,
    max_mock_track_b_n: int = 120,
    inject_one_retry_task: str | None = "track_b_mistral",
) -> dict[str, Any]:
    """Execute full CPU mock workflow (replay -> swap smoke -> retry/resume -> stats -> anti-mock validation)."""
    dry_run_root = Path(dry_run_root)
    dry_run_root.mkdir(parents=True, exist_ok=True)
    state_path = dry_run_root / "QUEUE_STATE_MOCK.json"
    if state_path.exists():
        state_path.unlink()
    state = load_or_init_queue_state(state_path, mode="CPU_MOCK_E2E")

    tb_blocks = sorted({it["direction_d_meta"]["exchange_block_id"] for it in track_b_items})
    tb_sub = [it for it in track_b_items if it["direction_d_meta"]["exchange_block_id"] in set(tb_blocks[: max(4, max_mock_track_b_n // 20)])]
    tb_ids = {it["item_id"] for it in tb_sub}
    tb_gt = {it["item_id"]: it["correct_presented_letter"] for it in tb_sub}

    heldout_keys = [k for k in sorted(ext_test_cap.keys()) if Path(k).stem not in dev300_ids]
    ta_blocks = sorted({track_a_meta[k]["exchange_block_id"] for k in heldout_keys})
    ta_sub_keys = [k for k in heldout_keys if track_a_meta[k]["exchange_block_id"] in set(ta_blocks[: max(4, max_mock_track_a_n // 20)])]
    ext_sub = {k: ext_test_cap[k] for k in ta_sub_keys}
    coh_sub = {k: cap_coh[k] for k in ta_sub_keys}
    disp_sub = {k: cap_disp[k] for k in ta_sub_keys}

    # 1. Historical Replay Gate
    fixed_refs = {k: list(ext_sub[k][0][:2]) for k in ta_sub_keys}
    hist_a1 = _deterministic_mock_track_a_records(ext_sub, "A1", keys=ta_sub_keys, ref_caps_by_key=fixed_refs)
    hist_a7 = _deterministic_mock_track_a_records(ext_sub, "A7_REAL", keys=ta_sub_keys, ref_caps_by_key=fixed_refs)
    ta_replay_res = verify_track_a_replay_equivalence(
        replay_records=hist_a7[:16],
        historical_records=hist_a7,
        expected_video_ids=ta_sub_keys[:16],
    )

    hist_tb: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    tb_replays: dict[str, dict[str, Any]] = {}
    for m in TRACK_B_MODELS:
        hrows = _deterministic_mock_track_b_rows(tb_sub, TRACK_B_HISTORICAL_CONDITIONS, m)
        hist_tb[m] = {(r["item_id"], r["condition"]): r for r in hrows}
        replay_rows = [hist_tb[m][(it["item_id"], c)] for it in tb_sub[:20] for c in ("S1_NEG", "R6_NEG_TOP1")]
        tb_replays[m] = verify_track_b_replay_equivalence(
            model_key=m,
            replay_rows=replay_rows,
            historical_indexed=hist_tb[m],
            require_real_backend=False,
        )

    replay_gate = evaluate_full_historical_reuse_gate(
        asset_sha_checks={},
        track_a_replay=ta_replay_res,
        track_b_replays=tb_replays,
        source_git_sha=resolve_git_sha(package_root),
        manifest_bundle_sha256="MOCK_BUNDLE",
        out_path=dry_run_root / "MOCK_REPLAY_GATE_RECEIPT.json",
    )
    assert replay_gate["overall_passed"]
    state["replay_gate_passed"] = True
    state["phase"] = "REPLAY_GATE_PASSED"
    atomic_write_json(state_path, state)

    # 2. Swap Smoke Gate with PRE-DETERMINED expected keys!
    smoke_checks: dict[str, dict[str, Any]] = {}
    smoke8_keys = ta_sub_keys[:8]
    for arm, cdict in (("A7_SWAP_COH", coh_sub), ("A7_SWAP_DISP", disp_sub)):
        p = dry_run_root / f"smoke_{arm}.json"
        recs = _deterministic_mock_track_a_records(cdict, arm, keys=smoke8_keys)
        atomic_write_json(p, recs)
        smoke_checks[f"smoke_{arm}"] = validate_track_a_predictions(p, expected_keys=set(smoke8_keys), require_real_backend=False)
    for m in TRACK_B_MODELS:
        p = dry_run_root / f"smoke_tb_{m}.jsonl"
        rows = _deterministic_mock_track_b_rows(tb_sub[:30], TRACK_B_NEW_CONDITIONS, m)
        atomic_write_jsonl(p, rows)
        smoke_checks[f"smoke_tb_{m}"] = validate_track_b_predictions(
            p,
            model_key=m,
            expected_item_ids={it["item_id"] for it in tb_sub[:30]},
            correct_letter_by_item=tb_gt,
            require_real_backend=False,
        )
    smoke_receipt = write_validation_receipt(smoke_checks, dry_run_root / "MOCK_SWAP_SMOKE_RECEIPT.json", is_mock=True)
    assert smoke_receipt["overall_passed"]
    state["swap_smoke_gate_passed"] = True
    state["phase"] = "SWAP_SMOKE_PASSED"
    atomic_write_json(state_path, state)

    # 3. Formal Mock Queue with Simulated Transient Failure + Retry
    injected_once = False
    new_tb_paths: dict[str, Path] = {}
    new_ta_paths: dict[str, Path] = {}

    for tid in FORMAL_TASKS:
        tstate = state["tasks"][tid]
        while tstate["status"] != "COMPLETED":
            if inject_one_retry_task == tid and not injected_once:
                injected_once = True
                tstate["retries"] += 1
                tstate["status"] = "RETRYING"
                tstate["last_error"] = "SIMULATED_TRANSIENT_OOM_FOR_RETRY_TEST"
                tstate["updated_utc"] = utcnow()
                atomic_write_json(state_path, state)
                continue

            if tid.startswith("track_b_"):
                m = tid.replace("track_b_", "")
                out_p = dry_run_root / f"mock_formal_{tid}.jsonl"
                rows = _deterministic_mock_track_b_rows(tb_sub, TRACK_B_NEW_CONDITIONS, m)
                atomic_write_jsonl(out_p, rows)
                new_tb_paths[m] = out_p
            elif tid == "track_a_swap_coh":
                out_p = dry_run_root / "mock_formal_track_a_swap_coh.json"
                atomic_write_json(out_p, _deterministic_mock_track_a_records(coh_sub, "A7_SWAP_COH", keys=ta_sub_keys, ref_caps_by_key=fixed_refs))
                new_ta_paths["A7_SWAP_COH"] = out_p
            elif tid == "track_a_swap_disp":
                out_p = dry_run_root / "mock_formal_track_a_swap_disp.json"
                atomic_write_json(out_p, _deterministic_mock_track_a_records(disp_sub, "A7_SWAP_DISP", keys=ta_sub_keys, ref_caps_by_key=fixed_refs))
                new_ta_paths["A7_SWAP_DISP"] = out_p

            tstate["status"] = "COMPLETED"
            tstate["last_error"] = None
            tstate["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)

    # 4. Statistical Analysis on Mock Outputs
    arm_recs = {
        "A1": hist_a1,
        "A7_REAL": hist_a7,
        "A7_SWAP_COH": read_json(new_ta_paths["A7_SWAP_COH"]),
        "A7_SWAP_DISP": read_json(new_ta_paths["A7_SWAP_DISP"]),
    }
    shown_caps = {
        "A7_REAL": {k: ext_sub[k][0] for k in ta_sub_keys},
        "A7_SWAP_COH": {k: coh_sub[k][0] for k in ta_sub_keys},
        "A7_SWAP_DISP": {k: disp_sub[k][0] for k in ta_sub_keys},
    }
    ta_analysis = analyze_track_a(
        arm_records=arm_recs,
        dev300_ids=dev300_ids,
        track_a_meta=track_a_meta,
        shown_caps_by_arm=shown_caps,
        expected_heldout_keys=set(ta_sub_keys),
        allow_mock_fallback=True,
        n_boot=200,
    )
    atomic_write_json(dry_run_root / "TRACK_A_MOCK_ANALYSIS.json", ta_analysis)

    merged_tb: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for m in TRACK_B_MODELS:
        mp = dict(hist_tb[m])
        for r in read_jsonl(new_tb_paths[m]):
            mp[(r["item_id"], r["condition"])] = r
        merged_tb[m] = mp
    tb_analysis = analyze_track_b(
        manifest_items=tb_sub,
        predictions_by_model=merged_tb,
        is_mock=True,
        n_boot=200,
    )
    atomic_write_json(dry_run_root / "TRACK_B_MOCK_ANALYSIS.json", tb_analysis)

    # 5. Verify anti-mock rejection
    anti_mock_rejected = not validate_track_b_predictions(
        new_tb_paths["qwen35_9b"],
        model_key="qwen35_9b",
        expected_item_ids=tb_ids,
        correct_letter_by_item=tb_gt,
        require_real_backend=True,
    )["passed"]
    assert anti_mock_rejected

    state["phase"] = "MOCK_E2E_COMPLETED"
    state["updated_utc"] = utcnow()
    atomic_write_json(state_path, state)

    receipt = {
        "schema": "uarcap_direction_d.full_queue_mock_receipt.v2",
        "data_authenticity_banner": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
        "generated_utc": utcnow(),
        "git_sha": resolve_git_sha(package_root),
        "replay_gate_passed": replay_gate["overall_passed"],
        "swap_smoke_gate_passed": smoke_receipt["overall_passed"],
        "transient_retry_tested_and_recovered": (state["tasks"][inject_one_retry_task]["retries"] == 1 if inject_one_retry_task else False),
        "mock_contamination_rejection_verified": anti_mock_rejected,
        "track_a_mock_n_videos": ta_analysis["n_videos"],
        "track_a_additive_identity_residual": ta_analysis["additive_identity_check"]["max_per_video_abs_residual"],
        "track_b_mock_n_items": tb_analysis["n_items"],
        "track_b_additive_identity_residuals": {
            m: tb_analysis["per_model"][m]["additive_identity_check"]["max_per_item_abs_residual"]
            for m in TRACK_B_MODELS
        },
        "tasks_final_status": {k: v["status"] for k, v in state["tasks"].items()},
    }
    atomic_write_json(dry_run_root / "FULL_QUEUE_MOCK_RECEIPT.json", receipt)
    return receipt
