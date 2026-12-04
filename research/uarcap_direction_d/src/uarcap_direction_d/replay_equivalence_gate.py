"""Historical baseline reuse, visual-tensor parity, and manifest-bound gate verification (P0 #2/#3, P1 #6)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .historical_loader import verify_file_sha256
from .io_utils import atomic_write_json, read_json, read_jsonl, utcnow
from .validator import EXPECTED_REAL_BACKEND_MODES, extract_parsed_letter


def _norm(s: str) -> str:
    return " ".join(str(s or "").strip().lower().split())


def verify_track_a_replay_equivalence(
    *,
    replay_records: list[dict[str, Any]],
    historical_records: list[dict[str, Any]],
    expected_video_ids: list[str] | None = None,
    min_exact_string_match: float = 0.9375,
) -> dict[str, Any]:
    hist_map = {str(r["image_name"]): _norm(r["prediction"]) for r in historical_records}
    got_ids = [str(r["image_name"]) for r in replay_records]
    id_order_ok = True if expected_video_ids is None else (got_ids == expected_video_ids)

    n_checked = 0
    n_exact = 0
    mismatches: list[dict[str, Any]] = []
    for r in replay_records:
        k = str(r["image_name"])
        if k not in hist_map:
            mismatches.append({"image_name": k, "reason": "MISSING_IN_HISTORICAL"})
            continue
        n_checked += 1
        rp = _norm(r["prediction"])
        hp = hist_map[k]
        if rp == hp:
            n_exact += 1
        else:
            mismatches.append({"image_name": k, "replay": rp, "historical": hp})

    rate = (n_exact / n_checked) if n_checked > 0 else 0.0
    missing_hist = len([m for m in mismatches if m.get("reason") == "MISSING_IN_HISTORICAL"])
    passed = id_order_ok and (n_checked >= 8) and (rate >= min_exact_string_match) and (missing_hist == 0)
    blocker = None
    if not id_order_ok:
        blocker = "Track A replay video IDs do not match frozen TRACK_A_REPLAY16_VIDEO_IDS.txt"
    elif not passed:
        blocker = f"Track A replay exact string match {rate:.4f} < {min_exact_string_match:.4f}"

    return {
        "gate": "TRACK_A_HISTORICAL_REPLAY_EQUIVALENCE",
        "passed": passed,
        "id_order_verified": id_order_ok,
        "n_checked": n_checked,
        "n_exact_string_match": n_exact,
        "exact_match_rate": round(rate, 4),
        "threshold": min_exact_string_match,
        "n_mismatches": len(mismatches),
        "mismatch_sample": mismatches[:5],
        "blocker_reason": blocker,
    }


def verify_track_a_visual_trace_parity(
    *,
    baseline_trace_path: Path | str,
    swap_trace_paths: dict[str, Path | str],
) -> dict[str, Any]:
    """Verify bit-for-bit visual tensor parity (clip ID, slot-1 sim, fused_external SHA-256) on GPU smoke."""
    base_rows = {str(r["image_name"]): r for r in read_jsonl(baseline_trace_path)}
    per_arm: dict[str, Any] = {}
    all_ok = len(base_rows) > 0
    for arm, p in swap_trace_paths.items():
        rows = {str(r["image_name"]): r for r in read_jsonl(p)}
        mismatches = []
        for k, sr in rows.items():
            if k not in base_rows:
                mismatches.append({"image_name": k, "reason": "NOT_IN_BASELINE_TRACE"})
                continue
            br = base_rows[k]
            if (
                sr.get("selected_clip_id") != br.get("selected_clip_id")
                or sr.get("fused_external_sha256") != br.get("fused_external_sha256")
                or abs(float(sr.get("slot1_sim_score") or 0.0) - float(br.get("slot1_sim_score") or 0.0)) > 1e-6
            ):
                mismatches.append({"image_name": k, "baseline": br, "swap": sr})
        ok = (len(rows) > 0) and (len(mismatches) == 0)
        all_ok = all_ok and ok
        per_arm[arm] = {"passed": ok, "n_checked": len(rows), "n_mismatches": len(mismatches), "mismatch_sample": mismatches[:3]}
    return {"passed": all_ok, "per_arm": per_arm}


def verify_track_b_replay_equivalence(
    *,
    model_key: str,
    replay_rows: list[dict[str, Any]],
    historical_indexed: dict[tuple[str, str], dict[str, Any]],
    require_real_backend: bool = True,
    min_exact_answer_match: float = 0.95,
) -> dict[str, Any]:
    n_checked = 0
    n_ans_match = 0
    n_corr_match = 0
    n_parse_ok = 0
    n_not_ok = 0
    n_bad_backend = 0
    exp_bm = EXPECTED_REAL_BACKEND_MODES[model_key]
    mismatches: list[dict[str, Any]] = []

    for r in replay_rows:
        key = (str(r["item_id"]), str(r["condition"]))
        if key not in historical_indexed:
            mismatches.append({"key": list(key), "reason": "MISSING_IN_HISTORICAL"})
            continue
        n_checked += 1
        if require_real_backend and str(r.get("backend_mode", "")) != exp_bm:
            n_bad_backend += 1
        if r.get("ok") is False:
            n_not_ok += 1
        h = historical_indexed[key]
        r_ans = extract_parsed_letter(r)
        h_ans = extract_parsed_letter(h)
        if r_ans in ("A", "B", "C", "D"):
            n_parse_ok += 1
        if r_ans == h_ans:
            n_ans_match += 1
        else:
            mismatches.append({"key": list(key), "replay": r_ans, "historical": h_ans})
        if bool(r.get("is_correct")) == bool(h.get("is_correct")):
            n_corr_match += 1

    ans_rate = (n_ans_match / n_checked) if n_checked > 0 else 0.0
    corr_rate = (n_corr_match / n_checked) if n_checked > 0 else 0.0
    parse_rate = (n_parse_ok / n_checked) if n_checked > 0 else 0.0
    passed = (
        (n_checked >= 10)
        and (ans_rate >= min_exact_answer_match)
        and (parse_rate >= 0.98)
        and (n_not_ok == 0)
        and (n_bad_backend == 0)
    )
    return {
        "gate": f"TRACK_B_HISTORICAL_REPLAY_EQUIVALENCE_{model_key.upper()}",
        "model": model_key,
        "passed": passed,
        "n_checked": n_checked,
        "n_exact_answer_match": n_ans_match,
        "exact_answer_match_rate": round(ans_rate, 4),
        "correctness_agreement_rate": round(corr_rate, 4),
        "parse_rate": round(parse_rate, 4),
        "n_not_ok": n_not_ok,
        "n_bad_backend": n_bad_backend,
        "threshold": min_exact_answer_match,
        "n_mismatches": len(mismatches),
        "mismatch_sample": mismatches[:5],
        "blocker_reason": None if passed else f"Track B ({model_key}) replay failed: ans={ans_rate:.4f}, parse={parse_rate:.4f}, not_ok={n_not_ok}, bad_bm={n_bad_backend}",
    }


def verify_gate_receipt_freshness(
    receipt_path: Path,
    *,
    expected_git_sha: str,
    expected_manifest_bundle_sha256: str,
) -> tuple[bool, str | None]:
    """Reject missing, failed, or stale gate receipts bound to a different Git SHA or manifest bundle."""
    if not receipt_path.exists():
        return False, f"MISSING_GATE_RECEIPT:{receipt_path.name}"
    rec = read_json(receipt_path)
    if not rec.get("overall_passed"):
        return False, f"FAILED_GATE_RECEIPT:{receipt_path.name}"
    if str(rec.get("source_git_sha", "")).lower() != expected_git_sha.lower():
        return False, f"STALE_GATE_GIT_SHA:{receipt_path.name} ({rec.get('source_git_sha')} != {expected_git_sha})"
    if str(rec.get("manifest_bundle_sha256", "")).lower() != expected_manifest_bundle_sha256.lower():
        return False, f"STALE_GATE_MANIFEST_SHA:{receipt_path.name} ({rec.get('manifest_bundle_sha256')} != {expected_manifest_bundle_sha256})"
    return True, None


def evaluate_full_historical_reuse_gate(
    *,
    asset_sha_checks: dict[str, tuple[Path | str, str | None]],
    track_a_replay: dict[str, Any] | None = None,
    track_b_replays: dict[str, dict[str, Any]] | None = None,
    source_git_sha: str | None = None,
    manifest_bundle_sha256: str | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    sha_results = {name: verify_file_sha256(p, exp) for name, (p, exp) in asset_sha_checks.items()}
    blockers: list[str] = []
    for name, res in sha_results.items():
        if not res["exists"] or not res["match"]:
            blockers.append(f"ASSET_SHA_MISMATCH:{name}")
    if track_a_replay is not None and not track_a_replay["passed"]:
        blockers.append(str(track_a_replay["blocker_reason"]))
    for m, res in (track_b_replays or {}).items():
        if not res["passed"]:
            blockers.append(str(res["blocker_reason"]))

    receipt = {
        "schema": "uarcap_direction_d.historical_reuse_gate.v2",
        "generated_utc": utcnow(),
        "source_git_sha": source_git_sha,
        "manifest_bundle_sha256": manifest_bundle_sha256,
        "overall_passed": len(blockers) == 0,
        "blockers": blockers,
        "asset_sha_checks": sha_results,
        "track_a_replay": track_a_replay,
        "track_b_replays": track_b_replays or {},
    }
    if out_path is not None:
        atomic_write_json(out_path, receipt)
    return receipt
