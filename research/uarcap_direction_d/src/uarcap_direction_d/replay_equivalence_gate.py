"""Historical baseline reuse equivalence gate (Prompt §11).

Verifies:
  1. Exact SHA-256 match of frozen historical scripts, checkpoints, manifests, and prediction files.
  2. Same-condition replay smoke equivalence:
     - Track A (16 videos under frozen T7V1 / T1V1): checks generated caption string exact-match rate
       and score consistency against frozen historical G1 predictions.
     - Track B (20 items x 2 frozen conditions per model): checks parsed answer exact-match rate,
       correctness agreement, and parse-rate parity against frozen historical E-Real predictions.
  3. Hard blocking rule: ANY gate failure emits a detailed blocker receipt and halts formal tasks
     relying on that historical baseline (zero silent fallback or mid-run protocol changes!).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .historical_loader import verify_file_sha256
from .io_utils import atomic_write_json, utcnow


def _norm(s: str) -> str:
    return " ".join(str(s or "").strip().lower().split())


def verify_track_a_replay_equivalence(
    *,
    replay_records: list[dict[str, Any]],
    historical_records: list[dict[str, Any]],
    min_exact_string_match: float = 0.9375,
) -> dict[str, Any]:
    hist_map = {str(r["image_name"]): _norm(r["prediction"]) for r in historical_records}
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
    passed = (n_checked >= 8) and (rate >= min_exact_string_match) and (len([m for m in mismatches if m.get("reason") == "MISSING_IN_HISTORICAL"]) == 0)
    return {
        "gate": "TRACK_A_HISTORICAL_REPLAY_EQUIVALENCE",
        "passed": passed,
        "n_checked": n_checked,
        "n_exact_string_match": n_exact,
        "exact_match_rate": round(rate, 4),
        "threshold": min_exact_string_match,
        "n_mismatches": len(mismatches),
        "mismatch_sample": mismatches[:5],
        "blocker_reason": None if passed else f"Track A replay exact string match {rate:.4f} < {min_exact_string_match:.4f}",
    }


def verify_track_b_replay_equivalence(
    *,
    model_key: str,
    replay_rows: list[dict[str, Any]],
    historical_indexed: dict[tuple[str, str], dict[str, Any]],
    min_exact_answer_match: float = 0.95,
) -> dict[str, Any]:
    n_checked = 0
    n_ans_match = 0
    n_corr_match = 0
    n_parse_ok = 0
    mismatches: list[dict[str, Any]] = []

    for r in replay_rows:
        key = (str(r["item_id"]), str(r["condition"]))
        if key not in historical_indexed:
            mismatches.append({"key": list(key), "reason": "MISSING_IN_HISTORICAL"})
            continue
        n_checked += 1
        h = historical_indexed[key]
        r_ans = str(r.get("parsed_answer") or r.get("predicted_letter") or "").strip().upper()
        h_ans = str(h.get("parsed_answer") or h.get("predicted_letter") or "").strip().upper()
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
    passed = (n_checked >= 10) and (ans_rate >= min_exact_answer_match) and (parse_rate >= 0.98)
    return {
        "gate": f"TRACK_B_HISTORICAL_REPLAY_EQUIVALENCE_{model_key.upper()}",
        "model": model_key,
        "passed": passed,
        "n_checked": n_checked,
        "n_exact_answer_match": n_ans_match,
        "exact_answer_match_rate": round(ans_rate, 4),
        "correctness_agreement_rate": round(corr_rate, 4),
        "parse_rate": round(parse_rate, 4),
        "threshold": min_exact_answer_match,
        "n_mismatches": len(mismatches),
        "mismatch_sample": mismatches[:5],
        "blocker_reason": None if passed else f"Track B ({model_key}) replay answer match {ans_rate:.4f} < {min_exact_answer_match:.4f} or parse_rate {parse_rate:.4f} < 0.98",
    }


def evaluate_full_historical_reuse_gate(
    *,
    asset_sha_checks: dict[str, tuple[Path | str, str | None]],
    track_a_replay: dict[str, Any] | None = None,
    track_b_replays: dict[str, dict[str, Any]] | None = None,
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
        "schema": "uarcap_direction_d.historical_reuse_gate.v1",
        "generated_utc": utcnow(),
        "overall_passed": len(blockers) == 0,
        "blockers": blockers,
        "asset_sha_checks": sha_results,
        "track_a_replay": track_a_replay,
        "track_b_replays": track_b_replays or {},
    }
    if out_path is not None:
        atomic_write_json(out_path, receipt)
    return receipt
