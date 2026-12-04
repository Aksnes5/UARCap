"""Strict historical asset loader and nesting/equivalence verifier (exact Package 2 contract)."""
from __future__ import annotations

import json
import math
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any

from .io_utils import read_json, read_jsonl, sha256_file
from .protocol import TRACK_B_HISTORICAL_CONDITIONS, TRACK_B_MODEL_IDS, TRACK_B_MODELS
from .validator import EXPECTED_REAL_BACKEND_MODES


def git_show_text(repo_dir: Path | str, commit: str, rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{commit}:{rel_path}"],
        cwd=str(repo_dir),
        text=True,
        errors="replace",
    )


def load_evcap_generated_captions(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            names = [n for n in zf.namelist() if n.endswith("generated_captions.json")]
            if not names:
                raise FileNotFoundError(f"No *generated_captions.json in {p}")
            return json.loads(zf.read(names[0]).decode("utf-8"))
    return json.loads(p.read_text(encoding="utf-8"))


def load_msrvtt_youtube_cluster_map(videodatainfo_path: Path | str) -> dict[str, str]:
    """Load exact video_id -> YouTube source ID map from MSR-VTT test_videodatainfo.json."""
    data = read_json(videodatainfo_path)
    out: dict[str, str] = {}
    yt_re = re.compile(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{6,})")
    for v in data.get("videos", []):
        vid = str(v.get("video_id", "")).strip()
        m = yt_re.search(str(v.get("url", "") or ""))
        if vid:
            out[vid] = m.group(1) if m else vid
    return out


def lookup_historical_slot1_sim(ext_sims: dict[str, Any], key: str, slot1_cap: str) -> float:
    """Resolve effective slot-1 similarity score via exact EVCap.fusion_train (L376-378) caption lookup."""
    if key not in ext_sims:
        raise KeyError(f"Missing key {key!r} in external_test_d7_sims.json")
    sim_caps, sim_vals = ext_sims[key][0], ext_sims[key][1]
    if slot1_cap not in sim_caps:
        raise ValueError(f"Slot-1 caption not found in external_test_d7_sims.json for {key!r}")
    idx = sim_caps.index(slot1_cap)
    val = float(sim_vals[idx])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite slot-1 similarity score for {key!r}: {val}")
    return val


def verify_track_a_t1v1_t7v1_nesting(
    ext_cap: dict[str, Any],
    ext_sims: dict[str, Any] | None,
    dev300_ids: set[str],
) -> dict[str, Any]:
    """Verify the TRUE frozen EVCap model input contract (prompt_wrap L281-282, fusion_train L339-383).

    Frozen EVCap reads ONLY:
      - `self.cap[k][0]` (captions)
      - `self.cap[k][2]` (clip IDs; deterministic selected clip is `cap[k][2][0][0]`)
      - `self.sims_scores[k][0]` (caption lookup table) & `self.sims_scores[k][1]` (effective similarity scores)
    `self.cap[k][1]` is NEVER read by the frozen prompt5 EVCap model; any difference between unused
    `cap[k][1]` and `sims_scores[k][1]` is logged transparently as diagnostic metadata, NOT as a failure.
    """
    all_keys = sorted(ext_cap.keys())
    heldout_keys = [k for k in all_keys if Path(k).stem not in dev300_ids]
    dev_keys = [k for k in all_keys if Path(k).stem in dev300_ids]

    bad_len: list[str] = []
    empty_slot1_cap: list[str] = []
    empty_slot1_clip: list[str] = []
    sims_missing_key: list[str] = []
    sims_bad_len: list[str] = []
    sims_caption_list_mismatch: list[str] = []
    sims_slot1_lookup_fail: list[str] = []
    sims_slot1_nonfinite: list[str] = []
    unused_cap_embedded_deltas: list[float] = []

    for k in all_keys:
        entry = ext_cap[k]
        caps, cap_embedded_sims, clips = entry[0], entry[1], entry[2]
        if len(caps) < 7 or len(clips) < 7:
            bad_len.append(k)
            continue
        if not caps or not str(caps[0]).strip():
            empty_slot1_cap.append(k)
        if not clips or not clips[0] or not str(clips[0][0]).strip():
            empty_slot1_clip.append(k)
        if ext_sims is not None:
            if k not in ext_sims:
                sims_missing_key.append(k)
                continue
            sim_caps, sim_vals = ext_sims[k][0], ext_sims[k][1]
            if len(sim_caps) < 7 or len(sim_vals) != len(sim_caps):
                sims_bad_len.append(k)
                continue
            if list(sim_caps[:7]) != list(caps[:7]):
                sims_caption_list_mismatch.append(k)
            if caps[0] not in sim_caps or sim_caps.index(caps[0]) != 0:
                sims_slot1_lookup_fail.append(k)
            else:
                sval = float(sim_vals[0])
                if not math.isfinite(sval):
                    sims_slot1_nonfinite.append(k)
                elif len(cap_embedded_sims) > 0:
                    unused_cap_embedded_deltas.append(abs(float(cap_embedded_sims[0]) - sval))

    strict_ok = (
        len(all_keys) == 2990
        and len(heldout_keys) == 2690
        and len(dev_keys) == 300
        and len(bad_len) == 0
        and len(empty_slot1_cap) == 0
        and len(empty_slot1_clip) == 0
        and len(sims_missing_key) == 0
        and len(sims_bad_len) == 0
        and len(sims_caption_list_mismatch) == 0
        and len(sims_slot1_lookup_fail) == 0
        and len(sims_slot1_nonfinite) == 0
    )
    sorted_unused = sorted(unused_cap_embedded_deltas)
    return {
        "strict_nesting_verified": strict_ok,
        "n_total_test2990": len(all_keys),
        "n_heldout_test2690": len(heldout_keys),
        "n_dev300": len(dev_keys),
        "n_bad_len": len(bad_len),
        "n_empty_slot1": len(empty_slot1_cap),
        "n_empty_slot1_clip": len(empty_slot1_clip),
        "n_sims_missing_key": len(sims_missing_key),
        "n_sims_bad_len": len(sims_bad_len),
        "n_sims_caption_list_mismatch": len(sims_caption_list_mismatch),
        "n_sims_slot1_lookup_fail": len(sims_slot1_lookup_fail),
        "n_sims_slot1_nonfinite": len(sims_slot1_nonfinite),
        "unused_cap_embedded_sims_diagnostic": {
            "read_by_frozen_evcap_model": False,
            "n_rows_differing_from_d7_sims_gt_1e6": sum(1 for d in sorted_unused if d > 1e-6),
            "median_abs_delta": round(sorted_unused[len(sorted_unused) // 2], 6) if sorted_unused else 0.0,
            "max_abs_delta": round(sorted_unused[-1], 6) if sorted_unused else 0.0,
            "note": (
                "Frozen EVCap (evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py "
                "L281-282, L339-383) reads ONLY cap[k][0] (captions), cap[k][2] (clip IDs), and "
                "sims_scores[k][0]/[1] (effective lookup similarities); cap[k][1] is never accessed."
            ),
        },
        "nesting_mechanism": (
            "Both frozen T1V1 (A1) and T7V1 load external_test_d7_cap.json (cap[k][0] captions, cap[k][2] clip IDs) "
            "and external_test_d7_sims.json (sims_scores[k][0]/[1] effective similarities), slicing [:text_topn] "
            "([:1] vs [:7]) and [:visual_topn] ([:1] for both) inside EVCap.prompt_wrap (L281-282) and "
            "EVCap.fusion_train (L339-383) with zero re-sorting."
        ),
    }


def verify_track_a_swap_visual_input_contract(
    ext_cap: dict[str, Any],
    ext_sims: dict[str, Any],
    swap_cap: dict[str, Any],
    swap_sims: dict[str, Any],
    *,
    arm_name: str,
) -> dict[str, Any]:
    """Verify exact frozen EVCap visual input invariance between historical d7 assets and a swapped Track A arm."""
    all_keys = sorted(ext_cap.keys())
    slot1_cap_mismatch = 0
    slot1_clip_mismatch = 0
    tail_clips_nonempty = 0
    sims_lookup_mismatch = 0
    sims_score_mismatch = 0
    sims_caption_sync_mismatch = 0

    for k in all_keys:
        if k not in swap_cap or k not in swap_sims:
            slot1_cap_mismatch += 1
            continue
        ref_cap0 = ext_cap[k][0][0]
        ref_clips0 = ext_cap[k][2][0]
        ref_eff_sim0 = lookup_historical_slot1_sim(ext_sims, k, ref_cap0)

        sc_caps, _sc_unused, sc_clips = swap_cap[k][0], swap_cap[k][1], swap_cap[k][2]
        ss_caps, ss_vals = swap_sims[k][0], swap_sims[k][1]

        if len(sc_caps) != 7 or sc_caps[0] != ref_cap0:
            slot1_cap_mismatch += 1
        if len(sc_clips) != 7 or sc_clips[0] != ref_clips0:
            slot1_clip_mismatch += 1
        if any(len(c) != 0 for c in sc_clips[1:7]):
            tail_clips_nonempty += 1
        if list(ss_caps) != list(sc_caps):
            sims_caption_sync_mismatch += 1
        if ref_cap0 not in ss_caps or ss_caps.index(ref_cap0) != 0:
            sims_lookup_mismatch += 1
        else:
            if abs(float(ss_vals[0]) - ref_eff_sim0) > 1e-12:
                sims_score_mismatch += 1

    passed = (
        len(swap_cap) == len(all_keys)
        and len(swap_sims) == len(all_keys)
        and slot1_cap_mismatch == 0
        and slot1_clip_mismatch == 0
        and tail_clips_nonempty == 0
        and sims_caption_sync_mismatch == 0
        and sims_lookup_mismatch == 0
        and sims_score_mismatch == 0
    )
    return {
        "arm": arm_name,
        "passed": passed,
        "n_checked": len(all_keys),
        "slot1_cap_mismatch": slot1_cap_mismatch,
        "slot1_clip_mismatch": slot1_clip_mismatch,
        "tail_clips_nonempty": tail_clips_nonempty,
        "sims_caption_sync_mismatch": sims_caption_sync_mismatch,
        "sims_lookup_mismatch": sims_lookup_mismatch,
        "sims_score_mismatch": sims_score_mismatch,
    }


def load_historical_ereal_predictions(
    pred_paths: dict[str, Path | str],
    expected_item_ids: set[str],
    *,
    require_real_backend: bool = True,
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    """Load and validate frozen historical E-Real predictions using real Package 2 JSONL contract."""
    out: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for m in TRACK_B_MODELS:
        if m not in pred_paths:
            raise KeyError(f"Missing historical E-Real predictions path for model {m}")
        rows = read_jsonl(pred_paths[m])
        indexed: dict[tuple[str, str], dict[str, Any]] = {}
        exp_bm = EXPECTED_REAL_BACKEND_MODES[m]
        exp_mid = TRACK_B_MODEL_IDS[m]
        for r in rows:
            cond = str(r.get("condition", ""))
            iid = str(r.get("item_id", ""))
            if cond not in TRACK_B_HISTORICAL_CONDITIONS or iid not in expected_item_ids:
                continue
            key = (iid, cond)
            if key in indexed:
                raise ValueError(f"Duplicate historical E-Real row for {m}: {key}")
            bm = str(r.get("backend_mode", ""))
            if "MOCK" in bm.upper():
                raise ValueError(f"MOCK_CONTAMINATION detected in historical E-Real predictions for {m}")
            if require_real_backend:
                if bm != exp_bm:
                    raise ValueError(f"Unexpected backend_mode for {m}: got {bm!r}, expected {exp_bm!r}")
                if str(r.get("model_id", "")) != exp_mid:
                    raise ValueError(f"Unexpected model_id for {m}: got {r.get('model_id')!r}, expected {exp_mid!r}")
            indexed[key] = r
        expected_n = len(expected_item_ids) * len(TRACK_B_HISTORICAL_CONDITIONS)
        if len(indexed) != expected_n:
            raise ValueError(f"Historical E-Real incomplete for {m}: got {len(indexed)}/{expected_n} rows")
        out[m] = indexed
    return out


def verify_file_sha256(path: Path | str, expected_sha: str | None) -> dict[str, Any]:
    """Cryptographically verify file SHA-256 against a pinned expected digest; never fake a match when unpinned."""
    p = Path(path)
    if not p.exists():
        return {
            "path": str(p),
            "exists": False,
            "actual_sha256": None,
            "expected_sha256": expected_sha,
            "sha256_verified": False,
            "verification_mode": "MISSING_FILE",
            "match": False,
        }
    actual = sha256_file(p)
    if not expected_sha or not str(expected_sha).strip():
        return {
            "path": str(p),
            "exists": True,
            "actual_sha256": actual,
            "expected_sha256": None,
            "sha256_verified": False,
            "verification_mode": "UNPINNED_SHA_FAIL_CLOSED",
            "match": False,
        }
    matched = actual.lower() == str(expected_sha).strip().lower()
    return {
        "path": str(p),
        "exists": True,
        "actual_sha256": actual,
        "expected_sha256": str(expected_sha).strip(),
        "sha256_verified": matched,
        "verification_mode": "PINNED_SHA256_EXACT",
        "match": matched,
    }
