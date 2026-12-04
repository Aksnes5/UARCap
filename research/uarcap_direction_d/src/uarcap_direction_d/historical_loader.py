"""Strict historical asset loader and nesting/equivalence verifier (exact Package 2 contract)."""
from __future__ import annotations

import json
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


def verify_track_a_t1v1_t7v1_nesting(
    ext_cap: dict[str, Any],
    ext_sims: dict[str, Any] | None,
    dev300_ids: set[str],
) -> dict[str, Any]:
    total_keys = len(ext_cap)
    heldout_keys = [k for k in sorted(ext_cap.keys()) if Path(k).stem not in dev300_ids]
    dev_keys = [k for k in sorted(ext_cap.keys()) if Path(k).stem in dev300_ids]

    bad_len = []
    empty_slot1 = []
    sims_mismatch = []
    for k in heldout_keys:
        entry = ext_cap[k]
        caps, sims, clips = entry[0], entry[1], entry[2]
        if len(caps) < 7 or len(sims) < 7 or len(clips) < 7:
            bad_len.append(k)
        if not caps or not str(caps[0]).strip():
            empty_slot1.append(k)
        if ext_sims is not None:
            if k not in ext_sims or ext_sims[k][0][0] != caps[0] or abs(float(ext_sims[k][1][0]) - float(sims[0])) > 1e-6:
                sims_mismatch.append(k)

    return {
        "strict_nesting_verified": (len(bad_len) == 0 and len(empty_slot1) == 0 and len(sims_mismatch) == 0 and len(heldout_keys) == 2690),
        "n_total_test2990": total_keys,
        "n_heldout_test2690": len(heldout_keys),
        "n_dev300": len(dev_keys),
        "n_bad_len": len(bad_len),
        "n_empty_slot1": len(empty_slot1),
        "n_sims_slot1_mismatch": len(sims_mismatch),
        "nesting_mechanism": (
            "Both frozen T1V1 (A1) and T7V1 load external_test_d7_cap.json and slice "
            "self.cap[image_id][0][:text_topn] ([:1] vs [:7]) and [:visual_topn] ([:1] for both) "
            "inside EVCap.prompt_wrap (L281-288) and EVCap.fusion_train (L339-355) with zero re-sorting."
        ),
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
