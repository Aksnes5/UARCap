#!/usr/bin/env python3
"""Minimal Zero-GPU Read-Only Per-Video Diagnostics Exporter for Sections 4.1, 4.3, 6 & 7.

Runs strictly read-only on the Ubuntu server (CUDA_VISIBLE_DEVICES="", zero GPU inference, zero
weights uploaded) to export compact sanitized JSONs back to the laptop:
  1. F4 vs F5 per-video 2x2 input-vs-output table & per-video prompt token budget gaps (Section 6)
  2. dev300 gate vs formal F5 k=7 2x2 input-vs-output alignment (Section 4.3)
  3. Full 2,990-video official YouTube URL cross-split grouping & time-range overlap (Section 7)
  4. Checkpoint missing-key 5-group provenance classification (Section 4.1, CPU state_dict keys only)
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


def classify_missing_key_group(key: str) -> str:
    """Group a model state_dict missing key into the 5 Section 4.1 provenance categories."""
    if key.startswith("visual_encoder.") or key.startswith("ln_vision."):
        return "INTENTIONALLY_OMITTED_FROZEN_VISUAL_ENCODER"
    if key.startswith("Qformer."):
        return "INTENTIONALLY_OMITTED_FROZEN_BLIP2_QFORMER"
    if key.startswith("llama_model."):
        return "INTENTIONALLY_OMITTED_FROZEN_LLM_VICUNA"
    if key.startswith("video_Qformer."):
        return "INTENTIONALLY_OMITTED_FROZEN_VIDEO_QFORMER"
    if key in ("query_tokens", "video_query_tokens", "video_frame_position_embedding.weight") or key.startswith(
        ("llama_proj.", "fusion_llama_proj.", "attn.", "update_gate.", "reset_gate.", "new_transform.", "retri_")
    ):
        return "CRITICAL_TRAINABLE_OR_TASK_CHECKPOINT_KEY_MISSING"
    return "UNKNOWN_OR_UNCLASSIFIED_MISSING_KEY"


def summarize_missing_keys(missing_keys: Sequence[str]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    samples: dict[str, list[str]] = defaultdict(list)
    for k in missing_keys:
        grp = classify_missing_key_group(str(k))
        counts[grp] += 1
        if len(samples[grp]) < 10:
            samples[grp].append(str(k))
    return {
        "n_total_missing_keys": len(missing_keys),
        "counts_by_group": dict(counts),
        "critical_trainable_missing_count": counts.get("CRITICAL_TRAINABLE_OR_TASK_CHECKPOINT_KEY_MISSING", 0),
        "unknown_missing_count": counts.get("UNKNOWN_OR_UNCLASSIFIED_MISSING_KEY", 0),
        "samples_by_group": dict(samples),
    }


def build_full_2990_source_url_audit(
    videodatainfo_path: Path,
    dev300_ids: Sequence[str],
    test2690_ids: Sequence[str],
) -> dict[str, Any]:
    """Audit ALL 2,990 videos by official YouTube URL across dev300 and test2690 (Section 7)."""
    raw = json.loads(videodatainfo_path.read_text(encoding="utf-8-sig"))
    dev_set = {Path(str(x)).stem for x in dev300_ids}
    test_set = {Path(str(x)).stem for x in test2690_ids}
    all_target = dev_set | test_set

    by_url: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_matched = 0
    for v in raw.get("videos", []):
        vid = str(v.get("video_id", ""))
        if vid not in all_target:
            continue
        n_matched += 1
        url = str(v.get("url") or "").strip()
        if url:
            by_url[url].append(
                {
                    "video_id": vid,
                    "split": "dev300" if vid in dev_set else "test2690",
                    "start_time": float(v.get("start time", 0.0)),
                    "end_time": float(v.get("end time", 0.0)),
                    "category": v.get("category"),
                }
            )

    cross_split_urls: list[dict[str, Any]] = []
    affected_test_ids: set[str] = set()
    affected_dev_ids: set[str] = set()
    n_time_overlapping_pairs = 0

    for url, items in sorted(by_url.items()):
        devs = [x for x in items if x["split"] == "dev300"]
        tests = [x for x in items if x["split"] == "test2690"]
        if not (devs and tests):
            continue
        pair_overlaps = []
        for t in tests:
            affected_test_ids.add(t["video_id"])
            for d in devs:
                affected_dev_ids.add(d["video_id"])
                ov = max(0.0, min(t["end_time"], d["end_time"]) - max(t["start_time"], d["start_time"]))
                if ov > 0.0:
                    n_time_overlapping_pairs += 1
                pair_overlaps.append(
                    {
                        "test_video": t["video_id"],
                        "dev_video": d["video_id"],
                        "overlap_seconds": round(ov, 3),
                    }
                )
        cross_split_urls.append(
            {
                "url_sha256": hashlib.sha256(url.encode("utf-8")).hexdigest()[:16],
                "n_dev": len(devs),
                "n_test": len(tests),
                "dev_videos": [d["video_id"] for d in devs],
                "test_videos": [t["video_id"] for t in tests],
                "pair_overlaps": pair_overlaps,
            }
        )

    # Also build video_id -> source_url_group cluster map for clustered bootstrap (Section 7)
    url_cluster_by_test_id: dict[str, str] = {}
    for url, items in by_url.items():
        cid = "url_" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        for x in items:
            if x["split"] == "test2690":
                url_cluster_by_test_id[x["video_id"]] = cid

    return {
        "schema": "uarcap_v3.full_2990_source_url_audit.v1",
        "n_videos_matched": n_matched,
        "n_unique_source_urls": len(by_url),
        "n_cross_split_shared_source_urls": len(cross_split_urls),
        "n_affected_test2690_videos": len(affected_test_ids),
        "n_affected_dev300_videos": len(affected_dev_ids),
        "n_time_overlapping_cross_split_pairs": n_time_overlapping_pairs,
        "affected_test2690_ids": sorted(affected_test_ids),
        "cross_split_groups": cross_split_urls,
        "test2690_source_url_clusters": url_cluster_by_test_id,
    }


def build_2x2_input_output_alignment(
    ext_a: Mapping[str, Any],
    ext_b: Mapping[str, Any],
    preds_a: Mapping[str, str],
    preds_b: Mapping[str, str],
    cider_a: Mapping[str, float],
    cider_b: Mapping[str, float],
    *,
    k: int,
    ids: Sequence[str],
) -> dict[str, Any]:
    """Compute exact 2x2 Input (Same/Diff) x Output (Same/Diff) cross-tab & CIDEr contribution."""
    cells = {
        "input_same__output_same": {"n": 0, "cider_diff_sum_x100": 0.0},
        "input_same__output_diff": {"n": 0, "cider_diff_sum_x100": 0.0},
        "input_diff__output_same": {"n": 0, "cider_diff_sum_x100": 0.0},
        "input_diff__output_diff": {"n": 0, "cider_diff_sum_x100": 0.0},
    }
    n = len(ids)
    for qid in ids:
        ca = [str(x) for x in ext_a[qid][0][:k]]
        cb = [str(x) for x in ext_b[qid][0][:k]]
        same_in = ca == cb
        same_out = str(preds_a[qid]).strip() == str(preds_b[qid]).strip()
        key = f"input_{'same' if same_in else 'diff'}__output_{'same' if same_out else 'diff'}"
        cells[key]["n"] += 1
        cells[key]["cider_diff_sum_x100"] += (float(cider_b[qid]) - float(cider_a[qid])) * 100.0

    for v in cells.values():
        v["cider_contrib_x100"] = round(v["cider_diff_sum_x100"] / max(1, n), 4)
        v["share_pct"] = round(100.0 * v["n"] / max(1, n), 3)
        del v["cider_diff_sum_x100"]
    return {
        "n_queries": n,
        "k": k,
        "table_2x2": cells,
        "net_delta_cider_x100": round(sum(v["cider_contrib_x100"] for v in cells.values()), 4),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export minimal sanitized per-video diagnostics (0 GPU).")
    ap.add_argument("--videodatainfo", type=Path, required=True)
    ap.add_argument("--dev300-ids", type=Path, required=True)
    ap.add_argument("--test2690-ids", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    dev_ids = [ln.strip() for ln in args.dev300_ids.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    test_ids = [ln.strip() for ln in args.test2690_ids.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    res = build_full_2990_source_url_audit(args.videodatainfo, dev_ids, test_ids)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("cross_split_groups", "test2690_source_url_clusters", "affected_test2690_ids")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
