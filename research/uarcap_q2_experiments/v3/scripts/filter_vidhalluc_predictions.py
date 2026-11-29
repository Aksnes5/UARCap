#!/usr/bin/env python3
"""Filter raw VidHalluc predictions to the deduped frozen manifest.

The first freeze contained 43 structural duplicate official groups: the same
(query clip, question) appeared in more than one binary-QA pair with a different
paired clip.  They are not independent.  The manifest now keeps one variant per
(query clip, question), selected deterministically before analysis.  This script
keeps the prediction row whose evidence text matches the kept variant and emits
exactly one row per (item_id, condition).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args(argv)

    manifest = read_jsonl(args.manifest)
    rows = read_jsonl(args.predictions)
    by_key: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in rows:
        if r.get("ok"):
            by_key[(str(r.get("item_id")), str(r.get("condition")))].append(r)

    kept = []
    missing = []
    for it in manifest:
        for cond, c in it["conditions"].items():
            if not c.get("evidence"):
                continue
            candidates = by_key.get((it["item_id"], cond), [])
            want = c.get("evidence")
            match = [r for r in candidates if str(r.get("evidence")) == str(want)]
            if not match:
                # Fall back to evidence_clip match for NEG-like conditions.
                want_clip = c.get("evidence_clip")
                match = [r for r in candidates if want_clip and str(r.get("evidence_clip")) == str(want_clip)]
            if not match:
                missing.append({"item_id": it["item_id"], "condition": cond, "n_candidates": len(candidates)})
                continue
            kept.append(match[0])

    with args.out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    receipt = {
        "schema": "uarcap_q2_v3.vidhalluc_prediction_filter.v1",
        "manifest": str(args.manifest),
        "n_manifest_items": len(manifest),
        "n_raw_prediction_rows": len(rows),
        "n_kept_rows": len(kept),
        "n_missing_item_condition": len(missing),
        "missing_examples": missing[:20],
        "conditions": dict(collections.Counter(r["condition"] for r in kept)),
        "unique_items": len({r["item_id"] for r in kept}),
    }
    args.receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
