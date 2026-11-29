#!/usr/bin/env python3
"""CaReBench reference-consistency metrics with the official pycocoevalcap implementation.

Labels used in every output:
  OFFICIAL_METRIC_IMPLEMENTATION: pycocoevalcap code (BLEU/METEOR/ROUGE-L/CIDEr/SPICE)
  REFERENCE_FIELD: caption (overall), spatial_caption (adapted spatial reference),
                   temporal_caption (adapted temporal reference)
  ADAPTED_REFERENCE: spatial/temporal scores are adapted reference-consistency measures,
                   not the official CaReBench CapST metric.

The official CaReBench CapST metric is an LLM-NLI metric whose code is not released.
It is implemented separately by capst_local_judge.py and labelled LOCALLY_REPRODUCED_CAPST.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

PYCOCO = "/home/bn/videoufo_research/evcap_external/evaluation"
if PYCOCO not in sys.path:
    sys.path.insert(0, PYCOCO)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_specs(paths: list[str]) -> list[dict]:
    """Each spec is FAMILY:MODEL_TAG:PATH.  MODEL_TAG is informational only."""
    out = []
    for spec in paths:
        parts = spec.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"Bad --predictions spec {spec!r}; expected family:model_tag:path")
        fam, tag, p = parts
        out.append({"family": fam, "model_tag": tag, "path": Path(p)})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal-candidates", type=Path, required=True)
    ap.add_argument("--predictions", action="append", required=True,
                    help="family:model_tag:path (repeatable)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="optional per-group qid cap for smoke")
    ap.add_argument("--skip-spice", action="store_true")
    ap.add_argument("--skip-adapted", action="store_true")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidates = {r["query_id"]: r for r in read_jsonl(args.formal_candidates)}
    specs = load_specs(args.predictions)

    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge

    spice = None
    if not args.skip_spice:
        from pycocoevalcap.spice.spice import Spice
        spice = Spice()

    all_rows: list[dict] = []
    summaries: list[dict] = []

    for spec in specs:
        preds = read_jsonl(spec["path"])
        by_group: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        for p in preds:
            qid = str(p.get("query_id", ""))
            if qid not in candidates:
                continue
            by_group[(str(p.get("model_id", spec["model_tag"])), str(p.get("arm", "UNKNOWN")))].append(p)

        for (model_id, arm), rows in sorted(by_group.items()):
            if args.limit:
                rows = rows[: args.limit]
            ref_fields = [("caption", "overall")]
            if not args.skip_adapted:
                ref_fields += [("spatial_caption", "spatial_adapted"), ("temporal_caption", "temporal_adapted")]
            for field, field_label in ref_fields:
                cand_key = "reference_caption" if field == "caption" else field
                gts = {i: [str(candidates[r["query_id"]].get(cand_key, ""))] for i, r in enumerate(rows)}
                res = {i: [str(r.get("caption", ""))] for i, r in enumerate(rows)}
                if any(not v[0].strip() for v in gts.values()):
                    summaries.append({"family": spec["family"], "model_id": model_id, "arm": arm,
                                      "reference_field": field, "status": "SKIPPED_EMPTY_REFERENCE"})
                    continue
                bleu_scores, _ = Bleu(4).compute_score(gts, res)
                meteor_score, meteor_per = Meteor().compute_score(gts, res)
                rouge_score, rouge_per = Rouge().compute_score(gts, res)
                cider_score, cider_per = Cider().compute_score(gts, res)
                spice_score = None
                spice_per = None
                if spice is not None and field == "caption":
                    try:
                        spice_score, spice_per = spice.compute_score(gts, res)
                    except Exception as e:  # SPICE is optional and Java-dependent
                        spice_score, spice_per = None, None
                        summaries.append({"family": spec["family"], "model_id": model_id, "arm": arm,
                                          "reference_field": field, "spice_error": str(e)[:400]})

                def _at(x, i, default=float("nan")):
                    try:
                        v = x[i]
                        return float(v)
                    except Exception:
                        return default

                for i, r in enumerate(rows):
                    qid = str(r["query_id"])
                    cand = candidates[qid]
                    spice_f = float("nan")
                    if spice_per is not None:
                        try:
                            spice_f = float(spice_per[i]["All"]["f"])
                        except Exception:
                            spice_f = float("nan")
                    all_rows.append(
                        {
                            "family": spec["family"],
                            "model_id": model_id,
                            "arm": arm,
                            "query_id": qid,
                            "parent_video_id": cand.get("parent_video_id"),
                            "category": cand.get("category"),
                            "reference_field": field,
                            "reference_label": field_label,
                            "caption_words": len(str(r.get("caption", "")).split()),
                            "reference_words": len(str(cand.get(cand_key, "")).split()),
                            "bleu1": _at(bleu_scores, 0, 0.0),
                            "bleu2": _at(bleu_scores, 1, 0.0),
                            "bleu3": _at(bleu_scores, 2, 0.0),
                            "bleu4": _at(bleu_scores, 3, 0.0),
                            "meteor": float(meteor_per[i]) if i < len(meteor_per) else float("nan"),
                            "rouge_l": float(rouge_per[i]) if i < len(rouge_per) else float("nan"),
                            "cider": float(cider_per[i]) if i < len(cider_per) else float("nan"),
                            "spice": spice_f,
                            "metric_implementation": "OFFICIAL_PYCOCOEVALCAP",
                            "reference_status": "REFERENCE_ONLY" if field == "caption" else "ADAPTED_SPATIAL_TEMPORAL_REFERENCE",
                        }
                    )

                def mean(key: str) -> float | None:
                    vals = []
                    for r in all_rows[-len(rows):]:
                        v = r.get(key)
                        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                            vals.append(v)
                    return round(sum(vals) / len(vals), 6) if vals else None

                summaries.append(
                    {
                        "family": spec["family"],
                        "model_id": model_id,
                        "arm": arm,
                        "reference_field": field,
                        "reference_label": field_label,
                        "n": len(rows),
                        "bleu1": mean("bleu1"),
                        "bleu2": mean("bleu2"),
                        "bleu3": mean("bleu3"),
                        "bleu4": mean("bleu4"),
                        "meteor": mean("meteor"),
                        "rouge_l": mean("rouge_l"),
                        "cider": mean("cider"),
                        "spice": mean("spice"),
                        "caption_words_mean": mean("caption_words"),
                        "metric_implementation": "OFFICIAL_PYCOCOEVALCAP",
                        "reference_status": "REFERENCE_ONLY" if field == "caption" else "ADAPTED_SPATIAL_TEMPORAL_REFERENCE",
                    }
                )

    with (args.out_dir / "carebench_pycoco_per_item.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (args.out_dir / "carebench_pycoco_summary.json").write_text(
        json.dumps({"schema": "uarcap_q2_v3.carebench_pycoco_summary.v1",
                    "source": str(args.formal_candidates),
                    "n_predictions": len(all_rows),
                    "summaries": summaries}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"ok": True, "n_rows": len(all_rows), "n_summaries": len(summaries),
                      "out": str(args.out_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
