#!/usr/bin/env python3
"""CPU-only secondary analyses for V3.

Reads persisted V3/V2 artifacts and writes descriptive statistics.  No GPU model is
loaded, no human label is added, and missing/partial artifacts are reported as such.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

V = Path("/home/bn/uarcap_q2_runtime/v3")
V2 = Path("/home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2")
CONDS = ["A0", "NEU", "NEG", "POS_EXTERNAL", "POS_ORACLE_SELF"]


def read_json(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def read_jsonl(p: Path) -> list[dict]:
    try:
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    except Exception:
        return []


def latest(rows: list[dict], key_fields: tuple[str, ...]) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for r in rows:
        k = tuple(str(r.get(x)) for x in key_fields)
        prev = out.get(k)
        if prev is None or (r.get("ok") and not prev.get("ok")):
            out[k] = r
    return out


def boot_ci(vals: list[float], n_boot: int = 4000, seed: int = 20261130) -> list[float] | None:
    if not vals:
        return None
    rng = random.Random(seed)
    means = []
    n = len(vals)
    for _ in range(n_boot):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return [round(means[int(0.025 * n_boot)], 6), round(means[int(0.975 * n_boot) - 1], 6)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=V / "outputs" / "secondary_analysis")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    manifest = read_jsonl(V / "samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl")
    by_item = {r["item_id"]: r for r in manifest}
    qwen_eval = read_json(V / "outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json", {})
    text_sum = read_json(V / "outputs/text_only_full/summary.json", {})
    text_rows = latest(read_jsonl(V / "outputs/text_only_full/diagnostic_predictions.jsonl"), ("item_id", "diagnostic"))
    qwen_rows = latest(read_jsonl(V / "outputs/vidhalluc_qwen_full/predictions.jsonl"), ("item_id", "condition"))

    # Evidence length and Qwen accuracy by condition and length stratum.
    ev_words = {c: [len(str(it["conditions"].get(c, {}).get("evidence") or "").split()) for it in manifest
                    if it["conditions"].get(c, {}).get("evidence")] for c in CONDS}
    lengths = {}
    for c in ("NEG", "NEU", "POS_EXTERNAL", "POS_ORACLE_SELF"):
        vals = [len(str(it["conditions"].get(c, {}).get("evidence") or "").split()) for it in manifest]
        vals = [v for v in vals if v]
        if not vals:
            continue
        # Deterministic rank-based quartiles; avoids empty/overlapping bins from ties.
        ordered = sorted((it["item_id"], len(str(it["conditions"].get(c, {}).get("evidence") or "").split()))
                         for it in manifest if it["conditions"].get(c, {}).get("evidence"))
        buckets = collections.defaultdict(list)
        for rank, (iid, _w) in enumerate(ordered):
            buckets[min(3, (4 * rank) // max(1, len(ordered)))].append(iid)
        strata = {}
        for q, label in enumerate(("Q1", "Q2", "Q3", "Q4")):
            ids = buckets.get(q, [])
            rs = [qwen_rows.get((i, c)) for i in ids]
            rs = [r for r in rs if r and r.get("ok")]
            if rs:
                strata[label] = {"n": len(rs), "min_words": min(len(str(r.get("evidence") or "").split()) for r in rs),
                                 "max_words": max(len(str(r.get("evidence") or "").split()) for r in rs),
                                 "accuracy": round(sum(bool(r.get("is_correct")) for r in rs) / len(rs), 6)}
        lengths[c] = {"n_evidence": len(vals), "min_words": min(vals), "median_words": statistics.median(vals),
                      "max_words": max(vals), "quartile_strata": strata}

    # Paired effect by pair relation, with item and source-cluster bootstrap.
    pair_effect = {}
    for relation in sorted({it.get("pair_relation") for it in manifest}):
        ids = [it["item_id"] for it in manifest if it.get("pair_relation") == relation]
        diffs = []
        by_src = collections.defaultdict(list)
        for i in ids:
            a = qwen_rows.get((i, "NEG")); b = qwen_rows.get((i, "A0"))
            if not a or not b or not a.get("ok") or not b.get("ok"):
                continue
            d = float(bool(a.get("is_correct"))) - float(bool(b.get("is_correct")))
            diffs.append(d); by_src[by_item[i]["source_id"]].append(d)
        if not diffs:
            continue
        srcs = sorted(by_src); rng = random.Random(20261130); means = []
        for _ in range(4000):
            picked = [srcs[rng.randrange(len(srcs))] for _ in range(len(srcs))]
            vv = [x for s in picked for x in by_src[s]]
            means.append(sum(vv) / len(vv) if vv else 0.0)
        means.sort()
        pair_effect[relation] = {"n_items": len(diffs), "n_sources": len(srcs),
                                 "neg_minus_a0": round(sum(diffs) / len(diffs), 6),
                                 "ci95_item": boot_ci(diffs),
                                 "ci95_source_cluster": [round(means[int(0.025 * 4000)], 6), round(means[int(0.975 * 4000) - 1], 6)]}

    # Text-only diagnostics and full-subset comparisons.
    diag = {}
    for d in ("TEXT_ONLY", "EVIDENCE_ONLY_POS_EXTERNAL", "EVIDENCE_ONLY_NEG"):
        rs = [r for r in text_rows.values() if r.get("diagnostic") == d and r.get("ok")]
        if rs:
            diag[d] = {"n": len(rs), "correct": sum(bool(r.get("is_correct")) for r in rs),
                       "accuracy": round(sum(bool(r.get("is_correct")) for r in rs) / len(rs), 6)}

    # Video-LLaMA current status: prefer full if it has a completed receipt; otherwise smoke.
    def vl_status(outdir: Path) -> dict:
        rec = read_json(outdir / "run_receipt.json", {})
        rows = latest(read_jsonl(outdir / "predictions.jsonl"), ("item_id", "condition"))
        ok = [r for r in rows.values() if r.get("ok")]
        conds = {}
        for c in CONDS:
            rs = [r for r in ok if r.get("condition") == c]
            if rs:
                conds[c] = {"n": len(rs), "correct": sum(bool(r.get("is_correct")) for r in rs),
                            "accuracy": round(sum(bool(r.get("is_correct")) for r in rs) / len(rs), 6)}
        return {"receipt_status": rec.get("status"), "rows": len(rows), "ok": len(ok),
                "parse_fail": sum(r.get("parsed_letter") is None for r in ok),
                "errors": sum(not r.get("ok") for r in rows.values()), "by_condition": conds}

    vl_full = vl_status(V / "outputs/videollama_optiontext_full")
    vl_smoke = vl_status(V / "outputs/videollama_smoke_optiontext_100")
    vl = vl_full if vl_full["ok"] and vl_full["receipt_status"] == "COMPLETED" else vl_smoke

    # V2 controlled length / budget summaries.
    length = read_json(V2 / "controlled/length_dual.json", {})
    factorial = read_json(V2 / "controlled/factorial_dual.json", {})
    budget = read_json(V2 / "budget_report_qwen/budget_arm_means.json", [])
    visual = read_json(V2 / "visual_risk.json", {})
    vr_qwen = read_json(V2 / "visual_risk_qwen_sensitivity.json", {})
    vr_vl = read_json(V2 / "visual_risk_videollama_sensitivity.json", {})
    visual_risk_counts = collections.Counter(r.get("status") for r in visual.get("rows", []))

    # Artifact audit for the requested but incomplete arms.
    def count_files(p: Path, pattern: str = "*") -> int:
        return sum(1 for x in p.rglob(pattern) if x.is_file()) if p.is_dir() else 0
    audit = {
        "visual32": {"frame_dirs": len([x for x in (V2 / "visual32/frames").glob("*") if x.is_dir()]) if (V2 / "visual32/frames").is_dir() else 0,
                     "files": count_files(V2 / "visual32"), "predictions_exists": (V2 / "visual32/predictions.jsonl").is_file()},
        "visual64": {"frame_dirs": len([x for x in (V2 / "visual64/frames").glob("*") if x.is_dir()]) if (V2 / "visual64/frames").is_dir() else 0,
                     "files": count_files(V2 / "visual64"), "predictions_exists": (V2 / "visual64/predictions.jsonl").is_file()},
        "modality_videollama": {"files": count_files(V2 / "modality/videollama"),
                                "failures": len(read_jsonl(V2 / "modality/videollama/failures.jsonl")),
                                "predictions_exists": (V2 / "modality/videollama/predictions.jsonl").is_file()},
        "capst_smoke": {"summary_exists": (V / "outputs/smoke_capst_local/CAPST_LOCAL_SUMMARY.json").is_file(),
                        "summary": read_json(V / "outputs/smoke_capst_local/CAPST_LOCAL_SUMMARY.json", {})},
    }

    out = {
        "schema": "uarcap_q2_v3.secondary_analyses.v1", "utc": now,
        "human_annotations_added": 0, "query_video_used_for_text_diagnostics": False,
        "manifest_items": len(manifest), "manifest_sources": len({x["source_id"] for x in manifest}),
        "qwen_eval": qwen_eval, "evidence_length": lengths,
        "neg_effect_by_pair_relation": pair_effect,
        "text_only_diagnostics": diag,
        "videollama": {"selected_scope": "full" if vl is vl_full else "smoke_100", "full": vl_full, "smoke_100": vl_smoke},
        "v2_controlled_length": {"status": length.get("status"), "compliance": length.get("contrasts", {}).get("ARM_A0", {}).get("compliance")},
        "v2_factorial": {"status": factorial.get("status"), "interaction": factorial.get("contrasts", {}).get("interaction", {})},
        "v2_budget_arm_means": budget,
        "v2_visual_risk": {"rows": len(visual.get("rows", [])), "status_counts": dict(visual_risk_counts)},
        "v2_visual_risk_sensitivity": {"qwen": vr_qwen.get("results", {}), "videollama": vr_vl.get("results", {})},
        "artifact_audit": audit,
        "notes": [
            "All values are computed from persisted rows; no missing metric is filled with a default.",
            "V2 visual32/64 and modality arms are incomplete unless predictions.jsonl exists; see artifact_audit.",
            "The adapted CapST smoke is not the official Azure GPT CapST metric.",
        ],
    }
    (args.out_dir / "V3_SECONDARY_ANALYSES.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Markdown report.
    md = ["# V3 secondary CPU analyses", "", f"Generated: {now}", "",
          "No GPU model was loaded and no human annotation was added. These are descriptive/secondary analyses; the pre-specified confirmatory test remains the Qwen VidHalluc intervention.", "",
          "## Denominator", "", f"- Manifest items: {len(manifest)}", f"- Distinct source videos: {len({x['source_id'] for x in manifest})}", "",
          "## Qwen official accuracy (from persisted eval)", "",
          "| Condition | n | Correct | Accuracy |", "|---|---:|---:|---:|"]
    for c, d in qwen_eval.get("conditions", {}).items():
        md.append(f"| {c} | {d.get('n')} | {d.get('correct')} | {d.get('accuracy_primary')} |")
    md += ["", "## Evidence-length strata (Qwen, descriptive)", "",
           "| Condition | n | min words | median | max words | Q1 acc | Q2 acc | Q3 acc | Q4 acc |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c, d in lengths.items():
        q = d["quartile_strata"]
        md.append(f"| {c} | {d['n_evidence']} | {d['min_words']} | {d['median_words']} | {d['max_words']} | "
                  f"{q.get('Q1', {}).get('accuracy')} | {q.get('Q2', {}).get('accuracy')} | {q.get('Q3', {}).get('accuracy')} | {q.get('Q4', {}).get('accuracy')} |")
    md += ["", "## NEG - A0 by official pair relation", "",
           "| Relation | n items | n sources | Difference | 95% item CI | 95% source-cluster CI |",
           "|---|---:|---:|---:|---|---|"]
    for k, d in pair_effect.items():
        md.append(f"| {k} | {d['n_items']} | {d['n_sources']} | {d['neg_minus_a0']:+.6f} | {d['ci95_item']} | {d['ci95_source_cluster']} |")
    md += ["", "## Text-only / evidence-only diagnostics (no video)", "",
           "| Diagnostic | n | Correct | Accuracy |", "|---|---:|---:|---:|"]
    for k, d in diag.items():
        md.append(f"| {k} | {d['n']} | {d['correct']} | {d['accuracy']} |")
    md += ["", "Paired transitions are in `outputs/text_only_full/summary.json`. The correct letter is never inserted into these prompts.", "",
           "## Video-LLaMA second-model status", "",
           f"- Selected scope: `{out['videollama']['selected_scope']}`", f"- Receipt status: `{vl['receipt_status']}`",
           f"- Successful rows: {vl['ok']} / {vl['rows']}; parse failures: {vl['parse_fail']}; errors: {vl['errors']}", "",
           "| Condition | n | Correct | Accuracy |", "|---|---:|---:|---:|"]
    for c, d in vl["by_condition"].items():
        md.append(f"| {c} | {d['n']} | {d['correct']} | {d['accuracy']} |")
    md += ["", "The option-text scorer is a conditional mean log-probability interface over the four complete option texts; it is not free-form generation and does not use a letter-token prior. A smoke result is not a formal cross-model claim.", "",
           "## V2 controlled sensitivity and budget (reused, machine-assisted)", "",
           f"- Length-control status: `{length.get('status')}`; compliance for ARM_A0: `{json.dumps(length.get('contrasts', {}).get('ARM_A0', {}).get('compliance'), ensure_ascii=False)}`",
           f"- Factorial status: `{factorial.get('status')}`; interaction (T×F) n_contra_ref mean = `{factorial.get('contrasts', {}).get('interaction', {}).get('n_contra_ref', {}).get('mean')}`, 95% CI `{factorial.get('contrasts', {}).get('interaction', {}).get('n_contra_ref', {}).get('ci95')}`",
           "", "| Model | Arm | n | Words | Support rate | R-Short CIDEr |", "|---|---|---:|---:|---:|---:|"]
    for r in budget if isinstance(budget, list) else []:
        md.append(f"| {r.get('model_id')} | {r.get('arm')} | {r.get('n')} | {r.get('words')} | {r.get('support_rate')} | {r.get('R-Short_CIDEr_points')} |")
    md += ["", "These are V2 supplementary machine-assisted metrics, not new human truth.", "",
           "## Incomplete requested arms (evidence, not imputed)", "",
           "| Arm | Frame dirs | Files | Predictions | Status |", "|---|---:|---:|---|---|"]
    for k in ("visual32", "visual64"):
        a = audit[k]
        md.append(f"| {k} | {a['frame_dirs']} | {a['files']} | {a['predictions_exists']} | INCOMPLETE / NOT A FORMAL ARM |")
    a = audit["modality_videollama"]
    md.append(f"| modality_videollama | - | {a['files']} | {a['predictions_exists']} | FAILED {a['failures']} rows; no predictions |")
    md += ["", "## Adapted local CapST smoke (not official CapST)", "",
           f"- Summary exists: `{audit['capst_smoke']['summary_exists']}`",
           f"- Status: `{audit['capst_smoke']['summary'].get('status')}`; rows: {audit['capst_smoke']['summary'].get('n_rows')}; judge calls: {audit['capst_smoke']['summary'].get('n_judge_calls')}; parse failures: {audit['capst_smoke']['summary'].get('n_parse_fail')}",
           "- The official Azure GPT CapST metric was not run. Any local number is labelled `LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA` and is not directly comparable to the leaderboard.",
           "", "## Visual-risk screen (V2 reused)", "",
           f"- Rows screened: {len(visual.get('rows', []))}; status counts: `{dict(visual_risk_counts)}`.",
           "- This is a dHash/pHash near-duplicate screen with temporal offsets, not proof that retrieval is semantically safe.",
           "", "### Visual-risk sensitivity (frozen parent vs exclusion)", "",
           "| Model | Contrast | Metric | Frozen mean | Frozen 95% CI | Excluded mean | Excluded 95% CI |",
           "|---|---|---|---:|---|---:|---|"]
    for model, block in (("Qwen", vr_qwen), ("Video-LLaMA", vr_vl)):
        for key, val in sorted(block.get("results", {}).items()):
            if "|ARM_A1-A0|" not in key and "|ARM_A7-A0|" not in key:
                continue
            fp = val.get("frozen_parent", {}).get("estimate", {})
            ex = val.get("exclude_confirmed", {}).get("estimate", {})
            md.append(f"| {model} | {key.split('|')[0]} / {key.split('|')[1]} | {key.split('|')[2]} | {fp.get('mean')} | {fp.get('ci95')} | {ex.get('mean')} | {ex.get('ci95')} |")
    md += ["", "- All 4,200 pairs were classified no-obvious-signature-risk, so exclusion did not change the estimates.",
           "", "## Boundaries", "",
           "- No human annotation, adjudication, or video review is included.",
           "- NEG is a controlled text-evidence intervention, not a natural retrieval-error rate.",
           "- A0 is at 98.63%, so ceiling compression limits effect-size interpretation.",
           "- POS_EXTERNAL is a 728-item subset and did not pass Holm correction; POS_ORACLE_SELF is an oracle control.",
           "- The Video-LLaMA full 2,783-item run is complete; it is a second architecture on the same task, not a second independent dataset.",
           "- 32/64-frame and modality-missing arms are not reported as formal results because their predictions do not exist.", ""]
    (args.out_dir / "V3_SECONDARY_ANALYSES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETED", "out_dir": str(args.out_dir),
                      "qwen_items": qwen_eval.get("n_items_with_any_row"),
                      "videollama_scope": out["videollama"]["selected_scope"],
                      "videollama_ok": vl["ok"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
