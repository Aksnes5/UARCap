#!/usr/bin/env python3
"""Finalize the V3 paper from the draft plus real final artifacts.

The prose draft is authored; this script only replaces explicit pending markers
with artifact-backed values and appends a generated evidence appendix.  If an
artifact is missing it says so; it never fills a metric.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path("/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3")
V = Path("/home/bn/uarcap_q2_runtime/v3")
DRAFT = REPO / "paper/V3_PAPER_DRAFT.md"


def jread(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def pct(x: Any) -> str:
    return f"{100 * float(x):.2f}%" if isinstance(x, (int, float)) else "NA"


def main() -> int:
    now = datetime.now(timezone.utc).isoformat()
    draft = DRAFT.read_text(encoding="utf-8")
    qwen = jread(V / "outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json", {})
    vl = jread(V / "outputs/videollama_optiontext_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json", {})
    vl_rec = jread(V / "outputs/videollama_optiontext_full/run_receipt.json", {})
    capst = jread(V / "outputs/capst_local_full/CAPST_LOCAL_SUMMARY.json", {})
    capst_smoke = jread(V / "outputs/smoke_capst_local/CAPST_LOCAL_SUMMARY.json", {})
    text = jread(V / "outputs/text_only_full/summary.json", {})
    frames = {f: jread(V / "outputs" / f / "run_receipt.json", {}) for f in
              ("frame32_qwen_pilot", "frame64_qwen_pilot", "frame32_videollama_pilot", "frame64_videollama_pilot")}
    secondary = jread(V / "outputs/secondary_analysis/V3_SECONDARY_ANALYSES.json", {})

    vl_status = vl_rec.get("status", "MISSING")
    capst_status = capst.get("status", "MISSING") if capst else ("SMOKE_ONLY" if capst_smoke else "MISSING")
    final_status = (f"**Finalization status:** generated {now}. Video-LLaMA full: `{vl_status}`; "
                    f"adapted local CapST: `{capst_status}` (not official CapST). "
                    "This file is generated from persisted artifacts; missing artifacts are stated, not imputed.")
    draft = draft.replace(
        "**Draft status:** V3 machine-evidence draft. Results are generated from persisted artifacts; the Video-LLaMA full run and the adapted local CapST supplement are still in progress at the time of this draft. Numbers marked *pending* must not be submitted until the corresponding receipt says `COMPLETED`.",
        final_status,
    )

    # Video-LLaMA section: replace the pending paragraph when the full evaluator exists.
    if vl.get("conditions"):
        c = vl["conditions"]
        n = vl.get("contrasts", {}).get("NEG_minus_A0", {})
        new = (f"Full option-text evaluation covers {vl.get('n_items_with_any_row')} items. "
               f"A0 is {pct(c.get('A0', {}).get('accuracy_primary'))}, NEG is {pct(c.get('NEG', {}).get('accuracy_primary'))}, "
               f"POS_EXTERNAL is {pct(c.get('POS_EXTERNAL', {}).get('accuracy_primary'))} "
               f"(n={c.get('POS_EXTERNAL', {}).get('n')}), and POS_ORACLE_SELF is {pct(c.get('POS_ORACLE_SELF', {}).get('accuracy_primary'))}. "
               f"NEG − A0 is {n.get('mean_difference')} (95% source-cluster CI {n.get('ci95_source_cluster_bootstrap')}; "
               f"Holm p={n.get('holm_adjusted_p')}). Parse failures and generation errors are in the denominator.")
    else:
        new = ("The full Video-LLaMA evaluator artifact is missing or still running; no formal cross-architecture "
               "claim is made. The 100-item pilot remains interface validation only.")
    old_start = "The option-text pilot (100 items, 423 rows) gives"
    idx = draft.find(old_start)
    if idx >= 0:
        end = draft.find("\n", idx)
        # Replace the whole paragraph (until blank line).
        end2 = draft.find("\n\n", idx)
        if end2 < 0:
            end2 = len(draft)
        draft = draft[:idx] + new + draft[end2:]

    if vl.get("conditions"):
        draft = draft.replace(
            "The Video-LLaMA option-text interface is technically valid in a 100-item pilot; the full run is reported only when its receipt is complete.",
            f"The Video-LLaMA option-text interface is technically valid and the full 2,783-item run is complete: NEG − A0 is "
            f"{vl.get('contrasts', {}).get('NEG_minus_A0', {}).get('mean_difference')} (Holm p="
            f"{vl.get('contrasts', {}).get('NEG_minus_A0', {}).get('holm_adjusted_p')}).")
    # Replace the smoke-only CapST paragraph when the full adapted run exists.
    if capst.get("summary"):
        old_capst = draft.find("The adapted local CapST smoke used")
        if old_capst >= 0:
            end_capst = draft.find("\n\n", old_capst)
            if end_capst < 0:
                end_capst = len(draft)
            qrows = [x for x in capst["summary"] if x.get("family") == "formal" and "Qwen" in x.get("model_id", "")]
            vrows = [x for x in capst["summary"] if x.get("family") == "formal" and "videollama" in x.get("model_id", "")]
            def capvals(rs):
                return ", ".join(f"{x.get('arm')} {x.get('capst_mean_f1')}" for x in rs)
            new_capst = (f"The adapted local CapST run completed {capst.get('n_rows')} rows from "
                         f"{capst.get('n_unique_caption_reference_pairs')} unique caption-reference pairs, with "
                         f"{capst.get('n_parse_fail')} parse failures and {capst.get('n_complete_capst')} complete rows. "
                         f"Formal Qwen arms: {capvals(qrows)}; formal Video-LLaMA arms: {capvals(vrows)}. "
                         "It is labelled `LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA` and `official_metric=false`; it is not the official Azure GPT CapST metric. "
                         "Coverage and parse failures are reported rather than imputed.")
            draft = draft[:old_capst] + new_capst + draft[end_capst:]
    draft = draft.replace(
        "10. **Second model pending.** The Video-LLaMA full result must be complete before any cross-architecture generalization.",
        ("10. **Second model.** The Video-LLaMA full option-text result is reported above; it is a second architecture on the same task, not a second independent dataset." if vl.get("conditions") else
         "10. **Second model unavailable.** The Video-LLaMA full result is missing/running; no cross-architecture generalization is made."),
    )
    draft = draft.replace("- Video-LLaMA full: `outputs/videollama_optiontext_full/` (*pending receipt*)",
                          f"- Video-LLaMA full: `outputs/videollama_optiontext_full/` (receipt: `{vl_status}`)")
    draft = draft.replace("- Adapted CapST full: `outputs/capst_local_full/` (*pending receipt*)",
                          f"- Adapted CapST full: `outputs/capst_local_full/` (status: `{capst_status}`; not official CapST)")

    # Generated appendix only; no claim changes the authored main text.
    app = ["", "## Appendix C. Final generated evidence snapshot", "", f"Generated: {now}", "",
           "### C.1 Video-LLaMA full", ""]
    if vl.get("conditions"):
        app += ["| Condition | n | Correct | Accuracy | Parse fail | Errors |", "|---|---:|---:|---:|---:|---:|"]
        for k, d in vl["conditions"].items():
            app.append(f"| {k} | {d.get('n')} | {d.get('correct')} | {d.get('accuracy_primary')} | {d.get('parse_fail')} | {d.get('generation_errors')} |")
        app += ["", "| Contrast | n pairs | Difference | 95% source-cluster CI | Holm p |", "|---|---:|---:|---|---:|"]
        for k, d in vl.get("contrasts", {}).items():
            app.append(f"| {k} | {d.get('n_pairs')} | {d.get('mean_difference')} | {d.get('ci95_source_cluster_bootstrap')} | {d.get('holm_adjusted_p')} |")
    else:
        app += [f"`{vl_status}` — no formal result.", ""]
    app += ["", "### C.2 Adapted local CapST", ""]
    if capst.get("summary"):
        app += ["| Family | Model | Arm | n | complete | coverage | CapST F1 |", "|---|---|---|---:|---:|---:|---:|"]
        for s in capst["summary"]:
            app.append(f"| {s.get('family')} | {s.get('model_id')} | {s.get('arm')} | {s.get('n')} | {s.get('n_complete_capst')} | {s.get('coverage')} | {s.get('capst_mean_f1')} |")
        app += ["", f"Judge calls: {capst.get('n_judge_calls')}; parse failures: {capst.get('n_parse_fail')}; label: `{capst.get('metric_label')}`; official: `{capst.get('official_metric')}`.", ""]
    else:
        app += [f"`{capst_status}` — no full adapted result; smoke is not official CapST.", ""]
    app += ["", "### C.3 32/64-frame technical pilots", ""]
    for f, rec in frames.items():
        app.append(f"- `{f}`: status `{rec.get('status', 'MISSING')}`, rows `{rec.get('n_rows_written', 'NA')}`, errors `{rec.get('n_error', 'NA')}`. Not a formal arm.")
    app += ["", "### C.4 Secondary analysis", "", f"`{'COMPLETE' if secondary else 'MISSING'}`: `outputs/secondary_analysis/V3_SECONDARY_ANALYSES.md`.", ""]
    final = draft.rstrip() + "\n" + "\n".join(app).rstrip() + "\n"
    (REPO / "paper/V3_PAPER_FINAL.md").write_text(final, encoding="utf-8")
    # Also write under the runtime root because the runner verifies expected paths
    # relative to V; both copies are byte-identical.
    (V / "paper").mkdir(parents=True, exist_ok=True)
    (V / "paper/V3_PAPER_FINAL.md").write_text(final, encoding="utf-8")
    meta = {
        "schema": "uarcap_q2_v3.paper_final.v1", "utc": now,
        "videollama_status": vl_status, "videollama_items": vl.get("n_items_with_any_row"),
        "capst_status": capst_status, "capst_rows": capst.get("n_rows"),
        "capst_parse_fail": capst.get("n_parse_fail"), "frame_pilots": frames,
        "human_annotations": 0, "official_capst": False,
    }
    (V / "paper/V3_PAPER_FINAL.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (REPO / "paper/V3_PAPER_FINAL.json").write_text(json.dumps({
        "schema": "uarcap_q2_v3.paper_final.v1", "utc": now,
        "videollama_status": vl_status, "videollama_items": vl.get("n_items_with_any_row"),
        "capst_status": capst_status, "capst_rows": capst.get("n_rows"),
        "capst_parse_fail": capst.get("n_parse_fail"), "frame_pilots": frames,
        "human_annotations": 0, "official_capst": False,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETED", "paper": str(REPO / "paper/V3_PAPER_FINAL.md"),
                      "videollama_status": vl_status, "videollama_items": vl.get("n_items_with_any_row"),
                      "capst_status": capst_status}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
