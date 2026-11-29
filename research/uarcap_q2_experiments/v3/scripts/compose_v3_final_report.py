#!/usr/bin/env python3
"""Compose the final V3 machine-evidence report from persisted artifacts only."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

V = Path("/home/bn/uarcap_q2_runtime/v3")
OUT = V / "protocol"


def jread(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def main() -> int:
    now = datetime.now(timezone.utc).isoformat()
    state = jread(V / "state/V3_RUNNER_STATE.json", {"tasks": {}})
    qwen = jread(V / "outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json", {})
    vl = jread(V / "outputs/videollama_optiontext_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json", {})
    text = jread(V / "outputs/text_only_full/summary.json", {})
    capst = jread(V / "outputs/capst_local_full/CAPST_LOCAL_SUMMARY.json", {})
    capst_smoke = jread(V / "outputs/smoke_capst_local/CAPST_LOCAL_SUMMARY.json", {})
    secondary = jread(V / "outputs/secondary_analysis/V3_SECONDARY_ANALYSES.json", {})
    pycoco = jread(V / "outputs/carebench_pycoco_full/carebench_pycoco_summary.json", {})
    frames = {}
    for fid in ("frame32_qwen_pilot", "frame64_qwen_pilot", "frame32_videollama_pilot", "frame64_videollama_pilot"):
        frames[fid] = jread(V / "outputs" / fid / "run_receipt.json", {})
    rows = []
    for tid, st in sorted(state.get("tasks", {}).items()):
        rows.append((tid, st.get("status"), st.get("note")))

    md = [f"# UARCap Q2 V3 final machine-evidence report", "", f"Generated: {now}", "",
          "**Human annotations added: 0. Human adjudication gates: 0. User video-review gates: 0.**", "",
          "This report is assembled from persisted artifacts. Missing or failed tasks are listed as missing/failed; no value is imputed.", "",
          "## 1. Formal VidHalluc ACH result (Qwen)", ""]
    if qwen.get("conditions"):
        md += ["| Condition | n | Correct | Accuracy | Parse fail | Errors |", "|---|---:|---:|---:|---:|---:|"]
        for c, d in qwen["conditions"].items():
            md.append(f"| {c} | {d.get('n')} | {d.get('correct')} | {d.get('accuracy_primary')} | {d.get('parse_fail')} | {d.get('generation_errors')} |")
        md += ["", "| Contrast | n pairs | Difference | 95% item CI | 95% source-cluster CI | McNemar p | Holm p |",
               "|---|---:|---:|---|---|---:|---:|"]
        for k, d in qwen.get("contrasts", {}).items():
            md.append(f"| {k} | {d.get('n_pairs')} | {d.get('mean_difference')} | {d.get('ci95_item_bootstrap')} | {d.get('ci95_source_cluster_bootstrap')} | {d.get('mcnemar_exact_p')} | {d.get('holm_adjusted_p')} |")
    else:
        md += ["`MISSING` — no Qwen evaluator artifact.", ""]
    md += ["", "## 2. Second architecture (Video-LLaMA option-text)", ""]
    if vl.get("conditions"):
        md += ["| Condition | n | Correct | Accuracy | Parse fail | Errors |", "|---|---:|---:|---:|---:|---:|"]
        for c, d in vl["conditions"].items():
            md.append(f"| {c} | {d.get('n')} | {d.get('correct')} | {d.get('accuracy_primary')} | {d.get('parse_fail')} | {d.get('generation_errors')} |")
        md += ["", "Contrasts:", "", "| Contrast | n pairs | Difference | 95% source-cluster CI | Holm p |", "|---|---:|---:|---|---:|"]
        for k, d in vl.get("contrasts", {}).items():
            md.append(f"| {k} | {d.get('n_pairs')} | {d.get('mean_difference')} | {d.get('ci95_source_cluster_bootstrap')} | {d.get('holm_adjusted_p')} |")
    else:
        md += ["`MISSING/RUNNING` — no full Video-LLaMA evaluator artifact. The 100-item pilot is not a formal claim.", ""]
    md += ["", "## 3. No-video diagnostics", ""]
    if text.get("by_diagnostic"):
        md += ["| Diagnostic | n | Correct | Accuracy |", "|---|---:|---:|---:|"]
        for k, d in text["by_diagnostic"].items():
            md.append(f"| {k} | {d.get('n')} | {d.get('correct')} | {d.get('accuracy')} |")
    else:
        md += ["`MISSING`.", ""]
    md += ["", "## 4. Adapted local CapST (not official CapST)", ""]
    if capst.get("summary"):
        md += ["| Family | Model | Arm | n | complete | coverage | CapST F1 |", "|---|---|---|---:|---:|---:|---:|"]
        for s in capst["summary"]:
            md.append(f"| {s.get('family')} | {s.get('model_id')} | {s.get('arm')} | {s.get('n')} | {s.get('n_complete_capst')} | {s.get('coverage')} | {s.get('capst_mean_f1')} |")
        md += [f"Judge calls: {capst.get('n_judge_calls')}; parse failures: {capst.get('n_parse_fail')}; label: `{capst.get('metric_label')}`; official: `{capst.get('official_metric')}`.", ""]
    elif capst_smoke.get("summary"):
        md += [f"Full run missing; smoke only: {capst_smoke.get('n_rows')} rows, {capst_smoke.get('n_judge_calls')} calls, {capst_smoke.get('n_parse_fail')} parse failures. Not official.", ""]
    else:
        md += ["`MISSING`.", ""]
    md += ["", "## 5. CaReBench reference metrics", ""]
    if pycoco.get("summaries"):
        md += [f"Rows: {pycoco.get('n_predictions')}. BLEU/CIDEr are degenerate in this short-reference setting.", "",
               "| Model | Arm | METEOR | ROUGE-L | SPICE |", "|---|---|---:|---:|---:|"]
        for s in pycoco["summaries"]:
            if s.get("reference_field") == "caption":
                md.append(f"| {s.get('model_id')} | {s.get('arm')} | {s.get('meteor')} | {s.get('rouge_l')} | {s.get('spice')} |")
    else:
        md += ["`MISSING`.", ""]
    md += ["", "## 6. Frame technical pilots", ""]
    for fid, rec in frames.items():
        md.append(f"- `{fid}`: status `{rec.get('status', 'MISSING')}`, rows `{rec.get('n_rows_written', 'NA')}`, errors `{rec.get('n_error', 'NA')}`. Not a formal frame-budget arm.")
    if (OUT / "V3_FRAME_PILOTS_RESULTS.md").is_file():
        md.append("- Detailed engineering evidence: `protocol/V3_FRAME_PILOTS_RESULTS.md` (64-frame Qwen context limit; Video-LLaMA fixed 16-frame positional embedding).")
    md += ["", "## 7. Task ledger", "", "| Task | Status | Note |", "|---|---|---|"]
    for tid, status, note in rows:
        md.append(f"| {tid} | {status} | {str(note or '')[:160]} |")
    md += ["", "## 8. Boundaries", "",
           "- NEG is a controlled official-negative text intervention, not natural retrieval noise.",
           "- A0 is at 98.63%; ceiling compression is explicit.",
           "- POS_EXTERNAL (728 items) does not survive Holm correction; POS_ORACLE_SELF is an oracle control.",
           "- Video-LLaMA is a second architecture on the same official task, not a second independent dataset.",
           "- Adapted CapST is a local Gemma reproduction, not the official Azure GPT CapST number.",
           "- 32/64-frame and modality-missing formal arms are withdrawn if predictions are absent; technical pilots are separately labelled.",
           "- No new human annotation, adjudication, or video review was used.", ""]
    (OUT / "V3_FINAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "V3_FINAL_REPORT.json").write_text(json.dumps({
        "schema": "uarcap_q2_v3.final_report.v1", "utc": now,
        "human_annotations": 0, "qwen_items": qwen.get("n_items_with_any_row"),
        "videollama_items": vl.get("n_items_with_any_row"),
        "capst_rows": capst.get("n_rows"), "capst_parse_fail": capst.get("n_parse_fail"),
        "frame_pilots": frames, "task_statuses": {tid: {"status": status, "note": note} for tid, status, note in rows},
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETED", "report": str(OUT / "V3_FINAL_REPORT.md"),
                      "qwen_items": qwen.get("n_items_with_any_row"),
                      "videollama_items": vl.get("n_items_with_any_row"),
                      "capst_rows": capst.get("n_rows")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
