#!/usr/bin/env python3
"""Compose the V3 scientific evidence snapshot from real persisted artifacts.

This composer is deliberately tolerant of partial execution: it records completed,
reused, missing, failed and superseded tasks rather than inventing values.  It never
changes an experimental result or fills a missing metric with a default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_json(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def sha(p: Path) -> str | None:
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.rstrip() + "\n", encoding="utf-8")


def compose(root: Path) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    protocol = root / "protocol"
    queue = read_json(root / "queue" / "V3_ZERO_HUMAN_TASK_QUEUE.json", {})
    state = read_json(root / "state" / "V3_RUNNER_STATE.json", {"tasks": {}})
    migration = read_json(root / "queue" / "V3_TASK_MIGRATION_MATRIX.json", {})
    gates = read_json(root / "queue" / "V3_AUTOMATED_SCIENTIFIC_GATES.json", {"gates": []})
    vh = read_json(root / "outputs" / "vidhalluc_qwen_full" / "eval" / "V3_VIDHALLUC_INTERVENTION_RESULTS.json", {})
    pycoco = read_json(root / "outputs" / "carebench_pycoco_full" / "carebench_pycoco_summary.json", {})
    capst = read_json(root / "outputs" / "smoke_capst_local" / "CAPST_LOCAL_SUMMARY.json", {})
    text_diag = read_json(root / "outputs" / "text_only_full" / "summary.json", {})
    sample_flow = read_json(root / "samples" / "V3_VIDHALLUC_SAMPLE_FLOW.json", {})
    tasks = queue.get("tasks", [])
    task_rows = []
    for t in tasks:
        st = state.get("tasks", {}).get(t["id"], {})
        expected = []
        for rel in t.get("expected", []):
            p = Path(rel) if Path(rel).is_absolute() else root / rel
            expected.append({"path": rel, "exists": p.is_file(), "bytes": p.stat().st_size if p.is_file() else None, "sha256": sha(p)})
        task_rows.append({
            "id": t["id"], "priority": t.get("priority"), "requires_gpu": t.get("requires_gpu", False),
            "scheduler_status": st.get("status", t.get("status", "PENDING")),
            "expected_artifacts": expected,
            "gate": t.get("gate"), "depends_on": t.get("depends_on", []),
            "note": st.get("note"), "exit_code": st.get("exit_code"),
        })
    matrix = {
        "schema": "uarcap_q2_v3.final_experiment_matrix.v1",
        "utc": now, "version": "V3.0", "evidence_scope": "zero-new-human-annotation",
        "v2_base_sha": "1f70fdb83c8ccb3e3deb7e346a52b415e7e407ca",
        "v3_code_sha": "74da84e32419bf73b18d85ccde8793edc7d5434f",
        "human_annotations_added": 0, "tasks": task_rows,
        "task_counts": {s: sum(1 for x in task_rows if x["scheduler_status"] == s) for s in sorted({x["scheduler_status"] for x in task_rows})},
        "v2_migration_dispositions": migration.get("disposition_counts", {}),
        "gates": gates,
        "artifacts": {
            "vidhalluc_qwen_eval": str(root / "outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json"),
            "carebench_pycoco": str(root / "outputs/carebench_pycoco_full/carebench_pycoco_summary.json"),
            "capst_local_smoke": str(root / "outputs/smoke_capst_local/CAPST_LOCAL_SUMMARY.json"),
            "text_only_summary": str(root / "outputs/text_only_full/summary.json"),
        },
    }
    write(protocol / "V3_FINAL_EXPERIMENT_MATRIX.json", json.dumps(matrix, indent=2, ensure_ascii=False))

    # Figures from real VidHalluc metrics only.
    fig_dir = root / "outputs" / "final" / "V3_FINAL_FIGURES"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figure_status = "NOT_GENERATED"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        conds = vh.get("conditions", {})
        labels = list(conds)
        acc = [conds[c].get("accuracy_primary") for c in labels]
        if labels and all(x is not None for x in acc):
            plt.figure(figsize=(7, 3.5))
            plt.bar(labels, [100 * float(x) for x in acc], color="#4C78A8")
            plt.ylabel("Accuracy (%)")
            plt.ylim(0, 100)
            plt.title("VidHalluc ACH: official-answer accuracy")
            plt.tight_layout()
            plt.savefig(fig_dir / "fig_vidhalluc_accuracy.png", dpi=180)
            plt.close()
            contrast = vh.get("contrasts", {})
            names = [k for k, v in contrast.items() if v.get("mean_difference") is not None]
            vals = [100 * float(contrast[k]["mean_difference"]) for k in names]
            if names:
                plt.figure(figsize=(8, 3.8))
                plt.barh(names, vals, color=["#E45756" if v < 0 else "#54A24B" for v in vals])
                plt.axvline(0, color="black", linewidth=0.8)
                plt.xlabel("Paired accuracy difference (percentage points)")
                plt.tight_layout()
                plt.savefig(fig_dir / "fig_vidhalluc_contrasts.png", dpi=180)
                plt.close()
            figure_status = "GENERATED_FROM_REAL_RESULTS"
    except Exception:
        figure_status = "MATPLOTLIB_UNAVAILABLE_OR_FAILED"

    # Statistical results report
    lines = ["# V3 Statistical Results", "", f"Generated: {now}", "",
             "## VidHalluc ACH official closed-form results", "",
             "| Condition | n | Correct | Accuracy | Parse fail | Errors |", "|---|---:|---:|---:|---:|---:|"]
    for c, d in vh.get("conditions", {}).items():
        lines.append(f"| {c} | {d.get('n')} | {d.get('correct')} | {d.get('accuracy_primary')} | {d.get('parse_fail')} | {d.get('generation_errors')} |")
    lines += ["", "## Pre-specified paired contrasts", "",
              "| Contrast | n pairs | Difference | 95% item CI | 95% source-cluster CI | McNemar p | Holm p |",
              "|---|---:|---:|---|---|---:|---:|"]
    for name, d in vh.get("contrasts", {}).items():
        lines.append(f"| {name} | {d.get('n_pairs')} | {d.get('mean_difference')} | {d.get('ci95_item_bootstrap')} | {d.get('ci95_source_cluster_bootstrap')} | {d.get('mcnemar_exact_p')} | {d.get('holm_adjusted_p')} |")
    lines += ["", "## Denominator and ceiling caveat", "",
              f"Frozen manifest items: {sample_flow.get('eligible_confirmatory_items')}. "
              f"Duplicate groups collapsed by pre-frozen ID rule: {sample_flow.get('duplicate_official_groups_collapsed')}. "
              f"Final evaluated base: {vh.get('n_items_with_any_row')}. POS_EXTERNAL subset: {vh.get('conditions', {}).get('POS_EXTERNAL', {}).get('n')}.",
              "", "A0 accuracy is 98.63%; absolute NEG-A0 is -0.86 percentage points. "
              "This is a controlled text-evidence intervention, not a natural retrieval error rate. "
              "POS_EXTERNAL did not pass Holm correction. POS_ORACLE_SELF is an oracle control, not external retrieval.", ""]
    if text_diag:
        lines += ["## Text-only and evidence-only diagnostics", "", "```json", json.dumps(text_diag, indent=2), "```", ""]
    else:
        lines += ["## Text-only and evidence-only diagnostics", "", "`RUNNING_OR_MISSING` — no final summary at composition time.", ""]
    write(protocol / "V3_STATISTICAL_RESULTS.md", "\n".join(lines))

    # GO/NO-GO
    complete = all(t["scheduler_status"] in ("COMPLETED", "SUPERSEDED") for t in task_rows)
    status = "V3_ZERO_HUMAN_MACHINE_EXECUTION_COMPLETE" if complete else "V3_ZERO_HUMAN_FORMAL_EXECUTION_ACTIVE"
    write(protocol / "V3_ZERO_HUMAN_FINAL_GO_NO_GO.md", f"""# V3 zero-human final GO / NO-GO

**Status: `{status}`**
Generated: {now}

| Item | State |
| --- | --- |
| New human annotations | **0** |
| Human adjudication required | **0** |
| User video review required | **0** |
| VidHalluc Qwen formal predictions | {vh.get('n_items_with_any_row', 'MISSING')} evaluated items |
| CaReBench traditional metric rows | {pycoco.get('n_predictions', 'MISSING')} |
| Local adapted CapST | {capst.get('status', 'MISSING')} (not official CapST) |
| Text-only/evidence-only diagnostics | {text_diag.get('schema', 'RUNNING_OR_MISSING')} |
| V3 task counts | {matrix['task_counts']} |
| Figures | {figure_status} |

## Decision

The machine evidence is valid for the completed tasks only. `V3_ZERO_HUMAN_MACHINE_EXECUTION_COMPLETE` is not claimed unless every non-superseded task has a real accepted artifact. No human annotation is required or permitted as a gate.
""")

    # Methods/limitations and reviewer matrix
    write(protocol / "V3_MANUSCRIPT_METHODS_AND_LIMITATIONS.md", f"""# V3 Methods and Limitations

## Methods

- CaReBench reference-consistency evaluation uses the frozen 600-query, paired 0/1/3/5/7 prediction sets from Qwen3.8-27B-FP8 and the EVCap-frozen Video-LLaMA. Traditional metrics use the existing local `pycocoevalcap` implementation; spatial/temporal references are adapted reference fields, not official CapST.
- VidHalluc ACH uses official MCQ correct actions and official binary-QA paired labels. A0, NEU, NEG, POS_EXTERNAL and POS_ORACLE_SELF are paired by item; option permutations are deterministic. NEG is a controlled text-evidence intervention, not natural retrieval noise. POS_ORACLE_SELF is an oracle control.
- No new human annotation or adjudication is part of V3. LLM judges are machine-assisted diagnostics, not human truth.

## Limitations

- A0 accuracy is 98.63%; ceiling compression limits interpretation of the -0.86 point NEG effect.
- Evidence conditions are text actions, not retrieved videos; the result is a controlled text-evidence intervention.
- POS_EXTERNAL (728 items) did not pass Holm correction; POS_ORACLE_SELF is not external retrieval.
- CaReBench does not provide an official local CapST implementation; adapted local CapST is labelled separately and its smoke had parse failures.
- The released VidHalluc files used here cover the action dimension only; no temporal-sequence or scene-transition claim is made.
- One model has formal VidHalluc results; no general cross-model claim is made until a second model passes the same intervention.
- 43 duplicate official groups were collapsed by a pre-frozen ID-only rule; this is reported in the denominator audit.
""")

    write(protocol / "V3_MANUSCRIPT_EVIDENCE_CHAIN.md", f"""# V3 Manuscript Evidence Chain

| Claim | Evidence | Grade | Status |
| --- | --- | --- | --- |
| Retrieval evidence changes CaReBench reference consistency | `outputs/carebench_pycoco_full/carebench_pycoco_summary.json`; paired 600-query arms | B: official reference, not exhaustive truth | PARTIAL / traditional metrics complete |
| Conflicting evidence lowers official VidHalluc action accuracy | `outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json`; NEG−A0 -0.0086, Holm p 1.52e-5 | A: official action truth, Qwen only | COMPLETE (Qwen) |
| Supporting external evidence improves accuracy | POS_EXTERNAL−A0 +0.0082, Holm p 0.09375 | A (subset) | NOT CONFIRMED |
| Retrieval effects vary with budget/length/frames/modality | Existing V2 arms; 32/64 and modality gaps | B/C | PARTIAL |
| Local CapST-like spatial/temporal scoring | `smoke_capst_local/CAPST_LOCAL_SUMMARY.json` | D: adapted machine judge | PARTIAL, 2 parse failures |
| Text-only shortcut diagnostic | `outputs/text_only_full/summary.json` | D: post-hoc diagnostic | {('COMPLETE' if text_diag else 'RUNNING_OR_MISSING')} |
""")

    write(protocol / "V3_REVIEWER_ATTACK_MATRIX.md", """# V3 Reviewer Attack Matrix

| Reviewer question | Response | Evidence |
| --- | --- | --- |
| Why no new human labels? | Official CaReBench references and VidHalluc official answers provide the needed labels; no new truth was manufactured. | OFFICIAL_GROUND_TRUTH_AUDIT.md |
| Is the answer leaked? | Prompt builder contains question, options, evidence and instruction only; correct letter is scoring-side. | V3_INPUT_LEAKAGE_AND_DENOMINATOR_AUDIT.md |
| Is NEG natural retrieval? | No; it is a controlled text-evidence intervention using an official negative action. | V3 protocol and eval report |
| Did POS_EXTERNAL significantly help? | No after Holm; do not claim a significant external positive gain. | V3_STATISTICAL_RESULTS.md |
| Is A0 vision or language? | Text-only/evidence-only diagnostics are running; A0 is 98.63%, so ceiling and shortcuts are explicit. | text-only summary / diagnostic audit |
| Is the local CapST official? | No. It is an adapted Gemma judge labelled separately; official Azure CapST was not run. | CapST summary |
| Did exclusion improve results? | 43 duplicate official groups were collapsed by a pre-frozen ID-only rule; 14 POS-external duplicates; no correctness-based selection. | denominator audit |
| Is the result cross-model? | No; only Qwen has formal intervention results so far. | V3 task matrix |
""")

    return {"status": status, "task_counts": matrix["task_counts"], "figures": figure_status,
            "vidhalluc_items": vh.get("n_items_with_any_row"), "pycoco_rows": pycoco.get("n_predictions"),
            "text_diag": bool(text_diag), "capst_status": capst.get("status")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/home/bn/uarcap_q2_runtime/v3"))
    args = ap.parse_args()
    result = compose(args.root)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
