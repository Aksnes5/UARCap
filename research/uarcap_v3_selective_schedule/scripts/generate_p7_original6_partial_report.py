#!/usr/bin/env python3
"""Honest Staged P7 MSVD 6-Original-Baseline Report & External-Validation Isolation Guard (Sections 4.3 & 6).

Guarantees:
- Collects ONLY the 6 authorized MSVD Original baselines (`msvd_orig` k=1,3,5 & `videoufo_full` k=1,3,5).
- Explicitly records `milestone__M10_P7_MSVD_14 = DEFERRED_NOT_COMPLETE` (NEVER forges M10 complete!).
- Separates aggregate summary scores from per-sample test670 predictions so future method development
  cannot silently leak or tune on MSVD test670.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from uarcap_qfes.atomic_io import atomic_write_json, atomic_write_text, load_json, sha256_file, utc_now_iso

AUTHORIZED_P7_ORIGINAL_6: tuple[str, ...] = (
    "p7__msvd_orig__original__k1",
    "p7__msvd_orig__original__k3",
    "p7__msvd_orig__original__k5",
    "p7__videoufo_full__original__k1",
    "p7__videoufo_full__original__k3",
    "p7__videoufo_full__original__k5",
)

DEFERRED_P7_QFES_8: tuple[str, ...] = (
    "p7__msvd_orig__f5_qfes_joint__k3",
    "p7__msvd_orig__f2a_random_span_seedA__k3",
    "p7__msvd_orig__f5_qfes_joint__k5",
    "p7__msvd_orig__f2a_random_span_seedA__k5",
    "p7__videoufo_full__f5_qfes_joint__k3",
    "p7__videoufo_full__f2a_random_span_seedA__k3",
    "p7__videoufo_full__f5_qfes_joint__k5",
    "p7__videoufo_full__f2a_random_span_seedA__k5",
)


def generate_p7_original6_partial_report(
    *,
    runtime_root: Path,
    out_dir: Path | None = None,
    historical_msvd_tuning_exposure: str = "UNKNOWN_MUST_VERIFY_PRIOR_LOGS",
) -> dict[str, Any]:
    rt = Path(runtime_root)
    target_dir = Path(out_dir) if out_dir is not None else (rt / "reports")
    target_dir.mkdir(parents=True, exist_ok=True)

    dag_p = rt / "TASK_DAG_LIVE.json"
    dag = load_json(dag_p) if dag_p.is_file() else {"tasks": []}
    by_id = {str(t["task_id"]): t for t in dag.get("tasks", [])}

    rows: list[dict[str, Any]] = []
    n_completed = 0
    for tid in AUTHORIZED_P7_ORIGINAL_6:
        t = by_id.get(tid, {})
        run_dir = rt / "runs" / tid
        ms_p = run_dir / "METRICS_SPLITS.json"
        rec_p = run_dir / "RUN_RECEIPT.json"
        metrics_doc = load_json(ms_p) if ms_p.is_file() else {}
        sp670 = (metrics_doc.get("splits") or {}).get("test670", {})
        cider = sp670.get("CIDEr_x100")
        completed = (t.get("state") in {"COMPLETE_VERIFIED", "SKIPPED_VALIDATED"}) and (cider is not None)
        if completed:
            n_completed += 1
        # Strictly aggregate metrics ONLY — NEVER copy per-sample predictions into summary report!
        rows.append(
            {
                "task_id": tid,
                "dag_state": t.get("state", "UNKNOWN"),
                "completed_with_verified_metric": completed,
                "n_queries": sp670.get("n_queries"),
                "CIDEr_x100": cider,
                "Bleu_4": sp670.get("Bleu_4"),
                "METEOR": sp670.get("METEOR"),
                "ROUGE_L": sp670.get("ROUGE_L"),
                "metrics_sha256": sha256_file(ms_p) if ms_p.is_file() else None,
                "receipt_sha256": sha256_file(rec_p) if rec_p.is_file() else None,
                "per_sample_predictions_withheld_for_isolation": True,
            }
        )

    m10_state = (by_id.get("milestone__M10_P7_MSVD_14") or {}).get("state", "PENDING")
    if m10_state == "COMPLETE_VERIFIED":
        raise RuntimeError(
            "INTEGRITY_VIOLATION: milestone__M10_P7_MSVD_14 is marked COMPLETE_VERIFIED even though 8 P7 QFES/F2A tasks are deferred!"
        )

    isolation_policy = {
        "schema": "uarcap_v3.msvd_external_validation_isolation.v1",
        "generated_utc": utc_now_iso(),
        "dataset": "MSVD test670",
        "purpose_of_6_original_baselines": "Fixed external-validation reference anchors ONLY.",
        "prohibited_actions": [
            "Do NOT inspect per-sample MSVD test670 errors to design or tune new candidate methods.",
            "Do NOT select hyperparameters or architecture variants on MSVD test670.",
            "Do NOT claim MSVD is untouched if historical training/checkpoint selection already exposed test670 labels.",
        ],
        "historical_msvd_tuning_exposure_status": historical_msvd_tuning_exposure,
        "checkpoint_audit_note": "Original EVCap MSVD checkpoint (`train_evcap_top3_..._msvd.pt`) was trained on MSVD train split at k=3; record any prior val/test exposure transparently before claiming zero-touch external generalization.",
        "per_sample_prediction_access": "RESTRICTED_SEPARATE_RUN_DIR_ONLY",
    }
    atomic_write_json(target_dir / "MSVD_EXTERNAL_VAL_ISOLATION_POLICY.json", isolation_policy)

    report = {
        "schema": "uarcap_v3.p7_msvd_original6_partial_delivery.v1",
        "generated_utc": utc_now_iso(),
        "stage_label": "P7_MSVD_ORIGINAL_6_PARTIAL_ONLY",
        "m10_full_14_status": "DEFERRED_NOT_COMPLETE",
        "m10_dag_state": m10_state,
        "authorized_count": len(AUTHORIZED_P7_ORIGINAL_6),
        "completed_authorized_count": n_completed,
        "all_6_authorized_complete": n_completed == len(AUTHORIZED_P7_ORIGINAL_6),
        "deferred_p7_task_ids": list(DEFERRED_P7_QFES_8),
        "rows": rows,
        "isolation_policy_file": str(target_dir / "MSVD_EXTERNAL_VAL_ISOLATION_POLICY.json"),
    }
    atomic_write_json(target_dir / "P7_MSVD_ORIGINAL_6_PARTIAL_DELIVERY.json", report)

    md_lines = [
        "# P7 MSVD 六组 Original 基线阶段性交付报告（非完整 M10）",
        "",
        f"- 生成时间 (UTC): `{report['generated_utc']}`",
        f"- 阶段状态: `{report['stage_label']}`（已完成 `{n_completed}/{len(AUTHORIZED_P7_ORIGINAL_6)}`）",
        f"- 原 `milestone__M10_P7_MSVD_14` 状态: **`DEFERRED_NOT_COMPLETE`**（DAG 状态 `{m10_state}`；8 项 QFES/F2A 已主动暂缓，绝不伪造 M10 完成）",
        "",
        "| Task ID | DAG State | N | CIDEr ×100 | BLEU-4 | METEOR | ROUGE-L |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['task_id']}` | `{r['dag_state']}` | `{r['n_queries']}` | `{r['CIDEr_x100']}` | `{r['Bleu_4']}` | `{r['METEOR']}` | `{r['ROUGE_L']}` |"
        )
    md_lines.extend(
        [
            "",
            "## MSVD 外部验证防污染隔离声明",
            "- 本报告仅汇总整体指标，不包含 `test670` 逐样本预测文本，避免后续新方法开发阶段间接调参污染外部验证集。",
            f"- 历史暴露状态登记：`{historical_msvd_tuning_exposure}`；如历史研究曾使用 MSVD 测试标签进行方法选择，必须如实记录并为新方法寻找额外未接触外部验证集。",
            "",
        ]
    )
    atomic_write_text(target_dir / "P7_MSVD_ORIGINAL_6_PARTIAL_DELIVERY.md", "\n".join(md_lines))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate honest P7 MSVD 6-Original partial delivery report.")
    ap.add_argument("--runtime-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    rep = generate_p7_original6_partial_report(runtime_root=args.runtime_root, out_dir=args.out_dir)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
