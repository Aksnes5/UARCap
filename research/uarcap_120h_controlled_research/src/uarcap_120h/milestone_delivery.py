"""Staged Milestone Delivery & Safe Git Packaging (Section 16).

Every completed scientific milestone packages:
- RESULTS_TABLE.json (test2990, dev300, test2690 metrics side-by-side)
- Run receipts & SHA256SUMS.txt
- Actual GPU/CPU elapsed time accounting
- Unified statistical analysis JSON + publication figures
- Stage summary markdown + DELIVERY_STATUS.json

Strictly blocks prohibited upload artifacts: model weights (*.pt, *.pth, *.bin, *.safetensors),
video corpora (*.mp4, *.avi), dense embeddings (*.npy, *.npz), unauthorized original author
source code (EVCapCode/), and secrets/credentials.
"""

from __future__ import annotations

import fnmatch
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

from .atomic_io import atomic_write_json, atomic_write_text, load_json, sha256_file, utc_now_iso
from .constants import PROTOCOL_VERSION
from .figures import (
    plot_p3_nested_chain_stability,
    plot_rq1_scaling_curves,
    plot_rq2_ranking_budget_interaction,
    plot_rq3_fine_grained_filtering,
)

PROHIBITED_PATTERNS = (
    "*.pt",
    "*.pth",
    "*.bin",
    "*.safetensors",
    "*.mp4",
    "*.avi",
    "*.mkv",
    "*.npy",
    "*.npz",
    "*secret*",
    "*credential*",
    "*id_rsa*",
    "*EVCapCode*",
)


def audit_delivery_directory_safety(delivery_dir: str | Path) -> dict[str, Any]:
    """Ensure zero prohibited binaries, weights, videos, credentials, or author code exist in delivery dir."""
    root = Path(delivery_dir)
    violations: list[str] = []
    files_checked = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        files_checked += 1
        rel = p.relative_to(root).as_posix()
        for pat in PROHIBITED_PATTERNS:
            if fnmatch.fnmatch(p.name, pat) or fnmatch.fnmatch(rel, pat):
                violations.append(f"{rel} (matched {pat})")
                break
    return {
        "safe": len(violations) == 0,
        "files_checked": files_checked,
        "violations": violations,
    }


def package_milestone_delivery(
    stage_name: str,
    dag_state: Mapping[str, Any],
    results_table_by_split: Mapping[str, Mapping[str, Mapping[str, float]]],
    stats_report: Mapping[str, Any] | None,
    diagnostics_report: Mapping[str, Any] | None,
    receipt_paths: Sequence[str | Path],
    delivery_root: str | Path,
) -> dict[str, Any]:
    """Atomically write a complete, self-contained milestone delivery package."""
    root = Path(delivery_root)
    stage_dir = root / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir = stage_dir / "receipts"
    figs_dir = stage_dir / "figures"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    atomic_write_json(stage_dir / "RESULTS_TABLE.json", results_table_by_split)
    atomic_write_json(stage_dir / "DAG_SNAPSHOT.json", dag_state)
    if stats_report is not None:
        atomic_write_json(stage_dir / "STATISTICAL_ANALYSIS.json", stats_report)
    if diagnostics_report is not None:
        atomic_write_json(stage_dir / "EVIDENCE_DIAGNOSTICS.json", diagnostics_report)

    copied_receipts: list[str] = []
    for rp in receipt_paths:
        p = Path(rp)
        if p.exists() and p.is_file():
            dst = receipts_dir / p.name
            shutil.copy2(p, dst)
            copied_receipts.append(dst.name)

    # Generate figures for primary split (test2690 if present else test2990)
    primary_split = "test2690" if results_table_by_split.get("test2690") else "test2990"
    table_primary = results_table_by_split.get(primary_split, {})
    generated_figs: list[str] = []
    for fname, fn in [
        ("fig_rq1_scaling.png", plot_rq1_scaling_curves),
        ("fig_rq2_ranking_budget.png", plot_rq2_ranking_budget_interaction),
        ("fig_rq3_fine_grained.png", plot_rq3_fine_grained_filtering),
        ("fig_p3_nested_stability.png", plot_p3_nested_chain_stability),
    ]:
        out_p = fn(table_primary, figs_dir / fname, split_label=primary_split)
        if out_p is not None:
            generated_figs.append(out_p.name)

    summary = dag_state.get("summary", {})
    md_lines = [
        f"# UARCap 120h Milestone Delivery: {stage_name}",
        "",
        f"- **Generated UTC**: {utc_now_iso()}",
        f"- **Protocol Version**: {PROTOCOL_VERSION}",
        f"- **DAG Verdict**: `{summary.get('verdict', dag_state.get('dag_status', 'UNKNOWN'))}`",
        f"- **Actual GPU Hours Accumulated**: `{summary.get('actual_gpu_hours_total', 0.0)}` h",
        f"- **Actual CPU Hours Accumulated**: `{summary.get('actual_cpu_hours_total', 0.0)}` h",
        f"- **State Counts**: `{summary.get('state_counts', {})}`",
        f"- **Figures Generated**: `{generated_figs}`",
        f"- **Receipts Archived**: `{len(copied_receipts)}`",
        "",
        "## CIDEr Summary (Primary Split)",
        "",
        "| Task ID | CIDEr (x100) | Bleu_4 | METEOR | ROUGE_L |",
        "|---|---:|---:|---:|---:|",
    ]
    for tid in sorted(table_primary):
        m = table_primary[tid]
        md_lines.append(
            f"| `{tid}` | {m.get('CIDEr', 0.0):.3f} | {m.get('Bleu_4', 0.0):.3f} | {m.get('METEOR', 0.0):.3f} | {m.get('ROUGE_L', 0.0):.3f} |"
        )
    atomic_write_text(stage_dir / "STAGE_SUMMARY.md", "\n".join(md_lines) + "\n")

    # Safety audit before SHA256 ledger
    safety = audit_delivery_directory_safety(stage_dir)
    if not safety["safe"]:
        raise RuntimeError(f"DELIVERY_SAFETY_VIOLATION in {stage_dir}: {safety['violations']}")

    # Generate SHA256SUMS.txt
    sha_lines: list[str] = []
    for p in sorted(stage_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(stage_dir).as_posix()
            sha_lines.append(f"{sha256_file(p)}  {rel}")
    atomic_write_text(stage_dir / "SHA256SUMS.txt", "\n".join(sha_lines) + "\n")

    delivery_status = {
        "schema": "uarcap_120h.delivery_status.v1",
        "stage_name": stage_name,
        "delivered_utc": utc_now_iso(),
        "stage_dir": str(stage_dir),
        "safety_audit": safety,
        "n_files_hashed": len(sha_lines),
        "figures": generated_figs,
        "dag_verdict": summary.get("verdict", dag_state.get("dag_status")),
        "git_push_status": "PENDING_SCRIPT_PUSH",
    }
    atomic_write_json(stage_dir / "DELIVERY_STATUS.json", delivery_status)
    atomic_write_json(root / "DELIVERY_STATUS.json", delivery_status)
    return delivery_status
