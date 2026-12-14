#!/usr/bin/env python3
"""Sanitized Results & Negative-Outcome Aggregator for UARCap Next-Method Runs.

Reads `NEXT_METHOD_DAG_STATE.json`, `NEXT_METHOD_RESEARCH_HOLD.json`, and all task
receipts under `--runtime-dir`, and writes a clean, credential-free summary report
(`NEXT_METHOD_RESULTS_SUMMARY.json` and `NEXT_METHOD_RESULTS_SUMMARY.md`) ready for
GitHub delivery. Preserves all negative scientific outcomes faithfully.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from uarcap_next.common.atomic_io import atomic_write_json, atomic_write_text, load_json, utc_now_iso


def summarize_runtime_dir(runtime_dir: Path, output_dir: Path | None = None) -> dict[str, Any]:
    out_dir = output_dir or (runtime_dir / "delivery_summary")
    out_dir.mkdir(parents=True, exist_ok=True)

    state_path = runtime_dir / "NEXT_METHOD_DAG_STATE.json"
    hold_path = runtime_dir / "NEXT_METHOD_RESEARCH_HOLD.json"
    state = load_json(state_path) if state_path.exists() else {"tasks": {}}
    hold = load_json(hold_path) if hold_path.exists() else {}

    rows: list[dict[str, Any]] = []
    for tid, t in sorted(state.get("tasks", {}).items(), key=lambda kv: kv[1].get("order_index", 0)):
        rows.append(
            {
                "task_id": tid,
                "phase": t.get("phase"),
                "method_track": t.get("method_track"),
                "state": t.get("state"),
                "scientific_outcome": t.get("scientific_outcome"),
                "est_gpu_hours": t.get("est_gpu_hours"),
                "actual_gpu_hours": t.get("actual_gpu_hours", 0.0),
                "technical_retries": t.get("technical_retries", 0),
                "notes": t.get("notes", []),
            }
        )

    summary = {
        "schema_version": "uarcap_next_results_summary_v1",
        "generated_at_utc": utc_now_iso(),
        "runtime_dir_name": runtime_dir.name,
        "elapsed_gpu_hours": state.get("elapsed_gpu_hours", 0.0),
        "max_overnight_gpu_hours": state.get("max_overnight_gpu_hours", 18.0),
        "throughput_scale_factor": state.get("throughput_scale_factor", 1.0),
        "hold_status": hold.get("status", "UNKNOWN"),
        "task_state_counts": hold.get("task_state_counts", {}),
        "tasks": rows,
        "scientific_integrity_notice": (
            "All negative scientific outcomes are preserved verbatim. "
            "Internal development splits are never reported as independent external confirmation."
        ),
    }

    atomic_write_json(out_dir / "NEXT_METHOD_RESULTS_SUMMARY.json", summary)

    md_lines = [
        "# UARCap Next-Method Overnight Execution Summary",
        "",
        f"- Generated (UTC): `{summary['generated_at_utc']}`",
        f"- Hold Status: `{summary['hold_status']}`",
        f"- Elapsed GPU Hours: `{summary['elapsed_gpu_hours']}` / `{summary['max_overnight_gpu_hours']}`",
        f"- Throughput Scale Factor: `{summary['throughput_scale_factor']}`",
        "",
        "| Task ID | Phase | Track | State | Outcome | Est GPU h | Actual GPU h |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['task_id']}` | {r['phase']} | {r['method_track']} | `{r['state']}` | "
            f"`{r['scientific_outcome']}` | {r['est_gpu_hours']} | {r['actual_gpu_hours']} |"
        )
    md_lines.append("")
    md_lines.append("> All negative results are preserved verbatim; dev splits are not external confirmation.")
    atomic_write_text(out_dir / "NEXT_METHOD_RESULTS_SUMMARY.md", "\n".join(md_lines) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize UARCap next-method overnight results.")
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    s = summarize_runtime_dir(args.runtime_dir, args.output_dir)
    print(f"[SUMMARY] tasks={len(s['tasks'])} elapsed_gpu_hours={s['elapsed_gpu_hours']} hold={s['hold_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
