#!/usr/bin/env python3
"""15-Minute Deterministic Sanitized Status Aggregator & Git Auto-Delivery (Section 14).

- Runs purely in Python (zero LLM Token consumption, does not require Agent online).
- Strictly separates effective GPU compute, retry/failure time, model load, CPU analysis,
  and GPU wait time.
- Computes content SHA256 of the sanitized status snapshot and SKIPS creating duplicate
  Git commits whenever no substantive state change has occurred!
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_V2_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _V2_ROOT.parents[1]
for _p in (str(_V2_ROOT / "src"), str(_REPO_ROOT / "research" / "uarcap_next_method" / "src")):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.atomic_io import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    load_json,
    sha256_json,
    utc_now_iso,
)


def build_sanitized_v2_status_snapshot(runtime_dir: Path) -> dict[str, Any]:
    state = load_json(runtime_dir / "V2_DAG_STATE.json") if (runtime_dir / "V2_DAG_STATE.json").is_file() else {"tasks": {}}
    hb = load_json(runtime_dir / "V2_HEARTBEAT.json") if (runtime_dir / "V2_HEARTBEAT.json").is_file() else {}
    wd = load_json(runtime_dir / "V2_WATCHDOG_LATEST.json") if (runtime_dir / "V2_WATCHDOG_LATEST.json").is_file() else {}
    hold = load_json(runtime_dir / "V2_RESEARCH_HOLD.json") if (runtime_dir / "V2_RESEARCH_HOLD.json").is_file() else {}

    tasks = state.get("tasks", {})
    counts: dict[str, int] = {}
    est_rem_h = 0.0
    rows = []
    for tid, t in sorted(tasks.items(), key=lambda kv: kv[1].get("order_index", 0)):
        st = t.get("state", "UNKNOWN")
        counts[st] = counts.get(st, 0) + 1
        if st in {"PENDING", "RUNNING"}:
            est_rem_h += float(t.get("est_gpu_hours", 0.0)) * float(state.get("throughput_scale_factor", 1.0))
        rows.append(
            {
                "task_id": tid,
                "route": t.get("route"),
                "state": st,
                "scientific_outcome": t.get("scientific_outcome"),
                "effective_gpu_hours": t.get("effective_gpu_hours", 0.0),
                "retry_gpu_hours": t.get("retry_gpu_hours", 0.0),
                "error_signature": t.get("last_error_sig"),
            }
        )

    core_payload = {
        "current_task_id": hb.get("task_id"),
        "current_status": hb.get("status"),
        "progress_done": hb.get("progress_done", 0),
        "progress_total": hb.get("progress_total", 0),
        "train_step": hb.get("train_step", 0),
        "hold_status": hold.get("hold_status"),
        "timing_breakdown_hours": state.get("timing_breakdown_hours", {}),
        "max_effective_gpu_hours": state.get("max_effective_gpu_hours", 36.0),
        "estimated_remaining_gpu_hours": round(est_rem_h, 3),
        "task_state_counts": dict(sorted(counts.items())),
        "watchdog_action": wd.get("recommended_action"),
        "watchdog_reason": wd.get("reason"),
        "tasks": rows,
    }
    return {
        "schema_version": "uarcap_v2_live_status_v1",
        "generated_at_utc": utc_now_iso(),
        "substantive_state_sha256": sha256_json(core_payload),
        **core_payload,
    }


def deliver_status_if_changed(
    runtime_dir: Path,
    *,
    min_interval_sec: float = 900.0,
    git_push_branch: str | None = None,
    git_repo_dir: Path | None = None,
) -> dict[str, Any]:
    tracker_p = runtime_dir / "V2_STATUS_DELIVERY_TRACKER.json"
    prev = load_json(tracker_p) if tracker_p.is_file() else {}
    now_ep = time.time()
    if (now_ep - float(prev.get("last_attempt_epoch", 0.0))) < min_interval_sec:
        return {"action": "SKIPPED_INTERVAL_NOT_ELAPSED"}

    snap = build_sanitized_v2_status_snapshot(runtime_dir)
    if snap["substantive_state_sha256"] == prev.get("last_delivered_sha256"):
        atomic_write_json(tracker_p, {**prev, "last_attempt_epoch": now_ep})
        return {"action": "SKIPPED_NO_SUBSTANTIVE_CHANGE", "sha256": snap["substantive_state_sha256"]}

    out_dir = runtime_dir / "status_delivery"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "V2_LIVE_STATUS.json", snap)

    tb = snap["timing_breakdown_hours"]
    md = [
        "# UARCap Next-Method V2 Live Status",
        f"- Updated (UTC): `{snap['generated_at_utc']}`",
        f"- Current Task: `{snap['current_task_id']}` (`{snap['current_status']}` {snap['progress_done']}/{snap['progress_total']}, step={snap['train_step']})",
        f"- Hold Status: `{snap['hold_status']}` | Watchdog: `{snap['watchdog_action']}`",
        f"- Effective GPU Compute: `{tb.get('effective_gpu_compute_hours', 0.0)}h` / `{snap['max_effective_gpu_hours']}h` (Est Remaining: `{snap['estimated_remaining_gpu_hours']}h`)",
        f"- Segregated Non-Effective Time: retry=`{tb.get('technical_failure_retry_hours', 0.0)}h`, load=`{tb.get('model_load_hours', 0.0)}h`, cpu=`{tb.get('cpu_analysis_hours', 0.0)}h`, wait=`{tb.get('gpu_wait_hours', 0.0)}h`",
        "",
        "| Task | Route | State | Outcome | Eff GPU h | Retry h |",
        "|---|---|---|---|---:|---:|",
    ]
    for r in snap["tasks"]:
        md.append(f"| `{r['task_id']}` | {r['route']} | `{r['state']}` | `{r['scientific_outcome']}` | {r['effective_gpu_hours']} | {r['retry_gpu_hours']} |")
    atomic_write_text(out_dir / "V2_LIVE_STATUS.md", "\n".join(md) + "\n")

    pushed = False
    if git_push_branch and git_repo_dir and git_repo_dir.is_dir():
        dest = git_repo_dir / "research" / "uarcap_v2_live_status"
        dest.mkdir(parents=True, exist_ok=True)
        atomic_write_json(dest / "V2_LIVE_STATUS.json", snap)
        atomic_write_text(dest / "V2_LIVE_STATUS.md", "\n".join(md) + "\n")
        subprocess.run(["git", "-C", str(git_repo_dir), "add", "research/uarcap_v2_live_status"], check=False)
        c_res = subprocess.run(
            ["git", "-C", str(git_repo_dir), "commit", "-m", f"status(v2): update live status {snap['substantive_state_sha256'][:8]}"],
            capture_output=True, text=True,
        )
        if c_res.returncode == 0:
            p_res = subprocess.run(["git", "-C", str(git_repo_dir), "push", "origin", git_push_branch], capture_output=True, text=True)
            pushed = p_res.returncode == 0

    atomic_write_json(
        tracker_p,
        {
            "last_attempt_epoch": now_ep,
            "last_delivered_utc": utc_now_iso(),
            "last_delivered_sha256": snap["substantive_state_sha256"],
            "git_pushed": pushed,
        },
    )
    return {"action": "DELIVERED", "sha256": snap["substantive_state_sha256"], "git_pushed": pushed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="15-min sanitized V2 status auto-delivery.")
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--min-interval-sec", type=float, default=900.0)
    parser.add_argument("--git-push-branch", type=str, default=None)
    parser.add_argument("--git-repo-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    res = deliver_status_if_changed(
        args.runtime_dir,
        min_interval_sec=args.min_interval_sec,
        git_push_branch=args.git_push_branch,
        git_repo_dir=args.git_repo_dir,
    )
    print(f"[V2_STATUS_DELIVERY] {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
