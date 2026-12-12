"""Staged Milestone Delivery, Prohibited-Asset Safety Audit, Retryable Git Push Queue, & Final Report (Section 23).

Guarantees:
- Never commits or uploads weights (`*.pt`/`*.pth`/`*.bin`/`*.safetensors`), videos (`*.mp4`/`*.avi`/`*.mkv`),
  arrays (`*.npy`/`*.npz`), credentials (`*secret*`/`*token*`/`*credential*`/`*id_rsa*`), unauthorized
  original author source (`*EVCapCode*`), or any single file > 45 MB.
- Emits deterministic `SHA256SUMS.txt` and `DELIVERY_MANIFEST.json` for every milestone (M0..M15).
- Git push failures NEVER abort or crash independent GPU experiments: failed pushes are persisted
  in `GIT_DELIVERY_QUEUE.json` with status `PENDING_RETRY` so the watchdog / next milestone retries cleanly.
"""

from __future__ import annotations

import fnmatch
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from .atomic_io import atomic_write_json, atomic_write_text, load_json, sha256_file, utc_now_iso
from .constants import PROTOCOL_VERSION

DEFAULT_PROHIBITED_PATTERNS = (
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
    "*token*",
    "*id_rsa*",
    "*EVCapCode*",
)

# Frozen scientific method names that legitimately contain "token".  The *token*
# pattern must still flag secret-like file NAMES inside these directories; ONLY the
# exact 6 frozen P5 summary JSON paths are allowlisted (fixes J02, matching Codex 4b564d0).
_PATH_TOKEN_ALLOWLIST = frozenset(
    f"run_summaries/p5__{database}__fixed_mean_token_matched_ctrl/{filename}"
    for database in ("msrvtt_orig", "videoufo_full", "videoufo_100k")
    for filename in ("RUN_RECEIPT.json", "METRICS_SPLITS.json")
)


def audit_delivery_directory_safety(
    delivery_dir: str | Path,
    max_single_file_mb: float = 45.0,
    prohibited_patterns: Sequence[str] = DEFAULT_PROHIBITED_PATTERNS,
) -> dict[str, Any]:
    """Audit every file under `delivery_dir` before any Git add/commit/push."""
    root = Path(delivery_dir)
    if not root.exists():
        return {"safe": False, "n_files_checked": 0, "violations": [{"path": str(root), "reason": "DIR_NOT_FOUND"}]}

    violations: list[dict[str, Any]] = []
    checked = 0
    max_bytes = int(max_single_file_mb * 1024 * 1024)

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        checked += 1
        rel = p.relative_to(root).as_posix()
        name_low = p.name.lower()
        rel_low = rel.lower()

        for pat in prohibited_patterns:
            pat_low = pat.lower()
            if fnmatch.fnmatch(name_low, pat_low):
                violations.append({"path": rel, "reason": f"PROHIBITED_PATTERN:{pat}"})
                break
            if fnmatch.fnmatch(rel_low, pat_low):
                # A frozen scientific method directory may contain "token"; ONLY the
                # exact 6 frozen summary JSON paths are exempt (J02).
                if pat_low == "*token*" and rel in _PATH_TOKEN_ALLOWLIST:
                    continue
                violations.append({"path": rel, "reason": f"PROHIBITED_PATTERN:{pat}"})
                break

        size_b = p.stat().st_size
        if size_b > max_bytes:
            violations.append(
                {
                    "path": rel,
                    "reason": f"EXCEEDS_MAX_FILE_SIZE_MB:{size_b / (1024 * 1024):.2f}>{max_single_file_mb}",
                }
            )

    return {
        "safe": len(violations) == 0,
        "n_files_checked": checked,
        "max_single_file_mb": max_single_file_mb,
        "violations": violations,
    }


def write_sha256sums(directory: str | Path, out_name: str = "SHA256SUMS.txt") -> Path:
    root = Path(directory)
    lines: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != out_name:
            rel = p.relative_to(root).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    return atomic_write_text(root / out_name, "\n".join(lines) + ("\n" if lines else ""))


def _record_git_delivery_status(
    queue_path: str | Path,
    stage_name: str,
    status: str,
    detail: str,
) -> dict[str, Any]:
    qp = Path(queue_path)
    q = load_json(qp) if qp.exists() else {"schema": "uarcap_v3.git_delivery_queue.v1", "entries": {}}
    prev = q["entries"].get(stage_name, {"attempts": 0})
    q["entries"][stage_name] = {
        "stage_name": stage_name,
        "status": status,  # DELIVERED | PENDING_RETRY | SKIPPED_LOCAL_ONLY
        "attempts": int(prev.get("attempts", 0)) + 1,
        "last_utc": utc_now_iso(),
        "detail": detail,
    }
    q["updated_utc"] = utc_now_iso()
    atomic_write_json(qp, q)
    return q


def attempt_resilient_git_push(
    repo_dir: str | Path,
    results_branch: str,
    stage_name: str,
    relative_stage_dir: str,
    queue_path: str | Path,
    max_retries: int = 3,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stage, commit, and push compact milestone bundle without EVER raising on network failures."""
    if dry_run:
        _record_git_delivery_status(queue_path, stage_name, "SKIPPED_LOCAL_ONLY", "dry_run=True")
        return {"pushed": False, "status": "SKIPPED_LOCAL_ONLY", "detail": "dry_run=True"}

    repo = Path(repo_dir)
    norm_stage = relative_stage_dir.replace("\\", "/").strip("/")
    last_err = ""
    committed_files: list[str] = []
    try:
        has_head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).returncode == 0

        if has_head:
            # Fixes J03 (P1): stage ONLY relative_stage_dir and commit with `--only -- <dir>` so
            # pre-staged unrelated files in the repo index are NEVER swept into the delivery commit!
            subprocess.run(
                ["git", "-C", str(repo), "add", "--", norm_stage],
                check=True,
                capture_output=True,
                text=True,
            )
            diff = subprocess.run(
                ["git", "-C", str(repo), "diff", "--cached", "--quiet", "--", norm_stage],
                capture_output=True,
            )
            if diff.returncode != 0:
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(repo),
                        "commit",
                        "--only",
                        "-m",
                        f"uarcap-v3 milestone delivery: {stage_name}",
                        "--",
                        norm_stage,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
        else:
            import os
            import tempfile

            with tempfile.TemporaryDirectory() as td:
                env = dict(os.environ)
                env["GIT_INDEX_FILE"] = str(Path(td) / "delivery.index")
                subprocess.run(
                    ["git", "-C", str(repo), "add", "--", norm_stage],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                staged_ls = subprocess.run(
                    ["git", "-C", str(repo), "ls-files", "--cached"],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=env,
                ).stdout.strip()
                if staged_ls:
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            str(repo),
                            "commit",
                            "-m",
                            f"uarcap-v3 milestone delivery: {stage_name}",
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                        env=env,
                    )

        tree_proc = subprocess.run(
            ["git", "-C", str(repo), "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if tree_proc.returncode == 0:
            committed_files = [ln.strip() for ln in tree_proc.stdout.splitlines() if ln.strip()]
    except subprocess.CalledProcessError as exc:
        last_err = f"git_commit_error:{exc.stderr.strip()}"
        _record_git_delivery_status(queue_path, stage_name, "PENDING_RETRY", last_err)
        return {"pushed": False, "status": "PENDING_RETRY", "detail": last_err}

    for attempt in range(1, max_retries + 1):
        proc = subprocess.run(
            ["git", "-C", str(repo), "push", "-u", "origin", f"HEAD:{results_branch}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            _record_git_delivery_status(queue_path, stage_name, "DELIVERED", f"pushed on attempt {attempt}")
            return {"pushed": True, "status": "DELIVERED", "attempts": attempt, "committed_files": committed_files}
        last_err = proc.stderr.strip()[-400:]

    _record_git_delivery_status(queue_path, stage_name, "PENDING_RETRY", last_err)
    return {"pushed": False, "status": "PENDING_RETRY", "attempts": max_retries, "detail": last_err, "committed_files": committed_files}


def package_milestone_delivery(
    stage_name: str,
    runtime_root: str | Path,
    delivery_root: str | Path,
    dag_state_path: str | Path,
    results_branch: str = "bn/uarcap-v3-results-20261206",
    repo_dir: str | Path | None = None,
    push_to_git: bool = False,
) -> dict[str, Any]:
    """Assemble compact auditable milestone bundle, run safety audit, emit SHA256SUMS, and optionally push."""
    rt = Path(runtime_root)
    stage_dir = Path(delivery_root) / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    # Always snapshot DAG state and preflight receipt
    for src_rel in (
        Path(dag_state_path),
        rt / "preflight" / "PREFLIGHT_RECEIPT.json",
        rt / "reports" / "UNIFIED_STATISTICAL_REPORT.json",
        rt / "reports" / "EVIDENCE_DIAGNOSTICS.json",
    ):
        if src_rel.exists():
            dst = stage_dir / src_rel.name
            shutil.copy2(src_rel, dst)
            copied.append(src_rel.name)

    # Copy compact metrics & receipts from completed eval runs (never large raw arrays/weights)
    runs_dir = rt / "runs"
    if runs_dir.exists():
        metrics_out = stage_dir / "run_summaries"
        for run_sub in sorted(runs_dir.iterdir()):
            if not run_sub.is_dir():
                continue
            for fn in ("RUN_RECEIPT.json", "METRICS_SPLITS.json", "METRICS_VIDHALLUC.json", "QFES_GATE_REPORT.json"):
                fp = run_sub / fn
                if fp.exists():
                    target = metrics_out / run_sub.name / fn
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(fp, target)
                    copied.append(f"run_summaries/{run_sub.name}/{fn}")

    # Copy generated figures if any
    figs_src = rt / "figures"
    if figs_src.exists():
        figs_dst = stage_dir / "figures"
        for fig in sorted(figs_src.glob("*.png")):
            figs_dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fig, figs_dst / fig.name)
            copied.append(f"figures/{fig.name}")

    manifest = {
        "schema": "uarcap_v3.delivery_manifest.v1",
        "protocol_version": PROTOCOL_VERSION,
        "stage_name": stage_name,
        "generated_utc": utc_now_iso(),
        "n_files_collected": len(copied),
        "files": sorted(set(copied)),
    }
    atomic_write_json(stage_dir / "DELIVERY_MANIFEST.json", manifest)
    write_sha256sums(stage_dir)

    safety = audit_delivery_directory_safety(stage_dir)
    if not safety["safe"]:
        raise RuntimeError(f"Delivery safety audit FAILED for {stage_name}: {safety['violations']}")

    queue_path = rt / "GIT_DELIVERY_QUEUE.json"
    push_res = {"pushed": False, "status": "SKIPPED_LOCAL_ONLY"}
    if push_to_git and repo_dir is not None:
        rel_stage = Path(stage_dir).resolve().relative_to(Path(repo_dir).resolve()).as_posix()
        push_res = attempt_resilient_git_push(
            repo_dir=repo_dir,
            results_branch=results_branch,
            stage_name=stage_name,
            relative_stage_dir=rel_stage,
            queue_path=queue_path,
            dry_run=False,
        )
    else:
        _record_git_delivery_status(queue_path, stage_name, "SKIPPED_LOCAL_ONLY", "push_to_git=False")

    return {
        "stage_name": stage_name,
        "stage_dir": str(stage_dir),
        "safety_audit": safety,
        "manifest": manifest,
        "git_push": push_res,
    }


def generate_final_summary_markdown(
    dag_state: Mapping[str, Any],
    stats_report: Mapping[str, Any] | None,
    capacity_report: Mapping[str, Any] | None,
    out_md_path: str | Path,
) -> Path:
    """Generate honest terminal scientific summary separating verified, negative, and blocked branches."""
    summary = dag_state.get("summary", {})
    counts = summary.get("state_counts", {})
    lines = [
        "# UARCap V3.0 Unattended Research — Final Scientific Execution Summary",
        "",
        f"- **Protocol Version**: `{PROTOCOL_VERSION}`",
        f"- **Generated (UTC)**: `{utc_now_iso()}`",
        f"- **DAG Terminal Verdict**: `{summary.get('verdict', dag_state.get('dag_status', 'UNKNOWN'))}`",
        f"- **Actual GPU Hours Executed**: `{summary.get('actual_gpu_hours_total', 0.0):.3f} h`",
        "",
        "## 1. Task State Accounting (9-State Honest Reporting)",
        "",
        "| State | Count |",
        "|---|---:|",
    ]
    for st in sorted(counts):
        lines.append(f"| `{st}` | {counts[st]} |")

    lines.extend(
        [
            "",
            "## 2. Scientific Gate & Asset Block Isolation",
            f"- **Scientifically Blocked (`SCIENTIFIC_FAIL`)**: `{len(summary.get('scientific_fail_ids', []))}` tasks",
            f"- **Missing Server Assets (`BLOCKED_BY_ASSET`)**: `{len(summary.get('blocked_asset_ids', []))}` tasks",
            f"- **Downstream Dependency Blocked (`BLOCKED_BY_DEPENDENCY`)**: `{len(summary.get('blocked_dep_ids', []))}` tasks",
            f"- **Engineering Failures (`FAILED`)**: `{len(summary.get('failed_task_ids', []))}` tasks",
            "",
        ]
    )

    if stats_report:
        lines.append("## 3. Unified Statistical Protocol Summary")
        lines.append(f"- Evaluated Split: `{stats_report.get('split_evaluated', 'test2990')}`")
        lines.append(f"- Runs Collected: MSR-VTT=`{stats_report.get('n_msrvtt_runs_collected', 0)}`, MSVD=`{stats_report.get('n_msvd_runs_collected', 0)}`, VidHalluc=`{stats_report.get('n_vidhalluc_runs_collected', 0)}`")
        lines.append(f"- Confirmatory Family Size: `{stats_report.get('confirmatory_family_size', 0)}`")
        lines.append(f"- Exploratory Family Size: `{stats_report.get('exploratory_family_size', 0)}`")
        lines.append(f"- Multiple Testing Control: `{stats_report.get('multiple_testing_control')}`")
        conf = stats_report.get("confirmatory_results", {})
        if conf:
            lines.extend(["", "| Confirmatory Hypothesis | Mean Diff (CIDEr x100) | 95% CI | Raw p | Holm p | Reject |", "|---|---:|---|---:|---:|:---:|"])
            for hk, hv in sorted(conf.items()):
                lines.append(
                    f"| `{hk}` | `{hv.get('mean_diff', 'N/A')}` | `[{hv.get('ci95_low', 'N/A')}, {hv.get('ci95_high', 'N/A')}]` | "
                    f"`{hv.get('raw_p', hv.get('p_two_sided', 'N/A'))}` | `{hv.get('adjusted_p_holm', 'N/A')}` | `{hv.get('reject_at_alpha', 'N/A')}` |"
                )
        obs = stats_report.get("observational_stratified_analyses", {})
        if obs:
            lines.append("")
            lines.append("### Observational Stratified Analyses (Downgraded — Excluded from Controlled Claims)")
            for ok, ov in sorted(obs.items()):
                lines.append(f"- `{ok}` (`{ov.get('interpretation_level')}`): `{ov.get('state_cider_x100')}`")
        p9 = stats_report.get("p9_vidhalluc_summary", {})
        if p9:
            lines.append("")
            lines.append("### P9 VidHalluc Ground-Truth ACH-MCQ Summary (Cross-Task Generalization Only)")
            for pk, pv in sorted(p9.items()):
                lines.append(f"- `{pk}`: `overall_accuracy={pv.get('overall_accuracy')}` (`n={pv.get('n_scored')}`)")
        lines.append("")

    if capacity_report:
        cs = capacity_report.get("capacity_summary", {})
        lines.append("## 4. Capacity Accounting")
        lines.append(f"- Theoretical Total Capacity: `{cs.get('total_theoretical_est_gpu_hours', 0.0)} h`")
        lines.append(f"- QFES-Independent Capacity: `{cs.get('qfes_independent_est_gpu_hours', 0.0)} h`")
        lines.append("")

    lines.extend(
        [
            "## 5. Mandatory Scientific Interpretation Disclaimers",
            "- **Not Factuality**: CIDEr, BLEU-1..4, METEOR, ROUGE-L, SPICE, X-CLIP similarity, and lexical adoption do NOT measure factual correctness.",
            "- **Split Integrity**: `dev300` was used exclusively for method/threshold freezing; `test2690` is a holdout relative to V3.0 tuning (not an untouched historical benchmark).",
            "- **Adaptive Oracle**: Any Oracle budget curve is strictly an offline analytical upper bound, never a deployable method.",
            "- **Cross-Task P9**: VidHalluc ACH-MCQ evaluates ground-truth action-conflict labels on representative VLMs as cross-task generalization, not direct EVCap captioning factuality.",
            "",
        ]
    )
    return atomic_write_text(out_md_path, "\n".join(lines))
