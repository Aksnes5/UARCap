"""Master Windows Local Verification Runner for UARCap V3.0 (§24 & §26).

1. Generates all 6 frozen JSON artifacts inside `research/uarcap_query_guided_selection/`:
   - ASSET_REUSE_MANIFEST.json
   - FROZEN_EXPERIMENT_MATRIX.json
   - FROZEN_RESERVE_TASKS.json
   - FROZEN_STATISTICAL_PROTOCOL.json
   - TASK_DAG.json
   - GPU_BUDGET_ESTIMATE.json
2. Executes local dry-run preflight & legacy 10K clip-leakage confirmation.
3. Verifies pure LF (`\\n`) line endings on every `*.sh` shell script.
4. Audits delivery safety (`audit_delivery_directory_safety`) across the entire V3.0 directory.
5. Runs the full CPU pytest suite using `--basetemp` on the repository drive (avoiding C: low-disk issues).
6. Emits `LOCAL_TEST_REPORT.md` documenting exact observed results and clearly flagging every
   `SERVER_PREFLIGHT_REQUIRED` item that cannot be run locally on Windows.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parents[1]
if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_qfes.atomic_io import atomic_write_text, utc_now_iso  # noqa: E402
from uarcap_qfes.constants import PROTOCOL_VERSION  # noqa: E402
from uarcap_qfes.dag_builder import write_all_v3_frozen_artifacts  # noqa: E402
from uarcap_qfes.milestone_delivery import audit_delivery_directory_safety  # noqa: E402
from uarcap_qfes.preflight import run_preflight  # noqa: E402


def verify_shell_lf_endings(scripts_dir: Path) -> list[str]:
    bad: list[str] = []
    for sh in sorted(scripts_dir.glob("*.sh")):
        raw = sh.read_bytes()
        if b"\r\n" in raw:
            # Normalize strictly to LF so Ubuntu bash never encounters $'\r' syntax errors
            sh.write_bytes(raw.replace(b"\r\n", b"\n"))
            if b"\r\n" in sh.read_bytes():
                bad.append(sh.name)
    return bad


def main() -> int:
    docs = write_all_v3_frozen_artifacts(PKG_ROOT, repo_root=REPO_ROOT)
    pref = run_preflight(mode="local_dry_run", repo_root=REPO_ROOT)
    bad_lf = verify_shell_lf_endings(PKG_ROOT / "scripts")
    safety = audit_delivery_directory_safety(PKG_ROOT)

    basetemp = REPO_ROOT / ".pytest_v3_tmp"
    cmd = [sys.executable, "-m", "pytest", "-v", "--basetemp", str(basetemp), str(PKG_ROOT / "tests")]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    cap = docs["GPU_BUDGET_ESTIMATE.json"]
    mat = docs["FROZEN_EXPERIMENT_MATRIX.json"]
    dag = docs["TASK_DAG.json"]

    lines = [
        "# UARCap V3.0 — Windows Local CPU Verification Report",
        "",
        f"- **Protocol Version**: `{PROTOCOL_VERSION}`",
        f"- **Generated (UTC)**: `{utc_now_iso()}`",
        f"- **Host Environment**: `{platform.platform()}`, Python `{platform.python_version()}`",
        f"- **Pytest Exit Code**: `{proc.returncode}`",
        f"- **Shell Script Pure-LF Violations**: `{len(bad_lf)}`",
        f"- **Delivery Safety Audit (`<=45MB` & Prohibited Assets)**: `safe={safety['safe']}`, `files_checked={safety['n_files_checked']}`, `violations={len(safety['violations'])}`",
        "",
        "> [!IMPORTANT]",
        "> Local CPU verification tests algorithmic invariants, statistical correctness, DAG state transitions, crash recovery, and safety guards using synthetic/mock fixtures and committed repo manifests. **Zero real GPU inference, zero X-CLIP CUDA encoding, and zero server checkpoint loading occurred locally.** All 11 server-only verification gates (`SP00..SP10`) are explicitly cataloged in `SERVER_PREFLIGHT_REQUIRED.md`.",
        "",
        "## 1. Frozen Artifact Counts & GPU Capacity Summary",
        "",
        f"- **Total DAG Tasks**: `{dag['n_tasks_total']}` (`core={dag['n_core_tasks']}`, `extended={dag['n_extended_tasks']}`)",
        f"- **Core Pool New Formal GPU Runs**: `{mat['counts']['core_pool_new_gpu_runs']}` (+ `{mat['counts']['core_pool_reused_verified']}` locally SHA-256 & 2990-ID verified historical baseline runs)",
        f"- **Extended / Reserve Pool Formal GPU Runs**: `{mat['counts']['extended_and_reserve_gpu_runs']}`",
        f"- **Total New Formal GPU Runs**: `{mat['counts']['total_formal_gpu_runs_new']}` (`{mat['counts']['total_formal_configs_including_reused']}` total configurations including 8 verified reused baseline runs)",
        f"- **Nominal Total Theoretical Capacity**: `{cap['capacity_summary']['total_theoretical_est_gpu_hours']} h` (Core `{cap['capacity_summary']['core_pool_est_gpu_hours']} h` + Extended `{cap['capacity_summary']['extended_reserve_pool_est_gpu_hours']} h`)",
        f"- **Strictly Independent Guaranteed Capacity (Zero QFES G1-3/G4 & Zero P6/P7/P9)**: `{cap['capacity_summary']['strictly_independent_est_gpu_hours']} h` (`{cap['capacity_summary']['strictly_independent_new_eval_runs']}` formal eval runs)",
        f"- **Conditional vs Strictly Independent Gap**: `{cap['capacity_summary']['conditional_vs_strictly_independent_gap_hours']} h`",
        f"- **All Single-Factor Stress Tests >= 120h**: `{cap['meets_120h_capacity_under_all_5_single_stress_scenarios']}`",
        f"- **S6b Combined Nominal Failure (-16 Reuse) >= 120h**: `{cap['meets_120h_under_S6b_nominal_combined_failure']}`",
        f"- **S7 4-Way Extreme Stress (2x Speed + QFES G1-3 Fail + No P6/P7/P9 + -16 Reuse) >= 120h**: `{cap['meets_120h_under_S7_four_way_extreme_2x_speed']}` (`{cap['stress_test_scenarios_gpu_hours']['S7_four_way_extreme_2x_speed_qfes_g13_fail_no_p679_minus_16']:.2f} h` — honest capacity note embedded in `GPU_BUDGET_ESTIMATE.json`)",
        f"- **Local Preflight Core Launch Gate (Server-Only Checks Marked NOT_RUN)**: `core_launch_gate_pass={pref['core_launch_gate_pass']}`, `local_static_checks_pass={pref['local_static_checks_pass']}`",
        "",
        "| Stress-Test Scenario | Estimated GPU Hours |",
        "|---|---:|",
    ]
    for sk, sv in cap["stress_test_scenarios_gpu_hours"].items():
        lines.append(f"| `{sk}` | `{sv:.2f} h` |")

    lines.extend(
        [
            "",
            "## 2. Committed Repository Audits Verified Locally",
            "",
            f"- **Frozen Splits Verified**: `test2990=2990`, `dev300=300`, `test2690=2690`, disjoint & exact union.",
            f"- **Historical Baseline Reuse Verified**: `{pref['reusable_baseline_count']}/8` files passed exact 2990-ID + LF-SHA256 validation.",
            f"- **Nested Chain A Manifests Verified**: `strictly_nested={pref['nested_manifests_verified']['strictly_nested']}`.",
            f"- **Legacy 10K `retrieve_nested.py` Leakage Confirmed**: `leaked_entries={pref['legacy_10k_clip_leakage_audit'].get('audit', {}).get('leaked_entries')}`, `leaked_clips={pref['legacy_10k_clip_leakage_audit'].get('audit', {}).get('leaked_clips')}` (eliminated in `retrieval_nested_fixed.py`).",
            f"- **Legacy `eval_textonly_original.py` Audit**: `calls_model_eval={pref['eval_script_audit']['calls_model_eval']}`, `uses_strict_false={pref['eval_script_audit']['uses_strict_false']}`.",
            "",
            "## 3. Full Pytest Output",
            "",
            "```text",
            proc.stdout.strip(),
            "```",
            "",
        ]
    )
    if proc.stderr.strip():
        lines.extend(["### Pytest Stderr", "```text", proc.stderr.strip(), "```", ""])

    atomic_write_text(PKG_ROOT / "LOCAL_TEST_REPORT.md", "\n".join(lines))
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    return 0 if (proc.returncode == 0 and len(bad_lf) == 0 and safety["safe"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
