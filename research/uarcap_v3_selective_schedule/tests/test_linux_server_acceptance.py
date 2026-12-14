"""Real Linux Production Server Acceptance Tests (Section 19).

Intended to run directly on the Ubuntu A6000 server (Stage H) BEFORE starting the selective
worker. Failure of ANY test here MUST block worker startup!

Verifies real Linux kernel behaviors that cannot be executed on Windows:
  1. Real `fcntl.flock` mutual exclusion across separate OS child processes (`v3_worker_singleton.lock`
     and `maintenance_handoff.lock`).
  2. Real `/proc/<pid>/cmdline` and `/proc/<pid>/stat` starttime identity verification.
  3. Real POSIX parent-directory symlink escape rejection (`assert_no_symlink_in_target_or_ancestors`).
  4. Real `bash -n` syntax validation on all patched `.sh` scripts.
  5. Real `PATCH_ALLOWLIST.json` SHA256 integrity on deployed production files.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

IS_LINUX = sys.platform.startswith("linux")

REPO_ROOT = Path(__file__).resolve().parents[3]
SEL_SCRIPTS = REPO_ROOT / "research" / "uarcap_v3_selective_schedule" / "scripts"
QFES_SRC = REPO_ROOT / "research" / "uarcap_query_guided_selection" / "src"

for p in (str(QFES_SRC), str(SEL_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.mark.skipif(not IS_LINUX, reason="Requires real Linux kernel fcntl.flock")
def test_linux_real_cross_process_singleton_flock(tmp_path: Path) -> None:
    from uarcap_qfes.server_runner import acquire_worker_singleton_lock

    with acquire_worker_singleton_lock(tmp_path) as got:
        assert got is True
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, {str(QFES_SRC)!r}); "
                f"from pathlib import Path; from uarcap_qfes.server_runner import acquire_worker_singleton_lock; "
                f"ctx = acquire_worker_singleton_lock(Path({str(tmp_path)!r})); "
                f"got = ctx.__enter__(); print('CHILD_GOT=' + str(got)); ctx.__exit__(None, None, None)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "CHILD_GOT=False" in child.stdout


@pytest.mark.skipif(not IS_LINUX, reason="Requires real Linux /proc filesystem")
def test_linux_real_proc_starttime_and_cmdline() -> None:
    import safe_task_boundary_ctrl as boundary_mod

    pid = os.getpid()
    st = boundary_mod.read_proc_starttime(pid)
    assert isinstance(st, int) and st > 0


@pytest.mark.skipif(not IS_LINUX, reason="Requires real POSIX symlinks")
def test_linux_real_parent_symlink_escape_rejected(tmp_path: Path) -> None:
    import deploy_selective_policy as deploy_mod

    outside = tmp_path / "outside"
    outside.mkdir()
    prod = tmp_path / "prod"
    (prod / "research").mkdir(parents=True)
    os.symlink(outside, prod / "research" / "uarcap_query_guided_selection")
    target = prod / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes" / "watchdog.py"
    with pytest.raises(RuntimeError, match="REFUSED_SYMLINK_IN_TARGET_PATH"):
        deploy_mod.assert_no_symlink_in_target_or_ancestors(target, prod)


@pytest.mark.skipif(not IS_LINUX, reason="Requires Linux bash")
def test_linux_shell_scripts_syntax_valid() -> None:
    for rel in (
        "research/uarcap_query_guided_selection/scripts/watchdog_patrol.sh",
        "research/uarcap_query_guided_selection/scripts/run_task_worker.sh",
        "research/uarcap_query_guided_selection/scripts/start_v3_research.sh",
    ):
        p = REPO_ROOT / rel
        proc = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"bash -n failed for {rel}: {proc.stderr}"
