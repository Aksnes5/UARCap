"""Static Python compilation, LF line-ending hygiene, and bash -n shell syntax checks."""
from __future__ import annotations

import ast
from pathlib import Path
import py_compile
import shutil
import subprocess

from uarcap_route_f.config import MODULE_ROOT


def _find_bash() -> str | None:
    for cand in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        shutil.which("bash"),
    ):
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def test_all_python_files_compile_and_parse() -> None:
    py_files = sorted(MODULE_ROOT.rglob("*.py"))
    assert len(py_files) >= 12
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))


def test_posix_lf_line_endings_on_scripts_services_and_manifests() -> None:
    targets = (
        list((MODULE_ROOT / "scripts").glob("*.sh"))
        + list((MODULE_ROOT / "services").glob("*"))
        + list((MODULE_ROOT / "manifests").glob("*.jsonl"))
    )
    assert len(targets) >= 10
    for p in targets:
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF line endings detected in POSIX asset: {p}"


def test_all_shell_scripts_pass_bash_n_syntax_check() -> None:
    bash = _find_bash()
    assert bash is not None, "Git Bash / POSIX bash not found for shell syntax validation"
    scripts = sorted((MODULE_ROOT / "scripts").glob("*.sh"))
    assert len(scripts) == 7
    for s in scripts:
        proc = subprocess.run([bash, "-n", str(s)], capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, f"bash -n failed for {s}: {proc.stderr}"
