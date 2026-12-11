#!/usr/bin/env python3
"""Run the P2 tokenizer compatibility regression suite and emit a JSON report (CPU only)."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pytest


class Collector:
    def __init__(self) -> None:
        self.results: list[dict] = []
        self.started = time.time()

    def pytest_runtest_logreport(self, report) -> None:  # noqa: ANN001
        if report.when == "call":
            self.results.append({
                "nodeid": report.nodeid,
                "outcome": report.outcome,
                "duration_sec": round(float(report.duration), 4),
                "detail": "" if report.passed else str(report.longrepr)[:1200],
            })
        elif report.when == "setup" and report.skipped:
            self.results.append({
                "nodeid": report.nodeid,
                "outcome": "skipped",
                "duration_sec": 0.0,
                "detail": str(report.longrepr)[:600],
            })


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pkg-root", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args()

    pkg = Path(args.pkg_root).resolve()
    test_file = pkg / "tests/test_p2_tokenizer_compat.py"
    os.environ.setdefault("PYTHONPATH", str(pkg / "src"))
    collector = Collector()
    t0 = time.time()
    code = pytest.main(["-q", str(test_file), "-p", "no:cacheprovider"], plugins=[collector])

    # Environment / interface facts
    xclip = Path(os.environ.get(
        "UARCAP_XCLIP_DIR",
        "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP",
    ))
    native_sig = None
    eot_id = sot_id = None
    try:
        prev = os.getcwd()
        sys.path.insert(0, str(xclip))
        os.chdir(str(xclip))
        try:
            import clip  # type: ignore

            native_sig = str(inspect.signature(clip.tokenize))
            tok = clip.tokenize.__globals__["_tokenizer"]
            sot_id = int(tok.encoder["<|startoftext|>"])
            eot_id = int(tok.encoder["<|endoftext|>"])
        finally:
            os.chdir(prev)
            try:
                sys.path.remove(str(xclip))
            except ValueError:
                pass
    except Exception as exc:  # pragma: no cover
        native_sig = f"ERROR: {type(exc).__name__}: {exc}"

    import torch

    ckpt = None
    ctx = None
    try:
        cfg = json.loads((pkg / "configs/server_paths.json").read_text(encoding="utf-8"))
        ckpt = Path(cfg["original_assets"]["xclip_checkpoint"])
        if ckpt.exists():
            sd = torch.load(str(ckpt), map_location="cpu")["model"]
            ctx = int(sd["positional_embedding"].shape[0])
            del sd
    except Exception:
        pass

    def git(args_: list[str]) -> str:
        try:
            return subprocess.check_output(["git", "-C", str(pkg), *args_], text=True).strip()
        except Exception:
            return ""

    passed = [r for r in collector.results if r["outcome"] == "passed"]
    failed = [r for r in collector.results if r["outcome"] == "failed"]
    skipped = [r for r in collector.results if r["outcome"] == "skipped"]
    report = {
        "schema": "uarcap_v3.p2_tokenizer_compat_test_report.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASS" if code == 0 and not failed else "FAIL",
        "pytest_exit_code": int(code),
        "counts": {"total": len(collector.results), "passed": len(passed), "failed": len(failed), "skipped": len(skipped)},
        "elapsed_sec": round(time.time() - t0, 3),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "device_used": "cpu",
            "pkg_root": str(pkg),
            "git_head": git(["rev-parse", "HEAD"]),
            "git_branch": git(["rev-parse", "--abbrev-ref", "HEAD"]),
            "frozen_code_sha": "29ec97deb49b3c355c80f11ad2577b68957b7358",
        },
        "native_tokenizer": {
            "xclip_dir": str(xclip),
            "clip_py_sha256": sha256(xclip / "clip/clip.py") if (xclip / "clip/clip.py").exists() else None,
            "signature": native_sig,
            "sot_token_id": sot_id,
            "eot_token_id": eot_id,
            "model_context_length_from_checkpoint": ctx,
            "checkpoint_path": str(ckpt) if ckpt else None,
            "checkpoint_sha256": sha256(ckpt) if ckpt and ckpt.exists() else None,
        },
        "compat_semantics": {
            "maps": "truncate=True -> native cut=True + restore <|endoftext|> in final slot",
            "short_text": "bit-identical to native tokenize(context_length=77, cut=True)",
            "overlong": "SOT at position 0, content tokens 1..75, EOT at position 76; padding 0 elsewhere",
            "truncate_false": "overlong input raises RuntimeError (OpenAI CLIP semantics preserved)",
            "pooling": "XCLIP.encode_text uses argmax(token ids); restored EOT (49407) makes argmax=76 for truncated rows",
        },
        "tests": collector.results,
        "real_evidence_check": {
            "source": "300 dev300 queries x 7 original Top-k captions, QFES compute_query_visual_span_scores recorder",
            "covered_by_test": "tests/test_p2_tokenizer_compat.py::test_real_qfes_evidence_spans",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": report["status"], "counts": report["counts"], "out": str(out)}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
