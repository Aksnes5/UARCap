#!/usr/bin/env python3
"""Clean V3 text-only and evidence-only diagnostics for VidHalluc ACH (fixes BUG-001 & BUG-003).

Key guarantees:
  - Blocking pre-flight anti-leakage gate (`verify_manifest_passed_leakage_gate`).
  - Runs `TEXT_ONLY` (no query video, A0 null evidence) on all 2,783 clean items.
  - Optionally runs `EVIDENCE_ONLY_POS_EXTERNAL` and `EVIDENCE_ONLY_NEG` on the fixed
    728-item POS_EXTERNAL subset (enabled by default; can disable with `--skip-evidence-only`).
  - Fixes BUG-003 permanently: ALL paired contrasts between `TEXT_ONLY` and `EVIDENCE_ONLY_*`
    are computed strictly on the EXACT common paired denominator (`n = 728` common items),
    NEVER subtracting the 2,783-item marginal `TEXT_ONLY` rate from the 728-item subset!
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

REPO_Q2 = Path(__file__).resolve().parents[2]
if str(REPO_Q2) not in sys.path:
    sys.path.insert(0, str(REPO_Q2))

from audit_vidhalluc_leakage_gate import sha256_file, verify_manifest_passed_leakage_gate
from videollama_scoring_core import (
    QWEN_SYSTEM_PROMPT,
    build_qwen_prompt,
    parse_qwen_letter,
    sha256_text,
)

DEFAULT_MODEL = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Jnh_rag/models/Qwen3.8-27B-FP8"
GPU_LOCK = "/home/bn/videoufo_research/gpu.lock"
GPU_UUID = "GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_git_sha(explicit_sha: str | None = None) -> str:
    if explicit_sha:
        return str(explicit_sha).strip()
    try:
        import subprocess

        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[4]), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "UNKNOWN_GIT_SHA"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mock_text_only_predict(it: dict[str, Any], diag: str) -> str:
    h = int(hashlib.sha256(f"mock_txt|{it['item_id']}|{diag}".encode()).hexdigest()[:8], 16) % 100
    correct = it["correct_presented_letter"]
    wrong = [l for l in ("A", "B", "C", "D") if l != correct]
    neg_act = str(it.get("negative_action", "")).strip().lower()
    neg_l = [l for l, txt in it["presented_choices"].items() if str(txt).strip().lower() == neg_act]
    if diag == "TEXT_ONLY":
        return ("A", "B", "C", "D")[h % 4]
    if diag == "EVIDENCE_ONLY_POS_EXTERNAL":
        return correct if h < 88 else wrong[h % len(wrong)]
    if diag == "EVIDENCE_ONLY_NEG":
        if h < 12:
            return correct
        return neg_l[0] if neg_l else wrong[h % len(wrong)]
    return ("A", "B", "C", "D")[h % 4]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--ach-mcq", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--model-id", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-evidence-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--quantization", default="fp8", help="vLLM quantization; empty for BF16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--source-git-sha", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock-backend", action="store_true")
    args = ap.parse_args(argv)

    gate_report = verify_manifest_passed_leakage_gate(args.manifest, ach_mcq_path=args.ach_mcq)
    manifest_file_sha = sha256_file(args.manifest)
    source_git_sha = resolve_git_sha(args.source_git_sha)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(args.manifest)
    if args.limit:
        items = items[: args.limit]
    pos_items = (
        []
        if args.skip_evidence_only
        else [it for it in items if it.get("pos_external_available") and it["conditions"].get("POS_EXTERNAL", {}).get("evidence")]
    )

    tasks: list[tuple[dict[str, Any], str, str]] = []
    for it in items:
        prompt, _ = build_qwen_prompt(it, "A0")
        tasks.append((it, "TEXT_ONLY", prompt))
    for it in pos_items:
        for cond_name in ("POS_EXTERNAL", "NEG"):
            prompt, _ = build_qwen_prompt(it, cond_name)
            tasks.append((it, f"EVIDENCE_ONLY_{cond_name}", prompt))

    out_path = args.out_dir / "diagnostic_predictions.jsonl"
    receipt_path = args.out_dir / "run_receipt.json"
    done: set[tuple[str, str]] = set()
    if out_path.is_file():
        for row in read_jsonl(out_path):
            if row.get("ok"):
                done.add((str(row["item_id"]), str(row["diagnostic"])))
    tasks = [t for t in tasks if (t[0]["item_id"], t[1]) not in done]

    backend_mode = "CPU_MOCK_TEST" if args.mock_backend else "VLLM_GPU_REAL"
    receipt: dict[str, Any] = {
        "schema": "uarcap_q2_v3_clean.text_only_diagnostics.v1",
        "protocol_version": "v3_clean_post_audit_revised",
        "backend_mode": backend_mode,
        "status": "DRY_RUN" if args.dry_run else "RUNNING",
        "started_utc": utcnow(),
        "manifest": str(args.manifest),
        "manifest_file_sha256": manifest_file_sha,
        "source_git_sha": source_git_sha,
        "leakage_gate_status": gate_report["gate_status"],
        "model_id": args.model_id,
        "model_path": args.model_path,
        "n_text_only_items": len(items),
        "n_evidence_only_items": len(pos_items),
        "n_tasks_total": len(tasks),
        "query_video_used": False,
        "dry_run": args.dry_run,
    }

    if args.dry_run:
        receipt["sample_prompts"] = [{"item_id": it["item_id"], "diagnostic": diag, "prompt": pr} for it, diag, pr in tasks[:4]]
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2)[:3000])
        return 0

    t0 = time.time()
    n_ok = n_parse_fail = n_error = 0
    peak_vram = 0

    if args.mock_backend:
        with out_path.open("a", encoding="utf-8", newline="\n") as f:
            for it, diag, prompt in tasks:
                raw = _mock_text_only_predict(it, diag)
                letter = parse_qwen_letter(raw)
                if letter is None:
                    n_parse_fail += 1
                else:
                    n_ok += 1
                cond_name = "A0" if diag == "TEXT_ONLY" else diag.replace("EVIDENCE_ONLY_", "")
                f.write(json.dumps({
                    "item_id": it["item_id"],
                    "legacy_item_id": it.get("legacy_item_id"),
                    "protocol_version": "v3_clean_post_audit_revised",
                    "backend_mode": backend_mode,
                    "source_git_sha": source_git_sha,
                    "query_id": it["query_id"],
                    "source_id": it["source_id"],
                    "diagnostic": diag,
                    "condition": cond_name,
                    "model_id": args.model_id,
                    "question": it["question"],
                    "presented_choices": it["presented_choices"],
                    "correct_presented_letter": it["correct_presented_letter"],
                    "correct_action": it["correct_action"],
                    "evidence": it["conditions"][cond_name].get("evidence"),
                    "evidence_source": it["conditions"][cond_name].get("evidence_source"),
                    "raw_output": raw,
                    "parsed_letter": letter,
                    "selected_text": it["presented_choices"].get(letter) if letter else None,
                    "is_correct": bool(letter == it["correct_presented_letter"]),
                    "ok": True,
                    "manifest_file_sha256": manifest_file_sha,
                    "prompt_sha256": sha256_text(prompt),
                    "prompt": prompt,
                    "utc": utcnow(),
                }, ensure_ascii=False) + "\n")
    else:
        from uarcap_q2.common.gpu_lock import GPULockConfig, acquire_cooperative_gpu_lock
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams

        lock_cfg = GPULockConfig(
            lock_path=Path(GPU_LOCK),
            run_id="v3_clean_text_only_diagnostics",
            gpu_uuid=GPU_UUID,
            require_nvidia_smi_idle=True,
            sidecar_dir=args.out_dir,
        )
        with acquire_cooperative_gpu_lock(lock_cfg):
            llm = LLM(
                model=args.model_path,
                gpu_memory_utilization=args.gpu_mem,
                max_model_len=args.max_model_len,
                max_num_seqs=64,
                seed=args.seed,
                quantization=(args.quantization or None),
            )
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens, seed=args.seed)
            with out_path.open("a", encoding="utf-8", newline="\n") as f:
                for start in range(0, len(tasks), args.batch_size):
                    batch = tasks[start : start + args.batch_size]
                    msgs = [[{"role": "system", "content": QWEN_SYSTEM_PROMPT}, {"role": "user", "content": pr}] for _, _, pr in batch]
                    try:
                        outs = llm.chat(msgs, sampling_params=sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
                    except Exception as exc:
                        for it, diag, _ in batch:
                            f.write(json.dumps({
                                "item_id": it["item_id"],
                                "protocol_version": "v3_clean_post_audit_revised",
                                "backend_mode": backend_mode,
                                "diagnostic": diag,
                                "ok": False,
                                "error": f"GENERATION_FAILED: {exc}"[:500],
                                "utc": utcnow(),
                            }, ensure_ascii=False) + "\n")
                            n_error += 1
                        f.flush()
                        continue
                    for out, (it, diag, prompt) in zip(outs, batch):
                        raw = out.outputs[0].text if out.outputs else ""
                        letter = parse_qwen_letter(raw)
                        if letter is None:
                            n_parse_fail += 1
                        else:
                            n_ok += 1
                        cond_name = "A0" if diag == "TEXT_ONLY" else diag.replace("EVIDENCE_ONLY_", "")
                        f.write(json.dumps({
                            "item_id": it["item_id"],
                            "legacy_item_id": it.get("legacy_item_id"),
                            "protocol_version": "v3_clean_post_audit_revised",
                            "backend_mode": backend_mode,
                            "source_git_sha": source_git_sha,
                            "query_id": it["query_id"],
                            "source_id": it["source_id"],
                            "diagnostic": diag,
                            "condition": cond_name,
                            "model_id": args.model_id,
                            "question": it["question"],
                            "presented_choices": it["presented_choices"],
                            "correct_presented_letter": it["correct_presented_letter"],
                            "correct_action": it["correct_action"],
                            "evidence": it["conditions"][cond_name].get("evidence"),
                            "evidence_source": it["conditions"][cond_name].get("evidence_source"),
                            "raw_output": raw,
                            "parsed_letter": letter,
                            "selected_text": it["presented_choices"].get(letter) if letter else None,
                            "is_correct": bool(letter == it["correct_presented_letter"]),
                            "ok": True,
                            "manifest_file_sha256": manifest_file_sha,
                            "prompt_sha256": sha256_text(prompt),
                            "prompt": prompt,
                            "utc": utcnow(),
                        }, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    try:
                        import subprocess

                        used = int(
                            subprocess.check_output(
                                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
                            ).strip().splitlines()[0]
                        )
                        peak_vram = max(peak_vram, used)
                    except Exception:
                        pass
                    receipt.update({
                        "n_rows_written": n_ok + n_parse_fail + n_error,
                        "n_parse_fail": n_parse_fail,
                        "n_error": n_error,
                        "peak_vram_mib": peak_vram,
                        "elapsed_sec": round(time.time() - t0, 1),
                        "updated_utc": utcnow(),
                    })
                    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            try:
                llm.shutdown()  # type: ignore[attr-defined]
            except Exception:
                pass
            del llm
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass

    # Exact common-denominator paired summary (fixes BUG-003 permanently!)
    rows = read_jsonl(out_path)
    summary: dict[str, Any] = {}
    for diag in sorted({r["diagnostic"] for r in rows if r.get("ok")}):
        rs = [r for r in rows if r.get("ok") and r["diagnostic"] == diag]
        correct = sum(bool(r.get("is_correct")) and r.get("parsed_letter") is not None for r in rs)
        summary[diag] = {
            "n": len(rs),
            "correct": correct,
            "accuracy": round(correct / len(rs), 6) if rs else None,
            "parse_fail": sum(r.get("parsed_letter") is None for r in rs),
        }

    by_item: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in rows:
        if r.get("ok"):
            by_item[r["item_id"]][r["diagnostic"]] = r

    paired_contrasts: dict[str, Any] = {}
    for left, right in (("TEXT_ONLY", "EVIDENCE_ONLY_POS_EXTERNAL"), ("TEXT_ONLY", "EVIDENCE_ONLY_NEG")):
        keys = sorted(k for k, v in by_item.items() if left in v and right in v)
        if not keys:
            continue
        left_acc = sum(bool(by_item[k][left].get("is_correct")) for k in keys) / len(keys)
        right_acc = sum(bool(by_item[k][right].get("is_correct")) for k in keys) / len(keys)
        b01 = sum(not by_item[k][left].get("is_correct") and bool(by_item[k][right].get("is_correct")) for k in keys)
        c10 = sum(bool(by_item[k][left].get("is_correct")) and not by_item[k][right].get("is_correct") for k in keys)
        paired_contrasts[f"{right}_minus_{left}"] = {
            "n_common_pairs": len(keys),
            "left_accuracy_on_common_pairs": round(left_acc, 6),
            "right_accuracy_on_common_pairs": round(right_acc, 6),
            "exact_paired_delta": round(right_acc - left_acc, 6),
            "left_wrong_right_correct": b01,
            "left_correct_right_wrong": c10,
            "identity_check_passed": abs((right_acc - left_acc) - (b01 - c10) / len(keys)) < 1e-12,
        }

    (args.out_dir / "summary.json").write_text(
        json.dumps(
            {
                "schema": "uarcap_q2_v3_clean.text_only_diagnostics.summary.v1",
                "backend_mode": backend_mode,
                "query_video_used": False,
                "by_diagnostic_marginal": summary,
                "common_denominator_paired_contrasts": paired_contrasts,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    receipt.update({
        "status": "COMPLETED",
        "finished_utc": utcnow(),
        "n_rows_written": len(rows),
        "n_parse_fail": sum(1 for r in rows if r.get("ok") and r.get("parsed_letter") is None),
        "n_error": sum(1 for r in rows if not r.get("ok")),
        "peak_vram_mib": peak_vram,
        "elapsed_sec": round(time.time() - t0, 1),
    })
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETED", "backend_mode": backend_mode, "summary": summary, "paired_contrasts": paired_contrasts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
