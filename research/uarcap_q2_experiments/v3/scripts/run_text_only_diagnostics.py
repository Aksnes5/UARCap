#!/usr/bin/env python3
"""V3 text-only and evidence-only diagnostics for VidHalluc ACH.

These are post-hoc diagnostics, not pre-registered confirmatory experiments.
They intentionally remove the query video to test language shortcut / evidence
dependence while preserving the official question, options, option order and
correct answer scoring from the frozen V3 manifest.

Run inside the existing vLLM environment:
  /home/bn/frozen200_venv_20261108/bin/python scripts/run_text_only_diagnostics.py ...
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments"
if REPO not in sys.path:
    sys.path.insert(0, REPO)
SCRIPTS = str(Path(REPO) / "v3" / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from run_vidhalluc_mcq_qwen import ANSWER_INSTRUCTION, SYSTEM, build_prompt, parse_letter

DEFAULT_MODEL = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Jnh_rag/models/Qwen3.8-27B-FP8"
GPU_LOCK = "/home/bn/videoufo_research/gpu.lock"
GPU_UUID = "GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--model-id", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--text-only-limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(args.manifest)
    if args.limit:
        items = items[: args.limit]
    if args.text_only_limit:
        items = items[: args.text_only_limit]
    # Evidence-only is evaluated on the fixed POS_EXTERNAL-available subset.
    pos_items = [it for it in items if it.get("pos_external_available") and it["conditions"].get("POS_EXTERNAL", {}).get("evidence")]
    if args.limit:
        pos_items = pos_items[: args.limit]
    tasks: list[tuple[dict, str, str]] = []
    for it in items:
        prompt, _ = build_prompt(it, "A0")
        tasks.append((it, "TEXT_ONLY", prompt))
    for it in pos_items:
        for condition in ("POS_EXTERNAL", "NEG"):
            prompt, _ = build_prompt(it, condition)
            tasks.append((it, "EVIDENCE_ONLY_" + condition, prompt))

    receipt = {
        "schema": "uarcap_q2_v3.text_only_diagnostics.v1",
        "status": "RUNNING",
        "started_utc": utcnow(),
        "manifest": str(args.manifest),
        "manifest_sha256": sha("\n".join(json.dumps(x, sort_keys=True) for x in items)),
        "model_id": args.model_id,
        "model_path": args.model_path,
        "n_text_only_items": len(items),
        "n_evidence_only_items": len(pos_items),
        "n_tasks_total": len(tasks),
        "query_video_used": False,
        "note": "Post-hoc diagnostics; no video is supplied. The correct letter is never inserted into the prompt.",
    }
    out_path = args.out_dir / "diagnostic_predictions.jsonl"
    receipt_path = args.out_dir / "run_receipt.json"
    done: set[tuple[str, str]] = set()
    if out_path.is_file():
        for row in read_jsonl(out_path):
            if row.get("ok"):
                done.add((row["item_id"], row["diagnostic"]))
    tasks = [t for t in tasks if (t[0]["item_id"], t[1]) not in done]

    from uarcap_q2.common.gpu_lock import GPULockConfig, acquire_cooperative_gpu_lock
    from vllm import LLM, SamplingParams

    lock_cfg = GPULockConfig(lock_path=Path(GPU_LOCK), run_id="v3_text_only_diagnostics",
                             gpu_uuid=GPU_UUID, require_nvidia_smi_idle=True, sidecar_dir=args.out_dir)
    t0 = time.time()
    n_ok = n_parse_fail = n_error = 0
    peak_vram = 0
    with acquire_cooperative_gpu_lock(lock_cfg):
        llm = LLM(model=args.model_path, gpu_memory_utilization=args.gpu_mem,
                  max_model_len=args.max_model_len, max_num_seqs=64, seed=args.seed,
                  quantization="fp8")
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens, seed=args.seed)
        with out_path.open("a", encoding="utf-8") as f:
            for start in range(0, len(tasks), args.batch_size):
                batch = tasks[start:start + args.batch_size]
                msgs = [[{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}] for _, _, prompt in batch]
                try:
                    outs = llm.chat(msgs, sampling_params=sp, use_tqdm=False,
                                    chat_template_kwargs={"enable_thinking": False})
                except Exception as exc:
                    for it, diag, _ in batch:
                        f.write(json.dumps({"item_id": it["item_id"], "diagnostic": diag, "ok": False,
                                            "error": f"GENERATION_FAILED: {exc}"[:500], "utc": utcnow()}) + "\n")
                        n_error += 1
                    f.flush()
                    continue
                for out, (it, diag, prompt) in zip(outs, batch):
                    raw = out.outputs[0].text if out.outputs else ""
                    letter = parse_letter(raw)
                    if letter is None:
                        n_parse_fail += 1
                    else:
                        n_ok += 1
                    f.write(json.dumps({
                        "item_id": it["item_id"], "query_id": it["query_id"], "source_id": it["source_id"],
                        "diagnostic": diag, "condition": "A0" if diag == "TEXT_ONLY" else diag.replace("EVIDENCE_ONLY_", ""),
                        "model_id": args.model_id, "question": it["question"],
                        "presented_choices": it["presented_choices"],
                        "correct_presented_letter": it["correct_presented_letter"],
                        "correct_action": it["correct_action"],
                        "evidence": it["conditions"]["A0"].get("evidence") if diag == "TEXT_ONLY" else it["conditions"][diag.replace("EVIDENCE_ONLY_", "")].get("evidence"),
                        "raw_output": raw, "parsed_letter": letter,
                        "selected_text": it["presented_choices"].get(letter) if letter else None,
                        "is_correct": bool(letter == it["correct_presented_letter"]),
                        "ok": True, "prompt_sha256": sha(prompt), "prompt": prompt, "utc": utcnow(),
                    }, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                try:
                    import subprocess
                    used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])
                    peak_vram = max(peak_vram, used)
                except Exception:
                    pass
                receipt.update({"n_rows_written": n_ok + n_parse_fail + n_error,
                                "n_parse_fail": n_parse_fail, "n_error": n_error,
                                "peak_vram_mib": peak_vram, "elapsed_sec": round(time.time() - t0, 1),
                                "updated_utc": utcnow()})
                receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        try:
            llm.shutdown()
        except Exception:
            pass
        del llm
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    # Deterministic summaries from persisted rows only.
    rows = read_jsonl(out_path)
    summary: dict[str, dict] = {}
    for diag in sorted({r["diagnostic"] for r in rows if r.get("ok")}):
        rs = [r for r in rows if r.get("ok") and r["diagnostic"] == diag]
        correct = sum(bool(r.get("is_correct")) for r in rs)
        summary[diag] = {"n": len(rs), "correct": correct,
                         "accuracy": (correct / len(rs)) if rs else None,
                         "parse_fail": sum(r.get("parsed_letter") is None for r in rs)}
    # Paired text-only vs evidence-only on the fixed POS subset.
    by_item = collections.defaultdict(dict)
    for r in rows:
        if r.get("ok"):
            by_item[r["item_id"]][r["diagnostic"]] = r
    transitions = {}
    for left, right in (("TEXT_ONLY", "EVIDENCE_ONLY_POS_EXTERNAL"), ("TEXT_ONLY", "EVIDENCE_ONLY_NEG")):
        keys = [k for k, v in by_item.items() if left in v and right in v]
        transitions[f"{left}->{right}"] = {
            "n": len(keys),
            "both_correct": sum(by_item[k][left].get("is_correct") and by_item[k][right].get("is_correct") for k in keys),
            "left_correct_right_wrong": sum(by_item[k][left].get("is_correct") and not by_item[k][right].get("is_correct") for k in keys),
            "left_wrong_right_correct": sum(not by_item[k][left].get("is_correct") and by_item[k][right].get("is_correct") for k in keys),
            "both_wrong": sum(not by_item[k][left].get("is_correct") and not by_item[k][right].get("is_correct") for k in keys),
        }
    (args.out_dir / "summary.json").write_text(json.dumps({"schema": "uarcap_q2_v3.text_only_diagnostics.summary.v1",
                                                           "query_video_used": False, "by_diagnostic": summary,
                                                           "paired_transitions": transitions}, indent=2) + "\n", encoding="utf-8")
    receipt.update({"status": "COMPLETED", "finished_utc": utcnow(), "n_rows_written": len(rows),
                    "n_parse_fail": sum(1 for r in rows if r.get("ok") and r.get("parsed_letter") is None),
                    "n_error": sum(1 for r in rows if not r.get("ok")),
                    "peak_vram_mib": peak_vram, "elapsed_sec": round(time.time() - t0, 1)})
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETED", "summary": summary, "transitions": transitions,
                      "rows": len(rows), "parse_fail": receipt["n_parse_fail"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
