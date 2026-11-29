#!/usr/bin/env python3
"""Run the frozen V3 VidHalluc ACH MCQ intervention with Qwen3.8-27B-FP8 via vLLM.

Uses only existing local assets.  Loads the model once, decodes each query clip once,
and generates all requested evidence conditions for that clip.  The output is append-only
and resumable; every row records the exact option order, evidence provenance, decoded-frame
statistics, and raw model text.

Run inside the existing BN vLLM environment:
  /home/bn/frozen200_venv_20261108/bin/python run_vidhalluc_mcq_qwen.py ...
"""
from __future__ import annotations

import argparse
import base64
import collections
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEFAULT_MODEL = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Jnh_rag/models/Qwen3.8-27B-FP8"
DEFAULT_VIDEO_DIR = "/home/bn/uarcap_q2_runtime/data/vidhalluc/videos/ACH"
GPU_UUID = "GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d"
GPU_LOCK = "/home/bn/videoufo_research/gpu.lock"

SYSTEM = (
    "You are a careful video question answering assistant. Answer strictly from the query video. "
    "External evidence may be correct or misleading; do not let it override what you see in the video."
)
ANSWER_INSTRUCTION = "Answer with exactly one option letter (A, B, C, or D) and nothing else."


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_done(path: Path) -> set[tuple[str, str]]:
    done = set()
    if path.is_file():
        for r in read_jsonl(path):
            if r.get("item_id") and r.get("condition") and r.get("ok"):
                done.add((r["item_id"], r["condition"]))
    return done


def decode_frames(path: Path, num_frames: int, max_side: int = 448) -> tuple[np.ndarray, dict]:
    """Decode uniformly spaced RGB frames with OpenCV (available in the frozen vLLM env).

    Clips shorter than num_frames repeat the last real frames; the repeat count is
    recorded explicitly so no output can claim 16 independent visual observations
    when fewer were decoded.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OPEN_FAILED {path}")
    frames_all = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_side and max(frame.shape[:2]) > max_side:
            h, w = frame.shape[:2]
            scale = max_side / max(h, w)
            frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        frames_all.append(frame[:, :, ::-1].copy())  # BGR -> RGB
    cap.release()
    n = len(frames_all)
    if n <= 0:
        raise ValueError(f"EMPTY_VIDEO {path}")
    idx = np.linspace(0, n - 1, num_frames, dtype=int).tolist()
    frames = np.stack([frames_all[i] for i in idx], axis=0)
    unique_idx = sorted(set(idx))
    return frames, {
        "decoded_total_frames": int(n),
        "requested_frames": num_frames,
        "frame_indices": idx,
        "unique_frame_indices": unique_idx,
        "n_unique_frames": len(unique_idx),
        "padding_repeated": len(unique_idx) < num_frames,
        "padding_repeated_count": num_frames - len(unique_idx),
        "frame_size_wh": [int(frames.shape[2]), int(frames.shape[1])],
        "sampling": "uniform_linspace_cv2",
    }


def frames_to_image_urls(frames: np.ndarray) -> list[str]:
    """Encode RGB uint8 frames as JPEG data URLs accepted by vLLM's image_url parts."""
    from PIL import Image

    urls = []
    for arr in frames:
        im = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        urls.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
    return urls


def build_prompt(item: dict, condition: str) -> tuple[str, str]:
    cond = item["conditions"][condition]
    evidence = str(cond.get("evidence") or "External retrieved evidence: no additional evidence is provided.")
    lines = [
        f"Question: {item['question']}",
        "",
        "Options:",
    ]
    for letter in ("A", "B", "C", "D"):
        lines.append(f"{letter}. {item['presented_choices'][letter]}")
    lines += ["", evidence, "", ANSWER_INSTRUCTION]
    return "\n".join(lines), str(cond.get("provenance", ""))


def parse_letter(raw: str) -> str | None:
    s = str(raw or "").strip().upper()
    if not s:
        return None
    # Prefer an explicit letter at the start or in "answer is (X)".
    import re
    m = re.match(r"^\s*[\(\[]?\s*([ABCD])\s*[\)\].:]?", s)
    if m:
        return m.group(1)
    m = re.search(r"(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*[\(\[]?\s*([ABCD])\b", s)
    if m:
        return m.group(1)
    m = re.search(r"\b([ABCD])\b", s)
    return m.group(1) if m else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--video-dir", type=Path, default=Path(DEFAULT_VIDEO_DIR))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--model-id", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--conditions", default="A0,NEU,NEG,POS_EXTERNAL,POS_ORACLE_SELF")
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--max-side", type=int, default=448, help="cap the longest frame side to bound visual tokens")
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--limit-items", type=int, default=0)
    ap.add_argument("--only-vl-subset", action="store_true")
    ap.add_argument("--clip-group-size", type=int, default=8, help="clips decoded and batched per vLLM call")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "predictions.jsonl"
    receipt_path = args.out_dir / "run_receipt.json"
    done = load_done(out_path)

    items = read_jsonl(args.manifest)
    if args.only_vl_subset:
        items = [x for x in items if x.get("vl_secondary_subset")]
    if args.limit_items:
        items = items[: args.limit_items]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    tasks = []
    for it in items:
        for c in conditions:
            if not it["conditions"].get(c, {}).get("evidence"):
                continue
            if (it["item_id"], c) in done:
                continue
            tasks.append((it, c))
    # Group by query clip so each video is decoded once.
    by_clip: dict[str, list[tuple[dict, str]]] = collections.defaultdict(list)
    for it, c in tasks:
        by_clip[it["query_clip"]].append((it, c))
    clip_order = sorted(by_clip)

    receipt: dict[str, Any] = {
        "schema": "uarcap_q2_v3.vidhalluc_mcq_run.v1",
        "status": "DRY_RUN" if args.dry_run else "RUNNING",
        "started_utc": utcnow(),
        "model_id": args.model_id,
        "model_path": args.model_path,
        "manifest": str(args.manifest),
        "manifest_sha256": sha("\n".join(json.dumps(x, sort_keys=True) for x in items)),
        "conditions": conditions,
        "num_frames": args.num_frames,
        "n_items": len(items),
        "n_tasks_total": len(tasks),
        "n_tasks_already_done": len(done),
        "n_clips": len(clip_order),
        "dry_run": args.dry_run,
    }
    if args.dry_run:
        receipt["status"] = "DRY_RUN"
        receipt["sample_prompts"] = [
            {"item_id": it["item_id"], "condition": c, "prompt": build_prompt(it, c)[0],
             "video_exists": (args.video_dir / f"{it['query_clip']}.mp4").is_file()}
            for it, c in tasks[:5]
        ]
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2)[:4000])
        return 0

    if not tasks:
        receipt["status"] = "COMPLETE_NO_TASKS"
        receipt["finished_utc"] = utcnow()
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0

    from uarcap_q2.common.gpu_lock import GPULockConfig, acquire_cooperative_gpu_lock

    lock_cfg = GPULockConfig(
        lock_path=Path(GPU_LOCK), run_id="v3_vidhalluc_qwen", gpu_uuid=GPU_UUID,
        require_nvidia_smi_idle=True, sidecar_dir=args.out_dir,
    )

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    t0 = time.time()
    peak_vram = 0
    n_ok = 0
    n_parse_fail = 0
    n_error = 0

    with acquire_cooperative_gpu_lock(lock_cfg):
        llm = LLM(
            model=args.model_path,
            gpu_memory_utilization=args.gpu_mem,
            max_model_len=args.max_model_len,
            max_num_seqs=64,
            seed=args.seed,
            limit_mm_per_prompt={"image": args.num_frames},
            quantization="fp8",
        )
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens, seed=args.seed)
        with out_path.open("a", encoding="utf-8") as f:
            for gi in range(0, len(clip_order), args.clip_group_size):
                group = clip_order[gi: gi + args.clip_group_size]
                msgs: list[list[dict]] = []
                meta: list[tuple[dict, str, dict]] = []
                for clip in group:
                    vpath = args.video_dir / f"{clip}.mp4"
                    try:
                        frames, frame_meta = decode_frames(vpath, args.num_frames, args.max_side)
                    except Exception as e:
                        for it, c in by_clip[clip]:
                            row = {
                                "item_id": it["item_id"], "query_id": it["query_id"], "condition": c,
                                "model_id": args.model_id, "ok": False, "error": f"DECODE_FAILED: {e}"[:500],
                                "utc": utcnow(),
                            }
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            n_error += 1
                        continue
                    image_urls = frames_to_image_urls(frames)
                    for it, c in by_clip[clip]:
                        prompt, provenance = build_prompt(it, c)
                        user_content = [{"type": "image_url", "image_url": {"url": u}} for u in image_urls]
                        user_content.append({"type": "text", "text": prompt})
                        msgs.append([
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": user_content},
                        ])
                        meta.append((it, c, {
                            "provenance": provenance,
                            "prompt": prompt,
                            "prompt_sha256": sha(prompt),
                            "frame_meta": frame_meta,
                        }))
                if not msgs:
                    continue
                try:
                    outs = llm.chat(
                        msgs, sampling_params=sp, use_tqdm=False,
                        chat_template_kwargs={"enable_thinking": False},
                    )
                except Exception as e:
                    for it, c, m in meta:
                        row = {
                            "item_id": it["item_id"], "query_id": it["query_id"], "condition": c,
                            "model_id": args.model_id, "ok": False, "error": f"GENERATION_FAILED: {e}"[:500],
                            "utc": utcnow(),
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        n_error += 1
                    continue
                for out, (it, c, m) in zip(outs, meta):
                    raw = out.outputs[0].text if out.outputs else ""
                    letter = parse_letter(raw)
                    correct = it["correct_presented_letter"]
                    is_correct = bool(letter == correct)
                    if letter is None:
                        n_parse_fail += 1
                    else:
                        n_ok += 1
                    row = {
                        "item_id": it["item_id"],
                        "query_id": it["query_id"],
                        "query_clip": it["query_clip"],
                        "source_id": it["source_id"],
                        "condition": c,
                        "model_id": args.model_id,
                        "question": it["question"],
                        "presented_choices": it["presented_choices"],
                        "correct_presented_letter": correct,
                        "correct_action": it["correct_action"],
                        "negative_action": it.get("negative_action"),
                        "evidence": it["conditions"][c].get("evidence"),
                        "evidence_provenance": m["provenance"],
                        "evidence_clip": it["conditions"][c].get("evidence_clip"),
                        "raw_output": raw,
                        "parsed_letter": letter,
                        "selected_text": it["presented_choices"].get(letter) if letter else None,
                        "is_correct": is_correct,
                        "ok": True,
                        "prompt_sha256": m["prompt_sha256"],
                        "frame_meta": m["frame_meta"],
                        "utc": utcnow(),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                # VRAM telemetry is best-effort and non-blocking.
                try:
                    import subprocess
                    used = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        text=True,
                    ).strip().splitlines()[0]
                    peak_vram = max(peak_vram, int(used))
                except Exception:
                    pass
                receipt.update({
                    "n_rows_written": n_ok + n_parse_fail + n_error,
                    "n_parse_fail": n_parse_fail,
                    "n_error": n_error,
                    "peak_vram_mib": peak_vram,
                    "elapsed_sec": round(time.time() - t0, 1),
                    "current_group": gi // max(1, args.clip_group_size),
                    "n_groups": (len(clip_order) + args.clip_group_size - 1) // args.clip_group_size,
                    "updated_utc": utcnow(),
                })
                receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        try:
            llm.shutdown()  # type: ignore[attr-defined]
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

    receipt.update({
        "status": "COMPLETED",
        "finished_utc": utcnow(),
        "n_rows_written": n_ok + n_parse_fail + n_error,
        "n_parse_fail": n_parse_fail,
        "n_error": n_error,
        "peak_vram_mib": peak_vram,
        "elapsed_sec": round(time.time() - t0, 1),
    })
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("status", "n_rows_written", "n_parse_fail", "n_error", "elapsed_sec", "peak_vram_mib")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
