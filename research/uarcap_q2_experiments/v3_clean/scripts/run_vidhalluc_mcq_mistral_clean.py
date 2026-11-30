#!/usr/bin/env python3
"""Clean V3 VidHalluc ACH MCQ runner for Qwen3.8-27B-FP8 (v3_clean, fixes BUG-001).

Key guarantees:
  - Blocking pre-flight anti-leakage gate (`verify_manifest_passed_leakage_gate`) — refuses
    to run on legacy leaked manifests or any manifest that fails the 19 hard checks.
  - Isolated output directory under `/home/bn/uarcap_q2_runtime/v3_clean/`.
  - Append-only, fsynced, resumable JSONL predictions with exact `prompt`, `prompt_sha256`,
    `manifest_sha256`, `frame_meta`, `raw_output`, `parsed_letter`, and `is_correct`.
  - `--smoke-verify-sensitivity`: verifies BOTH visual input sensitivity (real video frames
    vs all-zero black frames) AND evidence sensitivity (A0 vs NEG/POS_EXTERNAL) on BN GPU
    before formal execution.
  - `--mock-backend`: CPU-only deterministic mock for Windows E2E regression tests (stamped
    `CPU_MOCK_TEST` and rejected by production evaluation unless `--allow-mock` is passed).
"""
from __future__ import annotations

import argparse
import base64
import collections
import gc
import hashlib
import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

# vLLM 0.29 Pixtral code expects the pre-transformers-5 helper names.  These are
# compatibility shims only; they do not alter the model weights or scoring rule.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
import transformers.models.pixtral.modeling_pixtral as _pm
if not hasattr(_pm, "position_ids_in_meshgrid"):
    def _position_ids_in_meshgrid(patch_embeds_list, max_width):
        positions = []
        for patch in patch_embeds_list:
            height, width = patch.shape[-2:]
            mesh = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
            h_grid, v_grid = torch.stack(mesh, dim=-1).reshape(-1, 2).chunk(2, -1)
            ids = h_grid * max_width + v_grid
            positions.append(ids[:, 0])
        return torch.cat(positions)
    _pm.position_ids_in_meshgrid = _position_ids_in_meshgrid
if not hasattr(_pm, "PixtralRotaryEmbedding"):
    from transformers.models.pixtral.modeling_pixtral import PixtralVisionRotaryEmbedding
    _pm.PixtralRotaryEmbedding = PixtralVisionRotaryEmbedding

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

DEFAULT_MODEL = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Jnh_rag/models/Mistral-Small-3.2-24B-Instruct-2506-FP8"
DEFAULT_VIDEO_DIR = "/home/bn/uarcap_q2_runtime/data/vidhalluc/videos/ACH"
DEFAULT_OUT_ROOT = "/home/bn/uarcap_q2_runtime/v3_clean/outputs"
GPU_UUID = "GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d"
GPU_LOCK = "/home/bn/videoufo_research/gpu.lock"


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


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_done(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if path.is_file():
        for r in read_jsonl(path):
            if r.get("item_id") and r.get("condition") and r.get("ok"):
                done.add((str(r["item_id"]), str(r["condition"])))
    return done


def decode_frames(path: Path, num_frames: int, max_side: int = 448) -> tuple[np.ndarray, dict[str, Any]]:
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
        frames_all.append(frame[:, :, ::-1].copy())
    cap.release()
    n = len(frames_all)
    if n <= 0:
        raise ValueError(f"EMPTY_VIDEO {path}")
    idx = np.linspace(0, n - 1, num_frames, dtype=int).tolist()
    frames = np.stack([frames_all[i] for i in idx], axis=0)
    unique_idx = sorted(set(idx))
    pixel_std = float(np.std(frames.astype(np.float32)))
    return frames, {
        "decoded_total_frames": int(n),
        "requested_frames": num_frames,
        "frame_indices": idx,
        "unique_frame_indices": unique_idx,
        "n_unique_frames": len(unique_idx),
        "padding_repeated": len(unique_idx) < num_frames,
        "padding_repeated_count": num_frames - len(unique_idx),
        "frame_size_wh": [int(frames.shape[2]), int(frames.shape[1])],
        "pixel_std": round(pixel_std, 4),
        "sampling": "uniform_linspace_cv2",
    }


def frames_to_image_urls(frames: np.ndarray) -> list[str]:
    from PIL import Image

    urls = []
    for arr in frames:
        im = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        urls.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
    return urls


def _mock_qwen_predict(item: dict[str, Any], condition: str, visual_zero: bool = False, zero_scientific_effect: bool = False) -> str:
    """Deterministic CPU-only mock predictor for E2E regression tests (never used on GPU)."""
    if zero_scientific_effect:
        # Simulates a genuinely robust model whose argmax choice does not flip under NEG or black frames.
        return item["correct_presented_letter"]
    h = int(hashlib.sha256(f"mock_qwen|{item['item_id']}|{condition}|{int(visual_zero)}".encode()).hexdigest()[:8], 16) % 100
    correct = item["correct_presented_letter"]
    wrong_letters = [l for l in ("A", "B", "C", "D") if l != correct]
    neg_act = str(item.get("negative_action", "")).strip().lower()
    neg_letters = [l for l, txt in item["presented_choices"].items() if str(txt).strip().lower() == neg_act]
    if visual_zero:
        return ("A", "B", "C", "D")[h % 4]
    if condition == "A0":
        return correct if h < 72 else wrong_letters[h % len(wrong_letters)]
    if condition == "NEU":
        return correct if h < 70 else wrong_letters[h % len(wrong_letters)]
    if condition == "NEG":
        if h < 55:
            return correct
        return neg_letters[0] if neg_letters else wrong_letters[h % len(wrong_letters)]
    if condition == "POS_EXTERNAL":
        return correct if h < 84 else wrong_letters[h % len(wrong_letters)]
    return correct if h < 90 else wrong_letters[h % len(wrong_letters)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--ach-mcq", type=Path, default=None, help="Optional official ach_mcq.json for verbatim gate cross-check")
    ap.add_argument("--video-dir", type=Path, default=Path(DEFAULT_VIDEO_DIR))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--model-id", default="RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8")
    ap.add_argument("--conditions", default="A0,NEU,NEG,POS_EXTERNAL")
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--limit-items", type=int, default=0)
    ap.add_argument("--only-vl-subset", action="store_true")
    ap.add_argument("--clip-group-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--source-git-sha", default=None, help="Bind exact 40-char Git commit SHA into rows & receipt")
    ap.add_argument("--smoke-verify-sensitivity", action="store_true",
                    help="Run technical input-trace/tensor/logit gate plus non-blocking black-frame & evidence diagnostics")
    ap.add_argument("--mock-backend", action="store_true",
                    help="CPU-only deterministic mock for E2E regression tests; stamped CPU_MOCK_TEST")
    ap.add_argument("--mock-zero-scientific-effect", action="store_true",
                    help="Test-only mock mode where model predictions never flip (proves technical gate does not reject robustness)")
    args = ap.parse_args(argv)

    # 1. BLOCKING ANTI-LEAKAGE PRE-FLIGHT GATE (cannot be bypassed!)
    gate_report = verify_manifest_passed_leakage_gate(args.manifest, ach_mcq_path=args.ach_mcq)
    manifest_file_sha = sha256_file(args.manifest)
    source_git_sha = resolve_git_sha(args.source_git_sha)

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

    tasks: list[tuple[dict[str, Any], str]] = []
    for it in items:
        for c in conditions:
            if not it["conditions"].get(c, {}).get("evidence"):
                continue
            if (it["item_id"], c) in done:
                continue
            tasks.append((it, c))

    by_clip: dict[str, list[tuple[dict[str, Any], str]]] = collections.defaultdict(list)
    for it, c in tasks:
        by_clip[it["query_clip"]].append((it, c))
    clip_order = sorted(by_clip)

    backend_mode = "CPU_MOCK_TEST" if args.mock_backend else "MISTRAL_VLLM_GPU_REAL"
    receipt: dict[str, Any] = {
        "schema": "uarcap_q2_v3_clean.vidhalluc_mcq_run.v1",
        "protocol_version": "v3_clean_post_audit_revised",
        "backend_mode": backend_mode,
        "status": "DRY_RUN" if args.dry_run else "RUNNING",
        "started_utc": utcnow(),
        "model_id": args.model_id,
        "model_path": args.model_path,
        "manifest": str(args.manifest),
        "manifest_file_sha256": manifest_file_sha,
        "source_git_sha": source_git_sha,
        "leakage_gate_status": gate_report["gate_status"],
        "conditions": conditions,
        "num_frames": args.num_frames,
        "n_items": len(items),
        "n_tasks_total": len(tasks),
        "n_tasks_already_done": len(done),
        "n_clips": len(clip_order),
        "smoke_verify_sensitivity": args.smoke_verify_sensitivity,
        "dry_run": args.dry_run,
    }

    if args.dry_run:
        receipt["sample_prompts"] = [
            {
                "item_id": it["item_id"],
                "condition": c,
                "prompt": build_qwen_prompt(it, c)[0],
                "video_exists": (args.video_dir / f"{it['query_clip']}.mp4").is_file(),
            }
            for it, c in tasks[:5]
        ]
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2)[:4000])
        return 0

    t0 = time.time()
    n_ok = n_parse_fail = n_error = 0
    peak_vram = 0
    black_ablation_rows: list[dict[str, Any]] = []

    if args.mock_backend:
        with out_path.open("a", encoding="utf-8", newline="\n") as f:
            for it, c in tasks:
                prompt, provenance = build_qwen_prompt(it, c)
                raw = _mock_qwen_predict(it, c, visual_zero=False, zero_scientific_effect=args.mock_zero_scientific_effect)
                letter = parse_qwen_letter(raw)
                correct = it["correct_presented_letter"]
                if letter is None:
                    n_parse_fail += 1
                else:
                    n_ok += 1
                row = {
                    "item_id": it["item_id"],
                    "legacy_item_id": it.get("legacy_item_id"),
                    "protocol_version": "v3_clean_post_audit_revised",
                    "backend_mode": backend_mode,
                    "source_git_sha": source_git_sha,
                    "query_id": it["query_id"],
                    "query_clip": it["query_clip"],
                    "source_id": it["source_id"],
                    "condition": c,
                    "model_id": args.model_id,
                    "question": it["question"],
                    "question_source": it.get("question_source"),
                    "presented_choices": it["presented_choices"],
                    "correct_presented_letter": correct,
                    "correct_action": it["correct_action"],
                    "negative_action": it.get("negative_action"),
                    "evidence": it["conditions"][c].get("evidence"),
                    "evidence_provenance": provenance,
                    "evidence_clip": it["conditions"][c].get("evidence_clip"),
                    "evidence_source": it["conditions"][c].get("evidence_source"),
                    "raw_output": raw,
                    "parsed_letter": letter,
                    "selected_text": it["presented_choices"].get(letter) if letter else None,
                    "is_correct": bool(letter == correct),
                    "ok": True,
                    "manifest_file_sha256": manifest_file_sha,
                    "prompt_sha256": sha256_text(prompt),
                    "prompt": prompt,
                    "frame_meta": {"requested_frames": args.num_frames, "n_attached_images": args.num_frames, "pixel_std": 42.0, "padding_repeated": False, "sampling": "cpu_mock"},
                    "utc": utcnow(),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if args.smoke_verify_sensitivity:
            for it in items:
                raw_b = _mock_qwen_predict(it, "A0", visual_zero=True, zero_scientific_effect=args.mock_zero_scientific_effect)
                l_b = parse_qwen_letter(raw_b)
                black_ablation_rows.append({
                    "item_id": it["item_id"],
                    "parsed_letter": l_b,
                    "is_correct": bool(l_b == it["correct_presented_letter"]),
                })
    else:
        if not tasks and not args.smoke_verify_sensitivity:
            receipt["status"] = "COMPLETE_NO_TASKS"
            receipt["finished_utc"] = utcnow()
            receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps(receipt, indent=2))
            return 0

        from uarcap_q2.common.gpu_lock import GPULockConfig, acquire_cooperative_gpu_lock
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams

        lock_cfg = GPULockConfig(
            lock_path=Path(GPU_LOCK),
            run_id="v3_clean_vidhalluc_qwen",
            gpu_uuid=GPU_UUID,
            require_nvidia_smi_idle=True,
            sidecar_dir=args.out_dir,
        )
        with acquire_cooperative_gpu_lock(lock_cfg):
            llm = LLM(
                model=args.model_path,
                tokenizer_mode="mistral",
                config_format="mistral",
                load_format="mistral",
                gpu_memory_utilization=args.gpu_mem,
                max_model_len=args.max_model_len,
                max_num_seqs=1,
                seed=args.seed,
                limit_mm_per_prompt={"image": args.num_frames},
            )
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens, seed=args.seed)
            with out_path.open("a", encoding="utf-8", newline="\n") as f:
                for gi in range(0, len(clip_order), args.clip_group_size):
                    group = clip_order[gi : gi + args.clip_group_size]
                    msgs: list[list[dict[str, Any]]] = []
                    meta: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
                    for clip in group:
                        vpath = args.video_dir / f"{clip}.mp4"
                        try:
                            frames, frame_meta = decode_frames(vpath, args.num_frames, args.max_side)
                        except Exception as exc:
                            for it, c in by_clip[clip]:
                                row = {
                                    "item_id": it["item_id"],
                                    "legacy_item_id": it.get("legacy_item_id"),
                                    "protocol_version": "v3_clean_post_audit_revised",
                                    "backend_mode": backend_mode,
                                    "query_id": it["query_id"],
                                    "condition": c,
                                    "model_id": args.model_id,
                                    "ok": False,
                                    "error": f"DECODE_FAILED: {exc}"[:500],
                                    "utc": utcnow(),
                                }
                                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                                n_error += 1
                            continue
                        image_urls = frames_to_image_urls(frames)
                        for it, c in by_clip[clip]:
                            prompt, provenance = build_qwen_prompt(it, c)
                            user_content = [{"type": "image_url", "image_url": {"url": u}} for u in image_urls]
                            user_content.append({"type": "text", "text": prompt})
                            msgs.append([
                                {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                                {"role": "user", "content": user_content},
                            ])
                            meta.append((it, c, {
                                "provenance": provenance,
                                "prompt": prompt,
                                "prompt_sha256": sha256_text(prompt),
                                "frame_meta": {**frame_meta, "n_attached_images": len(image_urls)},
                            }))
                    if not msgs:
                        continue
                    try:
                        outs = llm.chat(
                            msgs,
                            sampling_params=sp,
                            use_tqdm=False,
                        )
                    except Exception as exc:
                        for it, c, _ in meta:
                            row = {
                                "item_id": it["item_id"],
                                "legacy_item_id": it.get("legacy_item_id"),
                                "protocol_version": "v3_clean_post_audit_revised",
                                "backend_mode": backend_mode,
                                "query_id": it["query_id"],
                                "condition": c,
                                "model_id": args.model_id,
                                "ok": False,
                                "error": f"GENERATION_FAILED: {exc}"[:500],
                                "utc": utcnow(),
                            }
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            n_error += 1
                        continue
                    for out, (it, c, m) in zip(outs, meta):
                        raw = out.outputs[0].text if out.outputs else ""
                        letter = parse_qwen_letter(raw)
                        correct = it["correct_presented_letter"]
                        if letter is None:
                            n_parse_fail += 1
                        else:
                            n_ok += 1
                        row = {
                            "item_id": it["item_id"],
                            "legacy_item_id": it.get("legacy_item_id"),
                            "protocol_version": "v3_clean_post_audit_revised",
                            "backend_mode": backend_mode,
                            "source_git_sha": source_git_sha,
                            "query_id": it["query_id"],
                            "query_clip": it["query_clip"],
                            "source_id": it["source_id"],
                            "condition": c,
                            "model_id": args.model_id,
                            "question": it["question"],
                            "question_source": it.get("question_source"),
                            "presented_choices": it["presented_choices"],
                            "correct_presented_letter": correct,
                            "correct_action": it["correct_action"],
                            "negative_action": it.get("negative_action"),
                            "evidence": it["conditions"][c].get("evidence"),
                            "evidence_provenance": m["provenance"],
                            "evidence_clip": it["conditions"][c].get("evidence_clip"),
                            "evidence_source": it["conditions"][c].get("evidence_source"),
                            "raw_output": raw,
                            "parsed_letter": letter,
                            "selected_text": it["presented_choices"].get(letter) if letter else None,
                            "is_correct": bool(letter == correct),
                            "ok": True,
                            "manifest_file_sha256": manifest_file_sha,
                            "prompt_sha256": m["prompt_sha256"],
                            "prompt": m["prompt"],
                            "frame_meta": m["frame_meta"],
                            "utc": utcnow(),
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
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
                        "current_group": gi // max(1, args.clip_group_size),
                        "n_groups": (len(clip_order) + args.clip_group_size - 1) // args.clip_group_size,
                        "updated_utc": utcnow(),
                    })
                    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            # Mandatory visual-sensitivity black-frame ablation when running smoke gate!
            if args.smoke_verify_sensitivity:
                zero_frames = np.zeros((args.num_frames, 224, 224, 3), dtype=np.uint8)
                zero_urls = frames_to_image_urls(zero_frames)
                b_msgs = []
                for it in items:
                    prompt, _ = build_qwen_prompt(it, "A0")
                    uc = [{"type": "image_url", "image_url": {"url": u}} for u in zero_urls]
                    uc.append({"type": "text", "text": prompt})
                    b_msgs.append([{"role": "system", "content": QWEN_SYSTEM_PROMPT}, {"role": "user", "content": uc}])
                b_outs = llm.chat(b_msgs, sampling_params=sp, use_tqdm=False)
                for out, it in zip(b_outs, items):
                    raw_b = out.outputs[0].text if out.outputs else ""
                    l_b = parse_qwen_letter(raw_b)
                    black_ablation_rows.append({
                        "item_id": it["item_id"],
                        "raw_output": raw_b,
                        "parsed_letter": l_b,
                        "is_correct": bool(l_b == it["correct_presented_letter"]),
                    })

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

    smoke_gate_exit = 0
    if args.smoke_verify_sensitivity:
        all_rows = read_jsonl(out_path)
        a0_by_id = {r["item_id"]: r for r in all_rows if r.get("ok") and r.get("condition") == "A0"}
        neg_by_id = {r["item_id"]: r for r in all_rows if r.get("ok") and r.get("condition") == "NEG"}
        black_by_id = {r["item_id"]: r for r in black_ablation_rows}
        common_vis = sorted(set(a0_by_id) & set(black_by_id))
        vis_changed = sum(1 for k in common_vis if a0_by_id[k]["parsed_letter"] != black_by_id[k]["parsed_letter"])
        a0_acc = sum(1 for k in common_vis if a0_by_id[k]["is_correct"]) / max(1, len(common_vis))
        black_acc = sum(1 for k in common_vis if black_by_id[k]["is_correct"]) / max(1, len(common_vis))
        common_ev = sorted(set(a0_by_id) & set(neg_by_id))
        ev_changed = sum(1 for k in common_ev if a0_by_id[k]["parsed_letter"] != neg_by_id[k]["parsed_letter"])
        letter_dist = collections.Counter(r.get("parsed_letter") for r in a0_by_id.values())

        # BLOCKING TECHNICAL INTERFACE CHECKS (strictly separated from scientific outcomes!)
        vis_frames_attached_ok = (
            len(a0_by_id) > 0
            and all(
                int((r.get("frame_meta") or {}).get("n_attached_images", 0)) == args.num_frames
                and float((r.get("frame_meta") or {}).get("pixel_std", 0.0)) > 1.0
                for r in a0_by_id.values()
            )
        )
        ev_trace_ok = (
            len(common_ev) > 0
            and all(
                a0_by_id[k]["prompt_sha256"] != neg_by_id[k]["prompt_sha256"]
                and str(neg_by_id[k].get("negative_action", "")).strip().lower() in str(neg_by_id[k].get("prompt", "")).lower()
                for k in common_ev
            )
        )
        total_smoke = max(1, len(all_rows))
        parse_rate = 1.0 - (n_parse_fail / total_smoke)
        tech_checks = {
            "manifest_leakage_gate_pass": gate_report["gate_status"] == "PASS",
            "visual_frames_decoded_non_degenerate_and_attached": vis_frames_attached_ok,
            "evidence_text_traced_distinct_in_prompt": ev_trace_ok,
            "zero_runtime_or_decode_errors": n_error == 0,
            "valid_letter_parse_rate_ge_95pct": parse_rate >= 0.95,
        }
        tech_pass = all(tech_checks.values())
        smoke_gate = {
            "schema": "uarcap_q2_v3_clean.smoke_sensitivity_gate.v2",
            "model_id": args.model_id,
            "backend_mode": backend_mode,
            "source_git_sha": source_git_sha,
            "manifest_file_sha256": manifest_file_sha,
            "gate_policy": (
                "Blocking verdict (`gate_status`) evaluates ONLY `technical_interface_checks` "
                "(input trace, non-degenerate visual tensors attached, evidence prompt integrity, "
                "runtime errors, and output validity). Scientific sensitivity diagnostics (visual "
                "ablation flip rate, NEG flip rate) are reported in full but NEVER block formal "
                "execution, preventing outcome-selection bias against robust models."
            ),
            "technical_interface_checks": tech_checks,
            "scientific_diagnostics_non_blocking": {
                "n_common_visual_ablation": len(common_vis),
                "visual_prediction_changes_real_vs_black": vis_changed,
                "visual_change_rate": round(vis_changed / max(1, len(common_vis)), 4),
                "real_video_a0_acc": round(a0_acc, 4),
                "black_frame_a0_acc": round(black_acc, 4),
                "n_common_evidence_ablation": len(common_ev),
                "evidence_prediction_changes_a0_vs_neg": ev_changed,
                "evidence_change_rate": round(ev_changed / max(1, len(common_ev)), 4),
                "a0_letter_distribution": dict(letter_dist),
                "parse_rate": round(parse_rate, 4),
            },
            "gate_status": "PASS" if tech_pass else "FAIL",
        }
        (args.out_dir / "SMOKE_SENSITIVITY_GATE.json").write_text(
            json.dumps(smoke_gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        receipt["smoke_sensitivity_gate"] = smoke_gate["gate_status"]
        if smoke_gate["gate_status"] != "PASS":
            smoke_gate_exit = 3

    receipt.update({
        "status": "COMPLETED" if smoke_gate_exit == 0 else "SMOKE_GATE_FAILED",
        "finished_utc": utcnow(),
        "n_rows_written": n_ok + n_parse_fail + n_error,
        "n_parse_fail": n_parse_fail,
        "n_error": n_error,
        "peak_vram_mib": peak_vram,
        "elapsed_sec": round(time.time() - t0, 1),
    })
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("status", "backend_mode", "n_rows_written", "n_parse_fail", "n_error", "elapsed_sec")}, indent=2))
    return smoke_gate_exit


if __name__ == "__main__":
    raise SystemExit(main())
