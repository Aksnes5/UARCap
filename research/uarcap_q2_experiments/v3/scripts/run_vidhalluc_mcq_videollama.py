#!/usr/bin/env python3
"""V3 VidHalluc ACH controlled MCQ runner for the frozen EVCap/Video-LLaMA model.

The model is the existing EVCap cross-gating checkpoint with the existing
Video-LLaMA 7B Q-Former and Vicuna-7B-v1.3 language model.  This script does not
modify the frozen inference source.  It supplies the same official question,
four options, fixed option order and controlled text evidence as the Qwen V3 run.
No evidence video is supplied; this is a controlled text-evidence intervention.
"""
from __future__ import annotations

import argparse
import base64
import collections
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

EV_ROOT = Path("/home/bn/uar_v06_runtime/evcap_work")
V3_ROOT = Path("/home/bn/uarcap_q2_runtime/v3")
DEFAULT_MANIFEST = V3_ROOT / "samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl"
DEFAULT_VIDEO_DIR = Path("/home/bn/uarcap_q2_runtime/data/vidhalluc/videos/ACH")
CKPT = Path("/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/EVCapCode/outputs/train_evcap_msrvtt_quality_text/train_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_review.pt")
LLM = Path("/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/models/vicuna-7b-v1.3")
VIDEO_FEATURES = Path("/home/bn/videoufo_research/features/videollama_faithful_v2")
TORCH_HOME = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache"
GPU_LOCK = "/home/bn/videoufo_research/gpu.lock"
GPU_UUID = "GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d"
MODEL_ID = "videollama_evcap_frozen_v08"
CHECKPOINT_SHA = "a8b5af79d55a2c7e684771475d645be6373208bdaae5a4211bee556581eb8002"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def parse_letter(raw: str) -> str | None:
    import re
    s = str(raw or "").strip().upper()
    m = re.match(r"^\s*[\(\[]?\s*([ABCD])\s*[\)\].:]?", s)
    if m:
        return m.group(1)
    m = re.search(r"(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*[\(\[]?\s*([ABCD])\b", s)
    if m:
        return m.group(1)
    m = re.search(r"\b([ABCD])\b", s)
    return m.group(1) if m else None


def decode_frames(path: Path, num_frames: int = 16, max_side: int = 448) -> tuple[list[np.ndarray], dict]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OPEN_FAILED {path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if max_side and max(h, w) > max_side:
            scale = max_side / max(h, w)
            frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        frames.append(frame[:, :, ::-1].copy())
    cap.release()
    if not frames:
        raise ValueError(f"EMPTY_VIDEO {path}")
    idx = np.linspace(0, len(frames) - 1, num_frames, dtype=int).tolist()
    unique = sorted(set(idx))
    return [frames[i] for i in idx], {
        "decoded_total_frames": len(frames), "requested_frames": num_frames,
        "frame_indices": idx, "unique_frame_indices": unique,
        "n_unique_frames": len(unique), "padding_repeated": len(unique) < num_frames,
        "padding_repeated_count": num_frames - len(unique),
        "sampling": "uniform_linspace_cv2",
    }


def preprocess(frames: list[np.ndarray], device: str):
    import torch
    from PIL import Image
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize(224), transforms.CenterCrop((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return torch.stack([tf(Image.fromarray(x.astype(np.uint8), mode="RGB")) for x in frames], dim=0).to(device)


def prompt_template(item: dict) -> str:
    lines = [
        "###Human: <Video><VideoHere></Video>",
        "Similar videos <Video><VideoHere></Video> show",
        "{}.",
        f"Question: {item['question']}",
        "Options:",
    ]
    for letter in "ABCD":
        lines.append(f"{letter}. {item['presented_choices'][letter]}")
    lines += ["Answer with exactly one option letter (A, B, C, or D) and nothing else.", "###Assistant: "]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--conditions", default="A0,NEU,NEG,POS_EXTERNAL,POS_ORACLE_SELF")
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--beam-width", type=int, default=5)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(args.manifest)
    # Deterministic, result-independent technical pilot subset: lowest item_id.
    items = sorted(items, key=lambda x: x["item_id"])[: args.limit]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    out_path = args.out_dir / "predictions.jsonl"
    done = set()
    if out_path.is_file():
        for r in read_jsonl(out_path):
            if r.get("ok"):
                done.add((r["item_id"], r["condition"]))
    tasks = [(it, c) for it in items for c in conditions
             if it["conditions"].get(c, {}).get("evidence") and (it["item_id"], c) not in done]
    receipt = {
        "schema": "uarcap_q2_v3.videollama_mcq_run.v1", "status": "RUNNING", "started_utc": utcnow(),
        "model_id": MODEL_ID, "model_family": "EVCap + Video-LLaMA Q-Former + Vicuna-7B-v1.3",
        "checkpoint": str(CKPT), "checkpoint_sha256": CHECKPOINT_SHA,
        "llm_model": str(LLM), "video_feature_dir": str(VIDEO_FEATURES),
        "manifest": str(args.manifest), "conditions": conditions,
        "n_items": len(items), "n_tasks_total": len(tasks), "n_done_before": len(done),
        "query_video_used": True, "evidence_video_used": False,
        "evidence_type": "official-action text evidence; no evidence video",
        "technical_pilot": args.limit <= 100,
    }
    os.environ["TORCH_HOME"] = TORCH_HOME
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.chdir(EV_ROOT)
    sys.path.insert(0, str(EV_ROOT))
    import torch
    from collections import OrderedDict
    from models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5 import EVCap
    from uarcap_q2.common.gpu_lock import GPULockConfig, acquire_cooperative_gpu_lock

    # The constructor needs JSON paths; per-item cap/sims are installed dynamically below.
    tmp = args.out_dir
    (tmp / "_empty_cap.json").write_text("{}\n")
    (tmp / "_empty_sims.json").write_text("{}\n")
    lock_cfg = GPULockConfig(lock_path=Path(GPU_LOCK), run_id="v3_videollama_mcq",
                             gpu_uuid=GPU_UUID, require_nvidia_smi_idle=True, sidecar_dir=args.out_dir)
    t0 = time.time()
    peak_vram = 0
    n_ok = n_parse = n_err = 0
    with acquire_cooperative_gpu_lock(lock_cfg):
        model = EVCap(
            ext_path=str(tmp / "_empty_cap.json"), vit_model="eva_clip_g",
            q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
            img_size=224, drop_path_rate=0, use_grad_checkpoint=False, vit_precision="fp16",
            freeze_vit=True, freeze_qformer=True, num_query_token=32, num_query_token_txt=8,
            topn=1, text_topn=1, visual_topn=0, llama_model=str(LLM),
            prompt_path=str(EV_ROOT / "prompts/prompt_evcap_msrvtt_detail_smallcap_prompt5.txt"),
            prompt_template="###Human: {} ###Assistant: ", max_txt_len=128, end_sym="\n",
            low_resource=False, device_8bit=0, bs=1, frames=args.num_frames, retriever=True,
            num_video_query_token=32, freeze_video_qformer=True, freeze_qformer_txt=True,
            load_video_feature=True, share_query_tokens=True, freeze_llm=True,
            sim_scores_path=str(tmp / "_empty_sims.json"), video_feature_dir=str(VIDEO_FEATURES),
            use_fusion=True, deterministic=True, external_features=False, no_retrieval=False,
        )
        state = torch.load(CKPT, map_location=args.device)["model"]
        model.load_state_dict(OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in state.items()), strict=False)
        model.to(args.device)
        model.eval()
        tokenizer = model.llama_tokenizer
        with out_path.open("a", encoding="utf-8") as f:
            for it, condition in tasks:
                vpath = args.video_dir / f"{it['query_clip']}.mp4"
                try:
                    frames, fmeta = decode_frames(vpath, args.num_frames, args.max_side)
                    image = preprocess(frames, args.device)
                except Exception as exc:
                    f.write(json.dumps({"item_id": it["item_id"], "query_id": it["query_id"], "condition": condition,
                                        "model_id": MODEL_ID, "ok": False, "error": f"DECODE_FAILED: {exc}"[:500], "utc": utcnow()}) + "\n")
                    n_err += 1
                    continue
                cond = it["conditions"][condition]
                # A0 is strictly zero external evidence.  The null-evidence sentence
                # is not an external concept and is omitted from the EVCap text slot.
                evidence = "" if condition == "A0" else str(cond.get("evidence") or "")
                # text-evidence only; no evidence video is loaded
                model.prompt_list = [prompt_template(it)]
                model.cap = {it["item_id"]: [[evidence] if evidence else [], [0.0] if evidence else [], [[cond.get("evidence_clip")]] if evidence else []]}
                model.sims_scores = {it["item_id"]: [[evidence] if evidence else [], [0.0] if evidence else []]}
                model.text_topn = 1 if evidence else 0
                model.visual_topn = 0
                model.topn = 1 if evidence else 0
                prompt = model.prompt_list[0].replace("{}", evidence)
                try:
                    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
                        image = image.unsqueeze(0).reshape(-1, 3, 224, 224)
                        qform, atts, vproj = model.encode_img(image, [it["item_id"]], None, bs=1)
                        pemb, patts = model.prompt_wrap(qform, atts, model.prompt_list, [it["item_id"]], vproj)
                        bos = torch.ones([1, 1], dtype=torch.long, device=args.device) * tokenizer.bos_token_id
                        embeddings = torch.cat([model.llama_model.model.embed_tokens(bos), pemb], dim=1)
                        # The frozen model is a caption generator, not an instruction-following
                        # chat model.  Score each complete option text as a conditional sequence
                        # continuation, with length-normalized log probability.  No letter-token
                        # prior and no free-form answer parsing are used.
                        prompt_len = embeddings.shape[1]
                        scores = {}
                        score_detail = {}
                        for letter_cand in "ABCD":
                            option_text = str(it["presented_choices"][letter_cand])
                            ids = tokenizer.encode(" " + option_text, add_special_tokens=False)
                            if not ids:
                                score_detail[letter_cand] = {"tokens": [], "sum_logprob": None, "mean_logprob": None}
                                scores[letter_cand] = float("-inf")
                                continue
                            tok = torch.tensor(ids, dtype=torch.long, device=args.device)
                            opt_emb = model.llama_model.model.embed_tokens(tok).unsqueeze(0)
                            full_emb = torch.cat([embeddings, opt_emb], dim=1)
                            attn = torch.ones(full_emb.shape[:2], dtype=torch.long, device=args.device)
                            out = model.llama_model(inputs_embeds=full_emb, attention_mask=attn, return_dict=True)
                            logits = out.logits[0]
                            start = prompt_len - 1
                            logp = torch.log_softmax(logits[start:start + len(ids), :], dim=-1)
                            vals = logp.gather(1, tok.unsqueeze(1)).squeeze(1)
                            total = float(vals.sum().item())
                            mean = float(vals.mean().item())
                            scores[letter_cand] = mean
                            score_detail[letter_cand] = {"tokens": ids, "sum_logprob": total, "mean_logprob": mean}
                        letter = max(scores, key=scores.get)
                        raw = letter
                    if letter is None:
                        n_parse += 1
                    else:
                        n_ok += 1
                    f.write(json.dumps({
                        "item_id": it["item_id"], "query_id": it["query_id"], "query_clip": it["query_clip"],
                        "source_id": it["source_id"], "condition": condition, "model_id": MODEL_ID,
                        "question": it["question"], "presented_choices": it["presented_choices"],
                        "correct_presented_letter": it["correct_presented_letter"],
                        "correct_action": it["correct_action"], "negative_action": it.get("negative_action"),
                        "evidence": evidence, "evidence_provenance": cond.get("provenance"),
                        "evidence_clip": cond.get("evidence_clip"), "evidence_video_used": False,
                        "raw_output": raw, "parsed_letter": letter,
                        "option_text_scores": scores if 'scores' in locals() else None,
                        "option_text_score_detail": score_detail if 'score_detail' in locals() else None,
                        "answer_scoring": "OPTION_TEXT_CONDITIONAL_MEAN_LOGPROB",
                        "selected_text": it["presented_choices"].get(letter) if letter else None,
                        "is_correct": bool(letter == it["correct_presented_letter"]),
                        "ok": True, "prompt_sha256": sha(prompt), "prompt": prompt,
                        "frame_meta": fmeta, "utc": utcnow(),
                    }, ensure_ascii=False) + "\n")
                    f.flush(); os.fsync(f.fileno())
                except Exception as exc:
                    f.write(json.dumps({"item_id": it["item_id"], "query_id": it["query_id"], "condition": condition,
                                        "model_id": MODEL_ID, "ok": False, "error": f"GENERATION_FAILED: {exc}"[:500], "utc": utcnow()}) + "\n")
                    n_err += 1; f.flush()
                try:
                    import subprocess
                    used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])
                    peak_vram = max(peak_vram, used)
                except Exception:
                    pass
                receipt.update({"n_rows_written": n_ok + n_parse + n_err, "n_parse_fail": n_parse,
                                "n_error": n_err, "peak_vram_mib": peak_vram,
                                "elapsed_sec": round(time.time() - t0, 1), "updated_utc": utcnow()})
                (args.out_dir / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        try:
            del model
            torch.cuda.empty_cache()
        except Exception:
            pass
    receipt.update({"status": "COMPLETED", "finished_utc": utcnow(), "n_rows_written": n_ok + n_parse + n_err,
                    "n_parse_fail": n_parse, "n_error": n_err, "peak_vram_mib": peak_vram,
                    "elapsed_sec": round(time.time() - t0, 1)})
    (args.out_dir / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "n_rows_written", "n_parse_fail", "n_error", "elapsed_sec", "peak_vram_mib")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
