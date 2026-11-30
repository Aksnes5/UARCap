#!/usr/bin/env python3
"""Clean V3 VidHalluc ACH MCQ runner for frozen EVCap/Video-LLaMA (v3_clean, fixes BUG-001 & BUG-002).

Uses the exact shared production prompt & option-text continuation scorer in
`videollama_scoring_core.py`:
  - Blocking pre-flight anti-leakage gate (`verify_manifest_passed_leakage_gate`).
  - Clean option-text continuation prompt aligned with EVCap.prompt_wrap (2x `<VideoHere>`,
    1x `{}` slot, zero letter-only contradiction, zero dangling `show .`, zero `..`).
  - Clean SentencePiece continuation boundary encoding (zero bare space token 29871).
  - Exact BOS + prompt attention mask propagation + logits[prompt_len - 1 : prompt_len - 1 + L]
    alignment + per-token logprob persistence + tie & NaN/Inf guards.
  - Pre-frozen primary rule: `OPTION_TEXT_CLEAN_MEAN_LOGPROB` (`mean_logprob`), with
    `sum_logprob` and full per-token logprobs persisted for zero-GPU sensitivity analysis.
  - `--smoke-verify-sensitivity`: verifies BOTH visual input sensitivity (real video vs black
    frames L1 logprob shift & prediction change) AND evidence sensitivity (A0 vs NEG logprob
    shift), plus zero bare-space token 29871 & length-bias telemetry!
  - `--mock-backend`: CPU-only deterministic synthetic-logits mock exercising the EXACT
    `score_options_from_logits_fn` production scoring path for Windows E2E tests.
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
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

REPO_Q2 = Path(__file__).resolve().parents[2]
if str(REPO_Q2) not in sys.path:
    sys.path.insert(0, str(REPO_Q2))

from audit_vidhalluc_leakage_gate import sha256_file, verify_manifest_passed_leakage_gate
from videollama_scoring_core import (
    PRIMARY_SCORING_RULE,
    VIDEOLLAMA_CONTINUATION_ANCHOR,
    build_videollama_prompt_template,
    render_videollama_prompt,
    score_options_from_logits_fn,
    score_options_torch,
    sha256_text,
)

EV_ROOT = Path("/home/bn/uar_v06_runtime/evcap_work")
DEFAULT_VIDEO_DIR = Path("/home/bn/uarcap_q2_runtime/data/vidhalluc/videos/ACH")
CKPT = Path("/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/EVCapCode/outputs/train_evcap_msrvtt_quality_text/train_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_review.pt")
LLM = Path("/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/models/vicuna-7b-v1.3")
VIDEO_FEATURES = Path("/home/bn/videoufo_research/features/videollama_faithful_v2")
TORCH_HOME = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache"
HF_CACHE = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache"
GPU_LOCK = "/home/bn/videoufo_research/gpu.lock"
GPU_UUID = "GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d"
MODEL_ID = "videollama_evcap_frozen_v08"
CHECKPOINT_SHA = "a8b5af79d55a2c7e684771475d645be6373208bdaae5a4211bee556581eb8002"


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


def decode_frames(path: Path, num_frames: int = 16, max_side: int = 448) -> tuple[list[np.ndarray], dict[str, Any]]:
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
        "decoded_total_frames": len(frames),
        "requested_frames": num_frames,
        "frame_indices": idx,
        "unique_frame_indices": unique,
        "n_unique_frames": len(unique),
        "padding_repeated": len(unique) < num_frames,
        "padding_repeated_count": num_frames - len(unique),
        "sampling": "uniform_linspace_cv2",
    }


def preprocess(frames: list[np.ndarray], device: str):
    import torch
    from PIL import Image
    from torchvision import transforms

    tf = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return torch.stack([tf(Image.fromarray(x.astype(np.uint8), mode="RGB")) for x in frames], dim=0).to(device)


class _CPUWordTokenizer:
    """Deterministic SentencePiece-like tokenizer for CPU E2E mock testing only."""

    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self) -> None:
        self._w2i: dict[str, int] = {"▁": 29871}
        self._i2w: dict[int, str] = {29871: "▁"}

    def _tid(self, tok: str) -> int:
        if tok not in self._w2i:
            nid = 100 + len(self._w2i)
            self._w2i[tok] = nid
            self._i2w[nid] = tok
        return self._w2i[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        if text.startswith(" "):
            ids.append(29871)
        for w in text.strip().split():
            ids.append(self._tid(f"▁{w.lower()}"))
        return ids

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._i2w.get(i, f"<unk_{i}>") for i in ids]


def _mock_vl_score(
    item: dict[str, Any],
    condition: str,
    tok: _CPUWordTokenizer,
    visual_zero: bool = False,
    zero_scientific_effect: bool = False,
) -> dict[str, Any]:
    """Run the EXACT production `score_options_from_logits_fn` on deterministic synthetic logits."""
    prompt_len = 8
    correct = item["correct_presented_letter"]
    neg_act = str(item.get("negative_action", "")).strip().lower()
    neg_letters = {l for l, txt in item["presented_choices"].items() if str(txt).strip().lower() == neg_act}

    opt_first_toks = {}
    for l in ("A", "B", "C", "D"):
        enc = tok.encode(f"{VIDEOLLAMA_CONTINUATION_ANCHOR} {item['presented_choices'][l]}", add_special_tokens=False)
        anch = tok.encode(VIDEOLLAMA_CONTINUATION_ANCHOR, add_special_tokens=False)
        opt_first_toks[l] = enc[len(anch) :]

    seed_int = int(hashlib.sha256(f"vl_mock|{item['item_id']}|{condition}|{int(visual_zero)}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_int)

    def _logits_fn(cand_ids: list[int]) -> np.ndarray:
        seq_len = prompt_len + len(cand_ids)
        max_tid = max(cand_ids) + 16
        vsz = max(512, max_tid)
        arr = np.full((seq_len, vsz), -2.5, dtype=np.float64)
        matched = None
        for l, tids in opt_first_toks.items():
            if tids == cand_ids:
                matched = l
                break
        if zero_scientific_effect:
            # Continuous logits shift genuinely with video/evidence, while argmax stays on `correct`!
            base_boost = 4.0 if matched == correct else 0.0
            if visual_zero:
                base_boost -= 0.45
            if condition == "NEG":
                base_boost += 0.25 if matched in neg_letters else -0.10
        else:
            base_boost = 0.2 + float(rng.uniform(-0.3, 0.3))
            if not visual_zero and matched == correct:
                base_boost += 2.2
            if condition == "NEG" and matched in neg_letters:
                base_boost += 2.6 if (seed_int % 100) < 35 else 0.8
            if condition == "POS_EXTERNAL" and matched == correct:
                base_boost += 1.4
        for j, tid in enumerate(cand_ids):
            arr[prompt_len - 1 + j, tid] = base_boost
        return arr

    return score_options_from_logits_fn(
        presented_choices=item["presented_choices"],
        tokenizer=tok,
        prompt_len=prompt_len,
        logits_fn=_logits_fn,
        anchor_text=VIDEOLLAMA_CONTINUATION_ANCHOR,
        primary_rule=PRIMARY_SCORING_RULE,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--ach-mcq", type=Path, default=None)
    ap.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 means all items in manifest (or vl_subset if --only-vl-subset)")
    ap.add_argument("--only-vl-subset", action="store_true")
    ap.add_argument("--conditions", default="A0,NEU,NEG,POS_EXTERNAL")
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--source-git-sha", default=None, help="Bind exact 40-char Git commit SHA into rows & receipt")
    ap.add_argument("--smoke-verify-sensitivity", action="store_true",
                    help="Run technical visual-embedding/logit/29871 gate plus non-blocking scientific diagnostics")
    ap.add_argument("--mock-backend", action="store_true",
                    help="CPU-only synthetic-logits mock for E2E regression tests; stamped CPU_MOCK_TEST")
    ap.add_argument("--mock-zero-scientific-effect", action="store_true",
                    help="Test-only mock mode with genuine logit sensitivity but 0 argmax flips")
    args = ap.parse_args(argv)

    # 1. BLOCKING ANTI-LEAKAGE PRE-FLIGHT GATE
    gate_report = verify_manifest_passed_leakage_gate(args.manifest, ach_mcq_path=args.ach_mcq)
    manifest_file_sha = sha256_file(args.manifest)
    source_git_sha = resolve_git_sha(args.source_git_sha)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(args.manifest)
    if args.only_vl_subset:
        items = [x for x in items if x.get("vl_secondary_subset")]
    items = sorted(items, key=lambda x: x["item_id"])
    if args.limit:
        items = items[: args.limit]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    out_path = args.out_dir / "predictions.jsonl"
    receipt_path = args.out_dir / "run_receipt.json"
    done: set[tuple[str, str]] = set()
    if out_path.is_file():
        for r in read_jsonl(out_path):
            if r.get("ok"):
                done.add((str(r["item_id"]), str(r["condition"])))

    tasks = [
        (it, c)
        for it in items
        for c in conditions
        if it["conditions"].get(c, {}).get("evidence") and (it["item_id"], c) not in done
    ]

    backend_mode = "CPU_MOCK_TEST" if args.mock_backend else "EVCAP_VIDEOLLAMA_GPU_REAL"
    receipt: dict[str, Any] = {
        "schema": "uarcap_q2_v3_clean.videollama_mcq_run.v1",
        "protocol_version": "v3_clean_post_audit_revised",
        "backend_mode": backend_mode,
        "primary_scoring_rule": PRIMARY_SCORING_RULE,
        "status": "DRY_RUN" if args.dry_run else "RUNNING",
        "started_utc": utcnow(),
        "model_id": MODEL_ID,
        "model_family": "EVCap + Video-LLaMA Q-Former + Vicuna-7B-v1.3",
        "checkpoint": str(CKPT),
        "checkpoint_sha256": CHECKPOINT_SHA,
        "llm_model": str(LLM),
        "video_feature_dir": str(VIDEO_FEATURES),
        "manifest": str(args.manifest),
        "manifest_file_sha256": manifest_file_sha,
        "source_git_sha": source_git_sha,
        "leakage_gate_status": gate_report["gate_status"],
        "conditions": conditions,
        "n_items": len(items),
        "n_tasks_total": len(tasks),
        "n_done_before": len(done),
        "query_video_used": True,
        "evidence_video_used": False,
        "smoke_verify_sensitivity": args.smoke_verify_sensitivity,
        "dry_run": args.dry_run,
    }

    if args.dry_run:
        receipt["sample_prompts"] = [
            {
                "item_id": it["item_id"],
                "condition": c,
                "rendered_prompt": render_videollama_prompt(it, c)[0],
                "video_exists": (args.video_dir / f"{it['query_clip']}.mp4").is_file(),
            }
            for it, c in tasks[:4]
        ]
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2)[:4000])
        return 0

    t0 = time.time()
    peak_vram = 0
    n_ok = n_parse_fail = n_err = 0
    black_ablation: dict[str, dict[str, Any]] = {}
    visual_emb_l2_diffs: list[float] = []

    if args.mock_backend:
        tok = _CPUWordTokenizer()
        with out_path.open("a", encoding="utf-8", newline="\n") as f:
            for it, condition in tasks:
                rendered_prompt, provenance = render_videollama_prompt(it, condition)
                cond = it["conditions"][condition]
                evidence = "" if condition == "A0" else str(cond.get("evidence") or "")
                sc = _mock_vl_score(it, condition, tok, visual_zero=False, zero_scientific_effect=args.mock_zero_scientific_effect)
                letter = sc["parsed_letter"]
                if letter is None:
                    n_parse_fail += 1
                else:
                    n_ok += 1
                f.write(json.dumps({
                    "item_id": it["item_id"],
                    "legacy_item_id": it.get("legacy_item_id"),
                    "protocol_version": "v3_clean_post_audit_revised",
                    "backend_mode": backend_mode,
                    "source_git_sha": source_git_sha,
                    "query_id": it["query_id"],
                    "query_clip": it["query_clip"],
                    "source_id": it["source_id"],
                    "condition": condition,
                    "model_id": MODEL_ID,
                    "question": it["question"],
                    "question_source": it.get("question_source"),
                    "presented_choices": it["presented_choices"],
                    "correct_presented_letter": it["correct_presented_letter"],
                    "correct_action": it["correct_action"],
                    "negative_action": it.get("negative_action"),
                    "evidence": evidence,
                    "evidence_provenance": provenance,
                    "evidence_clip": cond.get("evidence_clip"),
                    "evidence_source": cond.get("evidence_source"),
                    "evidence_video_used": False,
                    "raw_output": letter,
                    "parsed_letter": letter,
                    "parsed_letter_mean_logprob": sc["parsed_letter_mean_logprob"],
                    "parsed_letter_sum_logprob": sc["parsed_letter_sum_logprob"],
                    "tie_detected": sc["tie_detected"],
                    "tied_letters": sc["tied_letters"],
                    "margin_top1_top2": sc["margin_top1_top2"],
                    "option_text_scores": sc["option_text_scores_mean"],
                    "option_text_scores_mean": sc["option_text_scores_mean"],
                    "option_text_scores_sum": sc["option_text_scores_sum"],
                    "option_text_score_detail": sc["option_text_score_detail"],
                    "answer_scoring": PRIMARY_SCORING_RULE,
                    "selected_text": it["presented_choices"].get(letter) if letter else None,
                    "is_correct": bool(letter is not None and letter == it["correct_presented_letter"]),
                    "ok": True,
                    "manifest_file_sha256": manifest_file_sha,
                    "prompt_sha256": sha256_text(rendered_prompt),
                    "prompt": rendered_prompt,
                    "frame_meta": {"requested_frames": args.num_frames, "padding_repeated": False, "sampling": "cpu_mock"},
                    "utc": utcnow(),
                }, ensure_ascii=False) + "\n")
        if args.smoke_verify_sensitivity:
            for it in items:
                black_ablation[it["item_id"]] = _mock_vl_score(
                    it, "A0", tok, visual_zero=True, zero_scientific_effect=args.mock_zero_scientific_effect
                )
                visual_emb_l2_diffs.append(1.25)
    else:
        os.environ["TORCH_HOME"] = TORCH_HOME
        # The frozen EVCap BLIP-2 Q-Former loads BERT config by name.  The clean
        # runner must point at the existing offline HF cache; otherwise offline
        # mode fails before model construction.
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", HF_CACHE)
        os.environ.setdefault("TRANSFORMERS_CACHE", HF_CACHE)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.chdir(EV_ROOT)
        sys.path.insert(0, str(EV_ROOT))
        import torch
        from collections import OrderedDict
        from models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5 import EVCap
        from uarcap_q2.common.gpu_lock import GPULockConfig, acquire_cooperative_gpu_lock

        (args.out_dir / "_empty_cap.json").write_text("{}\n", encoding="utf-8")
        (args.out_dir / "_empty_sims.json").write_text("{}\n", encoding="utf-8")
        lock_cfg = GPULockConfig(
            lock_path=Path(GPU_LOCK),
            run_id="v3_clean_videollama_mcq",
            gpu_uuid=GPU_UUID,
            require_nvidia_smi_idle=True,
            sidecar_dir=args.out_dir,
        )

        def _score_single_gpu(model: Any, tokenizer: Any, image_tensor: Any, it: dict[str, Any], condition: str, return_vis_summary: bool = False) -> tuple[dict[str, Any], str, str, np.ndarray | None]:
            cond = it["conditions"][condition]
            evidence = "" if condition == "A0" else str(cond.get("evidence") or "")
            rendered_prompt, provenance = render_videollama_prompt(it, condition)
            model.prompt_list = [build_videollama_prompt_template(it)]
            model.cap = {it["item_id"]: [[evidence] if evidence else [], [0.0] if evidence else [], [[cond.get("evidence_clip")]] if evidence else []]}
            model.sims_scores = {it["item_id"]: [[evidence] if evidence else [], [0.0] if evidence else []]}
            model.text_topn = 1 if evidence else 0
            model.visual_topn = 0
            model.topn = 1 if evidence else 0
            vis_vec = None
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
                img_in = image_tensor.unsqueeze(0).reshape(-1, 3, 224, 224)
                qform, atts, vproj = model.encode_img(img_in, [it["item_id"]], None, bs=1)
                if return_vis_summary:
                    vis_vec = torch.cat([qform.float().mean(dim=1), vproj.float().mean(dim=1)], dim=-1)[0].detach().cpu().numpy()
                pemb, patts = model.prompt_wrap(qform, atts, model.prompt_list, [it["item_id"]], vproj)
                bos = torch.ones([1, 1], dtype=torch.long, device=args.device) * tokenizer.bos_token_id
                bos_emb = model.llama_model.model.embed_tokens(bos)
                embeddings = torch.cat([bos_emb, pemb], dim=1)
                bos_attn = torch.ones([1, 1], dtype=patts.dtype, device=args.device)
                full_prompt_attn = torch.cat([bos_attn, patts.to(args.device)], dim=1).long()
                sc = score_options_torch(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_embeddings=embeddings,
                    prompt_attention_mask=full_prompt_attn,
                    presented_choices=it["presented_choices"],
                    device=args.device,
                    anchor_text=VIDEOLLAMA_CONTINUATION_ANCHOR,
                    primary_rule=PRIMARY_SCORING_RULE,
                )
            return sc, rendered_prompt, provenance, vis_vec

        with acquire_cooperative_gpu_lock(lock_cfg):
            model = EVCap(
                ext_path=str(args.out_dir / "_empty_cap.json"),
                vit_model="eva_clip_g",
                q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
                img_size=224,
                drop_path_rate=0,
                use_grad_checkpoint=False,
                vit_precision="fp16",
                freeze_vit=True,
                freeze_qformer=True,
                num_query_token=32,
                num_query_token_txt=8,
                topn=1,
                text_topn=1,
                visual_topn=0,
                llama_model=str(LLM),
                prompt_path=str(EV_ROOT / "prompts/prompt_evcap_msrvtt_detail_smallcap_prompt5.txt"),
                prompt_template="###Human: {} ###Assistant: ",
                max_txt_len=128,
                end_sym="\n",
                low_resource=False,
                device_8bit=0,
                bs=1,
                frames=args.num_frames,
                retriever=True,
                num_video_query_token=32,
                freeze_video_qformer=True,
                freeze_qformer_txt=True,
                load_video_feature=True,
                share_query_tokens=True,
                freeze_llm=True,
                sim_scores_path=str(args.out_dir / "_empty_sims.json"),
                video_feature_dir=str(VIDEO_FEATURES),
                use_fusion=True,
                deterministic=True,
                external_features=False,
                no_retrieval=False,
            )
            state = torch.load(CKPT, map_location=args.device)["model"]
            model.load_state_dict(OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in state.items()), strict=False)
            model.to(args.device)
            model.eval()
            tokenizer = model.llama_tokenizer

            # Cache decoded/preprocessed tensors by query_clip across conditions (3-4x less CPU decode!)
            by_clip: dict[str, list[tuple[dict[str, Any], str]]] = collections.defaultdict(list)
            for it, c in tasks:
                by_clip[it["query_clip"]].append((it, c))

            real_vis_vecs: dict[str, np.ndarray] = {}
            with out_path.open("a", encoding="utf-8", newline="\n") as f:
                for clip in sorted(by_clip):
                    vpath = args.video_dir / f"{clip}.mp4"
                    try:
                        frames, fmeta = decode_frames(vpath, args.num_frames, args.max_side)
                        image_t = preprocess(frames, args.device)
                    except Exception as exc:
                        for it, c in by_clip[clip]:
                            f.write(json.dumps({
                                "item_id": it["item_id"],
                                "legacy_item_id": it.get("legacy_item_id"),
                                "protocol_version": "v3_clean_post_audit_revised",
                                "backend_mode": backend_mode,
                                "source_git_sha": source_git_sha,
                                "query_id": it["query_id"],
                                "condition": c,
                                "model_id": MODEL_ID,
                                "ok": False,
                                "error": f"DECODE_FAILED: {exc}"[:500],
                                "utc": utcnow(),
                            }, ensure_ascii=False) + "\n")
                            n_err += 1
                        continue
                    for it, condition in by_clip[clip]:
                        cond = it["conditions"][condition]
                        evidence = "" if condition == "A0" else str(cond.get("evidence") or "")
                        try:
                            want_vec = bool(args.smoke_verify_sensitivity and condition == "A0")
                            sc, rendered_prompt, provenance, vvec = _score_single_gpu(model, tokenizer, image_t, it, condition, return_vis_summary=want_vec)
                            if vvec is not None:
                                real_vis_vecs[it["item_id"]] = vvec
                            letter = sc["parsed_letter"]
                            if letter is None:
                                n_parse_fail += 1
                            else:
                                n_ok += 1
                            f.write(json.dumps({
                                "item_id": it["item_id"],
                                "legacy_item_id": it.get("legacy_item_id"),
                                "protocol_version": "v3_clean_post_audit_revised",
                                "backend_mode": backend_mode,
                                "source_git_sha": source_git_sha,
                                "query_id": it["query_id"],
                                "query_clip": it["query_clip"],
                                "source_id": it["source_id"],
                                "condition": condition,
                                "model_id": MODEL_ID,
                                "question": it["question"],
                                "question_source": it.get("question_source"),
                                "presented_choices": it["presented_choices"],
                                "correct_presented_letter": it["correct_presented_letter"],
                                "correct_action": it["correct_action"],
                                "negative_action": it.get("negative_action"),
                                "evidence": evidence,
                                "evidence_provenance": provenance,
                                "evidence_clip": cond.get("evidence_clip"),
                                "evidence_source": cond.get("evidence_source"),
                                "evidence_video_used": False,
                                "raw_output": letter,
                                "parsed_letter": letter,
                                "parsed_letter_mean_logprob": sc["parsed_letter_mean_logprob"],
                                "parsed_letter_sum_logprob": sc["parsed_letter_sum_logprob"],
                                "tie_detected": sc["tie_detected"],
                                "tied_letters": sc["tied_letters"],
                                "margin_top1_top2": sc["margin_top1_top2"],
                                "option_text_scores": sc["option_text_scores_mean"],
                                "option_text_scores_mean": sc["option_text_scores_mean"],
                                "option_text_scores_sum": sc["option_text_scores_sum"],
                                "option_text_score_detail": sc["option_text_score_detail"],
                                "answer_scoring": PRIMARY_SCORING_RULE,
                                "selected_text": it["presented_choices"].get(letter) if letter else None,
                                "is_correct": bool(letter is not None and letter == it["correct_presented_letter"]),
                                "ok": True,
                                "manifest_file_sha256": manifest_file_sha,
                                "prompt_sha256": sha256_text(rendered_prompt),
                                "prompt": rendered_prompt,
                                "frame_meta": fmeta,
                                "utc": utcnow(),
                            }, ensure_ascii=False) + "\n")
                            f.flush()
                            os.fsync(f.fileno())
                        except Exception as exc:
                            f.write(json.dumps({
                                "item_id": it["item_id"],
                                "legacy_item_id": it.get("legacy_item_id"),
                                "protocol_version": "v3_clean_post_audit_revised",
                                "backend_mode": backend_mode,
                                "query_id": it["query_id"],
                                "condition": condition,
                                "model_id": MODEL_ID,
                                "ok": False,
                                "error": f"SCORING_FAILED: {exc}"[:500],
                                "utc": utcnow(),
                            }, ensure_ascii=False) + "\n")
                            n_err += 1
                            f.flush()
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
                            "n_rows_written": n_ok + n_parse_fail + n_err,
                            "n_parse_fail": n_parse_fail,
                            "n_error": n_err,
                            "peak_vram_mib": peak_vram,
                            "elapsed_sec": round(time.time() - t0, 1),
                            "updated_utc": utcnow(),
                        })
                        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            # Technical visual-embedding & continuous logit verification on smoke!
            if args.smoke_verify_sensitivity:
                zero_frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(args.num_frames)]
                zero_t = preprocess(zero_frames, args.device)
                for it in items:
                    sc_b, _, _, bvec = _score_single_gpu(model, tokenizer, zero_t, it, "A0", return_vis_summary=True)
                    black_ablation[it["item_id"]] = sc_b
                    if bvec is not None and it["item_id"] in real_vis_vecs:
                        visual_emb_l2_diffs.append(float(np.linalg.norm(real_vis_vecs[it["item_id"]] - bvec)))

            try:
                del model
                torch.cuda.empty_cache()
            except Exception:
                pass

    smoke_gate_exit = 0
    if args.smoke_verify_sensitivity:
        all_rows = read_jsonl(out_path)
        a0_by_id = {r["item_id"]: r for r in all_rows if r.get("ok") and r.get("condition") == "A0"}
        neg_by_id = {r["item_id"]: r for r in all_rows if r.get("ok") and r.get("condition") == "NEG"}

        # Check zero bare space token 29871 in ALL scored candidate tokens!
        bare_space_hits = 0
        non_finite_hits = 0
        longest_picks = 0
        for r in all_rows:
            if not r.get("ok"):
                continue
            det = r.get("option_text_score_detail") or {}
            lens = {}
            for l in ("A", "B", "C", "D"):
                d = det.get(l) or {}
                tids = d.get("token_ids") or []
                if tids and tids[0] == 29871:
                    bare_space_hits += 1
                if not d.get("valid"):
                    non_finite_hits += 1
                lens[l] = int(d.get("token_len", 0))
            if r.get("condition") == "A0" and r.get("parsed_letter") == max(lens, key=lens.get):
                longest_picks += 1

        common_vis = sorted(set(a0_by_id) & set(black_ablation))
        vis_l1_shifts = []
        vis_pred_changes = 0
        for k in common_vis:
            m_real = a0_by_id[k]["option_text_scores_mean"]
            m_blk = black_ablation[k]["option_text_scores_mean"]
            l1 = sum(abs(float(m_real[l]) - float(m_blk[l])) for l in ("A", "B", "C", "D") if m_real.get(l) is not None and m_blk.get(l) is not None) / 4.0
            vis_l1_shifts.append(l1)
            if a0_by_id[k]["parsed_letter"] != black_ablation[k]["parsed_letter"]:
                vis_pred_changes += 1

        common_ev = sorted(set(a0_by_id) & set(neg_by_id))
        ev_l1_shifts = []
        ev_pred_changes = 0
        for k in common_ev:
            m_a0 = a0_by_id[k]["option_text_scores_mean"]
            m_neg = neg_by_id[k]["option_text_scores_mean"]
            l1 = sum(abs(float(m_a0[l]) - float(m_neg[l])) for l in ("A", "B", "C", "D") if m_a0.get(l) is not None and m_neg.get(l) is not None) / 4.0
            ev_l1_shifts.append(l1)
            if a0_by_id[k]["parsed_letter"] != neg_by_id[k]["parsed_letter"]:
                ev_pred_changes += 1

        mean_vis_shift = float(np.mean(vis_l1_shifts)) if vis_l1_shifts else 0.0
        mean_ev_shift = float(np.mean(ev_l1_shifts)) if ev_l1_shifts else 0.0
        mean_vis_emb_l2 = float(np.mean(visual_emb_l2_diffs)) if visual_emb_l2_diffs else 0.0
        ev_prompt_traced_ok = (
            len(common_ev) > 0
            and all(
                a0_by_id[k]["prompt_sha256"] != neg_by_id[k]["prompt_sha256"]
                and str(neg_by_id[k].get("negative_action", "")).strip().lower() in str(neg_by_id[k].get("prompt", "")).lower()
                for k in common_ev
            )
        )
        # BLOCKING TECHNICAL CHECKS ONLY (scientific argmax flip rate NEVER blocks formal runs!)
        tech_checks = {
            "manifest_leakage_gate_pass": gate_report["gate_status"] == "PASS",
            "visual_embedding_and_logits_effective": len(common_vis) > 0 and mean_vis_emb_l2 > 1e-4 and mean_vis_shift > 1e-5,
            "evidence_prompt_traced_and_logits_effective": ev_prompt_traced_ok and mean_ev_shift > 1e-5,
            "zero_bare_space_token_29871": bare_space_hits == 0,
            "zero_non_finite_scores_and_runtime_errors": non_finite_hits == 0 and n_err == 0,
        }
        tech_pass = all(tech_checks.values())

        smoke_gate = {
            "schema": "uarcap_q2_v3_clean.videollama_smoke_sensitivity_gate.v2",
            "model_id": MODEL_ID,
            "backend_mode": backend_mode,
            "source_git_sha": source_git_sha,
            "manifest_file_sha256": manifest_file_sha,
            "checkpoint_sha256": CHECKPOINT_SHA,
            "primary_scoring_rule": PRIMARY_SCORING_RULE,
            "gate_policy": (
                "Blocking verdict (`gate_status`) evaluates ONLY `technical_interface_checks` "
                "(visual embedding L2 delta, continuous logit shift > 1e-5, evidence prompt trace, "
                "zero bare-space token 29871, and finite valid candidate scoring). Discrete prediction "
                "flip counts are reported under `scientific_diagnostics_non_blocking` and NEVER block "
                "formal execution, avoiding selection bias against robust models."
            ),
            "technical_interface_checks": tech_checks,
            "technical_telemetry": {
                "visual_embedding_mean_l2_diff_real_vs_black": round(mean_vis_emb_l2, 6),
                "visual_mean_l1_logprob_shift": round(mean_vis_shift, 6),
                "evidence_mean_l1_logprob_shift": round(mean_ev_shift, 6),
                "bare_space_token_29871_hits": bare_space_hits,
                "non_finite_option_hits": non_finite_hits,
            },
            "scientific_diagnostics_non_blocking": {
                "n_common_visual_ablation": len(common_vis),
                "visual_prediction_changes_real_vs_black": vis_pred_changes,
                "n_common_evidence_ablation": len(common_ev),
                "evidence_prediction_changes_a0_vs_neg": ev_pred_changes,
                "a0_longest_option_selection_rate": round(longest_picks / max(1, len(a0_by_id)), 4),
                "a0_letter_distribution": dict(collections.Counter(r.get("parsed_letter") for r in a0_by_id.values())),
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
        "n_rows_written": n_ok + n_parse_fail + n_err,
        "n_parse_fail": n_parse_fail,
        "n_error": n_err,
        "peak_vram_mib": peak_vram,
        "elapsed_sec": round(time.time() - t0, 1),
    })
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("status", "backend_mode", "n_rows_written", "n_parse_fail", "n_error", "elapsed_sec")}, indent=2))
    return smoke_gate_exit


if __name__ == "__main__":
    raise SystemExit(main())
