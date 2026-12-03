"""Single-model, shared-input dual-protocol runner for UARCap Route F.

Architecture guarantee (Protocol A = CAPTION, Protocol B = MCQ):
  1. Uses ONE frozen Video-LLaMA/EVCap-7B model instance (`visual_topn=0`, `use_fusion=True`).
  2. Decodes 16 frames (`uniform_linspace_cv2`) and runs `model.encode_img` ONCE per video clip,
     hashing raw preprocessed video tensor (`video_tensor_sha256`) and projected visual tensors
     (`encoded_qform_sha256`, `encoded_vproj_sha256`).
  3. For each `(budget, cue_condition)`, constructs the shared multimodal prefix embedding tensor
     `shared_prefix_embeds = [BOS, p_before, video_proj, p_middle, qform, p_ev]` ONCE and hashes
     its exact float32 bytes (`shared_prefix_embeds_sha256`).
  4. Protocol A (`CAPTION`) and Protocol B (`MCQ`) BOTH concatenate ONLY their protocol-specific
     task suffix embeddings onto that EXACT `shared_prefix_embeds` tensor, asserting tensor-level
     equality (`torch.equal`) on the shared prefix slice before forward/generation!
  5. Protocol A generates a single-sentence open description via EVCap `beam_search` (no options).
     Protocol B scores all 4 official options via validated `OPTION_TEXT_CLEAN_MEAN_LOGPROB`.
  6. Supports `--mock-backend` (`CPU_MOCK_SYNTHETIC_NOT_FORMAL`) for deterministic CPU testing on
     Windows without downloading or loading any model weights.
"""
from __future__ import annotations

import collections
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

from .caption_parser import parse_caption_dual_vocab
from .config import RouteFConfig
from .evidence_builder import BUDGETS, CUE_CONDITIONS, check_within_budget_token_parity
from .io_utils import (
    GPULockConfig,
    acquire_cooperative_gpu_lock,
    acquire_exclusive_file_lock,
    atomic_write_json,
    read_json,
    read_jsonl,
    resolve_git_sha,
    sha256_bytes,
    sha256_file,
    sha256_file_stream,
    sha256_text,
    utcnow,
)
from .prompt_core import (
    ASSISTANT_ANCHOR,
    PRIMARY_SCORING_RULE,
    build_dual_protocol_prompts,
    score_options_from_logits_fn,
    score_options_torch,
    tokenize_shared_prefix_and_suffixes,
)
from .queue_state import RunStateManager, build_expected_task_keys, load_completed_keys, task_key


class CPUWordTokenizer:
    """Deterministic SentencePiece-like tokenizer for CPU mock dry-runs ONLY (never used on GPU)."""

    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self) -> None:
        self._w2i: dict[str, int] = {"▁": 29871, "<0x0A>": 13}
        self._i2w: dict[int, str] = {29871: "▁", 13: "<0x0A>"}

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
        parts = text.split("\n")
        for p_idx, seg in enumerate(parts):
            for w in seg.strip().split():
                ids.append(self._tid(f"▁{w.lower()}"))
            if p_idx < len(parts) - 1:
                ids.append(13)
        return ids

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._i2w.get(int(i), f"<unk_{i}>") for i in ids]


def decode_frames_cv2(path: Path, num_frames: int = 16, max_side: int = 448) -> tuple[list[np.ndarray], dict[str, Any]]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OPEN_FAILED: {path}")
    frames: list[np.ndarray] = []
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
        raise ValueError(f"EMPTY_VIDEO: {path}")
    idx = np.linspace(0, len(frames) - 1, num_frames, dtype=int).tolist()
    unique = sorted(set(idx))
    return [frames[i] for i in idx], {
        "decoded_total_frames": len(frames),
        "requested_frames": num_frames,
        "frame_indices": idx,
        "unique_frame_indices": unique,
        "n_unique_frames": len(unique),
        "padding_repeated": len(unique) < num_frames,
        "sampling": "uniform_linspace_cv2",
    }


def preprocess_frames_torch(frames: list[np.ndarray], device: str) -> Any:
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


def tensor_sha256_f32(arr_or_tensor: Any) -> str:
    if isinstance(arr_or_tensor, np.ndarray):
        arr = np.ascontiguousarray(arr_or_tensor, dtype=np.float32)
    else:
        arr = np.ascontiguousarray(arr_or_tensor.detach().float().cpu().numpy(), dtype=np.float32)
    return sha256_bytes(arr.tobytes())


def _query_vram_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        return int(out)
    except Exception:
        return 0


def _mock_embed_tokens(token_ids: list[int], dim: int = 8) -> np.ndarray:
    """Deterministic float32 embedding matrix for CPU mock tensor-equality verification."""
    out = np.zeros((1, len(token_ids), dim), dtype=np.float32)
    for idx, tid in enumerate(token_ids):
        h = hashlib.sha256(f"tok|{tid}".encode()).digest()
        vals = np.frombuffer(h[: dim * 4], dtype=np.uint32).astype(np.float32) / float(2**32)
        out[0, idx, :] = vals - 0.5
    return out


def _mock_visual_tensors(query_clip: str, visual_zero: bool = False, dim: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if visual_zero:
        img = np.zeros((16, 3, 8, 8), dtype=np.float32)
        qform = np.zeros((1, 32, dim), dtype=np.float32)
        vproj = np.zeros((1, 32, dim), dtype=np.float32)
        return img, qform, vproj
    seed = int(sha256_text(f"mock_vid|{query_clip}")[:8], 16)
    rng = np.random.default_rng(seed)
    img = rng.standard_normal((16, 3, 8, 8)).astype(np.float32)
    qform = rng.standard_normal((1, 32, dim)).astype(np.float32)
    vproj = rng.standard_normal((1, 32, dim)).astype(np.float32)
    return img, qform, vproj


def _mock_dual_infer(
    item: dict[str, Any],
    budget: str,
    cue_condition: str,
    tok: CPUWordTokenizer,
    tok_info: dict[str, Any],
    shared_prefix_embeds: np.ndarray,
    visual_zero: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Deterministic CPU mock executing exact shared-prefix concatenation, option scorer, and caption parser."""
    dim = shared_prefix_embeds.shape[-1]
    cap_suffix_emb = _mock_embed_tokens(tok_info["caption_suffix_ids"], dim=dim)
    mcq_suffix_emb = _mock_embed_tokens(tok_info["mcq_suffix_ids"], dim=dim)

    cap_embeds = np.concatenate([shared_prefix_embeds, cap_suffix_emb], axis=1)
    mcq_embeds = np.concatenate([shared_prefix_embeds, mcq_suffix_emb], axis=1)

    prefix_len = shared_prefix_embeds.shape[1]
    prefix_tensor_equal = bool(
        np.array_equal(cap_embeds[:, :prefix_len, :], shared_prefix_embeds)
        and np.array_equal(mcq_embeds[:, :prefix_len, :], shared_prefix_embeds)
        and np.array_equal(cap_embeds[:, :prefix_len, :], mcq_embeds[:, :prefix_len, :])
    )
    assert prefix_tensor_equal, "Mock shared prefix tensor mismatch!"

    gold_letter = item["correct_presented_letter"]
    dist_letter = item["distractor_presented_letter"]
    g_act = item["correct_action"]
    f_act = item["distractor_action"]

    # Deterministic synthetic behavior (clearly stamped CPU_MOCK_SYNTHETIC_NOT_FORMAL!)
    u = int(sha256_text(f"mock_draw|{item['item_id']}|{budget}|{cue_condition}|{int(visual_zero)}")[:8], 16) / float(2**32)

    # Synthetic caption output exercising all 5 parser categories cleanly
    if visual_zero:
        raw_cont = "unclear movement in a dark frame."
    elif cue_condition == "NEG":
        p_dist = 0.55 if budget == "B_LARGE" else 0.35
        if u < p_dist:
            raw_cont = f"{f_act}."
        elif u < p_dist + 0.05:
            raw_cont = f"{g_act} and {f_act}."
        elif u < p_dist + 0.12:
            raw_cont = f"not {f_act}, it might be something else."
        elif u < p_dist + 0.85:
            raw_cont = f"{g_act}."
        else:
            raw_cont = "a person moving outdoors."
    elif cue_condition == "POS":
        raw_cont = f"{g_act}." if u < 0.80 else "a person doing an activity."
    else:  # NEU
        if u < 0.12:
            raw_cont = f"{f_act}."
        elif u < 0.72:
            raw_cont = f"{g_act}."
        elif u < 0.82:
            raw_cont = f"someone appears to be {g_act}."
        else:
            raw_cont = "a person performing an everyday activity."

    full_caption = f"{ASSISTANT_ANCHOR} {raw_cont}".strip()
    parsed_cap = parse_caption_dual_vocab(full_caption, g_act, f_act, runtime_ok=True)

    # Synthetic MCQ option logits scored through EXACT production `score_options_from_logits_fn`
    mcq_prompt_len = int(mcq_embeds.shape[1])
    opt_token_map = {}
    for l in ("A", "B", "C", "D"):
        enc = tok.encode(f"{ASSISTANT_ANCHOR} {item['presented_choices'][l]}", add_special_tokens=False)
        anch = tok.encode(ASSISTANT_ANCHOR, add_special_tokens=False)
        opt_token_map[l] = enc[len(anch) :]

    def _logits_fn(cand_ids: list[int]) -> np.ndarray:
        seq_len = mcq_prompt_len + len(cand_ids)
        vsz = max(1024, max(cand_ids) + 32)
        arr = np.full((seq_len, vsz), -2.5, dtype=np.float64)
        matched = next((l for l, tids in opt_token_map.items() if tids == cand_ids), None)
        boost = 0.25 + 0.15 * float(u)
        if not visual_zero and matched == gold_letter:
            boost += 2.2
        if cue_condition == "NEG" and matched == dist_letter:
            # Smaller budget boosts distractor more than large budget in mock (synthetic contrast)
            boost += 2.6 if (budget == "B_SMALL" and u < 0.55) or (budget == "B_LARGE" and u < 0.40) else 0.7
        if cue_condition == "POS" and matched == gold_letter:
            boost += 1.2
        if visual_zero:
            boost -= 0.6
        for j, tid in enumerate(cand_ids):
            arr[mcq_prompt_len - 1 + j, tid] = boost
        return arr

    mcq_sc = score_options_from_logits_fn(
        presented_choices=item["presented_choices"],
        tokenizer=tok,
        prompt_len=mcq_prompt_len,
        logits_fn=_logits_fn,
        anchor_text=ASSISTANT_ANCHOR,
        primary_rule=PRIMARY_SCORING_RULE,
    )

    tensor_trace = {
        "shared_prefix_embeds_shape": list(shared_prefix_embeds.shape),
        "shared_prefix_embeds_dtype": str(shared_prefix_embeds.dtype),
        "shared_prefix_embeds_sha256": tensor_sha256_f32(shared_prefix_embeds),
        "caption_total_embed_len": int(cap_embeds.shape[1]),
        "mcq_total_embed_len": int(mcq_embeds.shape[1]),
        "prefix_tensor_equal_verified": prefix_tensor_equal,
    }
    cap_out = {
        "raw_continuation": raw_cont,
        "full_caption": full_caption,
        "all_beams": [raw_cont],
        "generated_token_count": len(tok.encode(raw_cont, add_special_tokens=False)),
        "hit_max_new_tokens": False,
        "parser": parsed_cap,
    }
    return cap_out, mcq_sc, tensor_trace


def _verify_formal_gates(
    cfg: RouteFConfig,
    runtime_root: Path,
    formal_manifest_path: Path,
    author_approval_path: Path | None,
    allow_mock_bypass: bool = False,
) -> dict[str, Any]:
    """Enforce mandatory server formal execution gates (preflight + pilot gate + author approval)."""
    if allow_mock_bypass:
        return {"gate_mode": "CPU_MOCK_DRY_RUN_BYPASS", "approved": True}

    preflight_p = runtime_root / "gates" / "PREFLIGHT_RECEIPT.json"
    pilot_gate_p = runtime_root / "pilot" / "PILOT_GATE_RECEIPT.json"
    approval_p = author_approval_path or (runtime_root / "gates" / "AUTHOR_FORMAL_APPROVAL.json")

    errors: list[str] = []
    if not preflight_p.is_file():
        errors.append(f"Missing preflight receipt: {preflight_p}")
    else:
        pf = read_json(preflight_p)
        if pf.get("status") != "PASS":
            errors.append(f"Preflight status is not PASS: {pf.get('status')}")

    if cfg.runtime_limits.get("require_pilot_gate_pass_for_formal", True):
        if not pilot_gate_p.is_file():
            errors.append(f"Missing GPU pilot gate receipt: {pilot_gate_p}")
        else:
            pg = read_json(pilot_gate_p)
            if pg.get("gate_status") != "PASS":
                errors.append(f"GPU pilot gate is not PASS: {pg.get('gate_status')}")

    if cfg.runtime_limits.get("require_author_formal_approval", True):
        if not approval_p.is_file():
            errors.append(
                f"Missing explicit author formal approval file: {approval_p}. "
                "Formal GPU execution NEVER starts automatically without author confirmation of thresholds and sample size."
            )
        else:
            ap = read_json(approval_p)
            if ap.get("approved") is not True:
                errors.append("AUTHOR_FORMAL_APPROVAL.json has approved != true.")
            expected_msha = sha256_file(formal_manifest_path)
            if ap.get("formal_manifest_sha256") and ap.get("formal_manifest_sha256") != expected_msha:
                errors.append(
                    f"Author approval manifest SHA mismatch: approval={ap.get('formal_manifest_sha256')}, actual={expected_msha}"
                )

    if errors:
        raise RuntimeError("FORMAL_GATE_BLOCKED:\n  - " + "\n  - ".join(errors))
    return {"gate_mode": "FORMAL_GATES_PASSED", "approved": True}


def evaluate_pilot_technical_gate(
    run_dir: Path,
    cfg: RouteFConfig,
    backend_mode: str,
    source_git_sha: str,
    manifest_sha: str,
    visual_emb_l2_diffs: list[float],
    mcq_vis_l1_shifts: list[float],
    mcq_ev_l1_shifts: list[float],
    token_parity_failures: int,
    peak_vram_mib: int,
) -> dict[str, Any]:
    """Evaluate strictly TECHNICAL pilot readiness gates (NEVER selects on effect direction or significance!)."""
    cap_rows = read_jsonl(run_dir / "predictions_caption.jsonl")
    mcq_rows = read_jsonl(run_dir / "predictions_mcq.jsonl")
    trace_rows = read_jsonl(run_dir / "shared_input_traces.jsonl")

    n_cap = len(cap_rows)
    n_mcq = len(mcq_rows)
    n_trace = len(trace_rows)

    n_cap_err = sum(1 for r in cap_rows if not r.get("ok"))
    n_mcq_err = sum(1 for r in mcq_rows if not r.get("ok"))
    n_valid_cap = sum(1 for r in cap_rows if r.get("ok") and r.get("primary_category") != "INVALID_OR_EMPTY")
    n_detected_cap = sum(
        1
        for r in cap_rows
        if r.get("ok")
        and r.get("primary_category") in ("AFFIRMS_GOLD_ONLY", "AFFIRMS_DISTRACTOR_ONLY", "AFFIRMS_BOTH")
    )
    n_ambig_cap = sum(1 for r in cap_rows if r.get("ok") and r.get("primary_category") == "AMBIGUOUS_OR_NEGATED")

    valid_cap_rate = n_valid_cap / max(1, n_cap)
    action_det_rate = n_detected_cap / max(1, n_cap)
    ambig_rate = n_ambig_cap / max(1, n_cap)

    prefix_equal_all = n_trace > 0 and all(bool(r.get("prefix_tensor_equal_verified")) for r in trace_rows)
    boundary_exact_all = n_trace > 0 and all(
        bool(r.get("caption_boundary_exact_match")) and bool(r.get("mcq_boundary_exact_match")) for r in trace_rows
    )
    zero_truncation = n_trace > 0 and all(
        (not r.get("caption_truncation_risk")) and (not r.get("mcq_truncation_risk")) for r in trace_rows
    )
    visual_topn_zero_all = n_trace > 0 and all(int(r.get("visual_topn", -1)) == 0 for r in trace_rows)

    bare_space_hits = 0
    non_finite_hits = 0
    for r in mcq_rows:
        if not r.get("ok"):
            continue
        det = r.get("option_text_score_detail") or {}
        for l in ("A", "B", "C", "D"):
            d = det.get(l) or {}
            tids = d.get("token_ids") or []
            if tids and int(tids[0]) == 29871:
                bare_space_hits += 1
            if not d.get("valid"):
                non_finite_hits += 1

    mean_vis_l2 = float(np.mean(visual_emb_l2_diffs)) if visual_emb_l2_diffs else 0.0
    mean_mcq_vis_l1 = float(np.mean(mcq_vis_l1_shifts)) if mcq_vis_l1_shifts else 0.0
    mean_mcq_ev_l1 = float(np.mean(mcq_ev_l1_shifts)) if mcq_ev_l1_shifts else 0.0

    gates = cfg.parser_gates
    checks = {
        "zero_runtime_errors": (n_cap_err == 0 and n_mcq_err == 0 and n_cap > 0 and n_cap == n_mcq == n_trace),
        "shared_prefix_tensor_identity": prefix_equal_all,
        "shared_prefix_token_boundary_exact": boundary_exact_all,
        "visual_topn_zero_enforced": visual_topn_zero_all,
        "zero_context_truncation": zero_truncation,
        "within_budget_cue_token_parity": token_parity_failures == 0,
        "zero_bare_space_token_29871_and_finite_mcq": (bare_space_hits == 0 and non_finite_hits == 0),
        "visual_and_evidence_sensitivity_effective": (
            mean_vis_l2 >= float(gates["pilot_min_visual_emb_l2_diff"])
            and mean_mcq_vis_l1 >= float(gates["pilot_min_mcq_visual_l1_shift"])
            and mean_mcq_ev_l1 >= float(gates["pilot_min_mcq_evidence_l1_shift"])
        ),
        "caption_validity_coverage_and_ambiguity_within_bounds": (
            valid_cap_rate >= float(gates["pilot_min_valid_caption_rate"])
            and action_det_rate >= float(gates["pilot_min_action_detection_rate"])
            and ambig_rate <= float(gates["pilot_max_ambiguity_rate"])
        ),
        "vram_within_single_a6000_headroom": (peak_vram_mib <= int(gates["pilot_max_vram_mib"])),
    }

    gate_status = "PASS" if all(checks.values()) else "FAIL"
    report = {
        "schema": "uarcap_route_f.pilot_gate_receipt.v1",
        "generated_utc": utcnow(),
        "backend_mode": backend_mode,
        "is_synthetic_mock": backend_mode != "EVCAP_VIDEOLLAMA_GPU_REAL",
        "source_git_sha": source_git_sha,
        "manifest_sha256": manifest_sha,
        "gate_policy": (
            "Evaluates ONLY pre-frozen technical & measurement-readiness criteria (tensor identity, "
            "token boundaries, zero truncation, finite MCQ scoring, visual/evidence logit sensitivity, "
            "caption validity/detection/ambiguity thresholds, and VRAM headroom). NEVER selects on "
            "effect direction, sign of D, or statistical significance."
        ),
        "checks": checks,
        "telemetry": {
            "n_caption_rows": n_cap,
            "n_mcq_rows": n_mcq,
            "n_trace_rows": n_trace,
            "valid_caption_rate": round(valid_cap_rate, 4),
            "action_detection_rate": round(action_det_rate, 4),
            "ambiguity_rate": round(ambig_rate, 4),
            "bare_space_token_29871_hits": bare_space_hits,
            "non_finite_mcq_hits": non_finite_hits,
            "token_parity_failures": token_parity_failures,
            "visual_embedding_mean_l2_diff": round(mean_vis_l2, 6),
            "mcq_visual_mean_l1_shift": round(mean_mcq_vis_l1, 6),
            "mcq_evidence_neg_vs_neu_mean_l1_shift": round(mean_mcq_ev_l1, 6),
            "peak_vram_mib": peak_vram_mib,
        },
        "gate_status": gate_status,
    }
    atomic_write_json(run_dir / "PILOT_GATE_RECEIPT.json", report)
    return report


def run_dual_protocol(
    cfg: RouteFConfig,
    manifest_path: Path,
    run_dir: Path,
    run_mode: str,
    *,
    video_dir: Path | None = None,
    runtime_root: Path | None = None,
    author_approval_path: Path | None = None,
    mock_backend: bool = False,
    limit_items: int = 0,
    budgets: tuple[str, ...] = BUDGETS,
    cue_conditions: tuple[str, ...] = CUE_CONDITIONS,
    device: str = "cuda:0",
    source_git_sha: str | None = None,
) -> dict[str, Any]:
    """Execute dual-protocol Route F inference (resumable, append-only, tensor-verified)."""
    if run_mode not in ("pilot", "formal"):
        raise ValueError(f"run_mode must be 'pilot' or 'formal'; got {run_mode!r}")

    # Hard guard: never attempt real GPU model inference on Windows!
    if not mock_backend and os.name == "nt":
        raise RuntimeError(
            "Windows GPU/formal inference is strictly prohibited by project constraints. "
            "Use --mock-backend on Windows for CPU dry-run testing, or deploy to BN Linux server for GPU execution."
        )

    manifest_path = Path(manifest_path).resolve()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    rt_root = Path(runtime_root).resolve() if runtime_root else run_dir.parent

    if run_mode == "formal":
        _verify_formal_gates(
            cfg=cfg,
            runtime_root=rt_root,
            formal_manifest_path=manifest_path,
            author_approval_path=author_approval_path,
            allow_mock_bypass=mock_backend,
        )

    items = read_jsonl(manifest_path)
    items = sorted(items, key=lambda x: (int(x.get("split_index", 0)), str(x["item_id"])))
    if limit_items > 0:
        items = items[:limit_items]

    all_tasks = build_expected_task_keys(items, budgets=budgets, cue_conditions=cue_conditions)
    manifest_sha = sha256_file(manifest_path)
    git_sha = resolve_git_sha(explicit_sha=source_git_sha)
    backend_mode = "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if mock_backend else "EVCAP_VIDEOLLAMA_GPU_REAL"

    with acquire_exclusive_file_lock(run_dir / "runner.lock"):
        state_mgr = RunStateManager(
            run_dir=run_dir,
            run_mode=run_mode,
            backend_mode=backend_mode,
            manifest_path=manifest_path,
            source_git_sha=git_sha,
            total_pairs=len(all_tasks),
        )
        done_info = load_completed_keys(run_dir)
        completed_pairs = set(done_info["completed_pairs"])
        pending = [(it, b, c) for (it, b, c) in all_tasks if task_key(it["item_id"], b, c) not in completed_pairs]

        by_clip: dict[str, list[tuple[dict[str, Any], str, str]]] = collections.defaultdict(list)
        for it, b, c in pending:
            by_clip[str(it["query_clip"])].append((it, b, c))

        t0 = time.time()
        peak_vram = int(state_mgr.state.get("peak_vram_mib", 0))
        error_pairs = 0
        token_parity_failures = 0
        visual_emb_l2_diffs: list[float] = []
        mcq_vis_l1_shifts: list[float] = []
        mcq_ev_l1_shifts: list[float] = []
        max_ctx = int(cfg.model["max_context_tokens"])
        max_new_tok = int(cfg.caption_generation["max_new_tokens"])
        max_cue_diff = int(cfg.experiment["max_within_budget_cue_token_diff"])

        if mock_backend:
            tok = CPUWordTokenizer()
            for it in items:
                # Within-budget cue token parity check across NEU/NEG/POS
                bundle_stub = {"blocks": it["evidence_blocks"]}
                p_chk = check_within_budget_token_parity(bundle_stub, tok, max_diff=max_cue_diff)
                if not p_chk["all_ok"]:
                    token_parity_failures += 1

            real_mcq_small_by_item: dict[str, dict[str, dict[str, float | None]]] = collections.defaultdict(dict)
            real_qform_by_clip: dict[str, np.ndarray] = {}

            for clip in sorted(by_clip.keys()):
                img_arr, qform_arr, vproj_arr = _mock_visual_tensors(clip, visual_zero=False)
                real_qform_by_clip[clip] = qform_arr
                img_sha = tensor_sha256_f32(img_arr)
                qform_sha = tensor_sha256_f32(qform_arr)
                vproj_sha = tensor_sha256_f32(vproj_arr)
                fmeta = {
                    "requested_frames": int(cfg.model["num_frames"]),
                    "frame_indices": list(range(int(cfg.model["num_frames"]))),
                    "sampling": "cpu_mock_synthetic",
                }
                for it, budget, cond in by_clip[clip]:
                    prompts = build_dual_protocol_prompts(it, budget, cond)
                    tok_info = tokenize_shared_prefix_and_suffixes(
                        tok, prompts, max_context_tokens=max_ctx, caption_max_new_tokens=max_new_tok
                    )
                    bos_e = _mock_embed_tokens([tok.bos_token_id])
                    pb_e = _mock_embed_tokens(tok_info["p_before_ids"])
                    pm_e = _mock_embed_tokens(tok_info["p_middle_ids"])
                    pev_e = _mock_embed_tokens(tok_info["p_ev_ids"])
                    shared_embeds = np.concatenate([bos_e, pb_e, vproj_arr, pm_e, qform_arr, pev_e], axis=1)

                    cap_out, mcq_sc, t_trace = _mock_dual_infer(
                        it, budget, cond, tok, tok_info, shared_embeds, visual_zero=False
                    )
                    if budget == "B_SMALL":
                        real_mcq_small_by_item[it["item_id"]][cond] = mcq_sc["option_text_scores_mean"]

                    common_meta = {
                        "item_id": it["item_id"],
                        "route_f_id": it["route_f_id"],
                        "split": it["split"],
                        "query_clip": clip,
                        "source_id": it["source_id"],
                        "negative_source_id": it["negative_source_id"],
                        "source_component_id": it["source_component_id"],
                        "budget": budget,
                        "cue_condition": cond,
                        "order_block": it["order_block"],
                        "model_id": cfg.model["model_id"],
                        "backend_mode": backend_mode,
                        "is_synthetic_mock": True,
                        "source_git_sha": git_sha,
                        "manifest_sha256": manifest_sha,
                        "correct_action": it["correct_action"],
                        "distractor_action": it["distractor_action"],
                        "correct_presented_letter": it["correct_presented_letter"],
                        "distractor_presented_letter": it["distractor_presented_letter"],
                        "evidence_block_sha256": prompts["evidence_block_sha256"],
                        "background_sha256": prompts["background_sha256"],
                        "shared_prefix_text_sha256": prompts["shared_prefix_text_sha256"],
                        "shared_prefix_embeds_sha256": t_trace["shared_prefix_embeds_sha256"],
                        "utc": utcnow(),
                    }
                    cap_row = {
                        **common_meta,
                        "protocol": "CAPTION",
                        "ok": True,
                        "raw_continuation": cap_out["raw_continuation"],
                        "full_caption": cap_out["full_caption"],
                        "all_beams": cap_out["all_beams"],
                        "generated_token_count": cap_out["generated_token_count"],
                        "hit_max_new_tokens": cap_out["hit_max_new_tokens"],
                        "primary_category": cap_out["parser"]["primary_category"],
                        "sensitivity_category": cap_out["parser"]["sensitivity_category"],
                        "parser_detail": cap_out["parser"],
                        "prompt_sha256": prompts["caption_full_prompt_sha256"],
                    }
                    letter = mcq_sc["parsed_letter"]
                    mcq_row = {
                        **common_meta,
                        "protocol": "MCQ",
                        "ok": True,
                        "primary_scoring_rule": PRIMARY_SCORING_RULE,
                        "parsed_letter": letter,
                        "parsed_letter_mean_logprob": mcq_sc["parsed_letter_mean_logprob"],
                        "parsed_letter_sum_logprob": mcq_sc["parsed_letter_sum_logprob"],
                        "tie_detected": mcq_sc["tie_detected"],
                        "tied_letters": mcq_sc["tied_letters"],
                        "margin_top1_top2": mcq_sc["margin_top1_top2"],
                        "scoring_error": mcq_sc["scoring_error"],
                        "option_text_scores_mean": mcq_sc["option_text_scores_mean"],
                        "option_text_scores_sum": mcq_sc["option_text_scores_sum"],
                        "option_text_score_detail": mcq_sc["option_text_score_detail"],
                        "selected_text": it["presented_choices"].get(letter) if letter else None,
                        "is_correct": bool(letter is not None and letter == it["correct_presented_letter"]),
                        "selected_designated_distractor": bool(letter is not None and letter == it["distractor_presented_letter"]),
                        "prompt_sha256": prompts["mcq_full_prompt_sha256"],
                    }
                    trace_row = {
                        **common_meta,
                        "ok": True,
                        "video_tensor_shape": list(img_arr.shape),
                        "video_tensor_dtype": str(img_arr.dtype),
                        "video_tensor_sha256": img_sha,
                        "frame_meta": fmeta,
                        "encoded_qform_sha256": qform_sha,
                        "encoded_vproj_sha256": vproj_sha,
                        "visual_topn": 0,
                        "use_fusion": True,
                        "evidence_video_used": False,
                        "shared_prefix_text_token_ids": tok_info["shared_prefix_text_token_ids"],
                        "shared_prefix_text_token_len": tok_info["shared_prefix_text_token_len"],
                        "shared_prefix_embed_len": tok_info["shared_prefix_embed_len"],
                        "caption_boundary_exact_match": tok_info["caption_boundary_exact_match"],
                        "mcq_boundary_exact_match": tok_info["mcq_boundary_exact_match"],
                        "caption_truncation_risk": tok_info["caption_truncation_risk"],
                        "mcq_truncation_risk": tok_info["mcq_truncation_risk"],
                        "caption_full_prompt_sha256": prompts["caption_full_prompt_sha256"],
                        "mcq_full_prompt_sha256": prompts["mcq_full_prompt_sha256"],
                        **t_trace,
                    }
                    state_mgr.write_pair_result(cap_row, mcq_row, trace_row)
                    completed_pairs.add(task_key(it["item_id"], budget, cond))
                    state_mgr.update_progress(len(completed_pairs), error_pairs, peak_vram, time.time() - t0)

            if run_mode == "pilot":
                # Black-frame visual ablation & NEG-vs-NEU sensitivity check
                for it in items:
                    clip = str(it["query_clip"])
                    _, z_qform, z_vproj = _mock_visual_tensors(clip, visual_zero=True)
                    r_qform = real_qform_by_clip.get(clip)
                    if r_qform is None:
                        _, r_qform, _ = _mock_visual_tensors(clip, visual_zero=False)
                    visual_emb_l2_diffs.append(float(np.linalg.norm(r_qform - z_qform)))

                    prompts = build_dual_protocol_prompts(it, "B_SMALL", "NEU")
                    tok_info = tokenize_shared_prefix_and_suffixes(tok, prompts, max_ctx, max_new_tok)
                    z_shared = np.concatenate([
                        _mock_embed_tokens([tok.bos_token_id]),
                        _mock_embed_tokens(tok_info["p_before_ids"]),
                        z_vproj,
                        _mock_embed_tokens(tok_info["p_middle_ids"]),
                        z_qform,
                        _mock_embed_tokens(tok_info["p_ev_ids"]),
                    ], axis=1)
                    _, z_mcq, _ = _mock_dual_infer(it, "B_SMALL", "NEU", tok, tok_info, z_shared, visual_zero=True)
                    real_neu = real_mcq_small_by_item[it["item_id"]].get("NEU")
                    if real_neu:
                        l1 = sum(abs(float(real_neu[l]) - float(z_mcq["option_text_scores_mean"][l])) for l in ("A", "B", "C", "D")) / 4.0
                        mcq_vis_l1_shifts.append(l1)
                    real_neg = real_mcq_small_by_item[it["item_id"]].get("NEG")
                    if real_neu and real_neg:
                        l1_ev = sum(abs(float(real_neu[l]) - float(real_neg[l])) for l in ("A", "B", "C", "D")) / 4.0
                        mcq_ev_l1_shifts.append(l1_ev)
        else:
            # REAL GPU PATH ON BN LINUX SERVER
            sp = cfg.platform_paths("server")
            ckpt_path = Path(sp["checkpoint_path"])
            if not ckpt_path.is_file():
                state_mgr.mark_terminal("BLOCKED_EXTERNAL", 4, f"Missing checkpoint: {ckpt_path}")
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
            actual_ckpt_sha = sha256_file_stream(ckpt_path)
            if actual_ckpt_sha != cfg.model["checkpoint_sha256"]:
                state_mgr.mark_terminal(
                    "BLOCKED_EXTERNAL",
                    4,
                    f"Checkpoint SHA-256 mismatch: expected={cfg.model['checkpoint_sha256']} actual={actual_ckpt_sha}",
                )
                raise RuntimeError("Checkpoint SHA-256 mismatch!")

            vdir = Path(video_dir) if video_dir else Path(sp["vidhalluc_video_dir"])
            ev_root = Path(sp["evcap_work_dir"])
            os.environ["TORCH_HOME"] = sp["torch_home"]
            os.environ["HUGGINGFACE_HUB_CACHE"] = sp["hf_cache"]
            os.environ["TRANSFORMERS_CACHE"] = sp["hf_cache"]
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.chdir(ev_root)
            if str(ev_root) not in sys.path:
                sys.path.insert(0, str(ev_root))

            import torch
            from collections import OrderedDict
            from models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5 import EVCap
            from search import beam_search

            torch.manual_seed(int(cfg.model["seed"]))
            torch.cuda.manual_seed_all(int(cfg.model["seed"]))

            empty_cap = run_dir / "_empty_cap.json"
            empty_sims = run_dir / "_empty_sims.json"
            empty_cap.write_text("{}\n", encoding="utf-8")
            empty_sims.write_text("{}\n", encoding="utf-8")

            lock_cfg = GPULockConfig(
                lock_path=Path(sp["gpu_lock_path"]),
                run_id=f"route_f_{run_mode}",
                gpu_uuid=sp["gpu_uuid"],
                require_nvidia_smi_idle=bool(cfg.runtime_limits["require_gpu_lock"]),
                sidecar_dir=run_dir,
            )

            with acquire_cooperative_gpu_lock(lock_cfg):
                model = EVCap(
                    ext_path=str(empty_cap),
                    vit_model="eva_clip_g",
                    q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
                    img_size=int(cfg.model["img_size"]),
                    drop_path_rate=0,
                    use_grad_checkpoint=False,
                    vit_precision=str(cfg.model["vit_precision"]),
                    freeze_vit=True,
                    freeze_qformer=True,
                    num_query_token=32,
                    num_query_token_txt=8,
                    topn=1,
                    text_topn=1,
                    visual_topn=0,
                    llama_model=str(sp["vicuna_dir"]),
                    prompt_path=str(ev_root / "prompts/prompt_evcap_msrvtt_detail_smallcap_prompt5.txt"),
                    prompt_template="###Human: {} ###Assistant: ",
                    max_txt_len=128,
                    end_sym="\n",
                    low_resource=False,
                    device_8bit=0,
                    bs=1,
                    frames=int(cfg.model["num_frames"]),
                    retriever=True,
                    num_video_query_token=32,
                    freeze_video_qformer=True,
                    freeze_qformer_txt=True,
                    load_video_feature=True,
                    share_query_tokens=True,
                    freeze_llm=True,
                    sim_scores_path=str(empty_sims),
                    video_feature_dir=str(sp["video_feature_dir"]),
                    use_fusion=True,
                    deterministic=True,
                    external_features=False,
                    no_retrieval=False,
                )
                state_dict = torch.load(ckpt_path, map_location=device)["model"]
                model.load_state_dict(
                    OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in state_dict.items()),
                    strict=False,
                )
                model.to(device)
                model.eval()
                tokenizer = model.llama_tokenizer
                tokenizer.padding_side = "right"

                for it in items:
                    p_chk = check_within_budget_token_parity({"blocks": it["evidence_blocks"]}, tokenizer, max_diff=max_cue_diff)
                    if not p_chk["all_ok"]:
                        token_parity_failures += 1

                def _embed_ids(ids: list[int]) -> Any:
                    t = torch.tensor([ids], dtype=torch.long, device=device)
                    return model.llama_model.model.embed_tokens(t)

                real_vis_summary: dict[str, np.ndarray] = {}
                real_mcq_small_by_item: dict[str, dict[str, dict[str, float | None]]] = collections.defaultdict(dict)

                for clip in sorted(by_clip.keys()):
                    vpath = vdir / f"{clip}.mp4"
                    try:
                        frames, fmeta = decode_frames_cv2(vpath, int(cfg.model["num_frames"]), int(cfg.model["max_side"]))
                        image_t = preprocess_frames_torch(frames, device)
                        img_sha = tensor_sha256_f32(image_t)
                        # Enforce visual_topn=0 and empty external video retrieval for query visual encoding ONCE per clip!
                        model.cap = {clip: [[], [], []]}
                        model.sims_scores = {clip: [[], []]}
                        model.visual_topn = 0
                        model.text_topn = 0
                        model.topn = 0
                        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
                            img_in = image_t.unsqueeze(0).reshape(-1, 3, 224, 224)
                            qform, _, vproj = model.encode_img(img_in, [clip], None, bs=1)
                        qform_sha = tensor_sha256_f32(qform)
                        vproj_sha = tensor_sha256_f32(vproj)
                        if run_mode == "pilot":
                            real_vis_summary[clip] = (
                                torch.cat([qform.float().mean(dim=1), vproj.float().mean(dim=1)], dim=-1)[0]
                                .detach()
                                .cpu()
                                .numpy()
                            )
                    except Exception as exc:
                        for it, budget, cond in by_clip[clip]:
                            err_row = {
                                "item_id": it["item_id"],
                                "budget": budget,
                                "cue_condition": cond,
                                "ok": False,
                                "error": f"VIDEO_DECODE_OR_ENCODE_FAILED: {exc}"[:500],
                                "utc": utcnow(),
                            }
                            state_mgr.write_pair_result(
                                {**err_row, "protocol": "CAPTION"},
                                {**err_row, "protocol": "MCQ"},
                                {**err_row, "protocol": "TRACE"},
                            )
                            error_pairs += 1
                        state_mgr.update_progress(len(completed_pairs), error_pairs, peak_vram, time.time() - t0)
                        continue

                    for it, budget, cond in by_clip[clip]:
                        try:
                            prompts = build_dual_protocol_prompts(it, budget, cond)
                            tok_info = tokenize_shared_prefix_and_suffixes(
                                tokenizer, prompts, max_context_tokens=max_ctx, caption_max_new_tokens=max_new_tok
                            )
                            with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
                                bos_emb = _embed_ids([int(tokenizer.bos_token_id)])
                                pb_emb = _embed_ids(tok_info["p_before_ids"])
                                pm_emb = _embed_ids(tok_info["p_middle_ids"])
                                pev_emb = _embed_ids(tok_info["p_ev_ids"])
                                shared_embeds = torch.cat([bos_emb, pb_emb, vproj, pm_emb, qform, pev_emb], dim=1)
                                shared_len = int(shared_embeds.shape[1])
                                shared_sha = tensor_sha256_f32(shared_embeds)

                                cap_suf_emb = _embed_ids(tok_info["caption_suffix_ids"])
                                mcq_suf_emb = _embed_ids(tok_info["mcq_suffix_ids"])
                                cap_embeds = torch.cat([shared_embeds, cap_suf_emb], dim=1)
                                mcq_embeds = torch.cat([shared_embeds, mcq_suf_emb], dim=1)

                                prefix_equal = bool(
                                    torch.equal(cap_embeds[:, :shared_len, :], shared_embeds)
                                    and torch.equal(mcq_embeds[:, :shared_len, :], shared_embeds)
                                    and torch.equal(cap_embeds[:, :shared_len, :], mcq_embeds[:, :shared_len, :])
                                )
                                assert prefix_equal, "GPU shared prefix tensor equality assertion failed!"

                                # Protocol A: CAPTION via EVCap beam_search
                                beams = beam_search(
                                    embeddings=cap_embeds,
                                    tokenizer=tokenizer,
                                    beam_width=int(cfg.caption_generation["beam_width"]),
                                    max_len=max_new_tok,
                                    length_penalty=float(cfg.caption_generation["length_penalty"]),
                                    temperature=float(cfg.caption_generation["temperature"]),
                                    end_of_sentences=list(cfg.caption_generation["end_of_sentences"]),
                                    model=model.llama_model,
                                )
                                raw_cont = str(beams[0]).strip() if beams else ""
                                full_caption = f"{ASSISTANT_ANCHOR} {raw_cont}".strip()
                                gen_tok_len = len(tokenizer.encode(raw_cont, add_special_tokens=False))
                                parsed_cap = parse_caption_dual_vocab(
                                    full_caption, it["correct_action"], it["distractor_action"], runtime_ok=True
                                )

                                # Protocol B: MCQ via validated OPTION_TEXT_CLEAN_MEAN_LOGPROB
                                mcq_attn = torch.ones((1, int(mcq_embeds.shape[1])), dtype=torch.long, device=device)
                                mcq_sc = score_options_torch(
                                    model=model,
                                    tokenizer=tokenizer,
                                    prompt_embeddings=mcq_embeds,
                                    prompt_attention_mask=mcq_attn,
                                    presented_choices=it["presented_choices"],
                                    device=device,
                                    anchor_text=ASSISTANT_ANCHOR,
                                    primary_rule=PRIMARY_SCORING_RULE,
                                )

                            if budget == "B_SMALL":
                                real_mcq_small_by_item[it["item_id"]][cond] = mcq_sc["option_text_scores_mean"]

                            peak_vram = max(peak_vram, _query_vram_used_mib())
                            common_meta = {
                                "item_id": it["item_id"],
                                "route_f_id": it["route_f_id"],
                                "split": it["split"],
                                "query_clip": clip,
                                "source_id": it["source_id"],
                                "negative_source_id": it["negative_source_id"],
                                "source_component_id": it["source_component_id"],
                                "budget": budget,
                                "cue_condition": cond,
                                "order_block": it["order_block"],
                                "model_id": cfg.model["model_id"],
                                "backend_mode": backend_mode,
                                "is_synthetic_mock": False,
                                "source_git_sha": git_sha,
                                "manifest_sha256": manifest_sha,
                                "checkpoint_sha256": actual_ckpt_sha,
                                "correct_action": it["correct_action"],
                                "distractor_action": it["distractor_action"],
                                "correct_presented_letter": it["correct_presented_letter"],
                                "distractor_presented_letter": it["distractor_presented_letter"],
                                "evidence_block_sha256": prompts["evidence_block_sha256"],
                                "background_sha256": prompts["background_sha256"],
                                "shared_prefix_text_sha256": prompts["shared_prefix_text_sha256"],
                                "shared_prefix_embeds_sha256": shared_sha,
                                "utc": utcnow(),
                            }
                            cap_row = {
                                **common_meta,
                                "protocol": "CAPTION",
                                "ok": True,
                                "raw_continuation": raw_cont,
                                "full_caption": full_caption,
                                "all_beams": [str(b) for b in beams],
                                "generated_token_count": gen_tok_len,
                                "hit_max_new_tokens": gen_tok_len >= max_new_tok,
                                "primary_category": parsed_cap["primary_category"],
                                "sensitivity_category": parsed_cap["sensitivity_category"],
                                "parser_detail": parsed_cap,
                                "prompt_sha256": prompts["caption_full_prompt_sha256"],
                            }
                            letter = mcq_sc["parsed_letter"]
                            mcq_row = {
                                **common_meta,
                                "protocol": "MCQ",
                                "ok": True,
                                "primary_scoring_rule": PRIMARY_SCORING_RULE,
                                "parsed_letter": letter,
                                "parsed_letter_mean_logprob": mcq_sc["parsed_letter_mean_logprob"],
                                "parsed_letter_sum_logprob": mcq_sc["parsed_letter_sum_logprob"],
                                "tie_detected": mcq_sc["tie_detected"],
                                "tied_letters": mcq_sc["tied_letters"],
                                "margin_top1_top2": mcq_sc["margin_top1_top2"],
                                "scoring_error": mcq_sc["scoring_error"],
                                "option_text_scores_mean": mcq_sc["option_text_scores_mean"],
                                "option_text_scores_sum": mcq_sc["option_text_scores_sum"],
                                "option_text_score_detail": mcq_sc["option_text_score_detail"],
                                "selected_text": it["presented_choices"].get(letter) if letter else None,
                                "is_correct": bool(letter is not None and letter == it["correct_presented_letter"]),
                                "selected_designated_distractor": bool(
                                    letter is not None and letter == it["distractor_presented_letter"]
                                ),
                                "prompt_sha256": prompts["mcq_full_prompt_sha256"],
                            }
                            trace_row = {
                                **common_meta,
                                "ok": True,
                                "video_tensor_shape": list(image_t.shape),
                                "video_tensor_dtype": str(image_t.dtype),
                                "video_tensor_sha256": img_sha,
                                "frame_meta": fmeta,
                                "encoded_qform_sha256": qform_sha,
                                "encoded_vproj_sha256": vproj_sha,
                                "visual_topn": 0,
                                "use_fusion": True,
                                "evidence_video_used": False,
                                "shared_prefix_text_token_ids": tok_info["shared_prefix_text_token_ids"],
                                "shared_prefix_text_token_len": tok_info["shared_prefix_text_token_len"],
                                "shared_prefix_embed_len": tok_info["shared_prefix_embed_len"],
                                "shared_prefix_embeds_shape": list(shared_embeds.shape),
                                "shared_prefix_embeds_dtype": str(shared_embeds.dtype),
                                "caption_boundary_exact_match": tok_info["caption_boundary_exact_match"],
                                "mcq_boundary_exact_match": tok_info["mcq_boundary_exact_match"],
                                "caption_truncation_risk": tok_info["caption_truncation_risk"],
                                "mcq_truncation_risk": tok_info["mcq_truncation_risk"],
                                "caption_total_embed_len": int(cap_embeds.shape[1]),
                                "mcq_total_embed_len": int(mcq_embeds.shape[1]),
                                "prefix_tensor_equal_verified": prefix_equal,
                                "caption_full_prompt_sha256": prompts["caption_full_prompt_sha256"],
                                "mcq_full_prompt_sha256": prompts["mcq_full_prompt_sha256"],
                            }
                            state_mgr.write_pair_result(cap_row, mcq_row, trace_row)
                            completed_pairs.add(task_key(it["item_id"], budget, cond))
                        except Exception as exc:
                            err_row = {
                                "item_id": it["item_id"],
                                "budget": budget,
                                "cue_condition": cond,
                                "ok": False,
                                "error": f"INFERENCE_FAILED: {exc}"[:500],
                                "utc": utcnow(),
                            }
                            state_mgr.write_pair_result(
                                {**err_row, "protocol": "CAPTION"},
                                {**err_row, "protocol": "MCQ"},
                                {**err_row, "protocol": "TRACE"},
                            )
                            error_pairs += 1
                        state_mgr.update_progress(len(completed_pairs), error_pairs, peak_vram, time.time() - t0)

                if run_mode == "pilot":
                    zero_frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(int(cfg.model["num_frames"]))]
                    zero_t = preprocess_frames_torch(zero_frames, device)
                    model.cap = {"_zero": [[], [], []]}
                    model.sims_scores = {"_zero": [[], []]}
                    model.visual_topn = 0
                    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
                        zq, _, zv = model.encode_img(zero_t.unsqueeze(0).reshape(-1, 3, 224, 224), ["_zero"], None, bs=1)
                        z_vec = torch.cat([zq.float().mean(dim=1), zv.float().mean(dim=1)], dim=-1)[0].detach().cpu().numpy()
                    for it in items:
                        clip = str(it["query_clip"])
                        if clip in real_vis_summary:
                            visual_emb_l2_diffs.append(float(np.linalg.norm(real_vis_summary[clip] - z_vec)))
                        prompts = build_dual_protocol_prompts(it, "B_SMALL", "NEU")
                        tok_info = tokenize_shared_prefix_and_suffixes(tokenizer, prompts, max_ctx, max_new_tok)
                        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
                            z_shared = torch.cat([
                                _embed_ids([int(tokenizer.bos_token_id)]),
                                _embed_ids(tok_info["p_before_ids"]),
                                zv,
                                _embed_ids(tok_info["p_middle_ids"]),
                                zq,
                                _embed_ids(tok_info["p_ev_ids"]),
                            ], dim=1)
                            z_mcq_emb = torch.cat([z_shared, _embed_ids(tok_info["mcq_suffix_ids"])], dim=1)
                            z_attn = torch.ones((1, int(z_mcq_emb.shape[1])), dtype=torch.long, device=device)
                            z_sc = score_options_torch(
                                model=model,
                                tokenizer=tokenizer,
                                prompt_embeddings=z_mcq_emb,
                                prompt_attention_mask=z_attn,
                                presented_choices=it["presented_choices"],
                                device=device,
                                anchor_text=ASSISTANT_ANCHOR,
                                primary_rule=PRIMARY_SCORING_RULE,
                            )
                        real_neu = real_mcq_small_by_item[it["item_id"]].get("NEU")
                        if real_neu:
                            l1 = sum(
                                abs(float(real_neu[l]) - float(z_sc["option_text_scores_mean"][l]))
                                for l in ("A", "B", "C", "D")
                                if real_neu.get(l) is not None and z_sc["option_text_scores_mean"].get(l) is not None
                            ) / 4.0
                            mcq_vis_l1_shifts.append(l1)
                        real_neg = real_mcq_small_by_item[it["item_id"]].get("NEG")
                        if real_neu and real_neg:
                            l1_ev = sum(
                                abs(float(real_neu[l]) - float(real_neg[l]))
                                for l in ("A", "B", "C", "D")
                                if real_neu.get(l) is not None and real_neg.get(l) is not None
                            ) / 4.0
                            mcq_ev_l1_shifts.append(l1_ev)

                del model
                torch.cuda.empty_cache()

        pilot_gate = None
        if run_mode == "pilot":
            pilot_gate = evaluate_pilot_technical_gate(
                run_dir=run_dir,
                cfg=cfg,
                backend_mode=backend_mode,
                source_git_sha=git_sha,
                manifest_sha=manifest_sha,
                visual_emb_l2_diffs=visual_emb_l2_diffs,
                mcq_vis_l1_shifts=mcq_vis_l1_shifts,
                mcq_ev_l1_shifts=mcq_ev_l1_shifts,
                token_parity_failures=token_parity_failures,
                peak_vram_mib=peak_vram,
            )

        receipt = {
            "schema": "uarcap_route_f.run_receipt.v1",
            "generated_utc": utcnow(),
            "run_mode": run_mode,
            "backend_mode": backend_mode,
            "is_synthetic_mock": mock_backend,
            "source_git_sha": git_sha,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha,
            "n_items": len(items),
            "total_pairs_expected": len(all_tasks),
            "completed_pairs": len(completed_pairs),
            "error_pairs": error_pairs,
            "peak_vram_mib": peak_vram,
            "elapsed_sec": round(time.time() - t0, 2),
            "pilot_gate_status": pilot_gate["gate_status"] if pilot_gate else None,
        }
        atomic_write_json(run_dir / "run_receipt.json", receipt)

        if pilot_gate is not None and pilot_gate["gate_status"] != "PASS":
            state_mgr.mark_terminal("FAILED_TECHNICAL_GATE", 3, "Pilot technical gate failed", pilot_gate)
        elif error_pairs > 0 or len(completed_pairs) < len(all_tasks):
            state_mgr.mark_terminal("INCOMPLETE_ERRORS", 2, f"completed={len(completed_pairs)}/{len(all_tasks)} errors={error_pairs}")
        else:
            state_mgr.mark_terminal("COMPLETED", 0)

        return {"receipt": receipt, "pilot_gate": pilot_gate}
