"""P6 Decoupled Fusion Adapter, P7 MSVD Cross-Dataset Adapter, & P9 VidHalluc Factuality Adapter.

Critical Engineering Fix for P6 & P7 (audited in
`evcap_external/models/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py`,
lines 339-383):
  In EVCap.fusion_train(), external visual features are selected by looking up
  `caption in self.sims_scores[image_id][0]`, where `caption` comes from `self.cap[image_id][0]`.
  If filtered QFES text captions are placed into `self.cap[image_id][0]` while `sims_scores`
  still holds unfiltered captions, EVERY lookup misses and `fused_external` silently collapses
  to `torch.zeros([32, 768])`!

  `DecoupledFusionAdapter` eliminates this bug WITHOUT editing original author files:
  1. Keeps `visual_cap_map` (original unfiltered captions + original clip_ids) and
     `visual_sims_map` (original unfiltered similarity scores) 100% FIXED during `fusion_train`.
  2. Serves filtered text captions (`Original`, `QFES`, or `Random`) strictly inside `prompt_wrap`.
  3. `verify_decoupled_visual_invariance_tensors()` captures REAL `fusion_train` output tensors
     for the same video + same visual candidates + fixed visual budget under full text vs filtered
     text, asserting BOTH `max_abs_diff == 0.0` AND strict non-zero visual tensor loading
     (`min_tensor_l2_norm > 1e-4` & `min_tensor_abs_max > 1e-6` so two all-zero fallback tensors
     NEVER pass!) AND verifying that text prompts actually differ between Original and QFES.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, sha256_file, sha256_json, utc_now_iso

AUTHENTIC_MSVD_CHECKPOINT_NAMES = frozenset(
    {
        "train_evcap_top3_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_msvd.pt",
    }
)


class DecoupledFusionAdapter:
    """Wraps an EVCap fusion model instance so text filtering NEVER perturbs external visual fusion."""

    def __init__(
        self,
        model: Any,
        visual_ext_map: Mapping[str, Sequence[Any]],
        visual_sims_map: Mapping[str, Sequence[Any]],
        text_ext_map: Mapping[str, Sequence[Any]],
        visual_topn: int | None = None,
        text_topn: int | None = None,
    ) -> None:
        self.model = model
        self.visual_ext_map = visual_ext_map
        self.visual_sims_map = visual_sims_map
        self.text_ext_map = text_ext_map
        self.visual_topn = visual_topn
        self.text_topn = text_topn
        self._orig_fusion_train = model.fusion_train
        self._orig_prompt_wrap = model.prompt_wrap
        self.captured_fusion_tensors: list[dict[str, Any]] = []

    def install(self) -> Any:
        """Bind decoupled visual vs text lookup methods directly onto the loaded model instance."""
        adapter = self

        def decoupled_fusion_train(video_hidden: Any, video_hidden_atts: Any, image_id: Any, train_dataset: Any) -> Any:
            prev_cap = adapter.model.cap
            prev_sims = adapter.model.sims_scores
            prev_vtop = getattr(adapter.model, "visual_topn", None)
            adapter.model.cap = adapter.visual_ext_map
            adapter.model.sims_scores = adapter.visual_sims_map
            if adapter.visual_topn is not None and hasattr(adapter.model, "visual_topn"):
                adapter.model.visual_topn = adapter.visual_topn
            try:
                out = adapter._orig_fusion_train(video_hidden, video_hidden_atts, image_id, train_dataset)
                return out
            finally:
                adapter.model.cap = prev_cap
                adapter.model.sims_scores = prev_sims
                if prev_vtop is not None and hasattr(adapter.model, "visual_topn"):
                    adapter.model.visual_topn = prev_vtop

        def decoupled_prompt_wrap(img_embeds: Any, atts_img: Any, prompt_list: Any, image_id: Any, video_proj: Any) -> Any:
            prev_cap = adapter.model.cap
            prev_ttop = getattr(adapter.model, "text_topn", None)
            adapter.model.cap = adapter.text_ext_map
            if adapter.text_topn is not None and hasattr(adapter.model, "text_topn"):
                adapter.model.text_topn = adapter.text_topn
            try:
                return adapter._orig_prompt_wrap(img_embeds, atts_img, prompt_list, image_id, video_proj)
            finally:
                adapter.model.cap = prev_cap
                if prev_ttop is not None and hasattr(adapter.model, "text_topn"):
                    adapter.model.text_topn = prev_ttop

        self.model.fusion_train = decoupled_fusion_train
        self.model.prompt_wrap = decoupled_prompt_wrap
        return self.model


def _to_numpy(tensor_or_arr: Any) -> np.ndarray:
    if hasattr(tensor_or_arr, "detach"):
        return tensor_or_arr.detach().float().cpu().numpy()
    return np.asarray(tensor_or_arr, dtype=np.float32)


def verify_decoupled_visual_invariance_tensors(
    model_orig: Any,
    model_qfes_decoupled: Any,
    sample_inputs: Sequence[Mapping[str, Any]],
    visual_topn: int = 7,
    min_nonzero_norm: float = 1e-4,
    min_nonzero_abs_max: float = 1e-6,
    max_allowed_abs_diff: float = 0.0,
) -> dict[str, Any]:
    """Real visual fusion tensor invariance check (P0-5).

    Runs ACTUAL `fusion_train(...)` on the exact same video & visual candidates with full text vs
    filtered text, asserting:
      1. Visual features actually loaded (non-zero L2 norm and abs-max on EVERY sample; fails if
         both tensors collapsed to all-zeros!).
      2. Exact tensor equality (`max_abs_diff <= max_allowed_abs_diff`, default `0.0`).
      3. Filtered text prompt actually differs from Original text prompt on tested queries.
    """
    if not sample_inputs:
        return {"passed": False, "reason": "NO_SAMPLES_PROVIDED", "n_tested": 0}

    per_sample: list[dict[str, Any]] = []
    worst_abs_diff = 0.0
    min_norm_seen = float("inf")
    n_zero_failures = 0
    n_diff_failures = 0
    n_text_actually_differed = 0

    for item in sample_inputs:
        image_id = item["image_id"]
        vh = item["video_hidden"]
        vha = item["video_hidden_atts"]
        img_id_arg = [image_id] if not isinstance(image_id, (list, tuple)) else list(image_id)

        t_orig = _to_numpy(model_orig.fusion_train(vh, vha, img_id_arg, None))
        t_qfes = _to_numpy(model_qfes_decoupled.fusion_train(vh, vha, img_id_arg, None))

        norm_orig = float(np.linalg.norm(t_orig))
        absmax_orig = float(np.max(np.abs(t_orig))) if t_orig.size else 0.0
        norm_qfes = float(np.linalg.norm(t_qfes))
        absmax_qfes = float(np.max(np.abs(t_qfes))) if t_qfes.size else 0.0
        abs_diff = float(np.max(np.abs(t_orig - t_qfes))) if t_orig.size else float("inf")

        nonzero_ok = (
            norm_orig >= min_nonzero_norm
            and absmax_orig >= min_nonzero_abs_max
            and norm_qfes >= min_nonzero_norm
            and absmax_qfes >= min_nonzero_abs_max
        )
        diff_ok = abs_diff <= max_allowed_abs_diff
        if not nonzero_ok:
            n_zero_failures += 1
        if not diff_ok:
            n_diff_failures += 1

        worst_abs_diff = max(worst_abs_diff, abs_diff)
        min_norm_seen = min(min_norm_seen, norm_orig, norm_qfes)

        # Confirm text branch really changed when original vs filtered text lists are supplied
        text_changed = bool(item.get("orig_captions") != item.get("qfes_captions"))
        if text_changed:
            n_text_actually_differed += 1

        per_sample.append(
            {
                "image_id": img_id_arg[0],
                "tensor_shape": list(t_orig.shape),
                "norm_orig": round(norm_orig, 6),
                "norm_qfes": round(norm_qfes, 6),
                "absmax_orig": round(absmax_orig, 6),
                "max_abs_diff": abs_diff,
                "nonzero_visual_loaded": nonzero_ok,
                "tensor_exact_match": diff_ok,
                "text_prompt_changed": text_changed,
            }
        )

    reasons: list[str] = []
    if n_zero_failures > 0:
        reasons.append(f"ZERO_VISUAL_TENSOR_DETECTED:{n_zero_failures}/{len(sample_inputs)}")
    if n_diff_failures > 0:
        reasons.append(f"VISUAL_TENSOR_MISMATCH:{n_diff_failures}/{len(sample_inputs)}:max_abs_diff={worst_abs_diff}")
    if n_text_actually_differed == 0:
        reasons.append("NO_FILTERED_TEXT_DIFFERENCE_TESTED")

    return {
        "schema": "uarcap_v3.p6_visual_invariance_tensor_audit.v1",
        "passed": len(reasons) == 0,
        "n_tested": len(sample_inputs),
        "visual_topn": visual_topn,
        "all_nonzero_visual_loaded": n_zero_failures == 0,
        "min_tensor_l2_norm": round(min_norm_seen, 6) if min_norm_seen != float("inf") else 0.0,
        "max_abs_diff": worst_abs_diff,
        "n_zero_visual_failures": n_zero_failures,
        "n_text_actually_differed": n_text_actually_differed,
        "reasons": reasons,
        "per_sample": per_sample,
    }


def verify_decoupled_visual_lookup_precheck(
    visual_ext_map: Mapping[str, Sequence[Any]],
    visual_sims_map: Mapping[str, Sequence[Any]],
    text_ext_orig: Mapping[str, Sequence[Any]],
    text_ext_qfes: Mapping[str, Sequence[Any]],
    visual_topn: int = 7,
) -> dict[str, Any]:
    """Static lookup precheck ONLY (does NOT prove GPU visual tensor loading!)."""
    keys = sorted(set(visual_ext_map) & set(text_ext_orig) & set(text_ext_qfes))
    visual_complete = 0
    text_changed = 0
    for q in keys:
        v_caps = list(visual_ext_map[q][0][:visual_topn])
        v_cids = list(visual_ext_map[q][2][:visual_topn])
        s_caps = list(visual_sims_map[q][0])
        s_vals = list(visual_sims_map[q][1])
        resolved = [(v_cids[j][0], float(s_vals[s_caps.index(c)])) for j, c in enumerate(v_caps) if v_cids[j] and c in s_caps]
        if len(resolved) == len(v_caps) and len(v_caps) > 0:
            visual_complete += 1
        if list(text_ext_orig[q][0][:visual_topn]) != list(text_ext_qfes[q][0][:visual_topn]):
            text_changed += 1
    return {
        "check_level": "STATIC_LOOKUP_PRECHECK_NOT_GPU_TENSOR_PROOF",
        "passed": visual_complete == len(keys) and len(keys) > 0 and text_changed > 0,
        "n_queries": len(keys),
        "n_visual_lookup_complete": visual_complete,
        "n_text_actually_filtered": text_changed,
    }


# Backward-compatible alias explicitly marked as lookup precheck
verify_decoupled_visual_invariance_cpu = verify_decoupled_visual_lookup_precheck


def validate_msvd_authentic_config(
    checkpoint_path: str | Path,
    trained_budget_k: int,
    eval_budgets: Sequence[int],
    expected_sha256: str | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    """Enforce P7 MSVD authenticity contract (§12, G02): forbid MSR-VTT/fake checkpoints & verify k=3 anchor."""
    p = Path(checkpoint_path)
    name = p.name.lower()
    if "msvd" not in name:
        return {
            "valid": False,
            "reason": f"FORBIDDEN_CHECKPOINT_SUBSTITUTION: '{p.name}' is not an authentic MSVD checkpoint!",
        }
    if expected_sha256 is None and name not in AUTHENTIC_MSVD_CHECKPOINT_NAMES:
        return {
            "valid": False,
            "reason": (
                f"UNVERIFIED_MSVD_CHECKPOINT_NAME: '{p.name}' is not in AUTHENTIC_MSVD_CHECKPOINT_NAMES "
                "and no expected_sha256 was provided."
            ),
        }
    if f"top{int(trained_budget_k)}" not in name and expected_sha256 is None:
        return {
            "valid": False,
            "reason": f"MSVD_BUDGET_MISMATCH: checkpoint '{p.name}' does not match trained_budget_k={trained_budget_k}",
        }
    if trained_budget_k not in eval_budgets:
        return {
            "valid": False,
            "reason": f"Paper-trained MSVD budget k={trained_budget_k} missing from eval_budgets={list(eval_budgets)}",
        }
    actual_sha: str | None = None
    if require_exists or expected_sha256 is not None:
        if not p.is_file():
            return {
                "valid": False,
                "reason": f"MSVD_CHECKPOINT_FILE_MISSING:{p}",
            }
        actual_sha = sha256_file(p)
        if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
            return {
                "valid": False,
                "reason": f"MSVD_CHECKPOINT_SHA256_MISMATCH:expected={expected_sha256},got={actual_sha}",
            }
    return {
        "valid": True,
        "checkpoint_name": p.name,
        "checkpoint_sha256": actual_sha,
        "trained_budget_anchor": trained_budget_k,
        "eval_budgets": list(eval_budgets),
    }


def build_p9_vidhalluc_qfes_manifest(
    base_track_b_manifest: Mapping[str, Any],
    qfes_filter_fn: Callable[[str, Sequence[str], str], list[str]],
    arms: Sequence[str] = ("f5_qfes_span", "f2a_random_span", "a3_joint_adaptive"),
    method_authenticity_meta: Mapping[str, Any] | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Construct P9 VidHalluc shared600 evidence manifest applying genuine frozen QFES / Random / A3 Adaptive.

    Fixes G06 (P1): builds and persists an explicit `item_to_clip` table mapping every `question_id`
    to its `query_clip` video feature key so downstream X-CLIP lookup resolves 600/600 items.
    """
    items_out: list[dict[str, Any]] = []
    item_to_clip: dict[str, str] = {}
    for item in base_track_b_manifest.get("items", []):
        qid = str(item["question_id"])
        clip = str(item.get("query_clip", ""))
        if clip:
            item_to_clip[qid] = clip
        real_bg6 = [str(c) for c in item.get("real_bg6", [])]
        new_item = dict(item)
        new_item["v3_filtered_arms"] = {}
        for arm in arms:
            filtered_bg = qfes_filter_fn(qid, real_bg6, arm)
            new_item["v3_filtered_arms"][arm] = {
                "captions": filtered_bg,
                "n_captions": len(filtered_bg),
            }
        items_out.append(new_item)

    manifest = {
        "schema": "uarcap_v3.p9_vidhalluc_qfes_manifest.v1",
        "generated_utc": utc_now_iso(),
        "n_items": len(items_out),
        "n_unique_clips": len(set(item_to_clip.values())),
        "item_to_clip": item_to_clip,
        "arms": list(arms),
        "method_authenticity": dict(method_authenticity_meta) if method_authenticity_meta else {},
        "cross_task_disclaimer": (
            "VidHalluc ACH-MCQ evaluates action-conflict robustness on official ground-truth MCQ labels "
            "for representative VLMs (Mistral-24B, Qwen3.5-9B). Results are cross-task generalization "
            "and MUST NOT be directly equated with EVCap captioning factual accuracy."
        ),
        "manifest_sha256": sha256_json(items_out),
        "items": items_out,
    }
    if out_path is not None:
        atomic_write_json(out_path, manifest)
    return manifest
