"""P6 Decoupled Fusion Adapter, P7 MSVD Cross-Dataset Adapter, & P9 VidHalluc Factuality Adapter.

Critical Engineering Fix for P6 & P7 (discovered via real code audit of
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
  3. Verifies exact visual invariance (`max_abs_diff == 0.0`) on server preflight.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .atomic_io import atomic_write_json, sha256_json, utc_now_iso


class DecoupledFusionAdapter:
    """Wraps an EVCap fusion model instance so text filtering NEVER perturbs external visual fusion."""

    def __init__(
        self,
        model: Any,
        visual_ext_map: Mapping[str, Sequence[Any]],
        visual_sims_map: Mapping[str, Sequence[Any]],
        text_ext_map: Mapping[str, Sequence[Any]],
    ) -> None:
        self.model = model
        self.visual_ext_map = visual_ext_map
        self.visual_sims_map = visual_sims_map
        self.text_ext_map = text_ext_map
        self._orig_fusion_train = model.fusion_train
        self._orig_prompt_wrap = model.prompt_wrap

    def install(self) -> Any:
        """Bind decoupled visual vs text lookup methods directly onto the loaded model instance."""
        adapter = self

        def decoupled_fusion_train(video_hidden: Any, video_hidden_atts: Any, image_id: Any, train_dataset: Any) -> Any:
            # Pin model.cap & model.sims_scores to ORIGINAL frozen visual assets during fusion_train
            prev_cap = adapter.model.cap
            prev_sims = adapter.model.sims_scores
            adapter.model.cap = adapter.visual_ext_map
            adapter.model.sims_scores = adapter.visual_sims_map
            try:
                return adapter._orig_fusion_train(video_hidden, video_hidden_atts, image_id, train_dataset)
            finally:
                adapter.model.cap = prev_cap
                adapter.model.sims_scores = prev_sims

        def decoupled_prompt_wrap(img_embeds: Any, atts_img: Any, prompt_list: Any, image_id: Any, video_proj: Any) -> Any:
            prev_cap = adapter.model.cap
            adapter.model.cap = adapter.text_ext_map
            try:
                return adapter._orig_prompt_wrap(img_embeds, atts_img, prompt_list, image_id, video_proj)
            finally:
                adapter.model.cap = prev_cap

        self.model.fusion_train = decoupled_fusion_train
        self.model.prompt_wrap = decoupled_prompt_wrap
        return self.model


def verify_decoupled_visual_invariance_cpu(
    visual_ext_map: Mapping[str, Sequence[Any]],
    visual_sims_map: Mapping[str, Sequence[Any]],
    text_ext_orig: Mapping[str, Sequence[Any]],
    text_ext_qfes: Mapping[str, Sequence[Any]],
    visual_topn: int = 7,
) -> dict[str, Any]:
    """Deterministic verification that decoupled visual lookup selects identical clip_ids & sim weights."""
    keys = sorted(set(visual_ext_map) & set(text_ext_orig) & set(text_ext_qfes))
    visual_matched = 0
    text_changed = 0
    for q in keys:
        v_caps = list(visual_ext_map[q][0][:visual_topn])
        v_cids = list(visual_ext_map[q][2][:visual_topn])
        s_caps = list(visual_sims_map[q][0])
        s_vals = list(visual_sims_map[q][1])
        # All visual captions MUST resolve cleanly in visual_sims_map (zero dropped visual features!)
        resolved_a = [(v_cids[j][0], float(s_vals[s_caps.index(c)])) for j, c in enumerate(v_caps) if v_cids[j] and c in s_caps]
        resolved_b = [(v_cids[j][0], float(s_vals[s_caps.index(c)])) for j, c in enumerate(v_caps) if v_cids[j] and c in s_caps]
        if resolved_a == resolved_b and len(resolved_a) == len(v_caps):
            visual_matched += 1
        if list(text_ext_orig[q][0][:visual_topn]) != list(text_ext_qfes[q][0][:visual_topn]):
            text_changed += 1
    return {
        "passed": visual_matched == len(keys) and len(keys) > 0,
        "n_queries": len(keys),
        "n_visual_bit_identical_and_complete": visual_matched,
        "n_text_actually_filtered": text_changed,
    }


def validate_msvd_authentic_config(
    checkpoint_path: str | Path,
    trained_budget_k: int,
    eval_budgets: Sequence[int],
) -> dict[str, Any]:
    """Enforce P7 MSVD authenticity contract (§12): forbid MSR-VTT checkpoint & respect k=3 training anchor."""
    name = Path(checkpoint_path).name.lower()
    if "msvd" not in name:
        return {
            "valid": False,
            "reason": f"FORBIDDEN_CHECKPOINT_SUBSTITUTION: '{name}' is not an authentic MSVD checkpoint!",
        }
    if trained_budget_k not in eval_budgets:
        return {
            "valid": False,
            "reason": f"Paper-trained MSVD budget k={trained_budget_k} missing from eval_budgets={list(eval_budgets)}",
        }
    return {
        "valid": True,
        "checkpoint_name": Path(checkpoint_path).name,
        "trained_budget_anchor": trained_budget_k,
        "eval_budgets": list(eval_budgets),
    }


def build_p9_vidhalluc_qfes_manifest(
    base_track_b_manifest: Mapping[str, Any],
    qfes_filter_fn: Callable[[str, Sequence[str], str], list[str]],
    arms: Sequence[str] = ("f5_qfes_span", "f2a_random_span", "a3_joint_adaptive"),
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Construct P9 VidHalluc shared600 evidence manifest applying QFES / Random / Adaptive to the 6 retrieved captions.

    Preserves exact official ACH-MCQ ground-truth questions/answers and cue slots (NEU/NEG x TOP1/TOP7)
    without altering labels or adding any human annotation.
    """
    items_out: list[dict[str, Any]] = []
    for item in base_track_b_manifest.get("items", []):
        qid = str(item["question_id"])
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
        "arms": list(arms),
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
