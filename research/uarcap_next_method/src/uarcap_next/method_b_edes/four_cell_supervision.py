"""Four-Cell Frozen-Generator Teacher-Forcing Supervision (Method B: EDES).

Computes exact event-dependent substitution utility for training sources ONLY
(never reads reference captions during online inference):

    L_real_orig      = L(v, E)
    L_real_rep       = L(v, E')
    L_int_orig       = L(v^-, E)
    L_int_rep        = L(v^-, E')

    delta_real       = L_real_rep - L_real_orig
    delta_intervened = L_int_rep  - L_int_orig
    tau              = delta_real - delta_intervened

Also computes the matched unrelated-placebo-window control `tau_placebo` on the
EXACT same target caption, aligned subword mask `M_T`, and evidence pair `(E, E')`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from ..common.evcap_bridge import (
    BaseGeneratorBridge,
    align_content_words_to_subwords,
    extract_content_words,
)
from ..common.token_budget import RealPromptTokenizer
from .candidates import CandidateMove
from .event_window import TemporalWindowSpec, build_window_intervention


@dataclass(frozen=True)
class FourCellSupervisionRecord:
    video_id: str
    move_id: str
    pool_source: str
    slot_index: int
    target_caption: str
    aligned_content_words: tuple[str, ...]
    n_valid_target_tokens: int
    mask_sha256: str
    l_real_orig: float
    l_real_rep: float
    l_int_orig: float
    l_int_rep: float
    delta_real: float
    delta_intervened: float
    tau: float
    l_placebo_orig: float | None
    l_placebo_rep: float | None
    delta_placebo: float | None
    tau_placebo: float | None
    target_window: tuple[int, int]
    placebo_window: tuple[int, int] | None
    backend_kind: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["aligned_content_words"] = list(self.aligned_content_words)
        d["target_window"] = list(self.target_window)
        if d["placebo_window"] is not None:
            d["placebo_window"] = list(d["placebo_window"])
        return d


def select_training_target_caption_and_words(
    reference_captions: Sequence[str],
    base_evidence: Sequence[str],
) -> tuple[str, list[str]]:
    """Select representative training reference and its consensus content words.

    Uses consensus content words supported by multiple official training references,
    prioritizing words not already heavily repeated in the base evidence when available.
    Strictly restricted to official training sources.
    """
    refs = [str(r).strip() for r in reference_captions if str(r).strip()]
    if not refs:
        raise ValueError("Cannot compute 4-cell training supervision without official training references.")

    word_counts: Counter[str] = Counter()
    ref_word_sets: list[set[str]] = []
    for r in refs:
        ws = set(extract_content_words(r))
        ref_word_sets.append(ws)
        for w in ws:
            word_counts[w] += 1

    # Consensus words appearing in >=2 references (or all content words if single ref)
    min_support = 2 if len(refs) >= 3 else 1
    consensus = {w for w, cnt in word_counts.items() if cnt >= min_support}
    if not consensus:
        consensus = set(word_counts.keys())

    # Pick reference caption with highest coverage of consensus words (deterministic tie-break)
    best_idx = 0
    best_score = -1.0
    for idx, ws in enumerate(ref_word_sets):
        sc = sum(word_counts[w] for w in (ws & consensus)) / max(1, len(ws))
        if sc > best_score:
            best_score = sc
            best_idx = idx

    chosen_ref = refs[best_idx]
    ev_words = set()
    for c in base_evidence:
        ev_words.update(extract_content_words(c))

    ref_consensus_words = sorted(ref_word_sets[best_idx] & consensus)
    novel_event_words = [w for w in ref_consensus_words if w not in ev_words]
    target_words = novel_event_words if novel_event_words else ref_consensus_words
    return chosen_ref, target_words


def compute_four_cell_supervision_for_video(
    video_id: str,
    frame_features: np.ndarray,
    base_evidence: Sequence[str],
    moves: Sequence[CandidateMove],
    reference_captions: Sequence[str],
    target_window: TemporalWindowSpec,
    placebo_window: TemporalWindowSpec | None,
    bridge: BaseGeneratorBridge,
    tokenizer: RealPromptTokenizer,
    *,
    norm_match: bool = True,
) -> dict[str, Any]:
    """Compute exact 4-cell supervision (and optional placebo control) for all moves of one video.

    Reuses `L(v, E)` and `L(v^-, E)` across all candidate moves of the same video so zero
    redundant baseline teacher-forcing passes are performed.
    """
    chosen_ref, target_words = select_training_target_caption_and_words(reference_captions, base_evidence)
    aligned = align_content_words_to_subwords(chosen_ref, target_words, tokenizer)
    target_ids = aligned["token_ids"]
    target_mask = aligned["target_mask"]
    mask_sha = aligned["mask_sha256"]

    v_minus, target_audit = build_window_intervention(frame_features, target_window, norm_match=norm_match)
    v_placebo = None
    placebo_audit = None
    if placebo_window is not None:
        v_placebo, placebo_audit = build_window_intervention(
            frame_features, placebo_window, norm_match=norm_match
        )

    vis_id_orig = "orig"
    vis_id_minus = f"target_{target_window.start}_{target_window.end}"
    vis_id_placebo = f"placebo_{placebo_window.start}_{placebo_window.end}" if placebo_window else ""

    # Shared baseline cells for E
    res_real_orig = bridge.score_teacher_forcing(
        video_id, vis_id_orig, frame_features, base_evidence, target_ids, target_mask, tokenizer
    )
    res_int_orig = bridge.score_teacher_forcing(
        video_id, vis_id_minus, v_minus, base_evidence, target_ids, target_mask, tokenizer
    )
    res_pl_orig = (
        bridge.score_teacher_forcing(
            video_id, vis_id_placebo, v_placebo, base_evidence, target_ids, target_mask, tokenizer
        )
        if (v_placebo is not None and placebo_window is not None)
        else None
    )

    records: list[FourCellSupervisionRecord] = []
    for mv in moves:
        if mv.pool_source == "noop":
            # Exact zero substitution => delta_real == 0, delta_intervened == 0, tau == 0
            rec = FourCellSupervisionRecord(
                video_id=video_id,
                move_id=mv.move_id,
                pool_source="noop",
                slot_index=-1,
                target_caption=chosen_ref,
                aligned_content_words=tuple(aligned["aligned_words"]),
                n_valid_target_tokens=res_real_orig.n_valid_tokens,
                mask_sha256=mask_sha,
                l_real_orig=res_real_orig.mean_log_likelihood,
                l_real_rep=res_real_orig.mean_log_likelihood,
                l_int_orig=res_int_orig.mean_log_likelihood,
                l_int_rep=res_int_orig.mean_log_likelihood,
                delta_real=0.0,
                delta_intervened=0.0,
                tau=0.0,
                l_placebo_orig=res_pl_orig.mean_log_likelihood if res_pl_orig else None,
                l_placebo_rep=res_pl_orig.mean_log_likelihood if res_pl_orig else None,
                delta_placebo=0.0 if res_pl_orig else None,
                tau_placebo=0.0 if res_pl_orig else None,
                target_window=(target_window.start, target_window.end),
                placebo_window=(placebo_window.start, placebo_window.end) if placebo_window else None,
                backend_kind=bridge.backend_kind,
            )
            records.append(rec)
            continue

        # Verify strictly identical other slots
        for idx, (old_c, new_c) in enumerate(zip(base_evidence, mv.new_evidence)):
            if idx != mv.slot_index and str(old_c).strip() != str(new_c).strip():
                raise ValueError(f"Non-target slot {idx} mutated in move {mv.move_id}")

        res_real_rep = bridge.score_teacher_forcing(
            video_id, vis_id_orig, frame_features, mv.new_evidence, target_ids, target_mask, tokenizer
        )
        res_int_rep = bridge.score_teacher_forcing(
            video_id, vis_id_minus, v_minus, mv.new_evidence, target_ids, target_mask, tokenizer
        )

        # Invariant check: identical valid target token count across all 4 cells
        if not (
            res_real_orig.n_valid_tokens
            == res_real_rep.n_valid_tokens
            == res_int_orig.n_valid_tokens
            == res_int_rep.n_valid_tokens
        ):
            raise RuntimeError("Target token mask count diverged across 4-cell teacher forcing.")

        delta_real = res_real_rep.mean_log_likelihood - res_real_orig.mean_log_likelihood
        delta_int = res_int_rep.mean_log_likelihood - res_int_orig.mean_log_likelihood
        tau = delta_real - delta_int

        l_pl_rep_val = None
        delta_pl = None
        tau_pl = None
        if res_pl_orig is not None and v_placebo is not None and placebo_window is not None:
            res_pl_rep = bridge.score_teacher_forcing(
                video_id, vis_id_placebo, v_placebo, mv.new_evidence, target_ids, target_mask, tokenizer
            )
            l_pl_rep_val = res_pl_rep.mean_log_likelihood
            delta_pl = l_pl_rep_val - res_pl_orig.mean_log_likelihood
            tau_pl = delta_real - delta_pl

        records.append(
            FourCellSupervisionRecord(
                video_id=video_id,
                move_id=mv.move_id,
                pool_source=mv.pool_source,
                slot_index=mv.slot_index,
                target_caption=chosen_ref,
                aligned_content_words=tuple(aligned["aligned_words"]),
                n_valid_target_tokens=res_real_orig.n_valid_tokens,
                mask_sha256=mask_sha,
                l_real_orig=res_real_orig.mean_log_likelihood,
                l_real_rep=res_real_rep.mean_log_likelihood,
                l_int_orig=res_int_orig.mean_log_likelihood,
                l_int_rep=res_int_rep.mean_log_likelihood,
                delta_real=round(delta_real, 8),
                delta_intervened=round(delta_int, 8),
                tau=round(tau, 8),
                l_placebo_orig=res_pl_orig.mean_log_likelihood if res_pl_orig else None,
                l_placebo_rep=l_pl_rep_val,
                delta_placebo=round(delta_pl, 8) if delta_pl is not None else None,
                tau_placebo=round(tau_pl, 8) if tau_pl is not None else None,
                target_window=(target_window.start, target_window.end),
                placebo_window=(placebo_window.start, placebo_window.end) if placebo_window else None,
                backend_kind=bridge.backend_kind,
            )
        )

    return {
        "video_id": video_id,
        "target_caption": chosen_ref,
        "aligned": aligned,
        "target_window_audit": target_audit,
        "placebo_window_audit": placebo_audit,
        "records": records,
    }
