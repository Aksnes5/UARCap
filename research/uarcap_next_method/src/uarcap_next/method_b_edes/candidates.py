"""Unified Candidate Generator for EDES (Method B).

Generates budget-controlled single-slot substitution moves from balanced Top-20
in-database (MSR-VTT) and cross-database (VideoUFO) pools, plus a matched random
equal-budget control and an explicit zero-substitution (`noop`) action.

Strict invariants enforced:
- Source isolation: excludes query video itself and all same-source cluster clips.
- Real tokenizer budget: full prompt tokens after swap <= original prompt tokens.
- Balanced pool sizes when both in-db and cross-db pools are active.
- Maximum one slot substituted per video; irreplaceable videos cleanly return `noop`.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from ..common.source_isolation import filter_retrieval_candidates_by_source
from ..common.token_budget import RealPromptTokenizer, evaluate_slot_replacement_budget


@dataclass(frozen=True)
class CandidateMove:
    move_id: str
    video_id: str
    pool_source: str  # "noop" | "in_db" | "cross_db" | "random_equal_budget"
    slot_index: int  # -1 for noop
    candidate_text: str
    candidate_video_id: str
    candidate_rank: int
    visual_sim: float
    orig_prompt_tokens: int
    new_prompt_tokens: int
    delta_tokens: int
    new_evidence: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["new_evidence"] = list(self.new_evidence)
        return d


def _dedup_pool(
    candidates: Sequence[Mapping[str, Any]],
    base_lower: set[str],
    limit: int,
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for rank, item in enumerate(candidates):
        txt = str(item.get("caption") or item.get("text") or "").strip()
        if not txt:
            continue
        low = txt.lower()
        if low in base_lower or low in seen:
            continue
        seen.add(low)
        rec = dict(item)
        rec["caption"] = txt
        rec["rank"] = int(item.get("rank", rank))
        rec["sim"] = float(item.get("sim", item.get("score", 0.0)))
        out.append(rec)
        if len(out) >= limit:
            break
    return out


def build_candidate_moves(
    video_id: str,
    base_captions: Sequence[str],
    in_db_pool: Sequence[Mapping[str, Any]],
    cross_db_pool: Sequence[Mapping[str, Any]],
    video_to_cluster: Mapping[str, str],
    tokenizer: RealPromptTokenizer,
    *,
    top_m_per_pool: int = 20,
    pool_mode: str = "balanced_dual",  # "balanced_dual" | "indb_only" | "crossdb_only"
    budget_mode: str = "non_increasing",
    equal_tolerance_tokens: int = 0,
    max_slots_to_search: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build all legal single-slot substitution moves + noop + random control for one video."""
    base = [str(c).strip() for c in base_captions if str(c).strip()]
    orig_tokens = tokenizer.count_full_prompt_tokens(base)

    noop_move = CandidateMove(
        move_id=f"{video_id}::noop",
        video_id=video_id,
        pool_source="noop",
        slot_index=-1,
        candidate_text="",
        candidate_video_id="",
        candidate_rank=-1,
        visual_sim=0.0,
        orig_prompt_tokens=orig_tokens,
        new_prompt_tokens=orig_tokens,
        delta_tokens=0,
        new_evidence=tuple(base),
    )

    if not base:
        return {
            "video_id": video_id,
            "pool_mode": pool_mode,
            "orig_prompt_tokens": orig_tokens,
            "noop_move": noop_move,
            "moves": [noop_move],
            "random_control_move": noop_move,
            "actionable": False,
            "stats": {"n_indb_moves": 0, "n_crossdb_moves": 0, "n_balanced_per_pool": 0},
        }

    base_lower = {c.lower() for c in base}
    indb_clean, indb_filter_stats = filter_retrieval_candidates_by_source(
        video_id, in_db_pool, video_to_cluster
    )
    crossdb_clean, crossdb_filter_stats = filter_retrieval_candidates_by_source(
        video_id, cross_db_pool, video_to_cluster
    )

    indb_dedup = _dedup_pool(indb_clean, base_lower, top_m_per_pool)
    crossdb_dedup = _dedup_pool(crossdb_clean, base_lower, top_m_per_pool)

    if pool_mode == "indb_only":
        indb_use = indb_dedup
        crossdb_use: list[dict[str, Any]] = []
        balanced_cap = len(indb_use)
    elif pool_mode == "crossdb_only":
        indb_use = []
        crossdb_use = crossdb_dedup
        balanced_cap = len(crossdb_use)
    elif pool_mode == "balanced_dual":
        if indb_dedup and crossdb_dedup:
            balanced_cap = min(len(indb_dedup), len(crossdb_dedup), top_m_per_pool)
            indb_use = indb_dedup[:balanced_cap]
            crossdb_use = crossdb_dedup[:balanced_cap]
        else:
            indb_use = indb_dedup[:top_m_per_pool]
            crossdb_use = crossdb_dedup[:top_m_per_pool]
            balanced_cap = max(len(indb_use), len(crossdb_use))
    else:
        raise ValueError(f"Unsupported pool_mode: {pool_mode}")

    # Search slots from lowest-priority tail slot upward if max_slots_to_search is set
    all_slots = list(range(len(base)))
    if max_slots_to_search is not None and max_slots_to_search < len(base):
        search_slots = all_slots[-max_slots_to_search:]
    else:
        search_slots = all_slots

    moves: list[CandidateMove] = [noop_move]
    indb_moves: list[CandidateMove] = []
    crossdb_moves: list[CandidateMove] = []

    def _collect(pool_name: str, items: Sequence[Mapping[str, Any]]) -> list[CandidateMove]:
        collected: list[CandidateMove] = []
        for c_idx, item in enumerate(items):
            txt = str(item["caption"])
            cvid = str(item.get("video_id") or item.get("cand_video_id") or f"{pool_name}_{c_idx}")
            rank = int(item.get("rank", c_idx))
            sim = float(item.get("sim", 0.0))
            for slot in search_slots:
                chk = evaluate_slot_replacement_budget(
                    base,
                    slot,
                    txt,
                    tokenizer,
                    budget_mode=budget_mode,
                    equal_tolerance_tokens=equal_tolerance_tokens,
                )
                if not chk["allowed"]:
                    continue
                new_ev = list(base)
                new_ev[slot] = txt
                mv = CandidateMove(
                    move_id=f"{video_id}::{pool_name}::s{slot}::c{c_idx}",
                    video_id=video_id,
                    pool_source=pool_name,
                    slot_index=slot,
                    candidate_text=txt,
                    candidate_video_id=cvid,
                    candidate_rank=rank,
                    visual_sim=sim,
                    orig_prompt_tokens=chk["orig_prompt_tokens"],
                    new_prompt_tokens=chk["new_prompt_tokens"],
                    delta_tokens=chk["delta_tokens"],
                    new_evidence=tuple(new_ev),
                )
                collected.append(mv)
        return collected

    indb_moves = _collect("in_db", indb_use)
    crossdb_moves = _collect("cross_db", crossdb_use)
    moves.extend(indb_moves)
    moves.extend(crossdb_moves)

    non_noop = indb_moves + crossdb_moves
    rng = random.Random(f"{seed}::{video_id}")
    if non_noop:
        chosen = rng.choice(non_noop)
        random_ctrl = CandidateMove(
            move_id=f"{video_id}::random_equal_budget::s{chosen.slot_index}",
            video_id=video_id,
            pool_source="random_equal_budget",
            slot_index=chosen.slot_index,
            candidate_text=chosen.candidate_text,
            candidate_video_id=chosen.candidate_video_id,
            candidate_rank=chosen.candidate_rank,
            visual_sim=chosen.visual_sim,
            orig_prompt_tokens=chosen.orig_prompt_tokens,
            new_prompt_tokens=chosen.new_prompt_tokens,
            delta_tokens=chosen.delta_tokens,
            new_evidence=chosen.new_evidence,
        )
    else:
        random_ctrl = noop_move

    return {
        "video_id": video_id,
        "pool_mode": pool_mode,
        "orig_prompt_tokens": orig_tokens,
        "noop_move": noop_move,
        "moves": moves,
        "in_db_moves": indb_moves,
        "cross_db_moves": crossdb_moves,
        "random_control_move": random_ctrl,
        "actionable": len(non_noop) > 0,
        "stats": {
            "n_indb_candidates_used": len(indb_use),
            "n_crossdb_candidates_used": len(crossdb_use),
            "n_balanced_per_pool": balanced_cap,
            "n_indb_moves": len(indb_moves),
            "n_crossdb_moves": len(crossdb_moves),
            "indb_source_filter": indb_filter_stats,
            "crossdb_source_filter": crossdb_filter_stats,
        },
    }
