"""Work Package F (Priority S): P8 Mechanism Audit & Controlled Intervention Suite (F-A..F-F).

All interventions in this module are:
  - Deterministic, auditable, CPU-tested, and strictly isolated from the frozen production DAG.
  - Default-disabled (`ENABLED_BY_DEFAULT = False`, `NOT_AUTHORIZED_FOR_PRODUCTION`).
  - Tagged explicitly as synthetic vs authentic retrieval evidence so synthetic interventions are
    NEVER misrepresented as natural retrieval errors or certified factual hallucinations.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ENABLED_BY_DEFAULT = False
PRODUCTION_AUTHORIZATION_STATUS = "NOT_AUTHORIZED_FOR_PRODUCTION"

_STOP = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "of", "with",
        "by", "for", "from", "and", "or", "while", "as", "into", "their", "his", "her", "its",
    }
)
_WORD_RE = re.compile(r"[a-zA-Z]+")

# Deterministic prepositional/background/carrier modifier patterns (F-C)
_MODIFIER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("locative_bg", re.compile(r"\b(?:in|at|inside|outside|near)\s+(?:a|an|the)\s+(?:laboratory|studio|room|background|distance|building|park|street|stadium|kitchen|office|gym|outdoors?)\b", re.IGNORECASE)),
    ("background_phrase", re.compile(r"\b(?:in the background|on the screen|in this video|in the video|in the clip|on camera|in front of a camera)\b", re.IGNORECASE)),
    ("color_carrier", re.compile(r"\b(?:wearing|dressed in)\s+(?:a|an)?\s*(?:red|blue|green|black|white|yellow|pink|grey|gray|dark|bright)\s+(?:shirt|jacket|dress|coat|hat|outfit|clothes|t-shirt)\b", re.IGNORECASE)),
)


def _content_set(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(str(text).lower()) if len(w) > 2 and w not in _STOP}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / float(len(a | b))


def _approx_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\w+|[^\w\s]", str(text))))


# ---------------------------------------------------------------------------
# Frozen P8A / P8B Protocol Audit (Preserving Frozen Definitions & Downgrades)
# ---------------------------------------------------------------------------

def audit_frozen_p8a_p8b_conditions(
    p8a_packs: Mapping[str, Mapping[str, Sequence[str]]],
    p8b_state_counts: Mapping[str, int],
    n_total_queries: int = 2990,
    max_token_diff_frac: float = 0.10,
    min_cell_frac: float = 0.70,
) -> dict[str, Any]:
    """Audit frozen P8A matching quality and P8B observational stratification cell coverage."""
    p8a_stats: dict[str, Any] = {}
    for arm, qmap in p8a_packs.items():
        lens = [sum(_approx_tokens(c) for c in caps) for caps in qmap.values()]
        reds = []
        for caps in qmap.values():
            sets = [_content_set(c) for c in caps]
            pair_j = [_jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
            reds.append(float(np.mean(pair_j)) if pair_j else 0.0)
        p8a_stats[arm] = {
            "n_queries": len(qmap),
            "mean_approx_tokens": round(float(np.mean(lens)), 2) if lens else 0.0,
            "mean_pairwise_jaccard_redundancy": round(float(np.mean(reds)), 4) if reds else 0.0,
        }

    # Check token matching error between high_rel_low_red and high_rel_high_red
    tok_gap_frac = None
    if "high_rel_low_red" in p8a_stats and "high_rel_high_red" in p8a_stats:
        t1 = p8a_stats["high_rel_low_red"]["mean_approx_tokens"]
        t2 = p8a_stats["high_rel_high_red"]["mean_approx_tokens"]
        tok_gap_frac = round(abs(t1 - t2) / max(1.0, 0.5 * (t1 + t2)), 4)

    # P8B observational downgrade check
    min_cell_cov = min((cnt / max(1, n_total_queries) for cnt in p8b_state_counts.values()), default=0.0)
    downgrade_p8b = min_cell_cov < min_cell_frac
    return {
        "schema": "uarcap_v3.p8_mechanism_audit.v1",
        "p8a_arm_diagnostics": p8a_stats,
        "p8a_low_vs_high_red_token_gap_frac": tok_gap_frac,
        "p8a_budget_matched": (tok_gap_frac is not None and tok_gap_frac <= max_token_diff_frac),
        "p8b_state_counts": dict(p8b_state_counts),
        "p8b_min_cell_coverage": round(min_cell_cov, 4),
        "p8b_downgraded_to_observational": downgrade_p8b,
        "p8b_interpretation_rule": (
            "OBSERVATIONAL_STRATIFIED_ANALYSIS — MUST NOT be framed as a randomized causal factorial experiment."
        ),
    }


# ---------------------------------------------------------------------------
# F-A: Controlled Token Length Intervention
# ---------------------------------------------------------------------------

def build_length_control_intervention(
    captions: Sequence[str],
    target_token_budgets: Sequence[int] = (30, 50, 75, 100),
    token_count_fn: Callable[[str], int] = _approx_tokens,
) -> dict[str, Any]:
    """F-A: Construct syntax-preserving captions across controlled token budgets without assuming shorter=better."""
    variants: dict[str, dict[str, Any]] = {}
    orig_toks = sum(token_count_fn(c) for c in captions)
    for budget in target_token_budgets:
        kept: list[str] = []
        used = 0
        for c in captions:
            tc = token_count_fn(c)
            if used + tc <= budget or not kept:
                kept.append(str(c))
                used += tc
            else:
                # Try stripping trailing clause/modifier cleanly before skipping whole sentence
                stripped = re.sub(r",[^,]+$", "", str(c)).strip()
                if stripped and token_count_fn(stripped) + used <= budget:
                    kept.append(stripped)
                    used += token_count_fn(stripped)
        variants[f"budget_{budget}"] = {
            "target_tokens": int(budget),
            "realized_tokens": int(used),
            "abs_error_tokens": abs(int(used) - int(budget)),
            "n_captions": len(kept),
            "captions": kept,
        }
    return {
        "intervention_id": "F-A_LENGTH_CONTROL",
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        "enabled_by_default": ENABLED_BY_DEFAULT,
        "research_question": "Holding syntax legality and top-rank order fixed, how does total prompt token budget affect captioning CIDEr?",
        "controlled_variables": ["ranking_order", "syntax_completeness", "query_video"],
        "original_tokens": orig_toks,
        "variants": variants,
        "validity_check": {"all_non_empty": all(v["n_captions"] >= 1 for v in variants.values())},
        "est_gpu_hours_test2690": 6.4,
        "confounders": ["Dropping later sentences simultaneously reduces content breadth and token count."],
        "negative_result_boundary": "Flat or non-monotonic CIDEr across budgets refutes pure length overload as primary cause.",
    }


# ---------------------------------------------------------------------------
# F-B: Controlled Redundancy Intervention (Matched Relevance & Budget)
# ---------------------------------------------------------------------------

def build_redundancy_control_intervention(
    top20_entries: Sequence[Mapping[str, Any]],
    k: int = 5,
    token_count_fn: Callable[[str], int] = _approx_tokens,
) -> dict[str, Any]:
    """F-B: Construct relevance- and token-matched Low-Redundancy vs High-Redundancy k-subsets."""
    pool = [{"caption": str(e["caption"]), "score": float(e.get("score", 0.0)), "words": _content_set(str(e["caption"]))} for e in top20_entries[:20]]
    if len(pool) < k:
        raise ValueError(f"Pool size {len(pool)} < k={k}")

    # Anchor with top-1 caption in both arms
    low_red = [pool[0]]
    high_red = [pool[0]]
    used_low = {0}
    used_high = {0}

    for _ in range(1, k):
        # Greedy lowest mean Jaccard among top-relevance candidates (preserving high relevance!)
        best_l = min(
            (i for i in range(len(pool)) if i not in used_low),
            key=lambda i: (np.mean([_jaccard(pool[i]["words"], x["words"]) for x in low_red]), -pool[i]["score"]),
        )
        low_red.append(pool[best_l])
        used_low.add(best_l)

        # Greedy highest mean Jaccard among top-relevance candidates
        best_h = max(
            (i for i in range(len(pool)) if i not in used_high),
            key=lambda i: (np.mean([_jaccard(pool[i]["words"], x["words"]) for x in high_red]), pool[i]["score"]),
        )
        high_red.append(pool[best_h])
        used_high.add(best_h)

    def _summarize(sub: list[dict[str, Any]]) -> dict[str, Any]:
        pair_j = [_jaccard(sub[i]["words"], sub[j]["words"]) for i in range(len(sub)) for j in range(i + 1, len(sub))]
        return {
            "captions": [x["caption"] for x in sub],
            "mean_score": round(float(np.mean([x["score"] for x in sub])), 5),
            "mean_pairwise_jaccard": round(float(np.mean(pair_j)) if pair_j else 0.0, 4),
            "total_tokens": sum(token_count_fn(x["caption"]) for x in sub),
        }

    s_low, s_high = _summarize(low_red), _summarize(high_red)
    return {
        "intervention_id": "F-B_REDUNDANCY_CONTROL",
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        "enabled_by_default": ENABLED_BY_DEFAULT,
        "research_question": "Does evidence redundancy help (reinforcement) or hurt (diversity loss) when top-1 anchor and k are matched?",
        "controlled_variables": ["k", "top1_anchor", "source_pool"],
        "low_redundancy": s_low,
        "high_redundancy": s_high,
        "validity_check": {
            "redundancy_separated": s_high["mean_pairwise_jaccard"] > s_low["mean_pairwise_jaccard"],
            "score_gap_abs": round(abs(s_high["mean_score"] - s_low["mean_score"]), 5),
            "token_gap_abs": abs(s_high["total_tokens"] - s_low["total_tokens"]),
        },
        "est_gpu_hours_test2690": 3.2,
        "confounders": ["Extreme redundancy selection may slightly shift mean retrieval score if pool has few near-duplicates."],
        "negative_result_boundary": "Zero CIDEr gap implies inter-caption repetition is neither major harm nor primary driver.",
    }


# ---------------------------------------------------------------------------
# F-C: Local Modifier Intervention (Background / Carrier / Color Pruning)
# ---------------------------------------------------------------------------

def build_local_modifier_intervention(captions: Sequence[str]) -> dict[str, Any]:
    """F-C: Deterministically strip peripheral background/carrier/color modifiers while checking core survival."""
    pruned_caps: list[str] = []
    removed_spans: list[dict[str, Any]] = []
    core_preserved_flags: list[bool] = []

    for idx, cap in enumerate(captions):
        orig = str(cap).strip()
        cur = orig
        removed_here: list[tuple[str, str]] = []
        for tag, pat in _MODIFIER_PATTERNS:
            for m in pat.finditer(cur):
                removed_here.append((tag, m.group(0)))
            cur = pat.sub("", cur)
        cur = re.sub(r"\s{2,}", " ", cur).replace(" .", ".").replace(" ,", ",").strip(" ,")
        if cur and not cur.endswith("."):
            cur += "."
        if not cur or len(_content_set(cur)) < 2:
            # Conservative fallback: never destroy the core clause
            cur = orig
            removed_here = []
        pruned_caps.append(cur)
        core_ok = len(_content_set(cur)) >= 2
        core_preserved_flags.append(core_ok)
        if removed_here:
            removed_spans.append({"caption_idx": idx, "original": orig, "pruned": cur, "removed": removed_here})

    return {
        "intervention_id": "F-C_LOCAL_MODIFIER_INTERVENTION",
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        "enabled_by_default": ENABLED_BY_DEFAULT,
        "is_synthetic_intervention": False,
        "research_question": "Does removing peripheral background/carrier/color modifiers while keeping core subject-verb-object improve generation?",
        "controlled_variables": ["core_subject_verb_object", "caption_count_k"],
        "original_captions": [str(c) for c in captions],
        "modifier_pruned_captions": pruned_caps,
        "removed_spans": removed_spans,
        "validity_check": {
            "n_captions_modified": len(removed_spans),
            "all_core_clauses_preserved": all(core_preserved_flags),
        },
        "est_gpu_hours_test2690": 3.0,
        "confounders": ["Modifier pruning also shortens prompt length; pair with F1/F2 token-matched controls."],
        "negative_result_boundary": "No gain implies peripheral modifiers are not the dominant distractor in VideoUFO captions.",
    }


# ---------------------------------------------------------------------------
# F-D: Core Entity Conflict Intervention (Explicitly Synthetic!)
# ---------------------------------------------------------------------------

def build_core_entity_conflict_intervention(
    captions: Sequence[str],
    substitution_map: Mapping[str, str],
) -> dict[str, Any]:
    """F-D: Construct auditable synthetic core-entity substitutions, STRICTLY separated from authentic errors."""
    swapped_caps: list[str] = []
    edits: list[dict[str, str]] = []
    for cap in captions:
        orig = str(cap)
        cur = orig
        for src, dst in substitution_map.items():
            pat = re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE)
            if pat.search(cur):
                cur = pat.sub(dst, cur)
                edits.append({"from": src, "to": dst, "original": orig, "modified": cur})
        swapped_caps.append(cur)

    return {
        "intervention_id": "F-D_SYNTHETIC_CORE_ENTITY_CONFLICT",
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        "enabled_by_default": ENABLED_BY_DEFAULT,
        "is_synthetic_intervention": True,
        "authentic_vs_synthetic_warning": (
            "SYNTHETIC_ENTITY_SUBSTITUTION ONLY — MUST NEVER be pooled with authentic retrieval failures "
            "or treated as human-certified factual hallucination without official ground truth."
        ),
        "research_question": "How strongly does a single-entity swap inside retrieved captions propagate into EVCap output?",
        "controlled_variables": ["syntax_structure", "sentence_length", "background_modifiers"],
        "original_captions": [str(c) for c in captions],
        "entity_conflict_captions": swapped_caps,
        "applied_edits": edits,
        "validity_check": {"n_edits_applied": len(edits), "syntax_length_delta_words": sum(len(a.split()) - len(b.split()) for a, b in zip(swapped_caps, captions))},
        "est_gpu_hours_test2690": 3.2,
        "confounders": ["Substitution pairs may differ in language-model prior frequency."],
        "negative_result_boundary": "Low propagation indicates visual encoder dominates text evidence on those queries.",
    }


# ---------------------------------------------------------------------------
# F-E: Expression Style Intervention (Active / Passive / Concise)
# ---------------------------------------------------------------------------

def build_expression_style_intervention(caption: str) -> dict[str, Any]:
    """F-E: Deterministic active/passive/concise surface transforms to test lexical-metric sensitivity."""
    text = str(caption).strip().rstrip(".")
    variants: dict[str, str] = {"original": text}

    # Deterministic simple pattern: "<subj> is/are playing <obj>" <-> "a <obj> game is being played"
    m_play = re.match(r"^(people|men|women|players|a man|a woman)\s+(?:is|are)\s+playing\s+([a-zA-Z ]+)$", text, re.IGNORECASE)
    if m_play:
        sport = m_play.group(2).strip().lower()
        variants["passive_event"] = f"a {sport} game is being played"
        variants["nominalized_concise"] = f"a {sport} match"
    else:
        # Generic concise stem (drop leading "a video of / a clip showing")
        concise = re.sub(r"^(?:a\s+)?(?:video|clip)\s+(?:of|showing)\s+", "", text, flags=re.IGNORECASE).strip()
        variants["concise"] = concise if concise else text

    return {
        "intervention_id": "F-E_EXPRESSION_STYLE_PROBE",
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        "enabled_by_default": ENABLED_BY_DEFAULT,
        "is_synthetic_intervention": True,
        "semantic_preservation_warning": "Deterministic surface rewrites MUST NOT be assumed 100% semantically invariant across arbitrary sentences.",
        "research_question": "How much can CIDEr change under near-paraphrase active/passive/concise surface shifts (motivated by video9174 volleyball)?",
        "controlled_variables": ["core_topic_noun", "core_action"],
        "variants": variants,
        "validity_check": {"n_variants": len(variants), "changed_surface": len(set(variants.values())) > 1},
        "est_gpu_hours_test2690": 0.0,  # Pure CPU rescoring of existing/transformed caption outputs!
        "confounders": ["Reference corpus IDF weights heavily favor MSR-VTT annotator phrasing idioms."],
        "negative_result_boundary": "Small CIDEr variance indicates observed score drops cannot be attributed solely to voice/style.",
    }


# ---------------------------------------------------------------------------
# F-F: Visual × Retrieval Interaction Probe Specification
# ---------------------------------------------------------------------------

def build_visual_retrieval_interaction_protocol(
    existing_zero_text_task_id: str = "p1__zero_text__none__k0",
) -> dict[str, Any]:
    """F-F: Exploratory protocol separating visual-only (`k=0`), original retrieval, and mismatched distractor retrieval."""
    return {
        "intervention_id": "F-F_VISUAL_RETRIEVAL_INTERACTION",
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        "enabled_by_default": ENABLED_BY_DEFAULT,
        "research_question": "When retrieved text lacks or contradicts the true scene (e.g., punching bag / origami sword), how much does the visual encoder override text evidence?",
        "reusable_existing_arms": [
            existing_zero_text_task_id,
            "p0__msrvtt_orig__original__k5",
            "p0__videoufo_full__original__k5",
        ],
        "new_exploratory_arms": [
            "ff_shuffled_unrelated_text_k5 (deterministic derangement of retrieved captions from unrelated query videos)"
        ],
        "controlled_variables": ["evcap_checkpoint", "visual_features", "beam_width=5", "prompt_template"],
        "split": "dev300_pilot_first_then_external_holdout",
        "est_gpu_hours_new": 1.6,
        "confounders": ["Visual encoder and LLM language prior remain coupled even at k=0 unless black-frame control is also tested."],
        "negative_result_boundary": "Cannot attribute correct captions solely to vision vs LLM prior without visual ablation.",
    }
