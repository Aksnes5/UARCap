"""P2 True Intra-Caption Fine-Grained Information Filtering (Section 8).

Unlike whole-caption re-ranking (Original, D, CF), this module performs actual
sub-sentence / span-level information selection inside the Top-k retrieved captions:

1. Text Decomposition (§8.1):
   - Uses spaCy `en_core_web_lg` + original phrase segmentation on server (and an explicit
     deterministic rule-based segmenter with identical SpanUnit contract for CPU unit tests).
   - Preserves original left-to-right token order; ZERO generative rewriting or LLM hallucination.
   - Protects core subject, root predicate, essential direct arguments, and negation markers
     so deletion never inverts polarity or empties core event meaning.
   - Identifies removable modifiers (prepositional adjuncts, trailing relative/participial clauses,
     non-core descriptive modifiers, filler clauses).
   - Records full per-caption provenance trace: raw text, segments, removable spans, kept spans,
     per-span signal scores, rendered text, actual token count, and prompt format mode.

2. Two Independent Local Relevance Signals (§8.2):
   - Signal 1 (`consensus`): Candidate background support across the query's retrieved pool
     (phrase-level ROUGE-L max-match + pool-local IDF token coverage excluding host caption).
     DISCLAIMER: Candidate consensus support is NOT factual truthfulness or model confidence.
   - Signal 2 (`visual`): Query-video visual alignment via X-CLIP prompt-conditioned similarity,
     combining direct span similarity `sim(q, u)` and leave-one-span-out ablation delta
     `sim(q, c) - sim(q, c \\ {u})`.
     DISCLAIMER: X-CLIP local span similarity is NOT factual correctness.

3. Five Pre-Frozen Formal Controls (§8.3):
   - F1 (`f1_whole_budget`): Whole-caption token-budget control matching target token count.
   - F2 (`f2_random_span`): Random legal span deletion under identical budget, grammar constraints,
     and fixed deterministic seed.
   - F3 (`f3_consensus_span`): Candidate consensus-guided span filtering.
   - F4 (`f4_visual_span`): Query-visual-guided span filtering.
   - F5 (`f5_joint_span`): Joint visual + consensus span filtering under fixed token budget.

4. Finite dev300 Selection & Non-Leakage Freeze (§8.4):
   - Only `dev300` may be used to pick `(retention_ratio*, alpha*)` from the pre-frozen finite grid.
   - `test2690` ground truth and predictions are strictly prohibited from participating in selection.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .reranking import pycocoevalcap_rouge_calc_score

NEGATION_TOKENS = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "nothing",
        "nobody",
        "nowhere",
        "neither",
        "nor",
        "without",
        "cannot",
        "can't",
        "don't",
        "doesn't",
        "didn't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "won't",
        "wouldn't",
        "shouldn't",
        "couldn't",
        "haven't",
        "hasn't",
        "hadn't",
        "n't",
    }
)

PREPOSITION_LEADERS = frozenset(
    {
        "in",
        "on",
        "at",
        "with",
        "near",
        "behind",
        "beside",
        "inside",
        "outside",
        "around",
        "under",
        "over",
        "through",
        "during",
        "while",
        "along",
        "next",
        "against",
        "between",
        "among",
        "across",
        "into",
        "onto",
        "before",
        "after",
        "wearing",
        "holding",
        "featuring",
        "showing",
        "including",
        "which",
        "that",
        "where",
        "who",
    }
)

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "from",
        "as",
        "it",
        "its",
        "this",
        "that",
        "their",
        "his",
        "her",
        "there",
    }
)


@dataclass(frozen=True)
class SpanUnit:
    """Single ordered span within one retrieved caption."""

    span_index: int
    text: str
    role: str  # core_subject, core_predicate, core_object, negation, noun_phrase, prep_modifier, clause_modifier, adj_modifier, other
    protected: bool
    protection_reason: str
    token_count: int
    start_char: int
    end_char: int


def default_word_token_count(text: str) -> int:
    """Deterministic lightweight token counter fallback for CPU tests (server uses real Vicuna tokenizer)."""
    toks = re.findall(r"[A-Za-z0-9']+|[^\w\s]", text.strip())
    return len(toks)


def _contains_negation(text: str) -> bool:
    words = {w.lower() for w in re.findall(r"[A-Za-z']+", text)}
    return bool(words & NEGATION_TOKENS)


def _normalize_rendered_text(spans_text: Sequence[str], prompt_format_mode: str = "natural_clause") -> str:
    cleaned = [s.strip() for s in spans_text if s and s.strip()]
    if not cleaned:
        return ""
    if prompt_format_mode == "original_phrase_list":
        return " ; ".join(cleaned)
    joined = " ".join(cleaned)
    joined = re.sub(r"\s+([,.;:!?])", r"\1", joined)
    joined = re.sub(r"\s{2,}", " ", joined).strip()
    joined = re.sub(r"(?:,\s*)+$", "", joined).strip()
    joined = re.sub(r"\b(?:and|or|with|in|on|at|to|of)\s*$", "", joined, flags=re.IGNORECASE).strip()
    return joined


def decompose_caption_spacy(
    caption: str,
    nlp: Any,
    token_count_fn: Callable[[str], int] = default_word_token_count,
) -> list[SpanUnit]:
    """Server spaCy-based syntactic + noun-chunk decomposition preserving strict left-to-right order."""
    text = caption.strip()
    if not text:
        return []
    doc = nlp(text)
    if len(doc) == 0:
        return []

    # Identify core protected token indices: ROOT verb, its subject/object/negation/aux/prt/cop
    protected_tok_ids: set[int] = set()
    for tok in doc:
        if tok.dep_ in {"ROOT", "nsubj", "nsubjpass", "csubj", "dobj", "obj", "attr", "oprd", "neg", "aux", "auxpass", "cop", "prt"}:
            protected_tok_ids.add(tok.i)
            # Protect head of noun phrase if subject/object
            if tok.dep_ in {"nsubj", "nsubjpass", "dobj", "obj", "attr"}:
                for ch in tok.children:
                    if ch.dep_ in {"det", "compound", "neg"}:
                        protected_tok_ids.add(ch.i)
        if tok.lower_ in NEGATION_TOKENS:
            protected_tok_ids.add(tok.i)

    # Partition sentence into contiguous non-overlapping spans aligned with noun chunks and prepositional/clausal boundaries
    chunk_by_start: dict[int, Any] = {}
    in_chunk: set[int] = set()
    for nc in sorted(doc.noun_chunks, key=lambda c: (c.start, -c.end)):
        if any(i in in_chunk for i in range(nc.start, nc.end)):
            continue
        chunk_by_start[nc.start] = nc
        in_chunk.update(range(nc.start, nc.end))

    raw_spans: list[tuple[int, int, str]] = []  # (tok_start, tok_end, role)
    i = 0
    n_tok = len(doc)
    while i < n_tok:
        tok = doc[i]
        # Trailing relative / adverbial / participial modifier clause starting at comma or prep/relcl
        if tok.dep_ in {"prep", "agent"} and i not in protected_tok_ids and i > 0:
            # Capture prep + its pobj noun chunk if contiguous
            pobj_end = i + 1
            for ch in tok.children:
                if ch.dep_ == "pobj" and ch.i >= i:
                    # Extend to noun chunk end if inside chunk
                    nc_end = ch.i + 1
                    for nc in doc.noun_chunks:
                        if nc.start <= ch.i < nc.end:
                            nc_end = max(nc_end, nc.end)
                    pobj_end = max(pobj_end, nc_end)
            if pobj_end > i + 1 and not any(k in protected_tok_ids for k in range(i, pobj_end)):
                raw_spans.append((i, pobj_end, "prep_modifier"))
                i = pobj_end
                continue

        if i in chunk_by_start:
            nc = chunk_by_start[i]
            root_dep = nc.root.dep_
            if root_dep in {"nsubj", "nsubjpass", "csubj"}:
                role = "core_subject"
            elif root_dep in {"dobj", "obj", "attr", "oprd"}:
                role = "core_object"
            else:
                role = "noun_phrase"
            raw_spans.append((nc.start, nc.end, role))
            i = nc.end
            continue

        # Group contiguous non-chunk tokens up to next chunk or comma/prep boundary
        j = i + 1
        while j < n_tok and j not in chunk_by_start:
            if doc[j].text in {",", ";"}:
                break
            if doc[j].dep_ in {"prep", "agent"} and j not in protected_tok_ids:
                break
            j += 1
        span_deps = {doc[k].dep_ for k in range(i, j)}
        if "neg" in span_deps or any(doc[k].lower_ in NEGATION_TOKENS for k in range(i, j)):
            role = "negation"
        elif "ROOT" in span_deps or span_deps & {"aux", "auxpass", "cop"}:
            role = "core_predicate"
        elif span_deps & {"advmod", "amod", "relcl", "acl", "advcl"}:
            role = "clause_modifier"
        else:
            role = "other"
        raw_spans.append((i, j, role))
        i = j

    units: list[SpanUnit] = []
    for idx, (s_i, e_i, role) in enumerate(raw_spans):
        span = doc[s_i:e_i]
        stxt = span.text.strip()
        if not stxt:
            continue
        has_core = any(k in protected_tok_ids for k in range(s_i, e_i))
        has_neg = _contains_negation(stxt)
        is_punct_only = bool(re.fullmatch(r"[^\w]+", stxt))
        if has_neg:
            prot, reason = True, "negation_protection"
        elif role in {"core_subject", "core_predicate", "core_object"} or has_core:
            prot, reason = True, f"core_structure:{role}"
        elif is_punct_only:
            prot, reason = False, "punctuation_removable"
        else:
            prot, reason = False, "removable_modifier"
        units.append(
            SpanUnit(
                span_index=len(units),
                text=stxt,
                role=role,
                protected=prot,
                protection_reason=reason,
                token_count=max(1, token_count_fn(stxt)),
                start_char=span.start_char,
                end_char=span.end_char,
            )
        )

    # Safety fallback: guarantee at least one protected core span
    if units and not any(u.protected for u in units):
        u0 = units[0]
        units[0] = SpanUnit(
            span_index=u0.span_index,
            text=u0.text,
            role="core_fallback",
            protected=True,
            protection_reason="min_core_fallback",
            token_count=u0.token_count,
            start_char=u0.start_char,
            end_char=u0.end_char,
        )
    return units


def decompose_caption_rule_based(
    caption: str,
    token_count_fn: Callable[[str], int] = default_word_token_count,
) -> list[SpanUnit]:
    """Deterministic rule-based clause/modifier decomposition for CPU unit tests (mirrors spaCy SpanUnit contract).

    Splits captions strictly along left-to-right clause/prepositional boundaries while protecting
    the leading subject-verb-object core and any negation spans.
    """
    text = caption.strip()
    if not text:
        return []

    # Tokenize with character spans
    tok_matches = list(re.finditer(r"[A-Za-z0-9']+|[^\w\s]", text))
    if not tok_matches:
        return []

    # Find split boundaries at commas/semicolons or preposition/modifier leaders after the first 3 words
    boundaries = [0]
    word_count_so_far = 0
    for idx, m in enumerate(tok_matches):
        tok = m.group(0)
        low = tok.lower()
        is_word = bool(re.match(r"^[A-Za-z0-9']+$", tok))
        if idx > 0:
            if tok in {",", ";"}:
                boundaries.append(idx)
            elif word_count_so_far >= 3 and low in PREPOSITION_LEADERS:
                # Avoid splitting inside an immediate two-word boundary from previous split
                if idx - boundaries[-1] >= 2:
                    boundaries.append(idx)
        if is_word:
            word_count_so_far += 1
    boundaries.append(len(tok_matches))

    units: list[SpanUnit] = []
    for seg_i in range(len(boundaries) - 1):
        b_start, b_end = boundaries[seg_i], boundaries[seg_i + 1]
        if b_start >= b_end:
            continue
        c_start = tok_matches[b_start].start()
        c_end = tok_matches[b_end - 1].end()
        stxt = text[c_start:c_end].strip()
        if not stxt:
            continue
        first_word = tok_matches[b_start].group(0).lower()
        has_neg = _contains_negation(stxt)
        if seg_i == 0:
            role = "core_predicate"
            prot = True
            reason = "core_structure:lead_svo"
        elif has_neg:
            role = "negation"
            prot = True
            reason = "negation_protection"
        elif first_word in PREPOSITION_LEADERS:
            role = "prep_modifier"
            prot = False
            reason = "removable_modifier"
        elif first_word in {",", ";"}:
            role = "clause_modifier"
            prot = False
            reason = "removable_modifier"
        else:
            role = "adj_modifier"
            prot = False
            reason = "removable_modifier"

        units.append(
            SpanUnit(
                span_index=len(units),
                text=stxt,
                role=role,
                protected=prot,
                protection_reason=reason,
                token_count=max(1, token_count_fn(stxt)),
                start_char=c_start,
                end_char=c_end,
            )
        )

    # Also allow removing non-core descriptive adjectives inside long single-clause captions (>7 tokens)
    if len(units) == 1 and units[0].token_count > 7:
        # Split tail after token 4 as removable tail modifier unless it contains negation
        mid_tok = min(4, len(tok_matches) - 2)
        c1_s, c1_e = tok_matches[0].start(), tok_matches[mid_tok - 1].end()
        c2_s, c2_e = tok_matches[mid_tok].start(), tok_matches[-1].end()
        head_txt = text[c1_s:c1_e].strip()
        tail_txt = text[c2_s:c2_e].strip()
        if head_txt and tail_txt:
            tail_neg = _contains_negation(tail_txt)
            units = [
                SpanUnit(0, head_txt, "core_predicate", True, "core_structure:lead_svo", max(1, token_count_fn(head_txt)), c1_s, c1_e),
                SpanUnit(
                    1,
                    tail_txt,
                    "negation" if tail_neg else "clause_modifier",
                    tail_neg,
                    "negation_protection" if tail_neg else "removable_modifier",
                    max(1, token_count_fn(tail_txt)),
                    c2_s,
                    c2_e,
                ),
            ]
    return units


# ---------------------------------------------------------------------------
# Signal 1: Candidate Background Consensus Support (strictly pool-local)
# ---------------------------------------------------------------------------

def _content_words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in STOPWORDS and len(w) > 1]


def compute_pool_idf(pool_captions: Sequence[str]) -> dict[str, float]:
    """Compute IDF strictly inside the query's retrieved Top-20 candidate pool (zero test GT)."""
    n_docs = max(1, len(pool_captions))
    df: Counter[str] = Counter()
    for cap in pool_captions:
        for w in set(_content_words(cap)):
            df[w] += 1
    return {w: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for w, cnt in df.items()}


def score_span_consensus(
    span_text: str,
    host_caption_idx: int,
    pool_captions: Sequence[str],
    pool_segments: Sequence[Sequence[str]],
    pool_idf: Mapping[str, float],
    rouge_weight: float = 0.60,
    idf_weight: float = 0.40,
) -> float:
    """Compute candidate background support for a local span from all OTHER candidates in the pool."""
    other_indices = [j for j in range(len(pool_captions)) if j != host_caption_idx]
    if not other_indices or not span_text.strip():
        return 0.0

    # 1) Phrase-level ROUGE-L max-match averaged over other candidates
    rouge_vals = []
    for j in other_indices:
        refs = pool_segments[j] if pool_segments[j] else [pool_captions[j]]
        rouge_vals.append(pycocoevalcap_rouge_calc_score(span_text.strip(), refs, beta=1.2))
    rouge_mean = sum(rouge_vals) / float(len(rouge_vals))

    # 2) Pool-local IDF-weighted content word support across other candidates
    span_words = _content_words(span_text)
    if not span_words:
        idf_cov = 0.0
    else:
        w_weights = [pool_idf.get(w, 1.0) for w in span_words]
        denom = sum(w_weights)
        per_cand_cov = []
        for j in other_indices:
            other_set = set(_content_words(pool_captions[j]))
            hit = sum(wt for w, wt in zip(span_words, w_weights) if w in other_set)
            per_cand_cov.append(hit / max(denom, 1e-12))
        idf_cov = sum(per_cand_cov) / float(len(per_cand_cov))

    return float(rouge_weight * rouge_mean + idf_weight * idf_cov)


# ---------------------------------------------------------------------------
# Signal 2: Query-Video Local Visual Relevance (X-CLIP prompt-conditioned adapter)
# ---------------------------------------------------------------------------

def zscore_clipped(values: Sequence[float], clip: float = 3.0) -> list[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    std = float(np.std(arr))
    if std < 1e-12:
        return [0.0 for _ in values]
    z = (arr - float(np.mean(arr))) / std
    z = np.clip(z, -clip, clip)
    return [float(x) for x in z]


def compute_visual_span_scores_from_scorer(
    captions: Sequence[str],
    spans_per_caption: Sequence[Sequence[SpanUnit]],
    query_text_sim_fn: Callable[[Sequence[str]], Sequence[float]],
    direct_weight: float = 0.50,
    loo_weight: float = 0.50,
    zscore_clip: float = 3.0,
    prompt_format_mode: str = "natural_clause",
) -> dict[tuple[int, int], dict[str, float]]:
    """Compute direct span similarity AND leave-one-span-out ablation delta for every removable span."""
    texts_to_score: list[str] = []
    text_to_idx: dict[str, int] = {}

    def register(t: str) -> int:
        key = t.strip()
        if key not in text_to_idx:
            text_to_idx[key] = len(texts_to_score)
            texts_to_score.append(key)
        return text_to_idx[key]

    removable_meta: list[tuple[int, int, int, int, int]] = []  # (cap_i, span_j, full_id, span_id, loo_id)
    for ci, (cap, units) in enumerate(zip(captions, spans_per_caption)):
        full_rendered = _normalize_rendered_text([u.text for u in units], prompt_format_mode=prompt_format_mode) or cap.strip()
        full_id = register(full_rendered)
        for u in units:
            if u.protected:
                continue
            span_id = register(u.text)
            kept_without = [x.text for x in units if x.span_index != u.span_index]
            loo_rendered = _normalize_rendered_text(kept_without, prompt_format_mode=prompt_format_mode) or full_rendered
            loo_id = register(loo_rendered)
            removable_meta.append((ci, u.span_index, full_id, span_id, loo_id))

    if not removable_meta:
        return {}

    raw_sims = list(query_text_sim_fn(texts_to_score))
    if len(raw_sims) != len(texts_to_score):
        raise RuntimeError(f"query_text_sim_fn returned {len(raw_sims)} scores for {len(texts_to_score)} texts")

    direct_vals: list[float] = []
    loo_vals: list[float] = []
    for _, _, full_id, span_id, loo_id in removable_meta:
        s_full = float(raw_sims[full_id])
        s_span = float(raw_sims[span_id])
        s_loo = s_full - float(raw_sims[loo_id])
        direct_vals.append(s_span)
        loo_vals.append(s_loo)

    z_dir = zscore_clipped(direct_vals, clip=zscore_clip)
    z_loo = zscore_clipped(loo_vals, clip=zscore_clip)

    out: dict[tuple[int, int], dict[str, float]] = {}
    for idx, (ci, sj, _, _, _) in enumerate(removable_meta):
        combined = float(direct_weight * z_dir[idx] + loo_weight * z_loo[idx])
        out[(ci, sj)] = {
            "visual_direct_sim": direct_vals[idx],
            "visual_loo_delta": loo_vals[idx],
            "visual_z_direct": z_dir[idx],
            "visual_z_loo": z_loo[idx],
            "visual_combined": combined,
        }
    return out


# ---------------------------------------------------------------------------
# Five Formal Filtering Methods (F1 - F5)
# ---------------------------------------------------------------------------

def _select_f1_whole_budget(
    captions: Sequence[str],
    spans_per_caption: Sequence[Sequence[SpanUnit]],
    target_tokens: int,
    token_count_fn: Callable[[str], int],
    prompt_format_mode: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    """F1: Whole-caption token-budget control matching target token budget from Original order."""
    if not captions:
        return [], []
    cum_toks: list[int] = []
    running = 0
    for cap in captions:
        running += max(1, token_count_fn(cap))
        cum_toks.append(running)

    # Pick prefix m in 1..len(captions) minimizing |cum_toks[m-1] - target_tokens|
    best_m = min(range(1, len(captions) + 1), key=lambda m: (abs(cum_toks[m - 1] - target_tokens), m))
    kept_caps = [str(captions[i]).strip() for i in range(best_m)]
    traces = []
    for i, cap in enumerate(captions):
        kept = i < best_m
        traces.append(
            {
                "caption_index": i,
                "raw_caption": cap,
                "segments": [asdict(u) for u in spans_per_caption[i]],
                "candidate_removable_spans": [],
                "kept_spans": [u.text for u in spans_per_caption[i]] if kept else [],
                "deleted_spans": [] if kept else [u.text for u in spans_per_caption[i]],
                "span_scores": {},
                "rendered_text": cap.strip() if kept else "",
                "token_count": max(1, token_count_fn(cap)) if kept else 0,
                "whole_caption_retained": kept,
                "prompt_format_mode": prompt_format_mode,
            }
        )
    return kept_caps, traces


def _apply_span_deletion_budget(
    method: str,
    query_id: str,
    k: int,
    captions: Sequence[str],
    spans_per_caption: Sequence[Sequence[SpanUnit]],
    consensus_scores: Mapping[tuple[int, int], float],
    visual_scores: Mapping[tuple[int, int], Mapping[str, float]],
    target_tokens: int,
    alpha: float,
    random_seed: int,
    token_count_fn: Callable[[str], int],
    min_tokens_per_caption: int = 3,
    prompt_format_mode: str = "natural_clause",
) -> tuple[list[str], list[dict[str, Any]]]:
    """Execute F2/F3/F4/F5 over identical legal removable span space and token budget."""
    removable_keys: list[tuple[int, int]] = []
    for ci, units in enumerate(spans_per_caption):
        for u in units:
            if not u.protected:
                removable_keys.append((ci, u.span_index))

    # Build standardized consensus & visual scores across the query's removable spans
    c_raw = [float(consensus_scores.get(key, 0.0)) for key in removable_keys]
    v_raw = [float(visual_scores.get(key, {}).get("visual_combined", 0.0)) for key in removable_keys]
    c_z = zscore_clipped(c_raw, clip=3.0)
    v_z = zscore_clipped(v_raw, clip=3.0)

    key_score_detail: dict[tuple[int, int], dict[str, float]] = {}
    for idx, key in enumerate(removable_keys):
        joint = float(alpha * v_z[idx] + (1.0 - alpha) * c_z[idx])
        v_info = dict(visual_scores.get(key, {}))
        key_score_detail[key] = {
            "consensus_raw": c_raw[idx],
            "consensus_z": c_z[idx],
            "visual_combined": v_raw[idx],
            "visual_z": v_z[idx],
            "visual_direct_sim": float(v_info.get("visual_direct_sim", 0.0)),
            "visual_loo_delta": float(v_info.get("visual_loo_delta", 0.0)),
            "joint_score": joint,
        }

    # Determine deletion priority (lowest utility deleted first)
    if method == "f2_random_span":
        seed_hex = hashlib.sha256(f"{random_seed}|{query_id}|{k}".encode("utf-8")).hexdigest()[:16]
        rng = random.Random(int(seed_hex, 16))
        deletion_order = list(removable_keys)
        rng.shuffle(deletion_order)
    elif method == "f3_consensus_span":
        deletion_order = sorted(
            removable_keys,
            key=lambda key: (key_score_detail[key]["consensus_raw"], key[0], key[1]),
        )
    elif method == "f4_visual_span":
        deletion_order = sorted(
            removable_keys,
            key=lambda key: (key_score_detail[key]["visual_combined"], key[0], key[1]),
        )
    elif method == "f5_joint_span":
        deletion_order = sorted(
            removable_keys,
            key=lambda key: (key_score_detail[key]["joint_score"], key[0], key[1]),
        )
    else:
        raise ValueError(f"Unsupported span deletion method: {method}")

    kept_flags: list[list[bool]] = [[True for _ in units] for units in spans_per_caption]

    def render_caption(ci: int) -> str:
        kept_txts = [u.text for u, flag in zip(spans_per_caption[ci], kept_flags[ci]) if flag]
        return _normalize_rendered_text(kept_txts, prompt_format_mode=prompt_format_mode)

    current_rendered = [render_caption(ci) for ci in range(len(captions))]
    current_toks = [max(1, token_count_fn(txt)) for txt in current_rendered]
    total_toks = sum(current_toks)

    for ci, sj in deletion_order:
        if total_toks <= target_tokens:
            break
        # Trial removal: must keep caption valid and >= min_tokens_per_caption (unless original was shorter)
        orig_len = max(1, token_count_fn(captions[ci]))
        min_allowed = min(min_tokens_per_caption, orig_len)
        kept_flags[ci][sj] = False
        trial_txt = render_caption(ci)
        trial_tok = token_count_fn(trial_txt)
        if not trial_txt or trial_tok < min_allowed:
            kept_flags[ci][sj] = True
            continue
        delta = current_toks[ci] - trial_tok
        if delta <= 0:
            kept_flags[ci][sj] = True
            continue
        current_rendered[ci] = trial_txt
        current_toks[ci] = trial_tok
        total_toks -= delta

    traces: list[dict[str, Any]] = []
    for ci, (cap, units) in enumerate(zip(captions, spans_per_caption)):
        rem_spans = [u.text for u in units if not u.protected]
        kept_spans = [u.text for u, flag in zip(units, kept_flags[ci]) if flag]
        del_spans = [u.text for u, flag in zip(units, kept_flags[ci]) if not flag]
        sc_map = {
            str(u.span_index): key_score_detail[(ci, u.span_index)]
            for u in units
            if (ci, u.span_index) in key_score_detail
        }
        traces.append(
            {
                "caption_index": ci,
                "raw_caption": cap,
                "segments": [asdict(u) for u in units],
                "candidate_removable_spans": rem_spans,
                "kept_spans": kept_spans,
                "deleted_spans": del_spans,
                "span_scores": sc_map,
                "rendered_text": current_rendered[ci],
                "token_count": current_toks[ci],
                "prompt_format_mode": prompt_format_mode,
            }
        )
    return current_rendered, traces


def filter_query_topk(
    query_id: str,
    pool_top20_captions: Sequence[str],
    original_topk_captions: Sequence[str],
    method: str,
    retention_ratio: float,
    alpha: float,
    random_seed: int,
    decompose_fn: Callable[[str], list[SpanUnit]],
    query_text_sim_fn: Callable[[Sequence[str]], Sequence[float]] | None = None,
    token_count_fn: Callable[[str], int] = default_word_token_count,
    min_tokens_per_caption: int = 3,
    prompt_format_mode: str = "natural_clause",
) -> dict[str, Any]:
    """Apply one of F1..F5 to a single query's Original Top-k captions with full provenance trace."""
    k = len(original_topk_captions)
    spans_topk = [decompose_fn(c) for c in original_topk_captions]
    orig_tokens = sum(max(1, token_count_fn(c)) for c in original_topk_captions)
    target_tokens = max(k * min_tokens_per_caption, int(round(retention_ratio * orig_tokens)))

    if method == "f1_whole_budget":
        filtered_caps, traces = _select_f1_whole_budget(
            captions=original_topk_captions,
            spans_per_caption=spans_topk,
            target_tokens=target_tokens,
            token_count_fn=token_count_fn,
            prompt_format_mode=prompt_format_mode,
        )
    else:
        pool_segs = [[u.text for u in decompose_fn(c)] for c in pool_top20_captions]
        pool_idf = compute_pool_idf(pool_top20_captions)
        # Map each Top-k caption to its index inside pool_top20_captions for strict exclusion
        pool_index_map = {c: idx for idx, c in enumerate(pool_top20_captions)}

        consensus_scores: dict[tuple[int, int], float] = {}
        for ci, (cap, units) in enumerate(zip(original_topk_captions, spans_topk)):
            host_pool_idx = pool_index_map.get(cap, -1)
            for u in units:
                if not u.protected:
                    consensus_scores[(ci, u.span_index)] = score_span_consensus(
                        span_text=u.text,
                        host_caption_idx=host_pool_idx,
                        pool_captions=pool_top20_captions,
                        pool_segments=pool_segs,
                        pool_idf=pool_idf,
                    )

        visual_scores: dict[tuple[int, int], dict[str, float]] = {}
        if method in {"f4_visual_span", "f5_joint_span"}:
            if query_text_sim_fn is None:
                raise RuntimeError(f"Method {method} requires a query-video visual scorer (X-CLIP).")
            visual_scores = compute_visual_span_scores_from_scorer(
                captions=original_topk_captions,
                spans_per_caption=spans_topk,
                query_text_sim_fn=query_text_sim_fn,
                prompt_format_mode=prompt_format_mode,
            )

        filtered_caps, traces = _apply_span_deletion_budget(
            method=method,
            query_id=query_id,
            k=k,
            captions=original_topk_captions,
            spans_per_caption=spans_topk,
            consensus_scores=consensus_scores,
            visual_scores=visual_scores,
            target_tokens=target_tokens,
            alpha=alpha,
            random_seed=random_seed,
            token_count_fn=token_count_fn,
            min_tokens_per_caption=min_tokens_per_caption,
            prompt_format_mode=prompt_format_mode,
        )

    final_tokens = sum(max(0, token_count_fn(c)) for c in filtered_caps)
    return {
        "query_id": query_id,
        "method": method,
        "k": k,
        "retention_ratio_target": retention_ratio,
        "alpha": alpha,
        "orig_tokens": orig_tokens,
        "target_tokens": target_tokens,
        "final_tokens": final_tokens,
        "actual_retention_ratio": round(final_tokens / max(1, orig_tokens), 6),
        "n_output_captions": len(filtered_caps),
        "filtered_captions": filtered_caps,
        "traces": traces,
    }


def audit_p2_filter_integrity_and_non_leakage(
    records_by_method: Mapping[str, Sequence[Mapping[str, Any]]],
    forbidden_reference_fields: Sequence[str] = ("ground_truth_captions", "gt_captions", "model_prediction", "cider_score"),
    max_invalid_rate: float = 0.01,
    max_cross_method_token_gap: float = 0.08,
) -> dict[str, Any]:
    """Verify input integrity, order preservation, zero-leakage, and cross-method token matching."""
    method_stats: dict[str, Any] = {}
    leakage_violations: list[str] = []
    mean_tokens_span_methods: dict[str, float] = {}

    for method, recs in records_by_method.items():
        n_total_caps = 0
        n_empty_caps = 0
        n_order_violations = 0
        n_negation_lost = 0
        toks: list[int] = []
        orig_toks: list[int] = []

        for r in recs:
            # Verify no forbidden test-GT or prediction fields leaked into filter record
            for fkey in forbidden_reference_fields:
                if fkey in r:
                    leakage_violations.append(f"{method}:{r.get('query_id')}:{fkey}")
            toks.append(int(r["final_tokens"]))
            orig_toks.append(int(r["orig_tokens"]))
            for tr in r.get("traces", []):
                if method == "f1_whole_budget" and not tr.get("whole_caption_retained", True):
                    continue
                n_total_caps += 1
                rendered = str(tr.get("rendered_text", "")).strip()
                if not rendered:
                    n_empty_caps += 1
                # Verify kept spans appear strictly in original segment index order
                seg_texts = [s["text"] for s in tr.get("segments", [])]
                kept = list(tr.get("kept_spans", []))
                pos = 0
                for ks in kept:
                    found = False
                    while pos < len(seg_texts):
                        if seg_texts[pos] == ks:
                            pos += 1
                            found = True
                            break
                        pos += 1
                    if not found:
                        n_order_violations += 1
                        break
                # Verify negation polarity words in raw caption were not deleted
                raw_neg = {w.lower() for w in re.findall(r"[A-Za-z']+", str(tr.get("raw_caption", "")))} & NEGATION_TOKENS
                kept_neg = {w.lower() for w in re.findall(r"[A-Za-z']+", rendered)} & NEGATION_TOKENS
                if raw_neg - kept_neg:
                    n_negation_lost += 1

        invalid_rate = n_empty_caps / max(1, n_total_caps)
        mean_tok = float(np.mean(toks)) if toks else 0.0
        mean_orig = float(np.mean(orig_toks)) if orig_toks else 0.0
        method_stats[method] = {
            "n_queries": len(recs),
            "n_captions_checked": n_total_caps,
            "invalid_or_empty_rate": round(invalid_rate, 6),
            "order_violations": n_order_violations,
            "negation_losses": n_negation_lost,
            "mean_orig_tokens": round(mean_orig, 3),
            "mean_final_tokens": round(mean_tok, 3),
            "mean_retention_ratio": round(mean_tok / max(1e-9, mean_orig), 6),
        }
        if method in {"f2_random_span", "f3_consensus_span", "f4_visual_span", "f5_joint_span"}:
            mean_tokens_span_methods[method] = mean_tok

    max_gap = 0.0
    if len(mean_tokens_span_methods) >= 2:
        vals = list(mean_tokens_span_methods.values())
        avg = sum(vals) / len(vals)
        if avg > 0:
            max_gap = (max(vals) - min(vals)) / avg

    passed = (
        len(leakage_violations) == 0
        and max_gap <= max_cross_method_token_gap
        and all(
            st["invalid_or_empty_rate"] <= max_invalid_rate
            and st["order_violations"] == 0
            and st["negation_losses"] == 0
            for st in method_stats.values()
        )
    )
    return {
        "passed": passed,
        "leakage_violations": leakage_violations,
        "max_cross_method_token_gap_fraction": round(max_gap, 6),
        "method_stats": method_stats,
    }


def select_and_freeze_p2_from_dev300(
    dev300_grid_results: Sequence[Mapping[str, Any]],
    allowed_dev300_ids: set[str],
    default_retention_ratio: float = 0.75,
    default_alpha: float = 0.50,
) -> dict[str, Any]:
    """Select (retention_ratio*, alpha*) strictly from finite dev300 pilot results and freeze receipt.

    Hard-blocks if any evaluation record contains query IDs outside `dev300` (anti-leakage guard).
    """
    valid_rows: list[Mapping[str, Any]] = []
    for row in dev300_grid_results:
        eval_ids = set(row.get("evaluated_query_ids", []))
        if not eval_ids:
            raise ValueError("dev300 pilot row missing evaluated_query_ids")
        extra = eval_ids - allowed_dev300_ids
        if extra:
            raise RuntimeError(
                f"DATA LEAKAGE BLOCKED: P2 selection attempted with {len(extra)} non-dev300 queries!"
            )
        if row.get("integrity_passed") and row.get("signal_stability_passed"):
            valid_rows.append(row)

    if not valid_rows:
        return {
            "frozen_status": "FALLBACK_DEFAULT_DUE_TO_GATE",
            "selected_retention_ratio": default_retention_ratio,
            "selected_alpha": default_alpha,
            "n_candidates_checked": len(dev300_grid_results),
            "n_candidates_valid": 0,
            "selection_split": "dev300",
            "test2690_accessed": False,
        }

    # Select best retention ratio maximizing mean dev300 CIDEr of F4/F5 (tie-break toward default_retention_ratio)
    best_row = max(
        valid_rows,
        key=lambda r: (
            float(r["dev300_mean_cider_f4_f5"]),
            float(r.get("dev300_cider_f5", 0.0)),
            -abs(float(r["retention_ratio"]) - default_retention_ratio),
            -abs(float(r["alpha"]) - default_alpha),
        ),
    )
    return {
        "frozen_status": "FROZEN_FROM_DEV300",
        "selected_retention_ratio": float(best_row["retention_ratio"]),
        "selected_alpha": float(best_row["alpha"]),
        "selected_dev300_mean_cider_f4_f5": float(best_row["dev300_mean_cider_f4_f5"]),
        "n_candidates_checked": len(dev300_grid_results),
        "n_candidates_valid": len(valid_rows),
        "selection_split": "dev300",
        "test2690_accessed": False,
    }
