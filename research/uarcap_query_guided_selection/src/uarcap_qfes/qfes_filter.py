"""P2 Query-Guided Fine-Grained Evidence Selection (QFES) Engine (Section 7).

Distinctions explicitly enforced in code and receipts:
1. Original paper quality: whole-caption phrase-ROUGE (including j==i) selecting whole sentences.
2. QFES Query Relevance (Signal 1): prompt-conditioned X-CLIP local direct span similarity AND
   leave-one-span-out ablation delta similarity, calibrated via within-query clipped z-scoring
   so phrase-level and sentence-level raw similarities are NEVER mixed uncalibrated.
3. QFES Cross-Caption Support (Signal 2): local span support across OTHER candidates (strictly
   excluding host caption j==i) with near-duplicate caption clustering (Jaccard >= 0.85) and
   same-source clip down-weighting so repeated copies cannot inflate spurious consensus.
4. Structural Safety & Conservative Fallback: protects subject, root predicate, negation markers,
   and essential arguments; forbids arbitrary noun-phrase deletion and generative LLM rewriting;
   keeps original caption untouched (`conservative_fallback=True`) whenever safe deletion cannot
   be established.
5. Four-Tier Scientific Gate: strictly separates Engineering Validity, Intervention Validity,
   Budget Matching Quality, and dev300 Performance / Extension Gate.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .reranking import pycocoevalcap_rouge_calc_score

NEGATION_TOKENS = frozenset(
    {
        "no", "not", "never", "none", "nothing", "nobody", "nowhere", "neither", "nor",
        "without", "cannot", "can't", "don't", "doesn't", "didn't", "isn't", "aren't",
        "wasn't", "weren't", "won't", "wouldn't", "shouldn't", "couldn't", "haven't",
        "hasn't", "hadn't", "n't",
    }
)

MODIFIER_LEADERS = frozenset(
    {
        "in", "on", "at", "with", "near", "behind", "beside", "inside", "outside",
        "around", "under", "over", "through", "during", "while", "along", "next",
        "against", "between", "among", "across", "into", "onto", "before", "after",
        "wearing", "holding", "featuring", "showing", "including", "which", "where",
    }
)

STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "and", "or",
        "is", "are", "was", "were", "be", "by", "from", "as", "it", "its", "this",
        "that", "their", "his", "her", "there",
    }
)


@dataclass(frozen=True)
class QFESSpan:
    span_index: int
    text: str
    role: str
    protected: bool
    protection_reason: str
    token_count: int
    start_char: int
    end_char: int


DEFAULT_EVCAP_PROMPT_TEMPLATE = (
    "<Video><VideoHere></Video> \n"
    "Similar videos show \n"
    "{}.\n"
    "This video shows"
)


def default_token_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+|[^\w\s]", text.strip()))


def render_evcap_prompt_text(
    captions: Sequence[str],
    prompt_template: str = DEFAULT_EVCAP_PROMPT_TEMPLATE,
) -> str:
    """Render the exact smallcap prompt string delivered to EVCap.prompt_wrap (P0-3)."""
    cap_block = "\n" + "\n".join(str(c).strip() for c in captions if str(c).strip()) if captions else ""
    if "{}" in prompt_template:
        return prompt_template.format(cap_block)
    return prompt_template


class PromptTokenBudgetCounter:
    """Unified full-prompt token counter shared by QFES, F1-F5, & P5 Adaptive (P0-3).

    Always measures exact tokenized length of the rendered full prompt (`render_evcap_prompt_text`),
    NEVER summing independent phrase token counts to approximate full prompt length.
    """

    def __init__(
        self,
        encode_len_fn: Callable[[str], int],
        prompt_template: str = DEFAULT_EVCAP_PROMPT_TEMPLATE,
        tokenizer_provenance: str = "local_cpu_regex_test_only",
        tokenizer_path: str | None = None,
    ) -> None:
        self._encode_len_fn = encode_len_fn
        self.prompt_template = prompt_template
        self.tokenizer_provenance = tokenizer_provenance
        self.tokenizer_path = tokenizer_path
        self.base_template_tokens = int(self._encode_len_fn(render_evcap_prompt_text([], prompt_template)))

    def count_text_tokens(self, text: str) -> int:
        return int(self._encode_len_fn(text))

    def count_full_prompt_tokens(self, captions: Sequence[str]) -> int:
        rendered = render_evcap_prompt_text(captions, self.prompt_template)
        return int(self._encode_len_fn(rendered))


def load_vicuna_prompt_token_counter(
    vicuna_tokenizer_dir: str | Path,
    prompt_template_path: str | Path | None = None,
) -> PromptTokenBudgetCounter:
    """Load real server Vicuna LlamaTokenizer in offline mode (hard-fails if missing/corrupt)."""
    vdir = Path(vicuna_tokenizer_dir)
    if not vdir.exists():
        raise FileNotFoundError(f"Real Vicuna tokenizer directory missing: {vdir}")
    template = (
        Path(prompt_template_path).read_text(encoding="utf-8")
        if (prompt_template_path is not None and Path(prompt_template_path).exists())
        else DEFAULT_EVCAP_PROMPT_TEMPLATE
    )
    from transformers import LlamaTokenizer  # type: ignore

    tok = LlamaTokenizer.from_pretrained(str(vdir), local_files_only=True)

    def _vicuna_len(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    return PromptTokenBudgetCounter(
        encode_len_fn=_vicuna_len,
        prompt_template=template,
        tokenizer_provenance="real_vicuna_llama_tokenizer",
        tokenizer_path=str(vdir),
    )


def _content_words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in STOPWORDS and len(w) > 1]


def _has_negation(text: str) -> bool:
    return bool({w.lower() for w in re.findall(r"[A-Za-z']+", text)} & NEGATION_TOKENS)


def _render_kept_spans(spans_text: Sequence[str]) -> str:
    cleaned = [s.strip() for s in spans_text if s and s.strip()]
    if not cleaned:
        return ""
    joined = " ".join(cleaned)
    joined = re.sub(r"\s+([,.;:!?])", r"\1", joined)
    joined = re.sub(r"\s{2,}", " ", joined).strip()
    joined = re.sub(r"(?:,\s*)+$", "", joined).strip()
    joined = re.sub(r"\b(?:and|or|with|in|on|at|to|of)\s*$", "", joined, flags=re.IGNORECASE).strip()
    return joined


def decompose_caption_spacy(
    caption: str,
    nlp: Any,
    token_count_fn: Callable[[str], int] = default_token_count,
) -> tuple[list[QFESSpan], bool]:
    """Server spaCy decomposition protecting SVO/negations/core arguments.

    Returns `(spans, conservative_fallback)`. If no safe removable modifier exists or parse is
    ambiguous (e.g., no identifiable ROOT or short caption), marks all spans protected and sets
    `conservative_fallback=True`.
    """
    text = caption.strip()
    if not text:
        return [], True
    doc = nlp(text)
    if len(doc) < 5 or not any(tok.dep_ == "ROOT" for tok in doc):
        return [
            QFESSpan(0, text, "core_whole_fallback", True, "conservative_fallback:short_or_no_root", max(1, token_count_fn(text)), 0, len(text))
        ], True

    # Strictly protect subject, ROOT verb, essential objects/arguments, negations, auxiliaries, particles
    protected_ids: set[int] = set()
    for tok in doc:
        if tok.dep_ in {"ROOT", "nsubj", "nsubjpass", "csubj", "dobj", "obj", "iobj", "attr", "oprd", "xcomp", "ccomp", "neg", "aux", "auxpass", "cop", "prt"}:
            protected_ids.add(tok.i)
            if tok.dep_ in {"nsubj", "nsubjpass", "dobj", "obj", "iobj", "attr"}:
                for ch in tok.children:
                    if ch.dep_ in {"det", "compound", "neg", "poss", "nummod"}:
                        protected_ids.add(ch.i)
        if tok.lower_ in NEGATION_TOKENS:
            protected_ids.add(tok.i)

    # Identify safe removable modifier subtrees: non-core prep phrases, adverbial/relative clauses, trailing participial adjuncts
    removable_ranges: list[tuple[int, int, str]] = []
    claimed: set[int] = set()
    for tok in doc:
        if tok.i in claimed or tok.i in protected_ids:
            continue
        if tok.dep_ in {"prep", "agent", "advcl", "relcl", "acl"} and tok.i > 0:
            sub_ids = sorted(t.i for t in tok.subtree)
            if not sub_ids:
                continue
            s_i, e_i = sub_ids[0], sub_ids[-1] + 1
            # Contiguous check & strict non-overlap with protected core or negations
            if sub_ids == list(range(s_i, e_i)) and not any(k in protected_ids for k in range(s_i, e_i)):
                if not any(k in claimed for k in range(s_i, e_i)):
                    role = "prep_modifier" if tok.dep_ in {"prep", "agent"} else "clause_modifier"
                    removable_ranges.append((s_i, e_i, role))
                    claimed.update(range(s_i, e_i))

    if not removable_ranges:
        return [
            QFESSpan(0, text, "core_whole_fallback", True, "conservative_fallback:no_safe_modifier", max(1, token_count_fn(text)), 0, len(text))
        ], True

    removable_ranges.sort(key=lambda x: x[0])
    spans: list[QFESSpan] = []
    cursor = 0
    for s_i, e_i, role in removable_ranges:
        if s_i > cursor:
            seg = doc[cursor:s_i]
            stxt = seg.text.strip()
            if stxt:
                spans.append(
                    QFESSpan(len(spans), stxt, "core_structure", True, "protected_core_svo_arg", max(1, token_count_fn(stxt)), seg.start_char, seg.end_char)
                )
        seg_r = doc[s_i:e_i]
        rtxt = seg_r.text.strip()
        if rtxt:
            has_neg = _has_negation(rtxt)
            spans.append(
                QFESSpan(
                    len(spans),
                    rtxt,
                    "negation" if has_neg else role,
                    has_neg,
                    "negation_protection" if has_neg else "safe_removable_modifier",
                    max(1, token_count_fn(rtxt)),
                    seg_r.start_char,
                    seg_r.end_char,
                )
            )
        cursor = e_i
    if cursor < len(doc):
        seg = doc[cursor:]
        stxt = seg.text.strip()
        if stxt:
            spans.append(
                QFESSpan(len(spans), stxt, "core_structure", True, "protected_tail_core", max(1, token_count_fn(stxt)), seg.start_char, seg.end_char)
            )

    has_rem = any(not u.protected for u in spans)
    return spans, (not has_rem)


def decompose_caption_rule_based(
    caption: str,
    token_count_fn: Callable[[str], int] = default_token_count,
) -> tuple[list[QFESSpan], bool]:
    """Deterministic rule-based decomposition for CPU unit tests (mirrors spaCy conservative fallback contract)."""
    text = caption.strip()
    if not text:
        return [], True
    matches = list(re.finditer(r"[A-Za-z0-9']+|[^\w\s]", text))
    if len(matches) < 5:
        return [
            QFESSpan(0, text, "core_whole_fallback", True, "conservative_fallback:short_caption", max(1, token_count_fn(text)), 0, len(text))
        ], True

    boundaries = [0]
    words_seen = 0
    for idx, m in enumerate(matches):
        tok = m.group(0)
        low = tok.lower()
        is_word = bool(re.match(r"^[A-Za-z0-9']+$", tok))
        if idx > 0:
            if tok in {",", ";"} and words_seen >= 3:
                boundaries.append(idx)
            elif words_seen >= 4 and low in MODIFIER_LEADERS and (idx - boundaries[-1] >= 2):
                boundaries.append(idx)
        if is_word:
            words_seen += 1
    boundaries.append(len(matches))

    if len(boundaries) <= 2:
        return [
            QFESSpan(0, text, "core_whole_fallback", True, "conservative_fallback:no_safe_modifier", max(1, token_count_fn(text)), 0, len(text))
        ], True

    units: list[QFESSpan] = []
    for seg_i in range(len(boundaries) - 1):
        bs, be = boundaries[seg_i], boundaries[seg_i + 1]
        if bs >= be:
            continue
        cs, ce = matches[bs].start(), matches[be - 1].end()
        stxt = text[cs:ce].strip()
        if not stxt:
            continue
        lead = matches[bs].group(0).lower()
        has_neg = _has_negation(stxt)
        if seg_i == 0:
            role, prot, reason = "core_structure", True, "protected_core_svo_arg"
        elif has_neg:
            role, prot, reason = "negation", True, "negation_protection"
        elif lead in MODIFIER_LEADERS:
            role, prot, reason = "prep_modifier", False, "safe_removable_modifier"
        elif lead in {",", ";"}:
            role, prot, reason = "clause_modifier", False, "safe_removable_modifier"
        else:
            role, prot, reason = "other_core", True, "conservative_protection"
        units.append(QFESSpan(len(units), stxt, role, prot, reason, max(1, token_count_fn(stxt)), cs, ce))

    has_rem = any(not u.protected for u in units)
    return units, (not has_rem)


# ---------------------------------------------------------------------------
# Signal 2: Cross-Caption Support (self-excluded & near-duplicate/source-deduplicated!)
# ---------------------------------------------------------------------------

def _jaccard_words(a: str, b: str) -> float:
    sa, sb = set(_content_words(a)), set(_content_words(b))
    u = sa | sb
    return len(sa & sb) / float(len(u)) if u else 0.0


def compute_dedup_support_weights(
    pool_captions: Sequence[str],
    pool_clip_ids: Sequence[Sequence[str]] | None = None,
    near_dup_jaccard: float = 0.85,
) -> list[float]:
    """Assign down-weighted inverse-cluster weights to duplicate/near-duplicate and same-source candidates."""
    n = len(pool_captions)
    if n == 0:
        return []
    # Cluster near-duplicate captions and shared primary source IDs
    weights = [1.0] * n
    src_counts: Counter[str] = Counter()
    primary_srcs: list[str | None] = []
    for i in range(n):
        src = None
        if pool_clip_ids and i < len(pool_clip_ids) and pool_clip_ids[i]:
            src = str(pool_clip_ids[i][0]).rsplit(".", 1)[0]
        primary_srcs.append(src)
        if src:
            src_counts[src] += 1

    for i in range(n):
        near_dup_count = sum(1 for j in range(n) if _jaccard_words(pool_captions[i], pool_captions[j]) >= near_dup_jaccard)
        src_dup = src_counts[primary_srcs[i]] if primary_srcs[i] else 1
        eff_cluster = max(1, near_dup_count, src_dup)
        weights[i] = 1.0 / float(eff_cluster)
    return weights


def compute_pool_idf_weighted(pool_captions: Sequence[str], weights: Sequence[float]) -> dict[str, float]:
    tot_w = sum(weights) if weights else float(max(1, len(pool_captions)))
    df: dict[str, float] = {}
    for cap, wt in zip(pool_captions, weights):
        for w in set(_content_words(cap)):
            df[w] = df.get(w, 0.0) + float(wt)
    return {w: math.log((tot_w + 1.0) / (d + 1.0)) + 1.0 for w, d in df.items()}


def score_span_cross_caption_support(
    span_text: str,
    host_pool_idx: int,
    pool_captions: Sequence[str],
    pool_segments: Sequence[Sequence[str]],
    cand_weights: Sequence[float],
    pool_idf: Mapping[str, float],
    rouge_weight: float = 0.55,
    idf_weight: float = 0.45,
) -> float:
    """Self-excluded, duplicate-downweighted cross-caption support for a removable span."""
    if not span_text.strip():
        return 0.0
    other_idx = [j for j in range(len(pool_captions)) if j != host_pool_idx]
    if not other_idx:
        return 0.0
    w_sum = sum(cand_weights[j] for j in other_idx)
    if w_sum <= 1e-12:
        return 0.0

    # Weighted phrase-level ROUGE-L across non-host candidates
    rouge_num = 0.0
    for j in other_idx:
        refs = pool_segments[j] if pool_segments[j] else [pool_captions[j]]
        rouge_num += cand_weights[j] * pycocoevalcap_rouge_calc_score(span_text.strip(), refs, beta=1.2)
    rouge_val = rouge_num / w_sum

    # Weighted pool-local IDF coverage across non-host candidates
    s_words = _content_words(span_text)
    if not s_words:
        idf_val = 0.0
    else:
        ww = [pool_idf.get(w, 1.0) for w in s_words]
        denom = sum(ww)
        cov_num = 0.0
        for j in other_idx:
            oset = set(_content_words(pool_captions[j]))
            hit = sum(wt for w, wt in zip(s_words, ww) if w in oset)
            cov_num += cand_weights[j] * (hit / max(denom, 1e-12))
        idf_val = cov_num / w_sum

    return float(rouge_weight * rouge_val + idf_weight * idf_val)


# ---------------------------------------------------------------------------
# Signal 1: Query-Video Relevance (Calibrated Direct + Leave-One-Out Delta)
# ---------------------------------------------------------------------------

def zscore_clipped(values: Sequence[float], clip: float = 3.0) -> list[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    sd = float(np.std(arr))
    if sd < 1e-12:
        return [0.0 for _ in values]
    return [float(x) for x in np.clip((arr - float(np.mean(arr))) / sd, -clip, clip)]


def compute_query_visual_span_scores(
    captions: Sequence[str],
    spans_per_caption: Sequence[Sequence[QFESSpan]],
    query_text_sim_fn: Callable[[Sequence[str]], Sequence[float]],
    direct_weight: float = 0.50,
    loo_weight: float = 0.50,
    zscore_clip: float = 3.0,
) -> tuple[dict[tuple[int, int], dict[str, float]], dict[str, float]]:
    """Score removable spans with calibrated direct similarity & LOO ablation delta.

    Also returns calibration diagnostics (raw phrase mean/std vs raw full-caption mean/std)
    confirming why raw scales are never mixed directly without z-calibration.
    """
    texts: list[str] = []
    t2i: dict[str, int] = {}

    def reg(s: str) -> int:
        k = s.strip()
        if k not in t2i:
            t2i[k] = len(texts)
            texts.append(k)
        return t2i[k]

    rem_meta: list[tuple[int, int, int, int, int]] = []
    full_ids_list: list[int] = []
    for ci, (cap, units) in enumerate(zip(captions, spans_per_caption)):
        full_txt = _render_kept_spans([u.text for u in units]) or cap.strip()
        fid = reg(full_txt)
        full_ids_list.append(fid)
        for u in units:
            if u.protected:
                continue
            sid = reg(u.text)
            loo_txt = _render_kept_spans([x.text for x in units if x.span_index != u.span_index]) or full_txt
            lid = reg(loo_txt)
            rem_meta.append((ci, u.span_index, fid, sid, lid))

    if not rem_meta:
        return {}, {"n_removable_spans": 0}

    sims = [float(x) for x in query_text_sim_fn(texts)]
    full_raw = [sims[fid] for fid in full_ids_list]
    dir_raw = [sims[sid] for _, _, _, sid, _ in rem_meta]
    loo_raw = [sims[fid] - sims[lid] for _, _, fid, _, lid in rem_meta]

    z_dir = zscore_clipped(dir_raw, clip=zscore_clip)
    z_loo = zscore_clipped(loo_raw, clip=zscore_clip)

    out: dict[tuple[int, int], dict[str, float]] = {}
    for idx, (ci, sj, _, _, _) in enumerate(rem_meta):
        out[(ci, sj)] = {
            "visual_direct_sim": dir_raw[idx],
            "visual_loo_delta": loo_raw[idx],
            "visual_z_direct": z_dir[idx],
            "visual_z_loo": z_loo[idx],
            "visual_calibrated": float(direct_weight * z_dir[idx] + loo_weight * z_loo[idx]),
        }

    cal_diag = {
        "n_removable_spans": len(rem_meta),
        "raw_full_caption_sim_mean": round(float(np.mean(full_raw)), 6),
        "raw_direct_span_sim_mean": round(float(np.mean(dir_raw)), 6),
        "raw_direct_span_sim_std": round(float(np.std(dir_raw)), 6),
        "raw_loo_delta_mean": round(float(np.mean(loo_raw)), 6),
        "raw_loo_delta_std": round(float(np.std(loo_raw)), 6),
    }
    return out, cal_diag


# ---------------------------------------------------------------------------
# Six Formal Controls: F1, F2-A, F2-B, F3, F4, F5 (QFES)
# ---------------------------------------------------------------------------

def apply_qfes_method_to_query(
    query_id: str,
    pool_top20_captions: Sequence[str],
    original_topk_captions: Sequence[str],
    method: str,
    deletion_ratio: float,
    alpha: float,
    seed_a: int,
    seed_b: int,
    decompose_fn: Callable[[str], tuple[list[QFESSpan], bool]],
    pool_clip_ids: Sequence[Sequence[str]] | None = None,
    query_text_sim_fn: Callable[[Sequence[str]], Sequence[float]] | None = None,
    token_count_fn: Callable[[str], int] = default_token_count,
    prompt_counter: PromptTokenBudgetCounter | None = None,
    min_tokens_per_caption: int = 4,
    host_pool_indices: Sequence[int] | None = None,
    preserve_unmodified_captions: bool = False,
) -> dict[str, Any]:
    """Run one of F1 / F2-A / F2-B / F3 / F4 / F5 on a query's Original Top-k captions using exact full-prompt token budget."""
    counter = prompt_counter or PromptTokenBudgetCounter(encode_len_fn=token_count_fn, tokenizer_provenance="local_cpu_regex_test_only")
    tok_fn = counter.count_text_tokens
    k = len(original_topk_captions)
    decomposed = [decompose_fn(c) for c in original_topk_captions]
    spans_topk = [d[0] for d in decomposed]
    fallbacks_topk = [d[1] for d in decomposed]

    base_tpl_toks = counter.base_template_tokens
    orig_prompt_tokens = counter.count_full_prompt_tokens(original_topk_captions)
    orig_evidence_tokens = max(1, orig_prompt_tokens - base_tpl_toks)
    retention_target = 1.0 - float(deletion_ratio)
    target_evidence_tokens = max(k * min_tokens_per_caption, int(round(retention_target * orig_evidence_tokens)))
    target_prompt_tokens = base_tpl_toks + target_evidence_tokens

    if method == "f1_whole_budget":
        prompt_lens = [counter.count_full_prompt_tokens(original_topk_captions[:m]) for m in range(1, k + 1)]
        best_m = min(range(1, k + 1), key=lambda m: (abs(prompt_lens[m - 1] - target_prompt_tokens), m))
        kept_caps = [str(original_topk_captions[i]).strip() for i in range(best_m)]
        traces = [
            {
                "caption_index": i,
                "raw_caption": original_topk_captions[i],
                "segments": [asdict(u) for u in spans_topk[i]],
                "removable_spans": [],
                "protected_spans": [u.text for u in spans_topk[i]],
                "kept_spans": [u.text for u in spans_topk[i]] if i < best_m else [],
                "deleted_spans": [] if i < best_m else [u.text for u in spans_topk[i]],
                "rendered_text": original_topk_captions[i].strip() if i < best_m else "",
                "orig_tokens": max(1, tok_fn(original_topk_captions[i])),
                "final_tokens": max(1, tok_fn(original_topk_captions[i])) if i < best_m else 0,
                "whole_caption_retained": i < best_m,
                "conservative_fallback": False,
                "span_scores": {},
            }
            for i in range(k)
        ]
        final_prompt_tokens = counter.count_full_prompt_tokens(kept_caps)
        final_evidence_tokens = max(0, final_prompt_tokens - base_tpl_toks)
        abs_err = abs(final_prompt_tokens - target_prompt_tokens)
        return {
            "query_id": query_id,
            "method": method,
            "k": k,
            "deletion_ratio_target": deletion_ratio,
            "alpha": alpha,
            "tokenizer_provenance": counter.tokenizer_provenance,
            "base_template_tokens": base_tpl_toks,
            "orig_prompt_tokens": orig_prompt_tokens,
            "target_prompt_tokens": target_prompt_tokens,
            "final_prompt_tokens": final_prompt_tokens,
            "orig_tokens": orig_evidence_tokens,
            "target_tokens": target_evidence_tokens,
            "final_tokens": final_evidence_tokens,
            "budget_abs_error_tokens": abs_err,
            "budget_rel_error_frac": round(abs_err / float(max(1, target_prompt_tokens)), 6),
            "budget_exact_matched": abs_err <= 3,
            "budget_unmatchable": abs_err > 3,
            "actual_token_reduction_frac": round(1.0 - final_evidence_tokens / float(max(1, orig_evidence_tokens)), 6),
            "n_output_captions": len(kept_caps),
            "n_legal_removable_spans": 0,
            "n_conservative_fallback_captions": 0,
            "filtered_captions": kept_caps,
            "visual_calibration_diag": {},
            "traces": traces,
        }

    # Build shared legal removable span list
    removable_keys = [(ci, u.span_index) for ci, units in enumerate(spans_topk) for u in units if not u.protected]

    # Signal 2: Cross-caption support (self-excluded + near-dup/source-downweighted)
    # Fixes C04 (P2): preserve ordered first-unused host index when duplicate captions appear in pool_top20,
    # or accept explicit caller-supplied `host_pool_indices`, and track `n_duplicate_pool_captions`.
    pool_segs = [[u.text for u in decompose_fn(c)[0]] for c in pool_top20_captions]
    cand_weights = compute_dedup_support_weights(pool_top20_captions, pool_clip_ids=pool_clip_ids)
    pool_idf = compute_pool_idf_weighted(pool_top20_captions, cand_weights)
    pool_indices_by_cap: dict[str, list[int]] = {}
    for idx, c in enumerate(pool_top20_captions):
        pool_indices_by_cap.setdefault(c, []).append(idx)
    n_dup_pool_captions = sum(max(0, len(idxs) - 1) for idxs in pool_indices_by_cap.values())
    used_pool_indices: set[int] = set()
    resolved_host_idx: list[int] = []
    for ci, cap in enumerate(original_topk_captions):
        if host_pool_indices is not None and ci < len(host_pool_indices):
            h_idx = int(host_pool_indices[ci])
        else:
            cands = pool_indices_by_cap.get(cap, [])
            h_idx = next((idx for idx in cands if idx not in used_pool_indices), (cands[0] if cands else -1))
        if h_idx >= 0:
            used_pool_indices.add(h_idx)
        resolved_host_idx.append(h_idx)

    sup_map: dict[tuple[int, int], float] = {}
    for ci, sj in removable_keys:
        host_idx = resolved_host_idx[ci]
        sup_map[(ci, sj)] = score_span_cross_caption_support(
            span_text=spans_topk[ci][sj].text,
            host_pool_idx=host_idx,
            pool_captions=pool_top20_captions,
            pool_segments=pool_segs,
            cand_weights=cand_weights,
            pool_idf=pool_idf,
        )

    # Signal 1: Query-visual relevance (only needed for F4 / F5)
    vis_map: dict[tuple[int, int], dict[str, float]] = {}
    vis_cal: dict[str, float] = {}
    if method in {"f4_visual_only", "f5_qfes_joint"}:
        if query_text_sim_fn is None:
            raise RuntimeError(f"Method {method} requires query_text_sim_fn (X-CLIP prompt-conditioned scorer).")
        vis_map, vis_cal = compute_query_visual_span_scores(
            captions=original_topk_captions,
            spans_per_caption=spans_topk,
            query_text_sim_fn=query_text_sim_fn,
        )

    s_raw = [sup_map[key] for key in removable_keys]
    v_raw = [vis_map.get(key, {}).get("visual_calibrated", 0.0) for key in removable_keys]
    s_z = zscore_clipped(s_raw, clip=3.0)
    v_z = zscore_clipped(v_raw, clip=3.0)

    detail: dict[tuple[int, int], dict[str, float]] = {}
    for idx, key in enumerate(removable_keys):
        ci, sj = key
        tok_cost = max(1, spans_topk[ci][sj].token_count)
        joint = float(alpha * v_z[idx] + (1.0 - alpha) * s_z[idx])
        detail[key] = {
            "support_raw": s_raw[idx],
            "support_z": s_z[idx],
            "visual_calibrated": v_raw[idx],
            "visual_z": v_z[idx],
            "visual_direct_sim": float(vis_map.get(key, {}).get("visual_direct_sim", 0.0)),
            "visual_loo_delta": float(vis_map.get(key, {}).get("visual_loo_delta", 0.0)),
            "joint_qfes_score": joint,
            "token_cost": float(tok_cost),
        }

    # Deletion order (lowest utility deleted first until total_tokens <= target_tokens)
    if method in {"f2a_random_span_seedA", "f2b_random_span_seedB"}:
        seed_val = seed_a if method == "f2a_random_span_seedA" else seed_b
        sh = hashlib.sha256(f"{seed_val}|{query_id}|{k}".encode("utf-8")).hexdigest()[:16]
        rng = random.Random(int(sh, 16))
        del_order = list(removable_keys)
        rng.shuffle(del_order)
    elif method == "f3_consensus_only":
        del_order = sorted(removable_keys, key=lambda key: (detail[key]["support_raw"], key[0], key[1]))
    elif method == "f4_visual_only":
        del_order = sorted(removable_keys, key=lambda key: (detail[key]["visual_calibrated"], key[0], key[1]))
    elif method == "f5_qfes_joint":
        del_order = sorted(removable_keys, key=lambda key: (detail[key]["joint_qfes_score"], key[0], key[1]))
    else:
        raise ValueError(f"Unsupported QFES method: {method}")

    kept_flags = [[True for _ in units] for units in spans_topk]

    def _render(ci: int) -> str:
        # C03 diagnostic/v2 option: when preserve_unmodified_captions=True and zero spans were
        # removed, preserve the verbatim original caption (default False retains frozen P2 parity).
        if preserve_unmodified_captions and all(kept_flags[ci]):
            return str(original_topk_captions[ci]).strip()
        return _render_kept_spans([u.text for u, flg in zip(spans_topk[ci], kept_flags[ci]) if flg])

    cur_rendered = [_render(ci) for ci in range(k)]
    cur_cap_toks = [max(1, tok_fn(t)) for t in cur_rendered]
    cur_prompt_tokens = counter.count_full_prompt_tokens(cur_rendered)

    for ci, sj in del_order:
        if cur_prompt_tokens <= target_prompt_tokens:
            break
        orig_len = max(1, tok_fn(original_topk_captions[ci]))
        min_allowed = min(min_tokens_per_caption, orig_len)
        kept_flags[ci][sj] = False
        trial_cap = _render(ci)
        t_cap_tok = tok_fn(trial_cap)
        if not trial_cap or t_cap_tok < min_allowed:
            kept_flags[ci][sj] = True
            continue
        trial_list = list(cur_rendered)
        trial_list[ci] = trial_cap
        trial_prompt_tokens = counter.count_full_prompt_tokens(trial_list)
        if trial_prompt_tokens >= cur_prompt_tokens:
            kept_flags[ci][sj] = True
            continue
        cur_rendered = trial_list
        cur_cap_toks[ci] = t_cap_tok
        cur_prompt_tokens = trial_prompt_tokens

    traces = []
    for ci, units in enumerate(spans_topk):
        orig_c_tok = max(1, tok_fn(original_topk_captions[ci]))
        traces.append(
            {
                "caption_index": ci,
                "raw_caption": original_topk_captions[ci],
                "segments": [asdict(u) for u in units],
                "removable_spans": [u.text for u in units if not u.protected],
                "protected_spans": [u.text for u in units if u.protected],
                "kept_spans": [u.text for u, flg in zip(units, kept_flags[ci]) if flg],
                "deleted_spans": [u.text for u, flg in zip(units, kept_flags[ci]) if not flg],
                "rendered_text": cur_rendered[ci],
                "orig_tokens": orig_c_tok,
                "final_tokens": cur_cap_toks[ci],
                "conservative_fallback": bool(fallbacks_topk[ci]),
                "span_scores": {str(u.span_index): detail[(ci, u.span_index)] for u in units if (ci, u.span_index) in detail},
            }
        )

    n_unmodified_rewritten = sum(
        1
        for ci in range(k)
        if all(kept_flags[ci]) and cur_rendered[ci].strip() != str(original_topk_captions[ci]).strip()
    )
    final_prompt_tokens = counter.count_full_prompt_tokens(cur_rendered)
    final_evidence_tokens = max(0, final_prompt_tokens - base_tpl_toks)
    abs_err = abs(final_prompt_tokens - target_prompt_tokens)
    return {
        "query_id": query_id,
        "method": method,
        "k": k,
        "deletion_ratio_target": deletion_ratio,
        "alpha": alpha,
        "tokenizer_provenance": counter.tokenizer_provenance,
        "base_template_tokens": base_tpl_toks,
        "orig_prompt_tokens": orig_prompt_tokens,
        "target_prompt_tokens": target_prompt_tokens,
        "final_prompt_tokens": final_prompt_tokens,
        "orig_tokens": orig_evidence_tokens,
        "target_tokens": target_evidence_tokens,
        "final_tokens": final_evidence_tokens,
        "budget_abs_error_tokens": abs_err,
        "budget_rel_error_frac": round(abs_err / float(max(1, target_prompt_tokens)), 6),
        "budget_exact_matched": abs_err <= 3,
        "budget_unmatchable": abs_err > 3,
        "actual_token_reduction_frac": round(1.0 - final_evidence_tokens / float(max(1, orig_evidence_tokens)), 6),
        "n_output_captions": len(cur_rendered),
        "n_legal_removable_spans": len(removable_keys),
        "n_conservative_fallback_captions": sum(1 for f in fallbacks_topk if f),
        "n_duplicate_pool_captions": n_dup_pool_captions,
        "n_unmodified_rewritten_captions": n_unmodified_rewritten,
        "host_pool_indices": resolved_host_idx,
        "filtered_captions": cur_rendered,
        "visual_calibration_diag": vis_cal,
        "traces": traces,
    }


def evaluate_qfes_four_tier_gates(
    records_by_method: Mapping[str, Sequence[Mapping[str, Any]]],
    dev300_cider_by_method: Mapping[str, float] | None = None,
    dev300_original_k7_cider: float | None = None,
    allowed_dev300_ids: set[str] | None = None,
    gate_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Four-tier scientific gate separating Engineering / Intervention / Budget Match / Dev300 Performance (§7.6)."""
    forbidden = ("ground_truth_captions", "gt_captions", "model_prediction", "cider_score")
    leak_hits: list[str] = []
    method_diag: dict[str, Any] = {}
    span_method_toks: dict[str, float] = {}

    for method, recs in records_by_method.items():
        n_caps = 0
        n_empty = 0
        n_order_err = 0
        n_neg_lost = 0
        n_fallback_caps = 0
        n_queries_with_rem = 0
        exact_budget_hits = 0
        tok_red_list: list[float] = []
        tok_list: list[int] = []
        prompt_tok_list: list[int] = []
        abs_err_list: list[int] = []
        unmatchable_hits = 0
        vis_stds: list[float] = []
        tok_provs: set[str] = set()

        for r in recs:
            if allowed_dev300_ids is not None and str(r.get("query_id")) not in allowed_dev300_ids:
                leak_hits.append(f"NON_DEV300_QUERY:{method}:{r.get('query_id')}")
            for fk in forbidden:
                if fk in r:
                    leak_hits.append(f"FORBIDDEN_FIELD:{method}:{r.get('query_id')}:{fk}")
            if int(r.get("n_legal_removable_spans", 0)) > 0:
                n_queries_with_rem += 1
            if r.get("budget_exact_matched"):
                exact_budget_hits += 1
            if r.get("budget_unmatchable"):
                unmatchable_hits += 1
            tok_red_list.append(float(r.get("actual_token_reduction_frac", 0.0)))
            tok_list.append(int(r.get("final_tokens", 0)))
            prompt_tok_list.append(int(r.get("final_prompt_tokens", r.get("final_tokens", 0))))
            abs_err_list.append(int(r.get("budget_abs_error_tokens", 0)))
            if r.get("tokenizer_provenance"):
                tok_provs.add(str(r["tokenizer_provenance"]))
            vc = r.get("visual_calibration_diag", {})
            if "raw_direct_span_sim_std" in vc:
                vis_stds.append(float(vc["raw_direct_span_sim_std"]))

            for tr in r.get("traces", []):
                if method == "f1_whole_budget" and not tr.get("whole_caption_retained", True):
                    continue
                n_caps += 1
                if tr.get("conservative_fallback"):
                    n_fallback_caps += 1
                rend = str(tr.get("rendered_text", "")).strip()
                if not rend:
                    n_empty += 1
                seg_txts = [s["text"] for s in tr.get("segments", [])]
                kept = list(tr.get("kept_spans", []))
                p = 0
                for ks in kept:
                    ok = False
                    while p < len(seg_txts):
                        if seg_txts[p] == ks:
                            p += 1
                            ok = True
                            break
                        p += 1
                    if not ok:
                        n_order_err += 1
                        break
                raw_neg = {w.lower() for w in re.findall(r"[A-Za-z']+", str(tr.get("raw_caption", "")))} & NEGATION_TOKENS
                kept_neg = {w.lower() for w in re.findall(r"[A-Za-z']+", rend)} & NEGATION_TOKENS
                if raw_neg - kept_neg:
                    n_neg_lost += 1

        nq = max(1, len(recs))
        method_diag[method] = {
            "n_queries": len(recs),
            "tokenizer_provenances": sorted(tok_provs),
            "invalid_or_empty_rate": round(n_empty / max(1, n_caps), 6),
            "order_violations": n_order_err,
            "negation_losses": n_neg_lost,
            "legal_deletion_query_coverage": round(n_queries_with_rem / float(nq), 6),
            "conservative_fallback_caption_rate": round(n_fallback_caps / max(1, n_caps), 6),
            "mean_token_reduction_frac": round(float(np.mean(tok_red_list)) if tok_red_list else 0.0, 6),
            "mean_final_tokens": round(float(np.mean(tok_list)) if tok_list else 0.0, 3),
            "mean_final_prompt_tokens": round(float(np.mean(prompt_tok_list)) if prompt_tok_list else 0.0, 3),
            "mean_abs_budget_error_tokens": round(float(np.mean(abs_err_list)) if abs_err_list else 0.0, 4),
            "p95_abs_budget_error_tokens": round(float(np.percentile(abs_err_list, 95)) if abs_err_list else 0.0, 4),
            "exact_budget_match_rate": round(exact_budget_hits / float(nq), 6),
            "budget_unmatchable_rate": round(unmatchable_hits / float(nq), 6),
            "mean_visual_signal_std": round(float(np.mean(vis_stds)) if vis_stds else 0.0, 6),
        }
        if method in {"f2a_random_span_seedA", "f2b_random_span_seedB", "f3_consensus_only", "f4_visual_only", "f5_qfes_joint"}:
            span_method_toks[method] = method_diag[method]["mean_final_prompt_tokens"]

    # Gate 1: Engineering (+ C01 required arms & complete unique query coverage)
    required_arms = ("f5_qfes_joint", "f2a_random_span_seedA", "f2b_random_span_seedB")
    missing_required_arms = [m for m in required_arms if m not in records_by_method or len(records_by_method[m]) == 0]
    coverage_errors: list[str] = []
    prompt_toks_by_method_q: dict[str, dict[str, int]] = {}
    for method, recs in records_by_method.items():
        qmap: dict[str, int] = {}
        for r in recs:
            qid = str(r.get("query_id", ""))
            if qid in qmap:
                coverage_errors.append(f"DUPLICATE_QUERY_ID:{method}:{qid}")
            qmap[qid] = int(r.get("final_prompt_tokens", r.get("final_tokens", 0)))
        prompt_toks_by_method_q[method] = qmap
        if allowed_dev300_ids is not None:
            missing_ids = allowed_dev300_ids - set(qmap.keys())
            if missing_ids:
                coverage_errors.append(f"MISSING_ALLOWED_DEV300_IDS:{method}:{len(missing_ids)}")

    g1_max_inv = float((gate_cfg or {}).get("gate_1_engineering", {}).get("max_invalid_or_empty_rate", 0.005))
    gate1_pass = (
        len(leak_hits) == 0
        and len(missing_required_arms) == 0
        and len(coverage_errors) == 0
        and len(method_diag) > 0
        and all(
            d["invalid_or_empty_rate"] <= g1_max_inv and d["order_violations"] == 0 and d["negation_losses"] == 0
            for d in method_diag.values()
        )
    )

    # Gate 2: Intervention Validity (evaluated on F5 QFES; fixes C01: reject zero visual signal variance)
    f5_d = method_diag.get("f5_qfes_joint")
    g2_cfg = (gate_cfg or {}).get("gate_2_intervention_validity", {})
    min_vis_std = float(g2_cfg.get("min_visual_signal_std", 1e-6))
    gate2_pass = bool(
        f5_d is not None
        and f5_d["legal_deletion_query_coverage"] >= float(g2_cfg.get("min_legal_deletion_coverage_queries", 0.65))
        and f5_d["mean_token_reduction_frac"] >= float(g2_cfg.get("min_mean_token_reduction_fraction", 0.08))
        and f5_d["conservative_fallback_caption_rate"] <= float(g2_cfg.get("max_conservative_fallback_rate", 0.40))
        and f5_d["mean_visual_signal_std"] >= min_vis_std
    )

    # Gate 3: Cross-method Budget Matching (fixes C02: verify BOTH aggregate mean gap AND paired per-query gap!)
    tok_gap = 0.0
    if len(span_method_toks) >= 2:
        vals = list(span_method_toks.values())
        avg = sum(vals) / len(vals)
        tok_gap = (max(vals) - min(vals)) / avg if avg > 0 else 0.0

    paired_budget_diag: dict[str, Any] = {}
    max_paired_rel_gap = 0.0
    span_methods_present = [m for m in sorted(span_method_toks.keys()) if m in prompt_toks_by_method_q]
    for i in range(len(span_methods_present)):
        for j in range(i + 1, len(span_methods_present)):
            m1, m2 = span_methods_present[i], span_methods_present[j]
            q1, q2 = prompt_toks_by_method_q[m1], prompt_toks_by_method_q[m2]
            common_q = sorted(set(q1) & set(q2))
            if not common_q:
                continue
            abs_diffs = [abs(q1[q] - q2[q]) for q in common_q]
            avg_pair = float(np.mean([0.5 * (q1[q] + q2[q]) for q in common_q]))
            mean_abs = float(np.mean(abs_diffs))
            rel_gap = mean_abs / avg_pair if avg_pair > 0 else 0.0
            gt3_rate = sum(1 for d in abs_diffs if d > 3) / float(len(common_q))
            max_paired_rel_gap = max(max_paired_rel_gap, rel_gap)
            paired_budget_diag[f"{m1}__vs__{m2}"] = {
                "n_common": len(common_q),
                "mean_abs_token_diff": round(mean_abs, 4),
                "max_abs_token_diff": int(max(abs_diffs)),
                "paired_rel_gap_fraction": round(rel_gap, 6),
                "paired_gt3_rate": round(gt3_rate, 6),
            }

    g3_cfg = (gate_cfg or {}).get("gate_3_budget_matching", {})
    g3_max_gap = float(g3_cfg.get("max_cross_method_token_gap_fraction", 0.06))
    g3_max_paired_gap = float(g3_cfg.get("max_paired_mean_abs_token_gap_fraction", g3_max_gap))
    gate3_pass = bool(
        len(span_method_toks) >= 2
        and tok_gap <= g3_max_gap
        and max_paired_rel_gap <= g3_max_paired_gap
    )

    # Gate 4: dev300 Performance & Extension Gate
    p2_formal_authorized = bool(gate1_pass and gate2_pass and gate3_pass)
    extension_authorized = False
    gain_vs_orig = None
    gain_vs_rand = None
    if dev300_cider_by_method and "f5_qfes_joint" in dev300_cider_by_method:
        c_f5 = float(dev300_cider_by_method["f5_qfes_joint"])
        rand_vals = [float(dev300_cider_by_method[m]) for m in ("f2a_random_span_seedA", "f2b_random_span_seedB") if m in dev300_cider_by_method]
        if dev300_original_k7_cider is not None:
            gain_vs_orig = round(c_f5 - float(dev300_original_k7_cider), 4)
        if rand_vals:
            gain_vs_rand = round(c_f5 - (sum(rand_vals) / len(rand_vals)), 4)
        g4_cfg = (gate_cfg or {}).get("gate_4_dev300_performance", {})
        min_orig = float(g4_cfg.get("extension_gate_p3_p6_min_dev300_gain_vs_original_k7", 0.0))
        min_rand = float(g4_cfg.get("extension_gate_p3_p6_min_dev300_gain_vs_random", 0.0))
        extension_authorized = (
            p2_formal_authorized
            and (gain_vs_orig is not None and gain_vs_orig >= min_orig)
            and (gain_vs_rand is not None and gain_vs_rand >= min_rand)
        )

    return {
        "gate_1_engineering_pass": gate1_pass,
        "gate_2_intervention_validity_pass": gate2_pass,
        "gate_3_budget_matching_pass": gate3_pass,
        "gate_4_extension_authorized": extension_authorized,
        "p2_formal_authorized": p2_formal_authorized,
        "missing_required_arms": missing_required_arms,
        "coverage_errors": coverage_errors,
        "cross_method_token_gap_fraction": round(tok_gap, 6),
        "max_paired_token_gap_fraction": round(max_paired_rel_gap, 6),
        "paired_budget_diagnostics": paired_budget_diag,
        "dev300_gain_vs_original_k7": gain_vs_orig,
        "dev300_gain_vs_random_mean": gain_vs_rand,
        "leakage_violations": leak_hits,
        "method_diagnostics": method_diag,
    }
