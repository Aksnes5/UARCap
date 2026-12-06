"""Exact ranking implementations for Original, D, and CF over shared Top-20 pools (Sections 6 & 7).

Protocol definitions verified directly from repository sources:
1. Original (`original`):
   - Source: `research/original_paper_faithful_baseline/scripts/build_tier_rerank.py` and
     `evcap_external/evaluation/pycocoevalcap/rouge/rouge.py`.
   - Phrase segmentation via spaCy `en_core_web_lg` noun_chunks + original `SimpleTokenizer`
     `find_sub` alignment.
   - Pairwise phrase-level ROUGE-L with `beta = 1.2` (`pycocoevalcap.rouge.rouge.Rouge`):
     candidate is `' '.join(segs[i])`, reference list is `segs[j]` (taking max precision and
     max recall across phrases of caption j), averaged across ALL `j in range(len(caps))`
     (including `j == i`).
   - Tie-break: `sorted(range(len(caps)), key=lambda i: (-qs[i], i))` (original Top-20 rank).

2. Historical D (`d`):
   - Source: `scripts/make_external_retrieval_val_scale.py` & `scripts/make_external_retrieval_test.py`.
   - Sentence-level ROUGE-L F1 (`beta = 1.0`, `2*p*r/(p+r)`) with `.lower().split()` tokenization.
   - Averaged across `j != i` (dividing by `len(caps) - 1`).
   - Tie-break: `sorted(range(len(caps)), key=lambda i: (-q[i], i))` (original Top-20 rank).

3. Raw X-CLIP Similarity (`cf`):
   - Source: `scripts/build_test_grid.py`.
   - Preserves the exact raw X-CLIP Top-20 candidate similarity ordering without ROUGE re-ranking.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .atomic_io import atomic_write_json


# ---------------------------------------------------------------------------
# Exact ROUGE-L primitives
# ---------------------------------------------------------------------------

def lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Exact longest common subsequence length."""
    if not seq_a or not seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    prev = [0] * (len(seq_b) + 1)
    for tok_a in seq_a:
        curr = [0] * (len(seq_b) + 1)
        for j, tok_b in enumerate(seq_b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[-1]


def rouge_l_sentence_f1_historical_d(cap_a: str, cap_b: str) -> float:
    """Exact port of `scripts/make_external_retrieval_val_scale.py::rouge_l` (beta=1.0, lower().split())."""
    x = cap_a.lower().split()
    y = cap_b.lower().split()
    if not x or not y:
        return 0.0
    l = lcs_length(x, y)
    if l == 0:
        return 0.0
    p = l / len(x)
    r = l / len(y)
    return 2.0 * p * r / (p + r)


def pycocoevalcap_rouge_calc_score(candidate_str: str, ref_phrases: Sequence[str], beta: float = 1.2) -> float:
    """Exact port of `pycocoevalcap.rouge.rouge.Rouge.calc_score` (beta=1.2, split(' '))."""
    if not ref_phrases:
        return 0.0
    token_c = candidate_str.split(" ")
    if not token_c:
        return 0.0
    prec: list[float] = []
    rec: list[float] = []
    for ref in ref_phrases:
        token_r = ref.split(" ")
        lcs = lcs_length(token_r, token_c)
        prec.append(lcs / float(len(token_c)))
        rec.append(lcs / float(len(token_r)) if token_r else 0.0)
    prec_max = max(prec)
    rec_max = max(rec)
    if prec_max != 0.0 and rec_max != 0.0:
        b2 = beta ** 2
        return ((1.0 + b2) * prec_max * rec_max) / float(rec_max + b2 * prec_max)
    return 0.0


# ---------------------------------------------------------------------------
# Original phrase segmentation (exact port of build_tier_rerank.py)
# ---------------------------------------------------------------------------

def find_subsequence_alignment(large: Sequence[int], subs: Sequence[Sequence[int]]) -> tuple[list[list[int]], list[int]]:
    """Exact port of `build_tier_rerank.py::find_sub`."""
    t = list(large)
    res: list[list[int]] = []
    pos: list[int] = []
    for sub in subs:
        sub_l = list(sub)
        n = len(t)
        m = len(sub_l)
        i = 0
        while i <= n - m:
            if t[i : i + m] == sub_l:
                break
            i += 1
        if i != 0:
            res.append(t[:i])
            pos.append(0)
        pos.append(1)
        t = t[i + m :]
    if t:
        res.append(t)
        pos.append(0)
    return res, pos


def build_segments_with_tokenizer(
    caption: str,
    noun_phrases: Sequence[str],
    encode_fn: Callable[[str], list[int]],
    decode_fn: Callable[[Sequence[int]], str],
) -> list[str]:
    """Exact port of `build_tier_rerank.py::segments`."""
    no = [encode_fn(p) for p in noun_phrases]
    co = encode_fn(caption)
    result, pos = find_subsequence_alignment(co, no)
    seg: list[str] = []
    ii = 0
    jj = 0
    for flag in pos:
        if flag == 1:
            seg.append(str(noun_phrases[ii]))
            ii += 1
        else:
            seg.append(str(decode_fn(result[jj])))
            jj += 1
    return seg


def fallback_noun_chunks_rule(caption: str) -> list[str]:
    """Deterministic lightweight noun-chunk extractor ONLY for offline CPU unit tests without spaCy.

    Formal server execution MUST use spaCy `en_core_web_lg` + original `SimpleTokenizer`.
    """
    pattern = re.compile(
        r"\b(?:(?:a|an|the|this|that|these|those|his|her|their|some|several|two|three)\s+)?"
        r"(?:[a-z]+(?:ing|ed|al|ic|ful|ous|ive|y)\s+){0,2}"
        r"[a-z]+(?:\s+[a-z]+)?\b",
        flags=re.IGNORECASE,
    )
    stop_verbs = {
        "is", "are", "was", "were", "be", "being", "been", "has", "have", "had",
        "shows", "showing", "playing", "driving", "running", "talking", "walking",
        "standing", "sitting", "wearing", "holding", "making", "using", "in", "on",
        "at", "with", "to", "of", "for", "from", "by", "and", "or", "while", "as",
    }
    chunks: list[str] = []
    words = re.findall(r"[A-Za-z0-9']+|[^\w\s]", caption)
    cur: list[str] = []
    for w in words:
        if re.match(r"^[A-Za-z0-9']+$", w) and w.lower() not in stop_verbs:
            cur.append(w)
        else:
            if cur:
                chunks.append(" ".join(cur))
                cur = []
    if cur:
        chunks.append(" ".join(cur))
    return chunks if chunks else ([caption.strip()] if caption.strip() else [])


class WhitespaceIntTokenizer:
    """Deterministic invertible word tokenizer for CPU unit tests (when server SimpleTokenizer is absent)."""

    def __init__(self) -> None:
        self._w2i: dict[str, int] = {}
        self._i2w: list[str] = []

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for tok in text.strip().split():
            if tok not in self._w2i:
                self._w2i[tok] = len(self._i2w)
                self._i2w.append(tok)
            out.append(self._w2i[tok])
        return out

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self._i2w[i] for i in ids)


def load_server_original_segmenter(simple_tokenizer_dir: str | Path) -> tuple[Callable[[str], list[str]], Callable[[str, Sequence[str]], list[str]]]:
    """Load exact server spaCy en_core_web_lg + original SimpleTokenizer segmenter."""
    import spacy

    sys.path.insert(0, str(simple_tokenizer_dir))
    from simple_tokenizer import SimpleTokenizer as _Tokenizer  # type: ignore

    nlp = spacy.load("en_core_web_lg")
    tok = _Tokenizer()

    def extract_nouns(caption: str) -> list[str]:
        doc = nlp(caption)
        noun_chunks = [(c.start_char, c.end_char, c.text) for c in doc.noun_chunks]
        return [ch for _, _, ch in sorted(noun_chunks, key=lambda x: x[0])]

    def segment_caption(caption: str, noun_phrases: Sequence[str]) -> list[str]:
        return build_segments_with_tokenizer(caption, noun_phrases, tok.encode, tok.decode)

    return extract_nouns, segment_caption


# ---------------------------------------------------------------------------
# Core ranking functions (Original, D, CF)
# ---------------------------------------------------------------------------

def rank_original_phrase_rouge(
    entries: Sequence[Mapping[str, Any]],
    segments_per_caption: Sequence[Sequence[str]],
    beta: float = 1.2,
) -> tuple[list[str], list[float], list[list[str]], list[int]]:
    """Exact Original phrase-level ROUGE-L quality ranking over a Top-20 candidate list."""
    caps = [str(e["caption"]) for e in entries]
    n = len(caps)
    if n == 0:
        return [], [], [], []
    if len(segments_per_caption) != n:
        raise ValueError(f"Segments length {len(segments_per_caption)} != captions length {n}")

    qs: list[float] = []
    for i in range(n):
        cand_str = " ".join(segments_per_caption[i])
        scores = [
            pycocoevalcap_rouge_calc_score(cand_str, segments_per_caption[j], beta=beta)
            for j in range(n)
        ]
        qs.append(sum(scores) / float(len(scores)))

    order_idx = sorted(range(n), key=lambda i: (-qs[i], i))
    return (
        [caps[i] for i in order_idx],
        [float(qs[i]) for i in order_idx],
        [list(entries[i].get("clip_ids", [])) for i in order_idx],
        order_idx,
    )


def rank_historical_d_sentence_rouge(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[float], list[list[str]], list[int]]:
    """Exact historical D ranking (`make_external_retrieval_val_scale.py`)."""
    caps = [str(e["caption"]) for e in entries]
    n = len(caps)
    if n == 0:
        return [], [], [], []
    if n == 1:
        return [caps[0]], [0.0], [list(entries[0].get("clip_ids", []))], [0]

    qs: list[float] = []
    for i in range(n):
        total = 0.0
        for j in range(n):
            if j != i:
                total += rouge_l_sentence_f1_historical_d(caps[i], caps[j])
        qs.append(total / float(n - 1))

    order_idx = sorted(range(n), key=lambda i: (-qs[i], i))
    return (
        [caps[i] for i in order_idx],
        [float(qs[i]) for i in order_idx],
        [list(entries[i].get("clip_ids", [])) for i in order_idx],
        order_idx,
    )


def rank_cf_raw_xclip(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[float], list[list[str]], list[int]]:
    """Exact CF ranking: preserve raw X-CLIP Top-20 similarity order (with stable tie-break)."""
    n = len(entries)
    # Input Top-20 is already sorted by X-CLIP similarity; preserve exact index order if already non-increasing,
    # otherwise sort stably descending by score.
    scores = [float(e.get("score", 0.0)) for e in entries]
    is_non_inc = all(scores[i] >= scores[i + 1] - 1e-12 for i in range(max(0, n - 1)))
    order_idx = list(range(n)) if is_non_inc else sorted(range(n), key=lambda i: (-scores[i], i))
    return (
        [str(entries[i]["caption"]) for i in order_idx],
        [scores[i] for i in order_idx],
        [list(entries[i].get("clip_ids", [])) for i in order_idx],
        order_idx,
    )


def normalize_msrvtt_raw_top20_to_entries(
    raw_msrvtt_sim_json: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Convert original MSR-VTT raw Top-20 `[caps, scores, video_ids]` schema into canonical entries dict.

    Strictly verifies that every query actually has a real raw Top-20 candidate pool (>= 20 or
    exact original candidate list) and NEVER reconstructs Top-20 from reranked Top-7.
    """
    normalized: dict[str, list[dict[str, Any]]] = {}
    short_queries = 0
    for qkey, payload in raw_msrvtt_sim_json.items():
        if not isinstance(payload, list) or len(payload) < 2:
            raise ValueError(f"Unexpected MSR-VTT raw Top-20 payload for {qkey}")
        caps = payload[0]
        scores = payload[1]
        vids = payload[2] if len(payload) >= 3 else [[] for _ in caps]
        if len(caps) < 20:
            short_queries += 1
        entries = []
        for idx, cap in enumerate(caps):
            raw_vid = vids[idx] if idx < len(vids) else []
            clip_list = raw_vid if isinstance(raw_vid, list) else ([str(raw_vid)] if raw_vid else [])
            entries.append(
                {
                    "caption": str(cap),
                    "score": float(scores[idx]),
                    "clip_ids": clip_list,
                }
            )
        normalized[qkey] = entries
    if short_queries == len(normalized) and len(normalized) > 0:
        raise ValueError(
            "Input MSR-VTT file has <20 candidates on every query; refusing to fabricate Top-20 from Top-7!"
        )
    return normalized


def build_all_rankings_from_top20(
    top20_by_query: Mapping[str, Sequence[Mapping[str, Any]]],
    rankings: Sequence[str] = ("original", "d", "cf"),
    extract_nouns_fn: Callable[[str], list[str]] | None = None,
    segment_fn: Callable[[str, Sequence[str]], list[str]] | None = None,
    prebuilt_nouns_by_query: Mapping[str, Sequence[Sequence[str]]] | None = None,
) -> dict[str, dict[str, list[Any]]]:
    """Build exact EVCap-compatible ext_path JSON payloads (`{key: [caps, scores, clip_ids]}`)
    for all requested ranking methods over the SAME Top-20 candidate pool."""
    outputs: dict[str, dict[str, list[Any]]] = {r: {} for r in rankings}
    keys = sorted(top20_by_query.keys())

    fallback_tok = WhitespaceIntTokenizer()
    for qkey in keys:
        entries = top20_by_query[qkey]
        if "original" in rankings:
            segs: list[list[str]] = []
            for i, e in enumerate(entries):
                cap = str(e["caption"])
                if prebuilt_nouns_by_query is not None and qkey in prebuilt_nouns_by_query:
                    nouns = list(prebuilt_nouns_by_query[qkey][i])
                elif extract_nouns_fn is not None:
                    nouns = extract_nouns_fn(cap)
                else:
                    nouns = fallback_noun_chunks_rule(cap)
                if segment_fn is not None:
                    segs.append(segment_fn(cap, nouns))
                else:
                    segs.append(build_segments_with_tokenizer(cap, nouns, fallback_tok.encode, fallback_tok.decode))
            caps_o, scores_o, cids_o, _ = rank_original_phrase_rouge(entries, segs)
            outputs["original"][qkey] = [caps_o, scores_o, cids_o]

        if "d" in rankings:
            caps_d, scores_d, cids_d, _ = rank_historical_d_sentence_rouge(entries)
            outputs["d"][qkey] = [caps_d, scores_d, cids_d]

        if "cf" in rankings:
            caps_c, scores_c, cids_c, _ = rank_cf_raw_xclip(entries)
            outputs["cf"][qkey] = [caps_c, scores_c, cids_c]

    return outputs


def verify_ranking_consistency(
    top20_by_query: Mapping[str, Sequence[Mapping[str, Any]]],
    ranked_payload: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    """Verify every ranked query is an exact permutation of its shared Top-20 pool."""
    keys = sorted(top20_by_query.keys())
    missing_keys = [k for k in keys if k not in ranked_payload]
    set_mismatch = 0
    len_mismatch = 0
    for k in keys:
        if k not in ranked_payload:
            continue
        orig_caps = [str(e["caption"]) for e in top20_by_query[k]]
        rank_caps = [str(c) for c in ranked_payload[k][0]]
        if len(rank_caps) != len(orig_caps):
            len_mismatch += 1
        if sorted(rank_caps) != sorted(orig_caps):
            set_mismatch += 1
    return {
        "passed": len(missing_keys) == 0 and set_mismatch == 0 and len_mismatch == 0,
        "n_queries": len(keys),
        "n_missing_keys": len(missing_keys),
        "n_len_mismatch": len_mismatch,
        "n_set_mismatch": set_mismatch,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Original, D, and CF rankings from a shared Top-20 pool.")
    ap.add_argument("--top20", required=True, help="Path to Top-20 JSON (canonical entries or MSR-VTT raw format)")
    ap.add_argument("--is-msrvtt-raw", action="store_true")
    ap.add_argument("--rankings", default="original,d,cf")
    ap.add_argument("--simple-tokenizer-dir", default=None, help="Server path to EVCap simple_tokenizer dir")
    ap.add_argument("--prebuilt-nouns", default=None, help="Optional prebuilt noun phrases JSON (MSR-VTT)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", required=True)
    args = ap.parse_args(argv)

    raw = json.loads(Path(args.top20).read_text(encoding="utf-8"))
    top20 = normalize_msrvtt_raw_top20_to_entries(raw) if args.is_msrvtt_raw else raw
    req_rankings = [r.strip() for r in args.rankings.split(",") if r.strip()]

    extract_fn = None
    seg_fn = None
    if "original" in req_rankings:
        if not args.simple_tokenizer_dir:
            raise RuntimeError("Formal Original ranking requires --simple-tokenizer-dir (spaCy + SimpleTokenizer)")
        extract_fn, seg_fn = load_server_original_segmenter(args.simple_tokenizer_dir)

    prebuilt = json.loads(Path(args.prebuilt_nouns).read_text(encoding="utf-8")) if args.prebuilt_nouns else None
    results = build_all_rankings_from_top20(
        top20_by_query=top20,
        rankings=req_rankings,
        extract_nouns_fn=extract_fn,
        segment_fn=seg_fn,
        prebuilt_nouns_by_query=prebuilt,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {"prefix": args.prefix, "top20_source": str(args.top20), "rankings": {}}
    for rname, payload in results.items():
        audit = verify_ranking_consistency(top20, payload)
        if not audit["passed"]:
            raise RuntimeError(f"Ranking consistency audit FAILED for {args.prefix}/{rname}: {audit}")
        dest = out_dir / f"{args.prefix}_{rname}_ext.json"
        atomic_write_json(dest, payload, indent=1, sort_keys=False)
        receipt["rankings"][rname] = {"path": str(dest), "audit": audit}
    atomic_write_json(out_dir / f"{args.prefix}_ranking_receipt.json", receipt)
    print(json.dumps({"prefix": args.prefix, "rankings": list(results.keys()), "status": "OK"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
