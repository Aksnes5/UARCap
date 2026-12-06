"""Exact Original (phrase ROUGE beta=1.2), Historical D (sentence ROUGE beta=1.0), and CF rankings."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


def lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    if not seq_a or not seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    prev = [0] * (len(seq_b) + 1)
    for ta in seq_a:
        curr = [0] * (len(seq_b) + 1)
        for j, tb in enumerate(seq_b, start=1):
            curr[j] = prev[j - 1] + 1 if ta == tb else (curr[j - 1] if curr[j - 1] >= prev[j] else prev[j])
        prev = curr
    return prev[-1]


def rouge_l_sentence_f1_historical_d(cap_a: str, cap_b: str) -> float:
    """Exact port of `scripts/make_external_retrieval_val_scale.py::rouge_l` (beta=1.0, lower().split())."""
    x, y = cap_a.lower().split(), cap_b.lower().split()
    if not x or not y:
        return 0.0
    l = lcs_length(x, y)
    if l == 0:
        return 0.0
    p, r = l / len(x), l / len(y)
    return 2.0 * p * r / (p + r)


def pycocoevalcap_rouge_calc_score(candidate_str: str, ref_phrases: Sequence[str], beta: float = 1.2) -> float:
    """Exact port of `pycocoevalcap.rouge.rouge.Rouge.calc_score` (beta=1.2, split(' '))."""
    if not ref_phrases:
        return 0.0
    tok_c = candidate_str.split(" ")
    if not tok_c:
        return 0.0
    prec, rec = [], []
    for ref in ref_phrases:
        tok_r = ref.split(" ")
        lcs = lcs_length(tok_r, tok_c)
        prec.append(lcs / float(len(tok_c)))
        rec.append(lcs / float(len(tok_r)) if tok_r else 0.0)
    pm, rm = max(prec), max(rec)
    if pm != 0.0 and rm != 0.0:
        b2 = beta ** 2
        return ((1.0 + b2) * pm * rm) / float(rm + b2 * pm)
    return 0.0


def find_subsequence_alignment(large: Sequence[int], subs: Sequence[Sequence[int]]) -> tuple[list[list[int]], list[int]]:
    t = list(large)
    res: list[list[int]] = []
    pos: list[int] = []
    for sub in subs:
        s = list(sub)
        n, m = len(t), len(s)
        i = 0
        while i <= n - m and t[i : i + m] != s:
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
    no = [encode_fn(p) for p in noun_phrases]
    co = encode_fn(caption)
    result, pos = find_subsequence_alignment(co, no)
    seg, ii, jj = [], 0, 0
    for flag in pos:
        if flag == 1:
            seg.append(str(noun_phrases[ii]))
            ii += 1
        else:
            seg.append(str(decode_fn(result[jj])))
            jj += 1
    return seg


class WhitespaceIntTokenizer:
    def __init__(self) -> None:
        self._w2i: dict[str, int] = {}
        self._i2w: list[str] = []

    def encode(self, text: str) -> list[int]:
        out = []
        for tok in text.strip().split():
            if tok not in self._w2i:
                self._w2i[tok] = len(self._i2w)
                self._i2w.append(tok)
            out.append(self._w2i[tok])
        return out

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self._i2w[i] for i in ids)


def fallback_noun_chunks_rule(caption: str) -> list[str]:
    stop = {
        "is", "are", "was", "were", "be", "being", "been", "has", "have", "had",
        "shows", "showing", "playing", "driving", "running", "talking", "walking",
        "in", "on", "at", "with", "to", "of", "for", "from", "by", "and", "or", "while",
    }
    chunks, cur = [], []
    for w in re.findall(r"[A-Za-z0-9']+|[^\w\s]", caption):
        if re.match(r"^[A-Za-z0-9']+$", w) and w.lower() not in stop:
            cur.append(w)
        else:
            if cur:
                chunks.append(" ".join(cur))
                cur = []
    if cur:
        chunks.append(" ".join(cur))
    return chunks if chunks else ([caption.strip()] if caption.strip() else [])


def load_server_original_segmenter(simple_tokenizer_dir: str | Path) -> tuple[Callable[[str], list[str]], Callable[[str, Sequence[str]], list[str]]]:
    import spacy  # type: ignore

    sys.path.insert(0, str(simple_tokenizer_dir))
    from simple_tokenizer import SimpleTokenizer as _Tokenizer  # type: ignore

    nlp = spacy.load("en_core_web_lg")
    tok = _Tokenizer()

    def extract_nouns(caption: str) -> list[str]:
        doc = nlp(caption)
        nc = [(c.start_char, c.end_char, c.text) for c in doc.noun_chunks]
        return [ch for _, _, ch in sorted(nc, key=lambda x: x[0])]

    def segment_caption(caption: str, noun_phrases: Sequence[str]) -> list[str]:
        return build_segments_with_tokenizer(caption, noun_phrases, tok.encode, tok.decode)

    return extract_nouns, segment_caption


def rank_original_phrase_rouge(
    entries: Sequence[Mapping[str, Any]],
    segments_per_caption: Sequence[Sequence[str]],
    beta: float = 1.2,
) -> tuple[list[str], list[float], list[list[str]], list[int]]:
    caps = [str(e["caption"]) for e in entries]
    n = len(caps)
    if n == 0:
        return [], [], [], []
    qs = [
        sum(pycocoevalcap_rouge_calc_score(" ".join(segments_per_caption[i]), segments_per_caption[j], beta=beta) for j in range(n)) / float(n)
        for i in range(n)
    ]
    idx = sorted(range(n), key=lambda i: (-qs[i], i))
    return [caps[i] for i in idx], [float(qs[i]) for i in idx], [list(entries[i].get("clip_ids", [])) for i in idx], idx


def rank_historical_d_sentence_rouge(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[float], list[list[str]], list[int]]:
    caps = [str(e["caption"]) for e in entries]
    n = len(caps)
    if n == 0:
        return [], [], [], []
    if n == 1:
        return [caps[0]], [0.0], [list(entries[0].get("clip_ids", []))], [0]
    qs = [
        sum(rouge_l_sentence_f1_historical_d(caps[i], caps[j]) for j in range(n) if j != i) / float(n - 1)
        for i in range(n)
    ]
    idx = sorted(range(n), key=lambda i: (-qs[i], i))
    return [caps[i] for i in idx], [float(qs[i]) for i in idx], [list(entries[i].get("clip_ids", [])) for i in idx], idx


def rank_cf_raw_xclip(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[float], list[list[str]], list[int]]:
    n = len(entries)
    scores = [float(e.get("score", 0.0)) for e in entries]
    non_inc = all(scores[i] >= scores[i + 1] - 1e-12 for i in range(max(0, n - 1)))
    idx = list(range(n)) if non_inc else sorted(range(n), key=lambda i: (-scores[i], i))
    return [str(entries[i]["caption"]) for i in idx], [scores[i] for i in idx], [list(entries[i].get("clip_ids", [])) for i in idx], idx


def normalize_msrvtt_raw_top20_to_entries(raw_sim_json: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    normalized: dict[str, list[dict[str, Any]]] = {}
    short_q = 0
    for qk, payload in raw_sim_json.items():
        if not isinstance(payload, list) or len(payload) < 2:
            raise ValueError(f"Malformed raw Top-20 payload for {qk}")
        caps, scores = payload[0], payload[1]
        vids = payload[2] if len(payload) >= 3 else [[] for _ in caps]
        if len(caps) < 20:
            short_q += 1
        normalized[qk] = [
            {
                "caption": str(c),
                "score": float(scores[i]),
                "clip_ids": vids[i] if isinstance(vids[i], list) else ([str(vids[i])] if vids[i] else []),
            }
            for i, c in enumerate(caps)
        ]
    if short_q == len(normalized) and len(normalized) > 0:
        raise ValueError("Input MSR-VTT file has <20 candidates on every query; refusing to fabricate Top-20 from Top-7!")
    return normalized


def build_all_rankings_from_top20(
    top20_by_query: Mapping[str, Sequence[Mapping[str, Any]]],
    rankings: Sequence[str] = ("original", "d", "cf"),
    extract_nouns_fn: Callable[[str], list[str]] | None = None,
    segment_fn: Callable[[str, Sequence[str]], list[str]] | None = None,
    prebuilt_nouns_by_query: Mapping[str, Sequence[Sequence[str]]] | None = None,
) -> dict[str, dict[str, list[Any]]]:
    out: dict[str, dict[str, list[Any]]] = {r: {} for r in rankings}
    fb_tok = WhitespaceIntTokenizer()
    for qk in sorted(top20_by_query):
        entries = top20_by_query[qk]
        if "original" in rankings:
            segs = []
            for i, e in enumerate(entries):
                cap = str(e["caption"])
                nouns = (
                    list(prebuilt_nouns_by_query[qk][i])
                    if prebuilt_nouns_by_query and qk in prebuilt_nouns_by_query
                    else (extract_nouns_fn(cap) if extract_nouns_fn else fallback_noun_chunks_rule(cap))
                )
                segs.append(segment_fn(cap, nouns) if segment_fn else build_segments_with_tokenizer(cap, nouns, fb_tok.encode, fb_tok.decode))
            c, s, cid, _ = rank_original_phrase_rouge(entries, segs)
            out["original"][qk] = [c, s, cid]
        if "d" in rankings:
            c, s, cid, _ = rank_historical_d_sentence_rouge(entries)
            out["d"][qk] = [c, s, cid]
        if "cf" in rankings:
            c, s, cid, _ = rank_cf_raw_xclip(entries)
            out["cf"][qk] = [c, s, cid]
    return out


def verify_ranking_consistency(top20: Mapping[str, Sequence[Mapping[str, Any]]], ranked: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    keys = sorted(top20)
    missing = [k for k in keys if k not in ranked]
    set_err = sum(1 for k in keys if k in ranked and sorted(str(x) for x in ranked[k][0]) != sorted(str(e["caption"]) for e in top20[k]))
    return {"passed": len(missing) == 0 and set_err == 0, "n_queries": len(keys), "n_missing": len(missing), "n_set_mismatch": set_err}
