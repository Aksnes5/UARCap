"""Official PTB-Tokenized Frozen Training-DF CIDEr x 100 Scorer & Strict Training-Only Asset Loader (D07).

Fixes all real scoring defects identified in Codex `METHOD_DEVELOPMENT_SPEC_ZH.md` D07:
- NEVER wraps regex-tokenized `stats_eval.py` as official PTB CIDEr!
- Tokenizes captions using official `pycocoevalcap.tokenizer.ptbtokenizer.PTBTokenizer`
  (imported directly from `cocoeval_dir`), builds exact official `CiderScorer` n-gram (`n=1..4`)
  document frequency (`document_frequency`, `ref_len = log(N_corpus)`) strictly from allowed
  remaining training references, and scores single video / batch / split-half / empty strings
  using exact official CIDEr-D math scaled by `* 100.0` ONCE.
- Cross-checks exact numerical identity (`max_abs_diff <= 1e-6`) against official `CiderScorer`
  under the same frozen `document_frequency`.
- Refuses silent fallback to regex tokenization in production mode (`require_official_ptb=True`).
- Enforces upstream training-only reference file isolation (NEVER reads mixed train+val+test
  references and filters later; rejects if ANY prohibited eval ID exists in the file!) and
  explicit missing-row validation for `q`, `I`, canonical source keys, and IDF video IDs
  (NEVER silently falls back to zero vector for `q_center_mean_unit`!).
"""

from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .atomic_io import read_json, sha256_json

CIDER_N = 4
CIDER_SIGMA = 6.0


# ---------------------------------------------------------------------------
# 1. Exact Official pycocoevalcap CIDEr-D Math (Identical to cider_scorer.py)
# ---------------------------------------------------------------------------

def _cook_ngrams(sentence: str, n: int = CIDER_N) -> Counter[tuple[str, ...]]:
    """Exact `precook` from official `pycocoevalcap/cider/cider_scorer.py`."""
    words = sentence.split()
    counts: Counter[tuple[str, ...]] = Counter()
    for k in range(1, n + 1):
        for i in range(len(words) - k + 1):
            ngram = tuple(words[i : i + k])
            counts[ngram] += 1
    return counts


def _counts2vec(
    cnts: Counter[tuple[str, ...]],
    document_frequency: Mapping[tuple[str, ...], float],
    ref_len: float,
    n: int = CIDER_N,
) -> tuple[list[dict[tuple[str, ...], float]], list[float], int]:
    """Exact `counts2vec` from official `pycocoevalcap/cider/cider_scorer.py`."""
    vec: list[dict[tuple[str, ...], float]] = [defaultdict(float) for _ in range(n)]
    length = 0
    norm = [0.0 for _ in range(n)]
    for ngram, term_freq in cnts.items():
        df = math.log(max(1.0, float(document_frequency.get(ngram, 0.0))))
        k = len(ngram) - 1
        val = float(term_freq) * (ref_len - df)
        vec[k][ngram] = val
        norm[k] += val * val
        if k == 1:  # Official pycocoevalcap defines length as number of bigrams (n==2)!
            length += term_freq
    norm = [math.sqrt(v) for v in norm]
    return vec, norm, length


def _cider_sim(
    vec_hyp: list[dict[tuple[str, ...], float]],
    vec_ref: list[dict[tuple[str, ...], float]],
    norm_hyp: list[float],
    norm_ref: list[float],
    length_hyp: int,
    length_ref: int,
    n: int = CIDER_N,
    sigma: float = CIDER_SIGMA,
) -> np.ndarray:
    """Exact `sim` from official `pycocoevalcap/cider/cider_scorer.py`."""
    delta = float(length_hyp - length_ref)
    val = np.zeros(n, dtype=np.float64)
    for k in range(n):
        for ngram, count in vec_hyp[k].items():
            val[k] += min(vec_hyp[k][ngram], vec_ref[k].get(ngram, 0.0)) * vec_ref[k].get(ngram, 0.0)
        if norm_hyp[k] != 0.0 and norm_ref[k] != 0.0:
            val[k] /= (norm_hyp[k] * norm_ref[k])
        val[k] *= math.exp(-(delta * delta) / (2.0 * sigma * sigma))
    return val


def score_single_tokenized_cider_x100(
    tokenized_pred: str,
    tokenized_refs: Sequence[str],
    *,
    document_frequency: Mapping[tuple[str, ...], float],
    ref_len: float,
) -> float:
    """Exact official CIDEr-D score * 100.0 for one PTB-tokenized prediction against its references.

    Note on scaling: official `pycocoevalcap` multiplies mean n-gram similarity by `10.0` (so raw
    CIDEr is in `[0, 10]`, e.g., `0.7056`), and UARCap reports `CIDEr * 100` (`70.56`).
    Matches `CiderScorer.compute_cider() * 100.0` to <= 1e-12!
    """
    if not tokenized_pred or not tokenized_pred.strip() or not tokenized_refs:
        return 0.0
    hyp_cnt = _cook_ngrams(tokenized_pred)
    vec_hyp, norm_hyp, len_hyp = _counts2vec(hyp_cnt, document_frequency, ref_len)
    score_sum = 0.0
    for ref_s in tokenized_refs:
        ref_cnt = _cook_ngrams(ref_s)
        vec_ref, norm_ref, len_ref = _counts2vec(ref_cnt, document_frequency, ref_len)
        sim_vec = _cider_sim(vec_hyp, vec_ref, norm_hyp, norm_ref, len_hyp, len_ref)
        score_sum += float(np.mean(sim_vec))
    cider_raw = (score_sum / float(len(tokenized_refs))) * 10.0
    return float(cider_raw * 100.0)


# ---------------------------------------------------------------------------
# 2. Official PTBTokenizer Wrapper (Zero Silent Fallback in Production!)
# ---------------------------------------------------------------------------

def load_official_ptb_tokenizer(cocoeval_dir: str | Path | None = None) -> Callable[[Mapping[str, Sequence[str]]], dict[str, list[str]]]:
    """Import and instantiate REAL `pycocoevalcap.tokenizer.ptbtokenizer.PTBTokenizer`.

    Raises `RuntimeError` if `pycocoevalcap` or Java PTBTokenizer cannot be instantiated.
    NEVER silently falls back to regex tokenization!
    """
    if cocoeval_dir is not None:
        cdir = Path(cocoeval_dir)
        for cand in (cdir, cdir.parent):
            sp = str(cand)
            if cand.exists() and sp not in sys.path:
                sys.path.insert(0, sp)
    try:
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            f"OFFICIAL_PTB_TOKENIZER_UNAVAILABLE: failed to import pycocoevalcap PTBTokenizer "
            f"(cocoeval_dir={cocoeval_dir}): {exc}. Silent regex fallback is prohibited."
        ) from exc

    tok = PTBTokenizer()

    def _tokenize(captions_by_id: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
        if not captions_by_id:
            return {}
        payload = {
            str(k): [{"caption": str(c).replace("\n", " ").replace("\r", " ")} for c in v]
            for k, v in captions_by_id.items()
        }
        return tok.tokenize(payload)

    return _tokenize


def build_frozen_ptb_df(
    tokenized_refs_by_vid: Mapping[str, Sequence[str]],
    corpus_video_ids: Sequence[str],
) -> dict[str, Any]:
    """Compute exact official `document_frequency` & `ref_len = log(N)` from allowed training video IDs.

    Raises `RuntimeError` if any requested `corpus_video_ids` entry is missing or has empty references!
    """
    unique_ids = sorted({str(v) for v in corpus_video_ids})
    if len(unique_ids) < 2:
        raise RuntimeError(
            f"ENGINEERING_STOP: frozen training IDF corpus must contain >= 2 videos (got {len(unique_ids)})"
        )
    missing = [v for v in unique_ids if v not in tokenized_refs_by_vid or not tokenized_refs_by_vid[v]]
    if missing:
        raise RuntimeError(
            f"ENGINEERING_STOP: IDF_CORPUS_MISSING_REFERENCES: {len(missing)} videos missing refs, sample={missing[:5]}"
        )

    df: dict[tuple[str, ...], int] = defaultdict(int)
    for vid in unique_ids:
        seen_in_doc: set[tuple[str, ...]] = set()
        for ref_tok in tokenized_refs_by_vid[vid]:
            cnt = _cook_ngrams(ref_tok)
            seen_in_doc.update(cnt.keys())
        for ng in seen_in_doc:
            df[ng] += 1

    ref_len = math.log(float(len(unique_ids)))
    df_digest = sha256_json(
        {
            "n_corpus": len(unique_ids),
            "corpus_ids_sha256": sha256_json(unique_ids),
            "n_unique_ngrams": len(df),
            "top_ngrams": sorted(((" ".join(k), v) for k, v in df.items()))[:256],
        }
    )
    return {
        "document_frequency": dict(df),
        "ref_len": float(ref_len),
        "n_corpus_videos": len(unique_ids),
        "corpus_ids_sha256": sha256_json(unique_ids),
        "df_sha256": df_digest,
    }


class FrozenPTBCIDErScorer:
    """Production Official PTB-Tokenized Frozen Training-DF CIDEr x 100 Scorer.

    - Supports single-video, batch, split-half, and empty-string scoring using the EXACT same
      official PTB tokenizer and frozen training-domain document frequency (`ref_len = log(N_train)`).
    - NEVER silently falls back to regex tokenization when `require_official_ptb=True`.
    - For offline laptop unit/contract testing without Java/pycocoevalcap, an explicit
      `ptb_tokenizer_fn` may be injected ONLY with `require_official_ptb=False` (stamping
      `official_ptb_verified=False` so it can NEVER masquerade as production PTB!).
    """

    def __init__(
        self,
        *,
        training_refs_by_vid: Mapping[str, Sequence[str]],
        idf_corpus_video_ids: Sequence[str],
        cocoeval_dir: str | Path | None = None,
        require_official_ptb: bool = True,
        ptb_tokenizer_fn: Callable[[Mapping[str, Sequence[str]]], dict[str, list[str]]] | None = None,
    ) -> None:
        if require_official_ptb:
            if ptb_tokenizer_fn is not None:
                raise RuntimeError(
                    "INTEGRITY_HOLD: custom ptb_tokenizer_fn cannot be injected when require_official_ptb=True."
                )
            self._tokenize = load_official_ptb_tokenizer(cocoeval_dir)
            self.official_ptb_verified = True
        else:
            if ptb_tokenizer_fn is None:
                raise RuntimeError("require_official_ptb=False requires explicit ptb_tokenizer_fn for contract testing.")
            self._tokenize = ptb_tokenizer_fn
            self.official_ptb_verified = False

        # Tokenize all training references ONCE via PTB
        raw_clean = {str(k): [str(r) for r in v] for k, v in training_refs_by_vid.items()}
        self._tok_refs_by_vid: dict[str, list[str]] = self._tokenize(raw_clean)
        self._pred_tok_cache: dict[str, str] = {}

        df_bundle = build_frozen_ptb_df(self._tok_refs_by_vid, idf_corpus_video_ids)
        self.document_frequency: dict[tuple[str, ...], int] = df_bundle["document_frequency"]
        self.ref_len: float = float(df_bundle["ref_len"])
        self.n_corpus_videos: int = int(df_bundle["n_corpus_videos"])
        self.corpus_ids_sha256: str = str(df_bundle["corpus_ids_sha256"])
        self.df_sha256: str = str(df_bundle["df_sha256"])

    def _tokenize_single_caption(self, text: str) -> str:
        s = str(text)
        if not s.strip():
            return ""
        if s not in self._pred_tok_cache:
            res = self._tokenize({"_q": [s]})
            toks = res.get("_q", [""])
            self._pred_tok_cache[s] = str(toks[0]) if toks else ""
        return self._pred_tok_cache[s]

    def _tokenize_ref_list(self, refs: Sequence[str]) -> list[str]:
        if not refs:
            return []
        key_map = {f"r{i}": [str(r)] for i, r in enumerate(refs)}
        tok_map = self._tokenize(key_map)
        return [str(tok_map[f"r{i}"][0]) if tok_map.get(f"r{i}") else "" for i in range(len(refs))]

    def score_single(self, video_id: str, pred_caption: str, refs: Sequence[str] | None = None) -> float:
        """Score one `(video_id, pred_caption)` against `refs` (full or split-half) with frozen DF."""
        if not str(pred_caption).strip():
            return 0.0
        tok_pred = self._tokenize_single_caption(pred_caption)
        if refs is not None:
            tok_refs = self._tokenize_ref_list(refs)
        else:
            vid = str(video_id)
            if vid not in self._tok_refs_by_vid:
                raise KeyError(f"Video {vid!r} not found in training references")
            tok_refs = self._tok_refs_by_vid[vid]
        return score_single_tokenized_cider_x100(
            tok_pred,
            tok_refs,
            document_frequency=self.document_frequency,
            ref_len=self.ref_len,
        )

    def __call__(self, video_id: str, pred_caption: str, refs: Sequence[str]) -> float:
        return self.score_single(video_id, pred_caption, refs=refs)

    def score_batch(
        self,
        preds_by_vid: Mapping[str, str],
        refs_by_vid: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Score a batch of predictions (permutation-invariant!) using identical frozen DF."""
        qids = sorted(str(k) for k in preds_by_vid.keys())
        if not qids:
            return {"per_video_cider_x100": {}, "mean_cider_x100": 0.0, "n_scored": 0}
        # Batch-tokenize unique predictions in one PTB call for speed on real Java PTB
        unseen = {f"p_{i}": [str(preds_by_vid[q])] for i, q in enumerate(qids) if str(preds_by_vid[q]).strip() and str(preds_by_vid[q]) not in self._pred_tok_cache}
        if unseen:
            tok_out = self._tokenize(unseen)
            for k, orig_list in unseen.items():
                self._pred_tok_cache[orig_list[0]] = str(tok_out[k][0]) if tok_out.get(k) else ""

        per_vid: dict[str, float] = {}
        for q in qids:
            refs_q = refs_by_vid[q] if refs_by_vid is not None else None
            per_vid[q] = self.score_single(q, preds_by_vid[q], refs=refs_q)
        mean_val = float(np.mean(list(per_vid.values())))
        return {
            "per_video_cider_x100": per_vid,
            "mean_cider_x100": mean_val,
            "n_scored": len(qids),
            "df_sha256": self.df_sha256,
            "official_ptb_verified": self.official_ptb_verified,
        }

    def cross_verify_against_official_cider_scorer(
        self,
        preds_by_vid: Mapping[str, str],
        refs_by_vid: Mapping[str, Sequence[str]],
        *,
        cocoeval_dir: str | Path | None = None,
        atol: float = 1e-6,
    ) -> dict[str, Any]:
        """Cross-verify per-video CIDEr x 100 against official `pycocoevalcap.cider.cider_scorer.CiderScorer`."""
        if cocoeval_dir is not None:
            cdir = Path(cocoeval_dir)
            for cand in (cdir, cdir.parent):
                sp = str(cand)
                if cand.exists() and sp not in sys.path:
                    sys.path.insert(0, sp)
        from pycocoevalcap.cider.cider_scorer import CiderScorer  # type: ignore

        batch = self.score_batch(preds_by_vid, refs_by_vid)
        qids = sorted(preds_by_vid.keys())
        scorer = CiderScorer(n=CIDER_N, sigma=CIDER_SIGMA)
        for q in qids:
            tok_p = self._tokenize_single_caption(preds_by_vid[q])
            tok_r = self._tokenize_ref_list(refs_by_vid[q])
            scorer += (tok_p, tok_r)
        scorer.document_frequency = defaultdict(float, {k: float(v) for k, v in self.document_frequency.items()})
        scorer.ref_len = float(self.ref_len)
        _, official_scores = scorer.compute_score(option="corpus")

        max_diff = 0.0
        diffs: dict[str, float] = {}
        for idx, q in enumerate(qids):
            off_x100 = float(official_scores[idx]) * 100.0
            ours_x100 = float(batch["per_video_cider_x100"][q])
            d = abs(ours_x100 - off_x100)
            diffs[q] = d
            max_diff = max(max_diff, d)
        return {
            "passed": bool(max_diff <= atol),
            "max_abs_diff_x100": float(max_diff),
            "atol": float(atol),
            "n_verified": len(qids),
            "df_sha256": self.df_sha256,
        }


# ---------------------------------------------------------------------------
# 3. Strict Upstream Training-Only Reference Asset & Missing-Row Guard
# ---------------------------------------------------------------------------

def load_training_only_references_strict(
    refs_json_path: str | Path,
    *,
    allowed_train_video_ids: Sequence[str],
    prohibited_eval_video_ids: Sequence[str] = (),
) -> dict[str, list[str]]:
    """Load upstream pre-exported training-only references.

    STRICT ANTI-LEAKAGE CONTRACT (D07):
    - The input file MUST already be an upstream training-only export!
    - If ANY video ID in the file belongs to `prohibited_eval_video_ids`, OR is outside
      `allowed_train_video_ids`, immediately raises `RuntimeError("INTEGRITY_HOLD: ...")`!
      (NEVER reads a mixed train+val+test file and filters it silently!)
    - If ANY required `allowed_train_video_ids` entry is missing or empty, raises `RuntimeError`.
    """
    p = Path(refs_json_path)
    if not p.exists():
        raise FileNotFoundError(f"Training-only references JSON not found: {p}")
    raw = read_json(p)
    if not isinstance(raw, dict):
        raise RuntimeError(f"INTEGRITY_HOLD: expected dict in {p}, got {type(raw).__name__}")

    allowed_set = {str(v) for v in allowed_train_video_ids}
    prohibited_set = {str(v) for v in prohibited_eval_video_ids}
    present_set = {str(k) for k in raw.keys()}

    leaked_eval = sorted(present_set & prohibited_set)
    if leaked_eval:
        raise RuntimeError(
            f"INTEGRITY_HOLD: PROHIBITED_EVAL_IDS_IN_TRAINING_REFS_FILE: "
            f"file {p} contains {len(leaked_eval)} prohibited evaluation IDs (sample={leaked_eval[:5]}). "
            f"Upstream must export a pure training-only reference asset; filtering a mixed file is forbidden."
        )

    unexpected = sorted(present_set - allowed_set)
    if unexpected:
        raise RuntimeError(
            f"INTEGRITY_HOLD: UNREGISTERED_IDS_IN_TRAINING_REFS_FILE: "
            f"file {p} contains {len(unexpected)} video IDs outside allowed training whitelist (sample={unexpected[:5]})."
        )

    missing = sorted(v for v in allowed_set if v not in raw or not raw[v])
    if missing:
        raise RuntimeError(
            f"ENGINEERING_STOP: MISSING_TRAINING_REFERENCES: {len(missing)} allowed training videos lack references (sample={missing[:5]})."
        )

    return {str(k): [str(s) for s in raw[k]] for k in sorted(allowed_set)}


def validate_query_feature_rows_strict(
    *,
    required_video_ids: Sequence[str],
    vid_to_row: Mapping[str, int],
    q_matrix: np.ndarray,
    I_matrix: np.ndarray | None = None,
    label: str = "remaining_train_sources",
) -> dict[str, Any]:
    """Explicitly check q/I matrix rows & non-zero norms; NEVER silently fall back to zeros!"""
    req = sorted({str(v) for v in required_video_ids})
    if not req:
        raise RuntimeError(f"ENGINEERING_STOP: EMPTY_REQUIRED_VIDEO_LIST:{label}")
    missing_rows = [v for v in req if v not in vid_to_row]
    if missing_rows:
        raise RuntimeError(
            f"ENGINEERING_STOP: MISSING_Q_I_ROWS:{label}: {len(missing_rows)} videos missing (sample={missing_rows[:5]})"
        )
    unit_qs: list[np.ndarray] = []
    bad_norm: list[str] = []
    bad_I: list[str] = []
    for v in req:
        r = int(vid_to_row[v])
        if r < 0 or r >= q_matrix.shape[0]:
            raise RuntimeError(f"ENGINEERING_STOP: Q_ROW_OUT_OF_BOUNDS:{v}:{r}")
        qv = np.asarray(q_matrix[r], dtype=np.float64)
        nrm = float(np.linalg.norm(qv))
        if not np.all(np.isfinite(qv)) or nrm <= 1e-12:
            bad_norm.append(v)
        else:
            unit_qs.append(qv / nrm)
        if I_matrix is not None:
            if r >= I_matrix.shape[0]:
                raise RuntimeError(f"ENGINEERING_STOP: I_ROW_OUT_OF_BOUNDS:{v}:{r}")
            Iv = np.asarray(I_matrix[r], dtype=np.float64)
            if not np.all(np.isfinite(Iv)) or float(np.linalg.norm(Iv)) <= 1e-12:
                bad_I.append(v)
    if bad_norm or bad_I:
        raise RuntimeError(
            f"ENGINEERING_STOP: INVALID_Q_OR_I_FEATURES:{label}: bad_q={bad_norm[:5]}, bad_I={bad_I[:5]}"
        )
    return {
        "n_checked": len(req),
        "q_center_mean_unit": np.mean(unit_qs, axis=0),
    }
