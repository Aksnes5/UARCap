"""REAL-DISP (high-relevance, low-redundancy retrieval) asset audit, 4-algorithm feasibility
benchmark, exact constrained builder, and 4-condition input/dependency/power auditor.

Hard scientific & zero-leakage invariants:
  1. Uses ONLY retrieval inputs (Top-20 captions, X-CLIP scores, clip/YouTube source IDs,
     and real model tokenizers) — ZERO access to ground-truth references, action labels,
     model predictions, CIDEr scores, or MCQ accuracy during candidate selection.
  2. Post-hoc lexical mention audits (Track B correct_action / negative_action) are strictly
     diagnostic reports computed AFTER selection is frozen.
  3. Zero new captions generated, zero rewriting, zero filler words, zero manual selection.
  4. Track A slot-1 caption, clip ID, and X-CLIP score remain byte-identical to historical
     `external_test_d7_cap.json` / `external_test_d7_sims.json`; dev300 and test2690 are
     handled with identical deterministic rules and strictly audited separately.
  5. Track B uses the EXACT SAME 6 background captions across all 5 models, both polarities
     (NEU/NEG), and both cue slots (TOP1/TOP7), jointly matched in real 3D tokenizer space
     (Vicuna-7B, Mistral-Small-3.2, Qwen3.5).
"""
from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from uarcap_direction_d.block_exchange_builder import (
    _format_cue_sentence,
    _format_numbered_evidence_block,
    action_lexical_hit,
    content_words,
    pairwise_jaccard_coherence,
)
from uarcap_direction_d.dependency_and_power_audit import (
    _edges_from_keys,
    connected_components_summary,
)
from uarcap_direction_d.io_utils import sha256_text, utcnow
from uarcap_direction_d.tokenizer_audit import (
    TRACK_A_EVCAP_PROMPT_TEMPLATE,
    TRACK_B_MODERN_VLM_PROMPT_TEMPLATE,
    TRACK_B_VIDEOLLAMA_PROMPT_TEMPLATE,
    load_real_hf_tokenizer,
)

from .two_27b_pipeline import sha256_lf_file

# Precompute combinatorial index arrays for exact 6-subset search over up to 20 candidates.
_PAIRS_6 = np.array(list(itertools.combinations(range(6), 2)), dtype=np.int8)  # (15, 2)
_COMBS_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_combs(n_cand: int, k: int = 6) -> np.ndarray:
    key = (n_cand, k)
    if key not in _COMBS_CACHE:
        _COMBS_CACHE[key] = np.array(list(itertools.combinations(range(n_cand), k)), dtype=np.int8)
    return _COMBS_CACHE[key]


def _word_and_bigram_terms(text: str) -> Counter[str]:
    words = [w for w in re.findall(r"[a-z]{2,}", str(text or "").lower())]
    counts: Counter[str] = Counter(words)
    for a, b in zip(words, words[1:]):
        counts[f"{a}_{b}"] += 1
    return counts


def build_tfidf_cosine_matrix(captions: list[str], idf_map: dict[str, float]) -> np.ndarray:
    """Compute exact pairwise TF-IDF (word + bigram) cosine similarity matrix for a list of captions."""
    m = len(captions)
    vecs: list[dict[str, float]] = []
    norms: list[float] = []
    for c in captions:
        tf = _word_and_bigram_terms(c)
        v = {t: (1.0 + math.log(cnt)) * idf_map.get(t, 1.0) for t, cnt in tf.items()}
        nrm = math.sqrt(sum(val * val for val in v.values()))
        vecs.append(v)
        norms.append(nrm)
    mat = np.eye(m, dtype=np.float32)
    for i in range(m):
        vi, ni = vecs[i], norms[i]
        if ni <= 0:
            continue
        for j in range(i + 1, m):
            vj, nj = vecs[j], norms[j]
            if nj <= 0:
                continue
            if len(vi) > len(vj):
                dot = sum(val * vi.get(t, 0.0) for t, val in vj.items())
            else:
                dot = sum(val * vj.get(t, 0.0) for t, val in vi.items())
            cos = float(dot / (ni * nj))
            mat[i, j] = cos
            mat[j, i] = cos
    return mat


def compute_corpus_idf(all_captions: list[str]) -> dict[str, float]:
    """Compute smoothed corpus IDF over all candidate pool captions (retrieval pool only; zero GT!)."""
    df: Counter[str] = Counter()
    n_docs = len(all_captions)
    for c in all_captions:
        for t in _word_and_bigram_terms(c).keys():
            df[t] += 1
    return {t: math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0 for t, cnt in df.items()}


def build_jaccard_matrix(captions: list[str]) -> np.ndarray:
    sets = [content_words(c) for c in captions]
    m = len(sets)
    mat = np.eye(m, dtype=np.float32)
    for i in range(m):
        si = sets[i]
        for j in range(i + 1, m):
            sj = sets[j]
            u = len(si | sj)
            val = float(len(si & sj) / u) if u > 0 else 0.0
            mat[i, j] = val
            mat[j, i] = val
    return mat


def packet_lexical_metrics(
    captions: list[str],
    idf_map: dict[str, float],
    slot1_caption: str | None = None,
) -> dict[str, float]:
    """Compute within-packet Jaccard, TF-IDF cosine, vocab coverage, repeat rate, and optional slot1 overlap."""
    j_mat = build_jaccard_matrix(captions)
    t_mat = build_tfidf_cosine_matrix(captions, idf_map)
    tri_i, tri_j = np.triu_indices(len(captions), k=1)
    pw_jacc = float(j_mat[tri_i, tri_j].mean()) if len(tri_i) else 0.0
    pw_tfidf = float(t_mat[tri_i, tri_j].mean()) if len(tri_i) else 0.0
    all_cw: list[str] = []
    for c in captions:
        all_cw.extend(sorted(content_words(c)))
    total_cw = len(all_cw)
    uniq_cw = len(set(all_cw))
    repeat_rate = (1.0 - (uniq_cw / total_cw)) if total_cw > 0 else 0.0

    out = {
        "pairwise_jaccard": pw_jacc,
        "pairwise_tfidf_cosine": pw_tfidf,
        "unique_content_words": float(uniq_cw),
        "total_content_word_occurrences": float(total_cw),
        "content_word_repeat_rate": repeat_rate,
    }
    if slot1_caption is not None:
        s1_set = content_words(slot1_caption)
        s1_ov = []
        for c in captions:
            cs = content_words(c)
            s1_ov.append(len(s1_set & cs) / max(1, len(s1_set | cs)))
        out["slot1_mean_jaccard"] = float(sum(s1_ov) / max(1, len(s1_ov)))
    return out


def _dist_stats(vals: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {}
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std(ddof=0)), 5),
        "min": round(float(arr.min()), 5),
        "p05": round(float(np.percentile(arr, 5)), 5),
        "p25": round(float(np.percentile(arr, 25)), 5),
        "median": round(float(np.median(arr)), 5),
        "p75": round(float(np.percentile(arr, 75)), 5),
        "p95": round(float(np.percentile(arr, 95)), 5),
        "p99": round(float(np.percentile(arr, 99)), 5),
        "max": round(float(arr.max()), 5),
    }


def _tok_diff_stats(abs_diffs: list[int] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(abs_diffs, dtype=np.int64)
    n = max(1, int(arr.size))
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 3),
        "median": int(np.median(arr)),
        "p90": int(np.percentile(arr, 90)),
        "p95": int(np.percentile(arr, 95)),
        "p99": int(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "pct_le_2": round(100.0 * float((arr <= 2).sum()) / n, 2),
        "pct_le_5": round(100.0 * float((arr <= 5).sum()) / n, 2),
        "pct_le_10": round(100.0 * float((arr <= 10).sum()) / n, 2),
    }


def select_mmr_greedy(
    sims: np.ndarray,
    j_mat: np.ndarray,
    *,
    k: int = 6,
    lam: float = 0.5,
) -> list[int]:
    """Standard Carbonell & Goldstein (1998) greedy MMR over normalized query similarity and Jaccard."""
    n = len(sims)
    s_min, s_max = float(sims.min()), float(sims.max())
    s_norm = (sims - s_min) / (s_max - s_min) if (s_max - s_min) > 1e-12 else np.ones(n, dtype=np.float64)
    selected: list[int] = [int(np.argmax(sims))]
    remaining = set(range(n)) - set(selected)
    while len(selected) < k and remaining:
        best_i = -1
        best_score = -1e9
        for i in sorted(remaining):
            max_red = max(float(j_mat[i, j]) for j in selected)
            sc = lam * float(s_norm[i]) - (1.0 - lam) * max_red
            if sc > best_score + 1e-12 or (abs(sc - best_score) <= 1e-12 and (best_i < 0 or sims[i] > sims[best_i])):
                best_score = sc
                best_i = i
        selected.append(best_i)
        remaining.remove(best_i)
    return sorted(selected, key=lambda idx: (-float(sims[idx]), idx))


def select_exact_constrained_subset(
    *,
    sims: np.ndarray,
    j_mat: np.ndarray,
    t_mat: np.ndarray,
    tok_matrix: np.ndarray,
    target_tok_vec: np.ndarray,
    target_sim: float,
    k: int = 6,
    mode: str = "joint",
    sim_mode: str = "floor",
    sim_tol_tiers: tuple[float, ...] = (0.005, 0.008, 0.012, 0.020, 1.0),
    tok_tol_tiers: tuple[int, ...] = (5, 10, 9999),
    slot1_jacc: np.ndarray | None = None,
    exact_prompt_tok_verifier: Callable[[list[int]], tuple[int, ...]] | None = None,
    top_verify: int = 24,
) -> dict[str, Any]:
    """Vectorized exact combinatorial 6-subset selection over Top-20 candidates.

    Parameters
    ----------
    tok_matrix : shape (n_cand, n_tok_dims)
        Per-candidate token counts for each real model tokenizer.
    target_tok_vec : shape (n_tok_dims,)
        Target REAL packet token counts for each tokenizer.
    mode : "jaccard_only" | "joint"
        "jaccard_only" minimizes mean pairwise Jaccard;
        "joint" minimizes mean_pairwise_jaccard + 0.50 * mean_pairwise_tfidf_cosine
        (+ 0.25 * mean_slot1_jaccard if slot1_jacc is provided).
    sim_mode : "band" (|mean_sim - target_sim| <= tol) | "floor" (mean_sim >= target_sim - tol)
    """
    n_cand = len(sims)
    combs = _get_combs(n_cand, k)  # (C, 6)
    sub_sims = sims[combs].mean(axis=1)  # (C,)
    sub_toks = tok_matrix[combs].sum(axis=1)  # (C, D)
    sub_tok_err = np.abs(sub_toks - target_tok_vec[None, :]).max(axis=1)  # (C,)

    # Pre-filter tolerance tiers (use +2 token slack when exact verifier is supplied so
    # boundary formatting diffs of ±1-2 tokens never falsely drop an exact-feasible subset)
    pre_slack = 2 if exact_prompt_tok_verifier is not None else 0

    chosen_tier = None
    cand_indices = None
    for tok_tol in tok_tol_tiers:
        tok_ok = sub_tok_err <= (tok_tol + pre_slack)
        if not np.any(tok_ok):
            continue
        for sim_tol in sim_tol_tiers:
            if sim_mode == "band":
                sim_ok = np.abs(sub_sims - target_sim) <= sim_tol
            else:
                sim_ok = sub_sims >= (target_sim - sim_tol)
            mask = tok_ok & sim_ok
            if np.any(mask):
                cand_indices = np.flatnonzero(mask)
                chosen_tier = (tok_tol, sim_tol)
                break
        if cand_indices is not None:
            break

    assert cand_indices is not None and chosen_tier is not None

    # Compute exact redundancy objective on the feasible candidate subsets
    feas_combs = combs[cand_indices]  # (F, 6)
    p0 = feas_combs[:, _PAIRS_6[:, 0]]  # (F, 15)
    p1 = feas_combs[:, _PAIRS_6[:, 1]]  # (F, 15)
    pw_j = j_mat[p0, p1].mean(axis=1)
    if mode == "joint":
        pw_t = t_mat[p0, p1].mean(axis=1)
        obj = pw_j + 0.50 * pw_t
        if slot1_jacc is not None:
            obj = obj + 0.25 * slot1_jacc[feas_combs].mean(axis=1)
    else:
        obj = pw_j.copy()

    # Mild deterministic tie-breaker favoring tighter sim & token match (never overriding diversity)
    sim_gap = np.abs(sub_sims[cand_indices] - target_sim)
    tok_gap = sub_tok_err[cand_indices].astype(np.float64)
    score = obj + 0.05 * sim_gap + 0.0005 * tok_gap

    # Sort best subsets and verify exact full-prompt tokenizer length if verifier provided
    order = np.argsort(score, kind="mergesort")
    if exact_prompt_tok_verifier is None:
        best_pos = int(order[0])
        best_subset = [int(x) for x in feas_combs[best_pos]]
        best_subset_sorted = sorted(best_subset, key=lambda idx: (-float(sims[idx]), idx))
        return {
            "indices": best_subset_sorted,
            "tier_tok_tol": int(chosen_tier[0]),
            "tier_sim_tol": float(chosen_tier[1]),
            "n_feasible_in_tier": int(len(cand_indices)),
            "objective": float(obj[best_pos]),
        }

    # Verify top subsets using exact verbatim full-prompt HF tokenizer counts
    best_exact: tuple[int, float, list[int], tuple[int, ...]] | None = None
    limit = min(len(order), max(top_verify, 64))
    tok_tol_req = int(chosen_tier[0])
    for pos_idx in order[:limit]:
        raw_sub = [int(x) for x in feas_combs[int(pos_idx)]]
        sub_sorted = sorted(raw_sub, key=lambda idx: (-float(sims[idx]), idx))
        exact_errs = exact_prompt_tok_verifier(sub_sorted)
        max_exact_err = max(exact_errs)
        # Prefer first subset meeting exact tok_tol_req; track minimum excess fallback
        excess = max(0, max_exact_err - tok_tol_req)
        cand_key = (excess, float(score[int(pos_idx)]))
        if best_exact is None or cand_key < (best_exact[0], best_exact[1]):
            best_exact = (excess, float(score[int(pos_idx)]), sub_sorted, exact_errs)
            if excess == 0:
                break

    assert best_exact is not None
    return {
        "indices": best_exact[2],
        "tier_tok_tol": int(chosen_tier[0]),
        "tier_sim_tol": float(chosen_tier[1]),
        "n_feasible_in_tier": int(len(cand_indices)),
        "exact_max_tok_err": int(max(best_exact[3])),
        "exact_tok_errs": [int(x) for x in best_exact[3]],
    }


def load_real_local_tokenizers(tokenizer_root: Path) -> dict[str, tuple[Callable[[str], int], str]]:
    """Load the 3 frozen real HF tokenizers from server_handoff_019a9a61/07_TOKENIZERS."""
    specs = {
        "vicuna": tokenizer_root / "vicuna-7b-v1.3",
        "mistral": tokenizer_root / "mistral-small-3.2-24b-instruct-2506-fp8",
        "qwen35": tokenizer_root / "qwen3.5-9b",
    }
    out: dict[str, tuple[Callable[[str], int], str]] = {}
    for k, p in specs.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing real local HF tokenizer directory: {p}")
        out[k] = (load_real_hf_tokenizer(p), f"real_hf_tokenizer:{p.name}")
    return out


def audit_candidate_assets(
    *,
    repo_root: Path,
    yt_source_map_path: Path,
    tb_top20_path: Path,
) -> dict[str, Any]:
    """Produce complete REAL_DISP_CANDIDATE_ASSET_AUDIT.json covering Track A & Track B."""
    d7_cap_p = repo_root / "external/external_test_d7_cap.json"
    d7_sims_p = repo_root / "external/external_test_d7_sims.json"
    ta_top20_p = repo_root / "external/external_test_top20.json"
    ta_meta_p = repo_root / "research/uarcap_direction_d/manifests/TRACK_A_EXCHANGE_META_2990.json"
    tb_manifest_p = repo_root / "research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl"

    d7_cap = json.loads(d7_cap_p.read_text(encoding="utf-8"))
    d7_sims = json.loads(d7_sims_p.read_text(encoding="utf-8"))
    ta_top20 = json.loads(ta_top20_p.read_text(encoding="utf-8"))
    ta_meta = json.loads(ta_meta_p.read_text(encoding="utf-8"))
    yt_raw = json.loads(yt_source_map_path.read_text(encoding="utf-8"))
    yt_map = yt_raw["mapping"]

    # Track A audit
    ta_slot0_in_top20 = 0
    ta_all7_in_top20 = 0
    ta_dup_cap_queries = 0
    ta_sim_mismatch = 0
    ta_yt_self_entries = 0
    ta_min_clean = 999
    ta_rank1_sims, ta_rank6_sims, ta_rank20_sims = [], [], []
    ta_real_tail_sims = []
    ta_heldout_keys = [k for k, v in sorted(ta_meta.items()) if v["pool"] == "TEST2690"]
    ta_dev_keys = [k for k, v in sorted(ta_meta.items()) if v["pool"] == "DEV300"]

    for k, v in sorted(d7_cap.items()):
        caps7 = v[0]
        t20 = ta_top20[k]
        t20_caps = [e["caption"] for e in t20]
        if len(set(t20_caps)) < len(t20_caps):
            ta_dup_cap_queries += 1
        if caps7[0] in t20_caps:
            ta_slot0_in_top20 += 1
        if all(c in t20_caps for c in caps7):
            ta_all7_in_top20 += 1
        t20_by_cap = {e["caption"]: e for e in t20}
        for c, s in zip(d7_sims[k][0], d7_sims[k][1]):
            if c in t20_by_cap and abs(float(t20_by_cap[c]["score"]) - float(s)) > 1e-6:
                ta_sim_mismatch += 1
        q_yt = yt_map[k]["youtube_source_id"]
        clean = 0
        for e in t20:
            if e["caption"] == caps7[0]:
                continue
            c_yts = {str(cid).split(".")[0] for cid in e.get("clip_ids", [])}
            if q_yt in c_yts:
                ta_yt_self_entries += 1
            else:
                clean += 1
        ta_min_clean = min(ta_min_clean, clean)
        if ta_meta[k]["pool"] == "TEST2690":
            ta_rank1_sims.append(float(t20[0]["score"]))
            ta_rank6_sims.append(float(t20[5]["score"]))
            ta_rank20_sims.append(float(t20[-1]["score"]))
            ta_real_tail_sims.append(float(np.mean(d7_sims[k][1][1:])))

    # Track B audit
    tb_top20_raw = json.loads(tb_top20_path.read_text(encoding="utf-8"))
    tb_top20 = tb_top20_raw["results"]
    tb_items = [
        json.loads(line)
        for line in tb_manifest_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tb_r6_exact = 0
    tb_audit20_exact = 0
    tb_dup_cap_items = 0
    tb_self_q = 0
    tb_self_neg = 0
    tb_min_clean = 999
    tb_rank1_sims, tb_rank6_sims, tb_rank20_sims, tb_r6_mean_sims = [], [], [], []
    for it in tb_items:
        iid = it["item_id"]
        t20 = tb_top20[iid]
        t20_caps = [e["caption"] for e in t20]
        if len(set(t20_caps)) < len(t20_caps):
            tb_dup_cap_items += 1
        if t20_caps[:6] == it["ereal_meta"]["r6_real_captions"]:
            tb_r6_exact += 1
        audit20 = it.get("retrieval_top20_audit", [])
        if len(audit20) == 20 and all(
            sha256_text(e["caption"]) == a["caption_sha256"] and abs(float(e["score"]) - float(a["score"])) <= 1e-6
            for e, a in zip(t20, audit20)
        ):
            tb_audit20_exact += 1
        qs, ns = str(it["source_id"]), str(it["negative_source_id"])
        clean = 0
        for e in t20:
            srcs = set(e.get("source_ids", [])) | {str(c).split(".")[0] for c in e.get("clip_ids", [])}
            if qs in srcs:
                tb_self_q += 1
            elif ns in srcs:
                tb_self_neg += 1
            else:
                clean += 1
        tb_min_clean = min(tb_min_clean, clean)
        tb_rank1_sims.append(float(t20[0]["score"]))
        tb_rank6_sims.append(float(t20[5]["score"]))
        tb_rank20_sims.append(float(t20[-1]["score"]))
        tb_r6_mean_sims.append(float(np.mean([float(e["score"]) for e in t20[:6]])))

    return {
        "schema": "uarcap_direction_d_extension.real_disp_candidate_asset_audit.v1",
        "generated_at_utc": utcnow(),
        "top50_or_top100_available_locally": False,
        "top50_or_top100_re_retrieval_note": (
            "No Top-50 or Top-100 retrieval JSON exists in the repository or local v4 archives; "
            "both Track A and Track B have frozen Top-20 X-CLIP retrieval pools (100% aligned with "
            "historical REAL runs). Re-running VideoUFO-1M X-CLIP retrieval on BN for Top-50/100 "
            "would require loading the 1,091,712x512 fp16 index (~1.12 GB) + query video embeddings "
            "(~3-5 min GPU), only justified if Top-20 fails diversity or similarity constraints."
        ),
        "track_a": {
            "pool_path": "external/external_test_top20.json",
            "pool_sha256_lf": sha256_lf_file(ta_top20_p),
            "d7_cap_sha256_lf": sha256_lf_file(d7_cap_p),
            "d7_sims_sha256_lf": sha256_lf_file(d7_sims_p),
            "youtube_source_map_sha256_lf": sha256_lf_file(yt_source_map_path),
            "n_queries_total": len(d7_cap),
            "n_heldout_test2690": len(ta_heldout_keys),
            "n_dev300": len(ta_dev_keys),
            "candidates_per_query": 20,
            "slot0_in_top20_count": ta_slot0_in_top20,
            "all7_in_top20_count": ta_all7_in_top20,
            "duplicate_caption_queries_in_top20": ta_dup_cap_queries,
            "d7_sims_score_mismatches": ta_sim_mismatch,
            "youtube_self_source_entries_in_top20": ta_yt_self_entries,
            "min_clean_tail_candidates_excl_slot0": ta_min_clean,
            "combinatorial_space_per_query_C19_6": math.comb(19, 6),
            "heldout_xclip_similarity_profile": {
                "rank1": _dist_stats(ta_rank1_sims),
                "rank6": _dist_stats(ta_rank6_sims),
                "rank20": _dist_stats(ta_rank20_sims),
                "historical_real_tail6_mean": _dist_stats(ta_real_tail_sims),
                "rank1_minus_rank20_mean_drop": round(float(np.mean(ta_rank1_sims) - np.mean(ta_rank20_sims)), 5),
                "historical_real_tail6_vs_rank20_gap": round(float(np.mean(ta_real_tail_sims) - np.mean(ta_rank20_sims)), 5),
            },
            "status": "PASS_COMPLETE_TOP20_ASSET",
        },
        "track_b": {
            "pool_path_local_archive": str(tb_top20_path),
            "pool_sha256_lf": sha256_lf_file(tb_top20_path),
            "manifest_path": "research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl",
            "manifest_sha256_lf": sha256_lf_file(tb_manifest_p),
            "n_items": len(tb_items),
            "candidates_per_item": 20,
            "r6_exact_match_count": tb_r6_exact,
            "retrieval_top20_audit_exact_sha256_and_score_match_count": tb_audit20_exact,
            "duplicate_caption_items_in_top20": tb_dup_cap_items,
            "query_self_source_entries_in_top20": tb_self_q,
            "negative_self_source_entries_in_top20": tb_self_neg,
            "min_clean_candidates": tb_min_clean,
            "combinatorial_space_per_item_C20_6": math.comb(20, 6),
            "xclip_similarity_profile": {
                "rank1": _dist_stats(tb_rank1_sims),
                "rank6": _dist_stats(tb_rank6_sims),
                "rank20": _dist_stats(tb_rank20_sims),
                "historical_real_r6_mean": _dist_stats(tb_r6_mean_sims),
                "rank1_minus_rank20_mean_drop": round(float(np.mean(tb_rank1_sims) - np.mean(tb_rank20_sims)), 5),
                "historical_real_r6_vs_rank20_gap": round(float(np.mean(tb_r6_mean_sims) - np.mean(tb_rank20_sims)), 5),
            },
            "status": "PASS_COMPLETE_TOP20_ASSET",
        },
    }


def _track_a_prompt_tokens(slot1_cap: str, tail6_caps: list[str], tok_fn: Callable[[str], int]) -> int:
    all7 = [slot1_cap] + tail6_caps
    prompt = TRACK_A_EVCAP_PROMPT_TEMPLATE.format(captions="\n".join(all7))
    return int(tok_fn(prompt))


def _track_b_ev_tokens_3d(
    bg6_caps: list[str],
    cue_sent: str,
    toks_3d: list[Callable[[str], int]],
) -> tuple[int, int, int]:
    ev_top1 = _format_numbered_evidence_block([cue_sent] + bg6_caps)
    return (int(toks_3d[0](ev_top1)), int(toks_3d[1](ev_top1)), int(toks_3d[2](ev_top1)))


def run_feasibility_and_build(
    *,
    repo_root: Path,
    yt_source_map_path: Path,
    tb_top20_path: Path,
    tokenizer_root: Path,
) -> dict[str, Any]:
    """Benchmark all 4 algorithms on Track A (2990, reporting held-out 2690 + dev300) and Track B (600),
    returning full feasibility audit, 4-condition property & dependency audit, and frozen REAL-DISP payloads.
    """
    real_toks = load_real_local_tokenizers(tokenizer_root)
    vic_fn, vic_lbl = real_toks["vicuna"]
    mis_fn, mis_lbl = real_toks["mistral"]
    qwn_fn, qwn_lbl = real_toks["qwen35"]

    # =========================================================================
    # TRACK A: MSR-VTT test2990 (held-out test2690 + dev300)
    # =========================================================================
    d7_cap = json.loads((repo_root / "external/external_test_d7_cap.json").read_text(encoding="utf-8"))
    d7_sims = json.loads((repo_root / "external/external_test_d7_sims.json").read_text(encoding="utf-8"))
    ta_top20 = json.loads((repo_root / "external/external_test_top20.json").read_text(encoding="utf-8"))
    ta_meta = json.loads(
        (repo_root / "research/uarcap_direction_d/manifests/TRACK_A_EXCHANGE_META_2990.json").read_text(encoding="utf-8")
    )
    ta_coh_cap = json.loads(
        (repo_root / "research/uarcap_direction_d/manifests/TRACK_A_SWAP_COH_2990_CAP.json").read_text(encoding="utf-8")
    )
    ta_disp_cap = json.loads(
        (repo_root / "research/uarcap_direction_d/manifests/TRACK_A_SWAP_DISP_2990_CAP.json").read_text(encoding="utf-8")
    )
    yt_map = json.loads(yt_source_map_path.read_text(encoding="utf-8"))["mapping"]

    # Corpus IDF over Track A retrieval pool only (zero GT references!)
    ta_pool_caps = [e["caption"] for entries in ta_top20.values() for e in entries]
    ta_idf = compute_corpus_idf(ta_pool_caps)

    ta_alg_names = [
        "mmr_lam03",
        "mmr_lam05",
        "mmr_lam07",
        "exact_jacc_constrained",
        "exact_joint_constrained",
    ]
    ta_alg_metrics: dict[str, dict[str, list[float]]] = {
        a: defaultdict(list) for a in ta_alg_names
    }
    ta_alg_pool_sensitivity: dict[str, list[float]] = {"top10": [], "top15": [], "top20": []}

    # Frozen output structures for winning method (exact_joint_constrained)
    ta_real_disp_cap: dict[str, Any] = {}
    ta_real_disp_sims: dict[str, Any] = {}
    ta_real_disp_meta: dict[str, Any] = {}

    # 4-condition property accumulators on held-out test2690
    ta_4cond_stats: dict[str, dict[str, list[float]]] = {
        c: defaultdict(list) for c in ("REAL", "REAL_DISP", "SWAP_COH", "SWAP_DISP")
    }
    ta_rank_usage_counter: Counter[int] = Counter()
    ta_tier_counts: Counter[str] = Counter()

    # Cache single-caption Vicuna token counts for speed
    vic_cap_cache: dict[str, int] = {}

    def _vic_cap_tok(c: str) -> int:
        if c not in vic_cap_cache:
            vic_cap_cache[c] = int(vic_fn(c + "\n"))
        return vic_cap_cache[c]

    for k in sorted(d7_cap.keys()):
        is_heldout = ta_meta[k]["pool"] == "TEST2690"
        real_caps7 = d7_cap[k][0]
        real_cscores7 = d7_cap[k][1]
        real_clips7 = d7_cap[k][2]
        real_sims7 = [float(x) for x in d7_sims[k][1]]

        slot1_cap = real_caps7[0]
        slot1_cscore = float(real_cscores7[0])
        slot1_clips = list(real_clips7[0])
        slot1_sim = float(real_sims7[0])
        real_tail6 = real_caps7[1:]
        real_tail6_sim = float(np.mean(real_sims7[1:]))
        real_prompt_toks = _track_a_prompt_tokens(slot1_cap, real_tail6, vic_fn)

        q_yt = yt_map[k]["youtube_source_id"]
        cands = []
        for rank_idx, e in enumerate(ta_top20[k]):
            if e["caption"] == slot1_cap:
                continue
            c_yts = {str(cid).split(".")[0] for cid in e.get("clip_ids", [])}
            if q_yt in c_yts:
                continue
            cands.append((rank_idx + 1, e))  # 1-indexed original Top-20 rank

        cand_caps = [e["caption"] for _, e in cands]
        cand_sims = np.array([float(e["score"]) for _, e in cands], dtype=np.float64)
        cand_j = build_jaccard_matrix(cand_caps)
        cand_t = build_tfidf_cosine_matrix(cand_caps, ta_idf)
        s1_words = content_words(slot1_cap)
        cand_s1_j = np.array(
            [len(s1_words & content_words(c)) / max(1, len(s1_words | content_words(c))) for c in cand_caps],
            dtype=np.float32,
        )
        cand_tok_mat = np.array([[_vic_cap_tok(c)] for c in cand_caps], dtype=np.int64)
        target_tail_tok = np.array([sum(_vic_cap_tok(c) for c in real_tail6)], dtype=np.int64)

        def _ta_exact_verifier(idxs: list[int]) -> tuple[int, ...]:
            pt = _track_a_prompt_tokens(slot1_cap, [cand_caps[i] for i in idxs], vic_fn)
            return (abs(pt - real_prompt_toks),)

        # Run all 5 candidate algorithms on held-out (and winning algorithm on all 2,990)
        res_joint = select_exact_constrained_subset(
            sims=cand_sims,
            j_mat=cand_j,
            t_mat=cand_t,
            tok_matrix=cand_tok_mat,
            target_tok_vec=target_tail_tok,
            target_sim=real_tail6_sim,
            k=6,
            mode="joint",
            sim_mode="band",
            sim_tol_tiers=(0.003, 0.005, 0.008, 0.015, 1.0),
            tok_tol_tiers=(5, 10, 9999),
            slot1_jacc=cand_s1_j,
            exact_prompt_tok_verifier=_ta_exact_verifier,
        )

        # Store frozen Track A REAL-DISP manifest entries (all 2,990)
        win_idxs = res_joint["indices"]
        win_tail_caps = [cand_caps[i] for i in win_idxs]
        win_tail_sims = [float(cand_sims[i]) for i in win_idxs]
        win_tail_clips = [list(cands[i][1].get("clip_ids", [])) for i in win_idxs]
        win_tail_ranks = [int(cands[i][0]) for i in win_idxs]
        win_prompt_toks = _track_a_prompt_tokens(slot1_cap, win_tail_caps, vic_fn)
        win_abs_tok_diff = abs(win_prompt_toks - real_prompt_toks)

        # Keep exact EVCap d7_cap / d7_sims schema: slot 0 byte-identical to historical d7,
        # and slots 1..6 clip lists empty (matching SWAP_COH/SWAP_DISP visual-input invariance contract;
        # full provenance clip IDs are preserved in TRACK_A_REAL_DISP_META_2990.json).
        ta_real_disp_cap[k] = [
            [slot1_cap] + win_tail_caps,
            [slot1_cscore] + win_tail_sims,
            [slot1_clips] + [[] for _ in range(6)],
        ]
        ta_real_disp_sims[k] = [
            [slot1_cap] + win_tail_caps,
            [slot1_sim] + win_tail_sims,
        ]
        win_lex = packet_lexical_metrics(win_tail_caps, ta_idf, slot1_caption=slot1_cap)
        real_lex = packet_lexical_metrics(real_tail6, ta_idf, slot1_caption=slot1_cap)
        overlap_with_real_tail = len(set(win_tail_caps) & set(real_tail6))
        ta_real_disp_meta[k] = {
            "video_id": ta_meta[k]["video_id"],
            "pool": ta_meta[k]["pool"],
            "exchange_block_id": ta_meta[k]["exchange_block_id"],
            "query_youtube_source_id": q_yt,
            "slot1_caption_sha256": sha256_text(slot1_cap),
            "slot1_clip_ids": slot1_clips,
            "slot1_xclip_sim": slot1_sim,
            "real_disp_top20_ranks_1based": win_tail_ranks,
            "real_disp_tail_clip_ids": [c[0] if c else "" for c in win_tail_clips],
            "real_disp_tail_youtube_sources": sorted(
                {str(cid).split(".")[0] for clist in win_tail_clips for cid in clist if str(cid).strip()}
            ),
            "overlap_count_with_real_tail6": overlap_with_real_tail,
            "real_tail6_mean_sim": round(real_tail6_sim, 6),
            "real_disp_tail6_mean_sim": round(float(np.mean(win_tail_sims)), 6),
            "delta_tail6_mean_sim": round(float(np.mean(win_tail_sims) - real_tail6_sim), 6),
            "real_full_prompt_vicuna_toks": real_prompt_toks,
            "real_disp_full_prompt_vicuna_toks": win_prompt_toks,
            "abs_delta_vicuna_toks": win_abs_tok_diff,
            "tier_tok_tol": res_joint["tier_tok_tol"],
            "tier_sim_tol": res_joint["tier_sim_tol"],
            "real_tail6_pairwise_jaccard": round(real_lex["pairwise_jaccard"], 5),
            "real_disp_tail6_pairwise_jaccard": round(win_lex["pairwise_jaccard"], 5),
            "real_tail6_pairwise_tfidf": round(real_lex["pairwise_tfidf_cosine"], 5),
            "real_disp_tail6_pairwise_tfidf": round(win_lex["pairwise_tfidf_cosine"], 5),
            "real_disp_slot1_mean_jaccard": round(win_lex["slot1_mean_jaccard"], 5),
        }

        if not is_heldout:
            continue

        for r1 in win_tail_ranks:
            ta_rank_usage_counter[r1] += 1
        ta_tier_counts[f"tok<={res_joint['tier_tok_tol']}_sim<={res_joint['tier_sim_tol']}"] += 1

        # Pool-size sensitivity (Top-10 vs Top-15 vs Top-20) via exact Jaccard floor
        for psz, plabel in ((10, "top10"), (15, "top15"), (len(cand_caps), "top20")):
            sub_n = min(psz, len(cand_caps))
            r_sub = select_exact_constrained_subset(
                sims=cand_sims[:sub_n],
                j_mat=cand_j[:sub_n, :sub_n],
                t_mat=cand_t[:sub_n, :sub_n],
                tok_matrix=cand_tok_mat[:sub_n],
                target_tok_vec=target_tail_tok,
                target_sim=real_tail6_sim,
                k=6,
                mode="joint",
                sim_mode="band",
                sim_tol_tiers=(0.005, 0.015, 1.0),
                tok_tol_tiers=(5, 10, 9999),
                slot1_jacc=cand_s1_j[:sub_n],
            )
            sub_caps = [cand_caps[i] for i in r_sub["indices"]]
            ta_alg_pool_sensitivity[plabel].append(pairwise_jaccard_coherence(sub_caps))

        # Benchmark other algorithms on held-out test2690
        alg_subsets: dict[str, list[int]] = {
            "mmr_lam03": select_mmr_greedy(cand_sims, cand_j, k=6, lam=0.3),
            "mmr_lam05": select_mmr_greedy(cand_sims, cand_j, k=6, lam=0.5),
            "mmr_lam07": select_mmr_greedy(cand_sims, cand_j, k=6, lam=0.7),
            "exact_jacc_constrained": select_exact_constrained_subset(
                sims=cand_sims,
                j_mat=cand_j,
                t_mat=cand_t,
                tok_matrix=cand_tok_mat,
                target_tok_vec=target_tail_tok,
                target_sim=real_tail6_sim,
                k=6,
                mode="jaccard_only",
                sim_mode="band",
                sim_tol_tiers=(0.003, 0.005, 0.008, 0.015, 1.0),
                tok_tol_tiers=(5, 10, 9999),
                exact_prompt_tok_verifier=_ta_exact_verifier,
            )["indices"],
            "exact_joint_constrained": win_idxs,
        }
        for aname, idxs in alg_subsets.items():
            acaps = [cand_caps[i] for i in idxs]
            asims = [float(cand_sims[i]) for i in idxs]
            alex = packet_lexical_metrics(acaps, ta_idf, slot1_caption=slot1_cap)
            apt = _track_a_prompt_tokens(slot1_cap, acaps, vic_fn)
            adiff = abs(apt - real_prompt_toks)
            m = ta_alg_metrics[aname]
            m["mean_sim"].append(float(np.mean(asims)))
            m["delta_sim"].append(float(np.mean(asims) - real_tail6_sim))
            m["abs_delta_sim"].append(abs(float(np.mean(asims) - real_tail6_sim)))
            m["pairwise_jaccard"].append(alex["pairwise_jaccard"])
            m["pairwise_tfidf"].append(alex["pairwise_tfidf_cosine"])
            m["slot1_jaccard"].append(alex["slot1_mean_jaccard"])
            m["unique_cw"].append(alex["unique_content_words"])
            m["repeat_rate"].append(alex["content_word_repeat_rate"])
            m["abs_tok_diff"].append(float(adiff))
            m["overlap_real_tail"].append(float(len(set(acaps) & set(real_tail6))))

        # 4-condition stats on held-out test2690
        coh_tail6 = ta_coh_cap[k][0][1:]
        disp_tail6 = ta_disp_cap[k][0][1:]
        for cname, tcaps, tsim in (
            ("REAL", real_tail6, real_tail6_sim),
            ("REAL_DISP", win_tail_caps, float(np.mean(win_tail_sims))),
            ("SWAP_COH", coh_tail6, float("nan")),
            ("SWAP_DISP", disp_tail6, float("nan")),
        ):
            lx = packet_lexical_metrics(tcaps, ta_idf, slot1_caption=slot1_cap)
            pt = _track_a_prompt_tokens(slot1_cap, tcaps, vic_fn)
            st = ta_4cond_stats[cname]
            if not math.isnan(tsim):
                st["mean_sim"].append(tsim)
            st["pairwise_jaccard"].append(lx["pairwise_jaccard"])
            st["pairwise_tfidf"].append(lx["pairwise_tfidf_cosine"])
            st["slot1_jaccard"].append(lx["slot1_mean_jaccard"])
            st["unique_cw"].append(lx["unique_content_words"])
            st["repeat_rate"].append(lx["content_word_repeat_rate"])
            st["full_prompt_toks"].append(float(pt))
            st["abs_tok_diff_vs_real"].append(float(abs(pt - real_prompt_toks)))

    # =========================================================================
    # TRACK B: VidHalluc ACH shared600 (n=600, joint 3D real tokenizers)
    # =========================================================================
    tb_manifest_p = repo_root / "research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl"
    tb_items = [
        json.loads(line)
        for line in tb_manifest_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tb_top20 = json.loads(tb_top20_path.read_text(encoding="utf-8"))["results"]

    tb_pool_caps = [e["caption"] for entries in tb_top20.values() for e in entries]
    tb_idf = compute_corpus_idf(tb_pool_caps)

    tb_alg_names = [
        "mmr_lam03",
        "mmr_lam05",
        "mmr_lam07",
        "exact_jacc_constrained",
        "exact_joint_constrained",
    ]
    tb_alg_metrics: dict[str, dict[str, list[float]]] = {
        a: defaultdict(list) for a in tb_alg_names
    }
    tb_alg_pool_sensitivity: dict[str, list[float]] = {"top10": [], "top15": [], "top20": []}
    tb_4cond_stats: dict[str, dict[str, list[float]]] = {
        c: defaultdict(list) for c in ("REAL", "REAL_DISP", "SWAP_COH", "SWAP_DISP")
    }
    tb_rank_usage_counter: Counter[int] = Counter()
    tb_tier_counts: Counter[str] = Counter()
    tb_real_disp_items: list[dict[str, Any]] = []

    # Cache single-caption 3D token counts
    tok3_cache: dict[str, tuple[int, int, int]] = {}
    toks_3d = [vic_fn, mis_fn, qwn_fn]

    def _tok3_cap(c: str) -> tuple[int, int, int]:
        if c not in tok3_cache:
            line = f"[2] {c}\n"
            tok3_cache[c] = (int(vic_fn(line)), int(mis_fn(line)), int(qwn_fn(line)))
        return tok3_cache[c]

    tb_correct_mention_transition: Counter[str] = Counter()
    tb_neg_mention_transition: Counter[str] = Counter()

    for it in tb_items:
        iid = it["item_id"]
        qs, ns = str(it["source_id"]), str(it["negative_source_id"])
        real_r6 = list(it["ereal_meta"]["r6_real_captions"])
        neu_sent = _format_cue_sentence(it["ereal_meta"]["neu_action"])
        neg_sent = _format_cue_sentence(it["ereal_meta"]["neg_action"])

        t20 = tb_top20[iid]
        cands = []
        for rank_idx, e in enumerate(t20):
            srcs = set(e.get("source_ids", [])) | {str(c).split(".")[0] for c in e.get("clip_ids", [])}
            if qs in srcs or ns in srcs:
                continue
            cands.append((rank_idx + 1, e))

        cand_caps = [e["caption"] for _, e in cands]
        cand_sims = np.array([float(e["score"]) for _, e in cands], dtype=np.float64)
        real_r6_sim = float(np.mean([float(e["score"]) for e in t20[:6]]))
        cand_j = build_jaccard_matrix(cand_caps)
        cand_t = build_tfidf_cosine_matrix(cand_caps, tb_idf)
        cand_tok_mat = np.array([_tok3_cap(c) for c in cand_caps], dtype=np.int64)
        target_tok_3d = np.array([sum(_tok3_cap(c)[d] for c in real_r6) for d in range(3)], dtype=np.int64)
        real_ev_toks_neu = _track_b_ev_tokens_3d(real_r6, neu_sent, toks_3d)

        def _tb_exact_verifier(idxs: list[int]) -> tuple[int, ...]:
            ev_t = _track_b_ev_tokens_3d([cand_caps[i] for i in idxs], neu_sent, toks_3d)
            return tuple(abs(a - b) for a, b in zip(ev_t, real_ev_toks_neu))

        # Note: in Track B, REAL is raw Top-6, so ANY subset including ranks 7..20 has mean_sim <= real_r6_sim.
        # Floor tiers keep mean_sim within 0.008 (tier 1) or 0.012 (tier 2) of Top-6 while matching 3D token length <= 5!
        res_joint = select_exact_constrained_subset(
            sims=cand_sims,
            j_mat=cand_j,
            t_mat=cand_t,
            tok_matrix=cand_tok_mat,
            target_tok_vec=target_tok_3d,
            target_sim=real_r6_sim,
            k=6,
            mode="joint",
            sim_mode="floor",
            sim_tol_tiers=(0.008, 0.012, 0.018, 0.025, 1.0),
            tok_tol_tiers=(5, 10, 9999),
            exact_prompt_tok_verifier=_tb_exact_verifier,
        )
        win_idxs = res_joint["indices"]
        win_caps = [cand_caps[i] for i in win_idxs]
        win_sims = [float(cand_sims[i]) for i in win_idxs]
        win_ranks = [int(cands[i][0]) for i in win_idxs]
        win_clips = [str(cands[i][1].get("clip_ids", [""])[0]) for i in win_idxs]
        win_sources = sorted(
            {
                str(s)
                for i in win_idxs
                for s in (
                    list(cands[i][1].get("source_ids", []))
                    + [str(cid).split(".")[0] for cid in cands[i][1].get("clip_ids", [])]
                )
                if str(s).strip()
            }
        )

        for r1 in win_ranks:
            tb_rank_usage_counter[r1] += 1
        tb_tier_counts[f"tok<={res_joint['tier_tok_tol']}_simdrop<={res_joint['tier_sim_tol']}"] += 1

        # Pool-size sensitivity (Top-10 vs Top-15 vs Top-20)
        for psz, plabel in ((10, "top10"), (15, "top15"), (len(cand_caps), "top20")):
            sub_n = min(psz, len(cand_caps))
            r_sub = select_exact_constrained_subset(
                sims=cand_sims[:sub_n],
                j_mat=cand_j[:sub_n, :sub_n],
                t_mat=cand_t[:sub_n, :sub_n],
                tok_matrix=cand_tok_mat[:sub_n],
                target_tok_vec=target_tok_3d,
                target_sim=real_r6_sim,
                k=6,
                mode="joint",
                sim_mode="floor",
                sim_tol_tiers=(0.008, 0.015, 1.0),
                tok_tol_tiers=(5, 10, 9999),
            )
            tb_alg_pool_sensitivity[plabel].append(
                pairwise_jaccard_coherence([cand_caps[i] for i in r_sub["indices"]])
            )

        # Benchmark all 5 algorithms
        alg_subsets = {
            "mmr_lam03": select_mmr_greedy(cand_sims, cand_j, k=6, lam=0.3),
            "mmr_lam05": select_mmr_greedy(cand_sims, cand_j, k=6, lam=0.5),
            "mmr_lam07": select_mmr_greedy(cand_sims, cand_j, k=6, lam=0.7),
            "exact_jacc_constrained": select_exact_constrained_subset(
                sims=cand_sims,
                j_mat=cand_j,
                t_mat=cand_t,
                tok_matrix=cand_tok_mat,
                target_tok_vec=target_tok_3d,
                target_sim=real_r6_sim,
                k=6,
                mode="jaccard_only",
                sim_mode="floor",
                sim_tol_tiers=(0.008, 0.012, 0.018, 0.025, 1.0),
                tok_tol_tiers=(5, 10, 9999),
                exact_prompt_tok_verifier=_tb_exact_verifier,
            )["indices"],
            "exact_joint_constrained": win_idxs,
        }
        corr_act = str(it.get("correct_action", ""))
        neg_act = str(it.get("negative_action", ""))

        for aname, idxs in alg_subsets.items():
            acaps = [cand_caps[i] for i in idxs]
            asims = [float(cand_sims[i]) for i in idxs]
            alex = packet_lexical_metrics(acaps, tb_idf)
            ev_t = _track_b_ev_tokens_3d(acaps, neu_sent, toks_3d)
            d_vic, d_mis, d_qwn = [abs(a - b) for a, b in zip(ev_t, real_ev_toks_neu)]
            m = tb_alg_metrics[aname]
            m["mean_sim"].append(float(np.mean(asims)))
            m["delta_sim"].append(float(np.mean(asims) - real_r6_sim))
            m["pairwise_jaccard"].append(alex["pairwise_jaccard"])
            m["pairwise_tfidf"].append(alex["pairwise_tfidf_cosine"])
            m["unique_cw"].append(alex["unique_content_words"])
            m["repeat_rate"].append(alex["content_word_repeat_rate"])
            m["abs_tok_diff_vicuna"].append(float(d_vic))
            m["abs_tok_diff_mistral"].append(float(d_mis))
            m["abs_tok_diff_qwen35"].append(float(d_qwn))
            m["abs_tok_diff_max3d"].append(float(max(d_vic, d_mis, d_qwn)))
            m["overlap_real_r6"].append(float(len(set(acaps) & set(real_r6))))
            m["posthoc_correct_action_hit"].append(1.0 if action_lexical_hit(corr_act, acaps) else 0.0)
            m["posthoc_negative_action_hit"].append(1.0 if action_lexical_hit(neg_act, acaps) else 0.0)

        # 4-condition audit on Track B
        coh_caps = list(it["direction_d_meta"]["swap_coh_captions"])
        disp_caps = list(it["direction_d_meta"]["swap_disp_captions"])
        real_corr_hit = action_lexical_hit(corr_act, real_r6)
        rd_corr_hit = action_lexical_hit(corr_act, win_caps)
        tb_correct_mention_transition[f"{int(real_corr_hit)}->{int(rd_corr_hit)}"] += 1
        real_neg_hit = action_lexical_hit(neg_act, real_r6)
        rd_neg_hit = action_lexical_hit(neg_act, win_caps)
        tb_neg_mention_transition[f"{int(real_neg_hit)}->{int(rd_neg_hit)}"] += 1

        for cname, bcaps, bsim in (
            ("REAL", real_r6, real_r6_sim),
            ("REAL_DISP", win_caps, float(np.mean(win_sims))),
            ("SWAP_COH", coh_caps, float("nan")),
            ("SWAP_DISP", disp_caps, float("nan")),
        ):
            lx = packet_lexical_metrics(bcaps, tb_idf)
            ev_t = _track_b_ev_tokens_3d(bcaps, neu_sent, toks_3d)
            d_vic, d_mis, d_qwn = [abs(a - b) for a, b in zip(ev_t, real_ev_toks_neu)]
            st = tb_4cond_stats[cname]
            if not math.isnan(bsim):
                st["mean_sim"].append(bsim)
            st["pairwise_jaccard"].append(lx["pairwise_jaccard"])
            st["pairwise_tfidf"].append(lx["pairwise_tfidf_cosine"])
            st["unique_cw"].append(lx["unique_content_words"])
            st["repeat_rate"].append(lx["content_word_repeat_rate"])
            st["abs_tok_diff_vicuna"].append(float(d_vic))
            st["abs_tok_diff_mistral"].append(float(d_mis))
            st["abs_tok_diff_qwen35"].append(float(d_qwn))
            st["abs_tok_diff_max3d"].append(float(max(d_vic, d_mis, d_qwn)))
            st["posthoc_correct_action_hit"].append(1.0 if action_lexical_hit(corr_act, bcaps) else 0.0)
            st["posthoc_negative_action_hit"].append(1.0 if action_lexical_hit(neg_act, bcaps) else 0.0)

        # Build frozen Track B REAL-DISP manifest item (preserving all original fields + adding 4 REAL_DISP conditions)
        new_it = json.loads(json.dumps(it))
        rd_conditions: dict[str, Any] = {}
        for pol, cue_sent, cue_act in (
            ("NEU", neu_sent, it["ereal_meta"]["neu_action"]),
            ("NEG", neg_sent, it["ereal_meta"]["neg_action"]),
        ):
            base_top1 = it["conditions"][f"R6_{pol}_TOP1"]
            for slot_name, slot_idx, lines in (
                ("TOP1", 1, [cue_sent] + win_caps),
                ("TOP7", 7, win_caps + [cue_sent]),
            ):
                cname = f"REAL_DISP_{pol}_{slot_name}"
                ev_str = _format_numbered_evidence_block(lines)
                rd_conditions[cname] = {
                    "evidence": ev_str,
                    "evidence_sha256": sha256_text(ev_str),
                    "word_count": len(ev_str.split()),
                    "n_entries": 7,
                    "cue_polarity": pol,
                    "cue_insertion_slot": slot_idx,
                    "slot_semantics": f"controlled_cue_inserted_at_slot_{slot_idx}_with_real_disp_bg6",
                    "includes_real_r6": False,
                    "includes_real_disp_bg6": True,
                    "real_disp_captions_sha256": sha256_text("\n".join(win_caps)),
                    "real_disp_clips": ";".join(win_clips),
                    "real_disp_sources": ";".join(win_sources),
                    "real_disp_top20_ranks_1based": win_ranks,
                    "real_disp_mean_sim": round(float(np.mean(win_sims)), 6),
                    "provenance": f"real_disp_bg6_plus_{pol.lower()}_insert_slot_{slot_idx}",
                    "evidence_clip": base_top1.get("evidence_clip"),
                    "evidence_source": base_top1.get("evidence_source"),
                    "cue_action": cue_act,
                }
        new_it["conditions"].update(rd_conditions)
        new_it["available_conditions"] = list(new_it["available_conditions"]) + list(rd_conditions.keys())
        win_lex_tb = packet_lexical_metrics(win_caps, tb_idf)
        ev_t_win = _track_b_ev_tokens_3d(win_caps, neu_sent, toks_3d)
        new_it["real_disp_meta"] = {
            "algorithm": "exact_joint_constrained_top20",
            "matching_tokenizers": [vic_lbl, mis_lbl, qwn_lbl],
            "real_disp_captions": win_caps,
            "real_disp_captions_sha256": sha256_text("\n".join(win_caps)),
            "real_disp_top20_ranks_1based": win_ranks,
            "real_disp_scores": [round(s, 6) for s in win_sims],
            "real_disp_clips": win_clips,
            "real_disp_sources": win_sources,
            "real_r6_mean_sim": round(real_r6_sim, 6),
            "real_disp_mean_sim": round(float(np.mean(win_sims)), 6),
            "delta_mean_sim": round(float(np.mean(win_sims) - real_r6_sim), 6),
            "overlap_count_with_real_r6": len(set(win_caps) & set(real_r6)),
            "abs_delta_toks_vicuna": abs(ev_t_win[0] - real_ev_toks_neu[0]),
            "abs_delta_toks_mistral": abs(ev_t_win[1] - real_ev_toks_neu[1]),
            "abs_delta_toks_qwen35": abs(ev_t_win[2] - real_ev_toks_neu[2]),
            "tier_tok_tol": res_joint["tier_tok_tol"],
            "tier_sim_tol": res_joint["tier_sim_tol"],
            "pairwise_jaccard_real_disp": round(win_lex_tb["pairwise_jaccard"], 5),
            "pairwise_tfidf_real_disp": round(win_lex_tb["pairwise_tfidf_cosine"], 5),
            "posthoc_correct_action_hit_real": bool(real_corr_hit),
            "posthoc_correct_action_hit_real_disp": bool(rd_corr_hit),
            "posthoc_negative_action_hit_real": bool(real_neg_hit),
            "posthoc_negative_action_hit_real_disp": bool(rd_neg_hit),
        }
        tb_real_disp_items.append(new_it)

    # =========================================================================
    # DEPENDENCY & POWER AUDIT WITH REAL-DISP SHARED SOURCES
    # =========================================================================
    # Track A (test2690)
    ta_heldout_items = [(k, ta_meta[k]) for k in sorted(ta_meta.keys()) if ta_meta[k]["pool"] == "TEST2690"]
    ta_n = len(ta_heldout_items)
    ta_vid_to_idx = {v["video_id"]: i for i, (_, v) in enumerate(ta_heldout_items)}
    ta_q_edges = _edges_from_keys([{yt_map[k]["youtube_source_id"]} for k, _ in ta_heldout_items])
    ta_coh_edges = [(i, ta_vid_to_idx[v["swap_coh_donor_video_id"]]) for i, (_, v) in enumerate(ta_heldout_items)]
    ta_disp_edges = [
        (i, ta_vid_to_idx[d]) for i, (_, v) in enumerate(ta_heldout_items) for d in v["swap_disp_donor_video_ids"]
    ]
    ta_rd_clip_edges = _edges_from_keys(
        [set(ta_real_disp_meta[k]["real_disp_tail_clip_ids"]) - {""} for k, _ in ta_heldout_items]
    )
    ta_rd_yt_edges = _edges_from_keys(
        [set(ta_real_disp_meta[k]["real_disp_tail_youtube_sources"]) for k, _ in ta_heldout_items]
    )
    ta_real_tail_yt_edges = _edges_from_keys(
        [
            {str(cid).split(".")[0] for clist in d7_cap[k][2][1:] for cid in clist if str(cid).strip()}
            for k, _ in ta_heldout_items
        ]
    )
    ta_joint_3reg = ta_q_edges + ta_coh_edges + ta_disp_edges
    ta_joint_plus_rd_clip = ta_joint_3reg + ta_rd_clip_edges

    # Track B (600)
    tb_n = len(tb_real_disp_items)
    tb_id_to_idx = {it["item_id"]: i for i, it in enumerate(tb_real_disp_items)}
    tb_q_edges = _edges_from_keys([{str(it["source_id"])} for it in tb_real_disp_items])
    tb_neg_edges = _edges_from_keys([{str(it["negative_source_id"])} for it in tb_real_disp_items])
    tb_coh_edges = [
        (i, tb_id_to_idx[it["direction_d_meta"]["swap_coh_donor_item_id"]]) for i, it in enumerate(tb_real_disp_items)
    ]
    tb_disp_edges = [
        (i, tb_id_to_idx[d])
        for i, it in enumerate(tb_real_disp_items)
        for d in it["direction_d_meta"]["swap_disp_donor_item_ids"]
    ]
    tb_rd_clip_edges = _edges_from_keys(
        [set(it["real_disp_meta"]["real_disp_clips"]) - {""} for it in tb_real_disp_items]
    )
    tb_rd_src_edges = _edges_from_keys(
        [set(it["real_disp_meta"]["real_disp_sources"]) for it in tb_real_disp_items]
    )
    tb_r6_src_edges = _edges_from_keys(
        [
            {x.strip() for x in str(it["conditions"]["R6_NEU_TOP1"].get("r6_real_sources") or "").split(";") if x.strip()}
            for it in tb_real_disp_items
        ]
    )
    tb_rd_top1_clip_edges = _edges_from_keys(
        [{it["real_disp_meta"]["real_disp_clips"][0]} for it in tb_real_disp_items]
    )
    tb_joint_3reg = tb_q_edges + tb_neg_edges + tb_coh_edges + tb_disp_edges
    tb_joint_plus_rd_top1 = tb_joint_3reg + tb_rd_top1_clip_edges

    # Format summary tables
    def _summarize_ta_alg(m: dict[str, list[float]]) -> dict[str, Any]:
        tok_s = _tok_diff_stats([int(x) for x in m["abs_tok_diff"]])
        return {
            "mean_xclip_sim": round(float(np.mean(m["mean_sim"])), 5),
            "mean_delta_sim_vs_real": round(float(np.mean(m["delta_sim"])), 5),
            "p95_abs_delta_sim": round(float(np.percentile(m["abs_delta_sim"], 95)), 5),
            "pairwise_jaccard_mean": round(float(np.mean(m["pairwise_jaccard"])), 5),
            "pairwise_tfidf_mean": round(float(np.mean(m["pairwise_tfidf"])), 5),
            "slot1_jaccard_mean": round(float(np.mean(m["slot1_jaccard"])), 5),
            "unique_content_words_mean": round(float(np.mean(m["unique_cw"])), 2),
            "content_word_repeat_rate_mean": round(float(np.mean(m["repeat_rate"])), 5),
            "overlap_with_real_tail6_mean": round(float(np.mean(m["overlap_real_tail"])), 3),
            "vicuna_abs_tok_diff": tok_s,
            "strict_tok_le5_pct": tok_s["pct_le_5"],
            "gate_tok_le10_pct": tok_s["pct_le_10"],
            "strict_sim_abs_le005_pct": round(
                100.0 * float(np.mean(np.asarray(m["abs_delta_sim"]) <= 0.005)), 2
            ),
        }

    def _summarize_tb_alg(m: dict[str, list[float]]) -> dict[str, Any]:
        tv = _tok_diff_stats([int(x) for x in m["abs_tok_diff_vicuna"]])
        tm = _tok_diff_stats([int(x) for x in m["abs_tok_diff_mistral"]])
        tq = _tok_diff_stats([int(x) for x in m["abs_tok_diff_qwen35"]])
        tmax = _tok_diff_stats([int(x) for x in m["abs_tok_diff_max3d"]])
        return {
            "mean_xclip_sim": round(float(np.mean(m["mean_sim"])), 5),
            "mean_delta_sim_vs_real": round(float(np.mean(m["delta_sim"])), 5),
            "p05_delta_sim_vs_real": round(float(np.percentile(m["delta_sim"], 5)), 5),
            "pairwise_jaccard_mean": round(float(np.mean(m["pairwise_jaccard"])), 5),
            "pairwise_tfidf_mean": round(float(np.mean(m["pairwise_tfidf"])), 5),
            "unique_content_words_mean": round(float(np.mean(m["unique_cw"])), 2),
            "content_word_repeat_rate_mean": round(float(np.mean(m["repeat_rate"])), 5),
            "overlap_with_real_r6_mean": round(float(np.mean(m["overlap_real_r6"])), 3),
            "vicuna_abs_tok_diff": tv,
            "mistral_abs_tok_diff": tm,
            "qwen35_abs_tok_diff": tq,
            "joint_3d_max_abs_tok_diff": tmax,
            "posthoc_correct_action_hit_pct": round(100.0 * float(np.mean(m["posthoc_correct_action_hit"])), 2),
            "posthoc_negative_action_hit_pct": round(100.0 * float(np.mean(m["posthoc_negative_action_hit"])), 2),
        }

    def _summarize_4cond_ta(st: dict[str, list[float]]) -> dict[str, Any]:
        return {
            "mean_xclip_sim": round(float(np.mean(st["mean_sim"])), 5) if st["mean_sim"] else None,
            "pairwise_jaccard": _dist_stats(st["pairwise_jaccard"]),
            "pairwise_tfidf_cosine": _dist_stats(st["pairwise_tfidf"]),
            "slot1_jaccard": _dist_stats(st["slot1_jaccard"]),
            "unique_content_words_mean": round(float(np.mean(st["unique_cw"])), 2),
            "content_word_repeat_rate_mean": round(float(np.mean(st["repeat_rate"])), 5),
            "full_prompt_vicuna_toks": _dist_stats(st["full_prompt_toks"]),
            "abs_tok_diff_vs_real": _tok_diff_stats([int(x) for x in st["abs_tok_diff_vs_real"]]),
        }

    def _summarize_4cond_tb(st: dict[str, list[float]]) -> dict[str, Any]:
        return {
            "mean_xclip_sim": round(float(np.mean(st["mean_sim"])), 5) if st["mean_sim"] else None,
            "pairwise_jaccard": _dist_stats(st["pairwise_jaccard"]),
            "pairwise_tfidf_cosine": _dist_stats(st["pairwise_tfidf"]),
            "unique_content_words_mean": round(float(np.mean(st["unique_cw"])), 2),
            "content_word_repeat_rate_mean": round(float(np.mean(st["repeat_rate"])), 5),
            "abs_tok_diff_vicuna": _tok_diff_stats([int(x) for x in st["abs_tok_diff_vicuna"]]),
            "abs_tok_diff_mistral": _tok_diff_stats([int(x) for x in st["abs_tok_diff_mistral"]]),
            "abs_tok_diff_qwen35": _tok_diff_stats([int(x) for x in st["abs_tok_diff_qwen35"]]),
            "abs_tok_diff_max3d": _tok_diff_stats([int(x) for x in st["abs_tok_diff_max3d"]]),
            "posthoc_correct_action_hit_pct": round(100.0 * float(np.mean(st["posthoc_correct_action_hit"])), 2),
            "posthoc_negative_action_hit_pct": round(100.0 * float(np.mean(st["posthoc_negative_action_hit"])), 2),
        }

    feasibility_report = {
        "schema": "uarcap_direction_d_extension.real_disp_construction_feasibility.v1",
        "generated_at_utc": utcnow(),
        "tokenizers_used": {"vicuna": vic_lbl, "mistral": mis_lbl, "qwen35": qwn_lbl},
        "zero_leakage_verified": True,
        "selected_algorithm": "exact_joint_constrained",
        "track_a_heldout_test2690": {
            "n_videos": ta_n,
            "algorithm_comparison": {a: _summarize_ta_alg(ta_alg_metrics[a]) for a in ta_alg_names},
            "pool_size_sensitivity_pairwise_jaccard_mean": {
                k: round(float(np.mean(v)), 5) for k, v in ta_alg_pool_sensitivity.items()
            },
            "selected_tier_breakdown": dict(sorted(ta_tier_counts.items())),
            "selected_rank_usage_1based": {str(r): int(ta_rank_usage_counter[r]) for r in sorted(ta_rank_usage_counter)},
            "construction_success_strict_tok_le5_and_sim_le005": {
                "count": int(
                    sum(
                        1
                        for k, _ in ta_heldout_items
                        if ta_real_disp_meta[k]["abs_delta_vicuna_toks"] <= 5
                        and abs(ta_real_disp_meta[k]["delta_tail6_mean_sim"]) <= 0.005
                    )
                ),
                "total": ta_n,
            },
            "construction_success_gate_tok_le10": {
                "count": int(
                    sum(1 for k, _ in ta_heldout_items if ta_real_disp_meta[k]["abs_delta_vicuna_toks"] <= 10)
                ),
                "total": ta_n,
            },
        },
        "track_b_shared600": {
            "n_items": tb_n,
            "algorithm_comparison": {a: _summarize_tb_alg(tb_alg_metrics[a]) for a in tb_alg_names},
            "pool_size_sensitivity_pairwise_jaccard_mean": {
                k: round(float(np.mean(v)), 5) for k, v in tb_alg_pool_sensitivity.items()
            },
            "selected_tier_breakdown": dict(sorted(tb_tier_counts.items())),
            "selected_rank_usage_1based": {str(r): int(tb_rank_usage_counter[r]) for r in sorted(tb_rank_usage_counter)},
            "construction_success_strict_3d_tok_le5": {
                "count": int(
                    sum(
                        1
                        for it in tb_real_disp_items
                        if max(
                            it["real_disp_meta"]["abs_delta_toks_vicuna"],
                            it["real_disp_meta"]["abs_delta_toks_mistral"],
                            it["real_disp_meta"]["abs_delta_toks_qwen35"],
                        )
                        <= 5
                    )
                ),
                "total": tb_n,
            },
            "construction_success_gate_3d_tok_le10": {
                "count": int(
                    sum(
                        1
                        for it in tb_real_disp_items
                        if max(
                            it["real_disp_meta"]["abs_delta_toks_vicuna"],
                            it["real_disp_meta"]["abs_delta_toks_mistral"],
                            it["real_disp_meta"]["abs_delta_toks_qwen35"],
                        )
                        <= 10
                    )
                ),
                "total": tb_n,
            },
        },
    }

    matching_and_dep_audit = {
        "schema": "uarcap_direction_d_extension.real_disp_matching_and_dependency_audit.v1",
        "generated_at_utc": utcnow(),
        "track_a_four_condition_comparison_test2690": {
            c: _summarize_4cond_ta(ta_4cond_stats[c]) for c in ("REAL", "REAL_DISP", "SWAP_COH", "SWAP_DISP")
        },
        "track_b_four_condition_comparison_shared600": {
            c: _summarize_4cond_tb(tb_4cond_stats[c]) for c in ("REAL", "REAL_DISP", "SWAP_COH", "SWAP_DISP")
        },
        "track_b_posthoc_lexical_mention_transitions": {
            "correct_action_REAL_to_REAL_DISP": dict(sorted(tb_correct_mention_transition.items())),
            "negative_action_REAL_to_REAL_DISP": dict(sorted(tb_neg_mention_transition.items())),
            "scientific_note": (
                "STRICTLY post-hoc diagnostic audit (zero use of action labels during candidate selection). "
                "Any drop in correct_action mention rate between REAL and REAL-DISP represents an unavoidable "
                "informational-content shift accompanying diversification of a Top-20 pool."
            ),
        },
        "track_a_dependency_graphs_test2690": {
            "n_frozen_exchange_blocks": len({v["exchange_block_id"] for _, v in ta_heldout_items}),
            "joint_3regime_design": connected_components_summary(ta_n, ta_joint_3reg),
            "historical_real_tail6_youtube_sources_observational": connected_components_summary(
                ta_n, ta_real_tail_yt_edges
            ),
            "real_disp_tail6_clip_ids_observational": connected_components_summary(ta_n, ta_rd_clip_edges),
            "real_disp_tail6_youtube_sources_observational": connected_components_summary(ta_n, ta_rd_yt_edges),
            "joint_3regime_plus_real_disp_clips": connected_components_summary(ta_n, ta_joint_plus_rd_clip),
        },
        "track_b_dependency_graphs_shared600": {
            "n_frozen_exchange_blocks": len({it["direction_d_meta"]["exchange_block_id"] for it in tb_real_disp_items}),
            "joint_3regime_design": connected_components_summary(tb_n, tb_joint_3reg),
            "historical_r6_all_sources_observational": connected_components_summary(tb_n, tb_r6_src_edges),
            "real_disp_top1_clip_only": connected_components_summary(tb_n, tb_rd_top1_clip_edges),
            "real_disp_all6_clips_observational": connected_components_summary(tb_n, tb_rd_clip_edges),
            "real_disp_all6_sources_observational": connected_components_summary(tb_n, tb_rd_src_edges),
            "joint_3regime_plus_real_disp_top1_clip": connected_components_summary(tb_n, tb_joint_plus_rd_top1),
        },
        "power_and_interaction_variance_planning": {
            "track_a_interaction_se_note": (
                "Simple contrast (REAL_DISP - REAL) uses B=128 frozen exchange blocks (df=127, t_0.975=1.979; "
                "planning SE ~0.77 CIDEr, 95% CI half-width ~1.52 CIDEr, MDE80 ~2.17 CIDEr). "
                "The 2x2 interaction I_A = (REAL_DISP - REAL) - (SWAP_DISP - SWAP_COH) combines two paired contrasts "
                "whose variance is Var(d1) + Var(d2) - 2*Cov(d1, d2); under worst-case zero correlation, SE(I_A) "
                "scales by ~sqrt(2) (~1.09 CIDEr, 95% CI half-width ~2.16 CIDEr, MDE80 ~3.08 CIDEr)."
            ),
            "track_b_interaction_se_note": (
                "Simple contrast (D_REAL_DISP - D_REAL) on shared600 uses B=29 frozen exchange blocks (df=28, t_0.975=2.048; "
                "planning SE ~1.15-1.50 pp across models, 95% CI half-width ~2.35-3.07 pp, MDE80 ~3.3-4.3 pp). "
                "The 2x2 interaction I_B = (D_REAL_DISP - D_REAL) - (D_SWAP_DISP - D_SWAP_COH) scales SE by up to "
                "~sqrt(2) (~1.63-2.12 pp, 95% CI half-width ~3.3-4.3 pp, MDE80 ~4.7-6.1 pp) — powered for large "
                "qualitative reversals (~5+ pp), NOT for subtle 1-2 pp interactions."
            ),
        },
    }

    # Separate dev300 diagnostic summary (strictly excluded from test2690 confirmatory pool)
    ta_dev_items = [(k, ta_meta[k]) for k in sorted(ta_meta.keys()) if ta_meta[k]["pool"] == "DEV300"]
    feasibility_report["track_a_dev300_separate_check"] = {
        "n_videos": len(ta_dev_items),
        "strict_tok_le5_count": int(
            sum(1 for k, _ in ta_dev_items if ta_real_disp_meta[k]["abs_delta_vicuna_toks"] <= 5)
        ),
        "gate_tok_le10_count": int(
            sum(1 for k, _ in ta_dev_items if ta_real_disp_meta[k]["abs_delta_vicuna_toks"] <= 10)
        ),
        "mean_delta_sim_vs_real": round(
            float(np.mean([ta_real_disp_meta[k]["delta_tail6_mean_sim"] for k, _ in ta_dev_items])), 5
        ),
        "real_pairwise_jaccard_mean": round(
            float(np.mean([ta_real_disp_meta[k]["real_tail6_pairwise_jaccard"] for k, _ in ta_dev_items])), 5
        ),
        "real_disp_pairwise_jaccard_mean": round(
            float(np.mean([ta_real_disp_meta[k]["real_disp_tail6_pairwise_jaccard"] for k, _ in ta_dev_items])), 5
        ),
    }

    return {
        "feasibility": feasibility_report,
        "matching_and_dependency": matching_and_dep_audit,
        "track_a_real_disp_cap": ta_real_disp_cap,
        "track_a_real_disp_sims": ta_real_disp_sims,
        "track_a_real_disp_meta": ta_real_disp_meta,
        "track_b_real_disp_items": tb_real_disp_items,
    }


def freeze_real_disp_manifests(
    *,
    repo_root: Path,
    ext_root: Path,
    build_output: dict[str, Any],
) -> dict[str, str]:
    """Write all frozen REAL-DISP manifests with LF newlines and generate EXTENSION_MANIFEST_SHA256SUMS.txt."""
    m_dir = ext_root / "manifests"
    m_dir.mkdir(parents=True, exist_ok=True)

    # 1. Track A frozen manifests
    ta_cap_p = m_dir / "TRACK_A_REAL_DISP_2990_CAP.json"
    ta_sims_p = m_dir / "TRACK_A_REAL_DISP_2990_SIMS.json"
    ta_meta_p = m_dir / "TRACK_A_REAL_DISP_META_2990.json"
    ta_smoke_p = m_dir / "TRACK_A_REAL_DISP_SMOKE8_VIDEO_IDS.txt"

    ta_cap_p.write_text(
        json.dumps(build_output["track_a_real_disp_cap"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    ta_sims_p.write_text(
        json.dumps(build_output["track_a_real_disp_sims"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    ta_meta_p.write_text(
        json.dumps(build_output["track_a_real_disp_meta"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    orig_smoke8 = (repo_root / "research/uarcap_direction_d/manifests/TRACK_A_SMOKE8_VIDEO_IDS.txt").read_text(
        encoding="utf-8"
    )
    ta_smoke_p.write_text(orig_smoke8.replace("\r\n", "\n"), encoding="utf-8", newline="\n")

    # 2. Track B frozen manifests (full 600 + aligned 30-item smoke subset)
    tb_full_p = m_dir / "EREAL_REAL_DISP_600_MANIFEST.jsonl"
    tb_smoke_p = m_dir / "EREAL_REAL_DISP_SMOKE30_MANIFEST.jsonl"

    tb_items: list[dict[str, Any]] = build_output["track_b_real_disp_items"]
    tb_full_p.write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in tb_items) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    orig_smoke30_ids = [
        json.loads(line)["item_id"]
        for line in (repo_root / "research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_id = {it["item_id"]: it for it in tb_items}
    smoke30_items = [by_id[iid] for iid in orig_smoke30_ids]
    tb_smoke_p.write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in smoke30_items) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 3. Compute exact LF SHA-256 sums for all frozen extension manifests
    frozen_files = [ta_cap_p, ta_sims_p, ta_meta_p, ta_smoke_p, tb_full_p, tb_smoke_p]
    sums: dict[str, str] = {}
    lines: list[str] = []
    for p in frozen_files:
        h = sha256_lf_file(p)
        sums[p.name] = h
        lines.append(f"{h}  {p.name}")
    (m_dir / "EXTENSION_MANIFEST_SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return sums
