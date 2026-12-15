#!/usr/bin/env python3
"""CPU-only read-only U0 evidence recovery for UARCap V2 Route U (U1/U2/U3).

Never invokes GPU/model generation, never writes to source caches, never acquires gpu.lock.
Reconstructs per-video/per-action records from existing deterministic assets, pools, tokenizer,
frozen source split, and existing generation cache entries; recomputes rewards with the same
frozen-IDF CIDEr-D scorer used by the V2 worker.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

V2 = Path("/home/bn/videoufo_research/next_method_v2_workspace/repo/research/uarcap_next_method_v2")
V1 = Path("/home/bn/videoufo_research/next_method_v2_workspace/repo/research/uarcap_next_method")
for p in (str(V2 / "src"), str(V2), str(V1 / "src"), str(V1)):
    if p not in sys.path:
        sys.path.insert(0, p)

from types import SimpleNamespace  # noqa: E402
from uarcap_next.common.evcap_bridge import BaseGeneratorBridge, extract_content_words  # noqa: E402
from uarcap_next.common.token_budget import load_production_prompt_tokenizer  # noqa: E402
from uarcap_next.common.stats_eval import FrozenCIDErCorpusIDF, build_frozen_cider_corpus_idf, compute_cider_d_per_sample  # noqa: E402
from uarcap_next.method_b_edes.candidates import build_candidate_moves  # noqa: E402
from uarcap_next.method_b_edes.decision_calibrator import build_source_grouped_folds  # noqa: E402
from uarcap_next.method_b_edes.event_window import select_target_and_placebo_windows  # noqa: E402
from uarcap_next.method_b_edes.utility_learner import extract_move_feature_vector, FEATURE_DIM  # noqa: E402
from uarcap_v2.route_u_gen_utility.gen_utility import build_prespecified_dedup_actions  # noqa: E402

RUN = Path("/home/bn/videoufo_research/next_method_v2_runs/v2_20261215")
OUT = Path("/home/bn/videoufo_research/u0_evidence_workspace/recovered")
OUT.mkdir(parents=True, exist_ok=True)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def anon(s: str) -> str:
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()[:16]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def build_actions_with_audit(vid, frames, base, indb, cross, v2c, tokenizer):
    """Exact mirror of gen_utility.build_prespecified_dedup_actions plus elimination audit."""
    bundle = build_candidate_moves(vid, base, indb, cross, v2c, tokenizer, seed=42)
    actions = []
    seen_contexts = set()
    eliminations = []

    def _add(label, mv):
        if mv is None:
            eliminations.append({"label": label, "reason": "move_is_none"})
            return
        ctx_key = tuple(c.strip().lower() for c in mv.new_evidence)
        if ctx_key in seen_contexts:
            eliminations.append({"label": label, "reason": "duplicate_evidence_context_after_dedup", "move_id": mv.move_id})
            return
        seen_contexts.add(ctx_key)
        actions.append((label, mv))

    _add("keep_original", bundle["noop_move"])
    if bundle["in_db_moves"]:
        _add("in_db_swap", bundle["in_db_moves"][0])
    else:
        reasons = []
        if not indb:
            reasons.append("missing_or_empty_in_db_pool")
        else:
            reasons.append("no_budget_dedup_or_source_legal_in_db_move")
        eliminations.append({"label": "in_db_swap", "reason": "+".join(reasons), "source_filter": bundle["stats"].get("indb_source_filter"), "n_pool_entries_before_filter_source_unknown": len(indb)})
    if bundle["cross_db_moves"]:
        _add("cross_db_swap", bundle["cross_db_moves"][0])
    else:
        reasons = []
        if not cross:
            reasons.append("missing_or_empty_cross_db_pool")
        else:
            reasons.append("no_budget_dedup_or_source_legal_cross_db_move")
        eliminations.append({"label": "cross_db_swap", "reason": "+".join(reasons), "source_filter": bundle["stats"].get("crossdb_source_filter"), "n_pool_entries_before_filter_source_unknown": len(cross)})
    _add("random_equal_budget", bundle["random_control_move"])

    non_noop = bundle["in_db_moves"] + bundle["cross_db_moves"]
    if non_noop:
        base_words = set()
        for c in base:
            base_words.update(extract_content_words(c))

        def _cov_score(m):
            cw = set(extract_content_words(m.candidate_text))
            nov = len(cw - base_words) / max(1, len(cw)) if cw else 0.0
            return 0.6 * m.visual_sim + 0.4 * nov

        best_cov = max(non_noop, key=_cov_score)
        _add("visual_coverage_swap", best_cov)
        t_win, _ = select_target_and_placebo_windows(frames)
        tail_cands = [m for m in non_noop if tuple(c.strip().lower() for c in m.new_evidence) not in seen_contexts]
        if tail_cands:
            tail_cands.sort(key=lambda m: (-(m.visual_sim + 0.1 * (1.0 - t_win.coverage_score)), m.move_id))
            _add("temporal_query_swap", tail_cands[0])
        else:
            eliminations.append({"label": "temporal_query_swap", "reason": "no_distinct_tail_candidate_after_dedup"})
    else:
        eliminations.append({"label": "visual_coverage_swap", "reason": "no_non_noop_legal_moves"})
        eliminations.append({"label": "temporal_query_swap", "reason": "no_non_noop_legal_moves"})
    # Verify exact behavior matches delivered function
    orig = build_prespecified_dedup_actions(vid, frames, base, indb, cross, v2c, tokenizer)
    assert [(a, m.move_id) for a, m in actions] == [(a, m.move_id) for a, m in orig], (vid, [a for a,_ in actions], [a for a,_ in orig])
    return actions, eliminations, bundle


def pair_count(y, video_ids):
    by = {}
    for i, v in enumerate(video_ids):
        by.setdefault(v, []).append(i)
    pairs = 0
    for idxs in by.values():
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ia, ib = idxs[a], idxs[b]
                if abs(y[ia] - y[ib]) > 1e-4:
                    pairs += 1
    return pairs


def metrics_for_scale(rows, scale_name, source_clusters, y):
    video_ids = [r["video_id"] for r in rows]
    labels = [r["action_label"] for r in rows]
    is_keep = np.array([l == "keep_original" for l in labels])
    y = np.asarray(y, dtype=np.float64)
    if all(isinstance(r.get("fold_by_scale"), dict) and scale_name in r["fold_by_scale"] for r in rows):
        fold_ids = np.array([int(r["fold_by_scale"][scale_name]) for r in rows], dtype=np.int64)
    else:
        fold_ids, _c2f = build_source_grouped_folds(source_clusters, n_folds=5, seed=42)
    # OOF fold mean / median baselines (source-grouped folds exactly as calibrator)
    pred_mean = np.zeros_like(y)
    pred_med = np.zeros_like(y)
    fold_stats = []
    for f in range(5):
        val = fold_ids == f
        tr = ~val
        m = float(np.mean(y[tr])) if tr.any() else 0.0
        med = float(np.median(y[tr])) if tr.any() else 0.0
        pred_mean[val] = m
        pred_med[val] = med
        fold_stats.append({"fold": f, "n_train": int(tr.sum()), "n_val": int(val.sum()), "train_mean": m, "train_median": med})
    zero = np.zeros_like(y)

    def mae(pred, mask):
        if not mask.any():
            return None
        return float(np.mean(np.abs(pred[mask] - y[mask])))

    def macro_mae(pred, keys):
        d = {}
        for i, k in enumerate(keys):
            d.setdefault(k, []).append(abs(float(pred[i] - y[i])))
        return float(np.mean([np.mean(v) for v in d.values()]))

    def stats(pred, name):
        return {
            "predictor": name,
            "mae_all": round(mae(pred, np.ones(len(y), dtype=bool)), 8),
            "mae_keep": round(mae(pred, is_keep), 8),
            "mae_nonkeep": round(mae(pred, ~is_keep), 8),
            "macro_mae_per_video": round(macro_mae(pred, video_ids), 8),
            "macro_mae_per_source": round(macro_mae(pred, source_clusters), 8),
        }

    # Simple strategy replay: choose one non-keep action per video by score; fallback keep (0 gain).
    feature_names = [
        "is_noop", "is_indb", "is_crossdb", "slot_norm", "visual_sim", "slot_sim",
        "sim_gain_over_slot", "sim_gain_over_mean", "win_sim", "win_sim_minus_visual",
        "rank_inv", "novelty_vs_all", "novelty_vs_other", "overlap_with_slot",
        "overlap_with_other", "slot_redundancy", "cand_len_norm", "slot_len_norm",
        "delta_tok_norm", "coverage_score", "start_norm", "win_global_cos",
        "win_contrast_l2", "temporal_energy_mix",
    ]
    by_vid = {}
    for i, v in enumerate(video_ids):
        by_vid.setdefault(v, []).append(i)

    def replay(score_fn, name, tie_break_sign=1):
        gains = []
        selected_nonkeep = []
        for v in video_ids_order(rows):
            idxs = by_vid.get(v, [])
            nonkeep = [i for i in idxs if labels[i] != "keep_original"]
            if not nonkeep:
                gains.append(0.0)
                continue
            best = max(nonkeep, key=lambda i: (score_fn(rows[i]), -i))
            gains.append(float(y[best]))
            selected_nonkeep.append(best)
        gains = np.asarray(gains)
        by_source = {}
        for i, v in enumerate(video_ids_order(rows)):
            by_source.setdefault(rows[by_vid[v][0]]["source_anon_key"], []).append(gains[i])
        return {
            "strategy": name,
            "n_videos": len(gains),
            "n_videos_with_nonkeep_actions": int(sum(1 for v in video_ids_order(rows) if any(labels[i] != "keep_original" for i in by_vid.get(v, [])))),
            "n_videos_selecting_nonkeep": len(selected_nonkeep),
            "mean_gain_per_all_video_cider_x100": round(float(np.mean(gains)), 8) if len(gains) else None,
            "macro_gain_per_source_cider_x100": round(float(np.mean([np.mean(v) for v in by_source.values()])), 8) if by_source else None,
            "mean_gain_selected_nonkeep_cider_x100": round(float(np.mean([gains[i] for i, v in enumerate(video_ids_order(rows)) if v in {rows[j]['video_id'] for j in selected_nonkeep}])), 8) if selected_nonkeep else None,
            "win_count_selected_nonkeep": int(sum(1 for j in selected_nonkeep if y[j] > 0)),
            "loss_count_selected_nonkeep": int(sum(1 for j in selected_nonkeep if y[j] < 0)),
            "tie_count_selected_nonkeep": int(sum(1 for j in selected_nonkeep if y[j] == 0)),
        }

    # Helper order preserving first-occurrence video order
    vid_order = []
    seen = set()
    for v in video_ids:
        if v not in seen:
            seen.add(v)
            vid_order.append(v)

    def video_ids_order(_rows):
        return vid_order

    # Replay score functions
    def score_text(r):
        return float(r["text_similarity_to_slot"])

    def score_visual(r):
        return float(r["visual_sim"])

    def score_visual_cov(r):
        return float(r["visual_coverage_score"])

    # Text similarity to all base captions (max Jaccard) also
    def score_text_all(r):
        return float(r["text_similarity_to_any_base"])

    replay_text = replay(score_text, "text_similarity_max_to_replaced_slot (Jaccard content words)")
    replay_text_all = replay(score_text_all, "text_similarity_max_to_any_base_caption")
    replay_visual = replay(score_visual, "visual_similarity_max_candidate_visual_sim")
    replay_cov = replay(score_visual_cov, "visual_coverage_heuristic_0.6_visual_sim_0.4_novelty")

    # Random deterministic strategy (numpy RNG seed 42 over nonkeep actions per video)
    rng = np.random.default_rng(42)
    rand_gains = []
    for v in vid_order:
        nonkeep = [i for i in by_vid.get(v, []) if labels[i] != "keep_original"]
        if nonkeep:
            rand_gains.append(float(y[int(rng.choice(nonkeep))]))
        else:
            rand_gains.append(0.0)
    rand_replay = {
        "strategy": "random_uniform_over_legal_nonkeep_seed42",
        "n_videos": len(rand_gains),
        "mean_gain_per_all_video_cider_x100": round(float(np.mean(rand_gains)), 8) if rand_gains else None,
    }

    # Duplicate output metrics
    nonkeep_pairs = 0
    identical_nonkeep_pairs = 0
    nonkeep_same_as_keep = 0
    n_nonkeep = 0
    n_videos_multi_nonkeep = 0
    for v in vid_order:
        idxs = by_vid.get(v, [])
        keep_idx = [i for i in idxs if labels[i] == "keep_original"]
        nonkeep = [i for i in idxs if labels[i] != "keep_original"]
        n_nonkeep += len(nonkeep)
        if len(nonkeep) >= 2:
            n_videos_multi_nonkeep += 1
        for a in range(len(nonkeep)):
            ia = nonkeep[a]
            for b in range(a + 1, len(nonkeep)):
                ib = nonkeep[b]
                nonkeep_pairs += 1
                if str(rows[ia]["caption"]).strip() == str(rows[ib]["caption"]).strip():
                    identical_nonkeep_pairs += 1
        if keep_idx:
            kc = str(rows[keep_idx[0]]["caption"]).strip()
            for i in nonkeep:
                if str(rows[i]["caption"]).strip() == kc:
                    nonkeep_same_as_keep += 1
    dup = {
        "n_nonkeep_records": n_nonkeep,
        "n_videos_with_multiple_nonkeep_actions": n_videos_multi_nonkeep,
        "n_nonkeep_unordered_within_video_pairs": nonkeep_pairs,
        "n_nonkeep_pairs_with_exact_identical_caption": identical_nonkeep_pairs,
        "ratio_nonkeep_pairs_identical": round(identical_nonkeep_pairs / nonkeep_pairs, 8) if nonkeep_pairs else None,
        "n_nonkeep_caption_exactly_equal_to_keep_caption": nonkeep_same_as_keep,
        "ratio_nonkeep_equal_to_keep": round(nonkeep_same_as_keep / n_nonkeep, 8) if n_nonkeep else None,
    }
    zero_stats = stats(zero, "zero_prediction")
    mean_stats = stats(pred_mean, "oof_fold_mean_baseline")
    med_stats = stats(pred_med, "oof_fold_median_baseline")
    out = {
        "scale": scale_name,
        "n_videos": len(vid_order),
        "n_rows": len(rows),
        "n_keep": int(is_keep.sum()),
        "n_nonkeep": int((~is_keep).sum()),
        "n_source_clusters": len(set(source_clusters)),
        "n_unique_generation_cache_keys": len({r["cache_key"] for r in rows}),
        "n_cache_missing": int(sum(1 for r in rows if not r["cache_file_exists"])),
        "n_pairwise_training_pairs_gt_1e-4": pair_count(y, video_ids),
        "utility_summary": {
            "mean_all": round(float(np.mean(y)), 8),
            "mean_keep": round(float(np.mean(y[is_keep])), 8),
            "mean_nonkeep": round(float(np.mean(y[~is_keep])), 8),
            "std_nonkeep": round(float(np.std(y[~is_keep])), 8),
            "sum_abs_all": round(float(np.sum(np.abs(y))), 8),
            "sum_abs_nonkeep": round(float(np.sum(np.abs(y[~is_keep]))), 8),
            "positive_nonkeep": int(np.sum(y[~is_keep] > 0)),
            "negative_nonkeep": int(np.sum(y[~is_keep] < 0)),
            "zero_nonkeep": int(np.sum(y[~is_keep] == 0)),
        },
        "zero_prediction_mae": zero_stats,
        "oof_fold_mean_baseline": mean_stats,
        "oof_fold_median_baseline": med_stats,
        "fold_assignment_audit": fold_stats,
        "simple_strategy_replay": {
            "keep_original_baseline_gain": 0.0,
            "text_similarity_max_to_replaced_slot": replay_text,
            "text_similarity_max_to_any_base_caption": replay_text_all,
            "visual_similarity_max_candidate_visual_sim": replay_visual,
            "visual_coverage_heuristic": replay_cov,
            "random_uniform": rand_replay,
            "original_U_oof_predictor_replay": "NOT_IDENTIFIABLE: OOF predictions and trained model weights were not persisted; only calibrator summary/margin JSON exists.",
        },
        "duplicate_generation_outputs": dup,
        "feature_names": feature_names,
    }
    return out


def main():
    t0 = time.time()
    rcfg = json.load(open(RUN / "SERVER_RUNTIME_CONFIG.json"))
    exp = json.load(open(RUN / "V2_RESERVE_EXPANSION_MANIFEST.json"))
    base = json.load(open(rcfg["base_ext_json"]))
    indb = json.load(open(rcfg["indb_pool_json"]))
    cross = json.load(open(rcfg["crossdb_pool_json"]))
    refs = json.load(open(rcfg["references_json"]))
    base_man = json.load(open(rcfg["source_split_manifest_path"]))
    v2c = base_man["video_to_cluster"]
    q_dir = Path(rcfg["frame_qformer_cache_dir"])
    gen_dir = RUN / "caches/gen_cache"
    ckpt_sha = hashlib.sha256(Path(rcfg["evcap_msrvtt_checkpoint"]).read_bytes()).hexdigest()
    tok = load_production_prompt_tokenizer(Path(rcfg["vicuna_7b_v13_local_dir"]), allow_local_proxy=False)
    frozen_idf = build_frozen_cider_corpus_idf(refs, base_man["splits_videos"]["train_512"], corpus_name="train_512_source_isolated")
    ns = SimpleNamespace(model_identity_sha256=ckpt_sha, precision_mode=str(rcfg.get("precision_mode", "fp16")), backend_kind="real_frozen_evcap_gpu")
    decode_cfg = {"num_beams": 3, "max_new_tokens": 30, "min_length": 1, "do_sample": False, "repetition_penalty": 1.0, "length_penalty": 1.0, "seed": 42}

    tiers = ["train_512", "train_2048", "train_3972"]
    tier_vids = {t: [v for v in exp["tiers_videos"][t] if (q_dir / f"{v}.npy").is_file()] for t in tiers}
    print("tier_vids", {k: len(v) for k, v in tier_vids.items()}, flush=True)
    all_vids = list(tier_vids["train_3972"])
    assert set(tier_vids["train_512"]).issubset(set(tier_vids["train_2048"]))
    assert set(tier_vids["train_2048"]).issubset(set(tier_vids["train_3972"]))

    rows = []
    video_records = []
    missing_captions = 0
    for idx, vid in enumerate(all_vids):
        frames = np.load(q_dir / f"{vid}.npy")
        base_caps = list(base.get(vid, []))[:5]
        ip = indb.get(vid, [])
        cp = cross.get(vid, [])
        actions, eliminations, bundle = build_actions_with_audit(vid, frames, base_caps, ip, cp, v2c, tok)
        t_win, _ = select_target_and_placebo_windows(frames)
        # base generation (keep)
        keep_key = BaseGeneratorBridge.make_gen_cache_key(ns, vid, base_caps, decode_cfg)
        keep_path = gen_dir / keep_key[:2] / f"{keep_key}.json"
        keep_payload = json.load(open(keep_path)) if keep_path.is_file() else None
        if keep_payload is None:
            missing_captions += 1
        keep_caption = keep_payload.get("caption") if keep_payload else None
        base_sc = compute_cider_d_per_sample({vid: keep_caption or ""}, refs, video_ids=[vid], frozen_idf=frozen_idf)[vid] * 100.0
        vid_rows = []
        for label, mv in actions:
            ev = base_caps if label == "keep_original" else list(mv.new_evidence)
            key = keep_key if label == "keep_original" else BaseGeneratorBridge.make_gen_cache_key(ns, vid, ev, decode_cfg)
            path = gen_dir / key[:2] / f"{key}.json"
            payload = json.load(open(path)) if path.is_file() else None
            caption = payload.get("caption") if payload else None
            if label != "keep_original" and payload is None:
                missing_captions += 1
            if label == "keep_original":
                util = 0.0
                rep_sc = base_sc
            else:
                rep_sc = compute_cider_d_per_sample({vid: caption or ""}, refs, video_ids=[vid], frozen_idf=frozen_idf)[vid] * 100.0
                util = float(rep_sc - base_sc)
            feat = extract_move_feature_vector(frames, base_caps, mv, t_win)
            cand_words = set(extract_content_words(mv.candidate_text))
            slot_words = set(extract_content_words(base_caps[mv.slot_index])) if 0 <= mv.slot_index < len(base_caps) else set()
            all_base_words = set()
            for c in base_caps:
                all_base_words.update(extract_content_words(c))
            crowd = extract_content_words(mv.candidate_text)
            nov = len(cand_words - all_base_words) / max(1, len(cand_words)) if cand_words else 0.0
            r = {
                "video_id": vid,
                "video_anon_key": anon(vid),
                "source_anon_key": anon(v2c.get(vid, f"SINGLETON::{vid}")),
                "action_label": label,
                "pool_source": mv.pool_source,
                "slot_index": mv.slot_index,
                "candidate_text": mv.candidate_text,
                "candidate_video_id": mv.candidate_video_id,
                "candidate_rank": mv.candidate_rank,
                "visual_sim": float(mv.visual_sim),
                "orig_prompt_tokens": mv.orig_prompt_tokens,
                "new_prompt_tokens": mv.new_prompt_tokens,
                "delta_tokens": mv.delta_tokens,
                "new_evidence": list(ev),
                "raw_candidate_pool_present": {"in_db": vid in indb, "cross_db": vid in cross},
                "cache_key": key,
                "cache_file_relpath": f"caches/gen_cache/{key[:2]}/{key}.json",
                "cache_file_exists": bool(path.is_file()),
                "caption": caption,
                "utility_y_cider_x100": float(util),
                "features": [float(x) for x in feat],
                "text_similarity_to_slot": jaccard(cand_words, slot_words),
                "text_similarity_to_any_base": max((jaccard(cand_words, set(extract_content_words(c))) for c in base_caps), default=0.0),
                "visual_similarity": float(mv.visual_sim),
                "visual_coverage_score": 0.6 * float(mv.visual_sim) + 0.4 * nov,
                "scales": {
                    "U1": vid in set(tier_vids["train_512"]),
                    "U2": vid in set(tier_vids["train_2048"]),
                    "U3": vid in set(tier_vids["train_3972"]),
                },
                "fold_by_scale": {},
            }
            rows.append(r)
            vid_rows.append(r)
        video_records.append({
            "video_id": vid,
            "video_anon_key": anon(vid),
            "source_anon_key": anon(v2c.get(vid, f"SINGLETON::{vid}")),
            "scales": {"U1": vid in set(tier_vids["train_512"]), "U2": vid in set(tier_vids["train_2048"]), "U3": True},
            "base_captions": base_caps,
            "pool_presence": {"in_db": vid in indb, "cross_db": vid in cross},
            "raw_pool_counts": {"in_db": len(ip), "cross_db": len(cp)},
            "raw_indb_candidates": ip if len(ip) <= 25 else ip[:25],
            "raw_crossdb_candidates": cp if len(cp) <= 25 else cp[:25],
            "candidate_bundle_stats": bundle.get("stats"),
            "n_legal_in_db_moves": len(bundle.get("in_db_moves", [])),
            "n_legal_cross_db_moves": len(bundle.get("cross_db_moves", [])),
            "n_selected_actions": len(actions),
            "selected_action_labels": [l for l, _ in actions],
            "eliminations": eliminations,
        })
        if (idx + 1) % 500 == 0:
            print(f"processed {idx+1}/{len(all_vids)} rows={len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    # Assign per-scale source-grouped folds exactly as original calibrator would per scale.
    for name, tier in (("U1", "train_512"), ("U2", "train_2048"), ("U3", "train_3972")):
        vset = set(tier_vids[tier])
        scale_rows = [r for r in rows if r["video_id"] in vset]
        sc = [v2c.get(r["video_id"], f"SINGLETON::{r['video_id']}") for r in scale_rows]
        folds, _ = build_source_grouped_folds(sc, n_folds=5, seed=42)
        for r, f in zip(scale_rows, folds):
            r["fold_by_scale"][name] = int(f)

    # Save actions jsonl gz
    act_path = OUT / "U0_RECOVERED_ACTIONS.jsonl.gz"
    with gzip.open(act_path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pool_path = OUT / "U0_VIDEO_POOL_AUDIT.jsonl.gz"
    with gzip.open(pool_path, "wt", encoding="utf-8") as f:
        for r in video_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compute per-scale metrics
    scale_metrics = {}
    coverage = {}
    for name, tier in (("U1", "train_512"), ("U2", "train_2048"), ("U3", "train_3972")):
        vset = set(tier_vids[tier])
        scale_rows = [r for r in rows if r["video_id"] in vset]
        y = [r["utility_y_cider_x100"] for r in scale_rows]
        sc = [v2c.get(r["video_id"], f"SINGLETON::{r['video_id']}") for r in scale_rows]
        m = metrics_for_scale(scale_rows, name, sc, y)
        scale_metrics[name] = m
        # Coverage / video pool audit per scale
        vids_s = [v for v in tier_vids[tier]]
        n_v = len(vids_s)
        n_in_db = sum(1 for v in vids_s if v in indb)
        n_cross = sum(1 for v in vids_s if v in cross)
        n_both_missing = sum(1 for v in vids_s if (v not in indb and v not in cross))
        n_only_keep = sum(1 for v in vids_s if not any(r["action_label"] != "keep_original" for r in scale_rows if r["video_id"] == v))
        n_nonkeep = sum(1 for r in scale_rows if r["action_label"] != "keep_original")
        label_counts = {}
        for r in scale_rows:
            label_counts[r["action_label"]] = label_counts.get(r["action_label"], 0) + 1
        elim_counts = {}
        for vr in video_records:
            if vr["video_id"] in vset:
                for e in vr["eliminations"]:
                    k = f"{e['label']}:{e['reason']}"
                    elim_counts[k] = elim_counts.get(k, 0) + 1
        # cache stats
        unique_keys = {r["cache_key"] for r in scale_rows}
        cache_missing = sum(1 for r in scale_rows if not r["cache_file_exists"])
        hit_flag_counts = {}
        for r in scale_rows:
            if r["cache_file_exists"]:
                d = json.load(open(RUN / r["cache_file_relpath"]))
                k = str(d.get("cache_hit"))
                hit_flag_counts[k] = hit_flag_counts.get(k, 0) + 1
        coverage[name] = {
            "n_videos": n_v,
            "n_action_records": len(scale_rows),
            "n_keep": len(vids_s),
            "n_nonkeep": n_nonkeep,
            "videos_with_in_db_pool_key": n_in_db,
            "videos_with_cross_db_pool_key": n_cross,
            "videos_missing_both_pool_keys": n_both_missing,
            "videos_with_only_keep_action": n_only_keep,
            "action_label_counts": label_counts,
            "elimination_reason_counts": elim_counts,
            "n_unique_generation_cache_keys": len(unique_keys),
            "n_cache_missing": cache_missing,
            "stored_cache_hit_field_counts": hit_flag_counts,
            "n_pairwise_training_pairs": pair_count(y, [r["video_id"] for r in scale_rows]),
            "n_unique_generated_caption_strings": len({r["caption"] for r in scale_rows}),
            "n_nonkeep_cache_keys_shared_with_keep_key": len({r["cache_key"] for r in scale_rows if r["action_label"] != "keep_original"} & {r["cache_key"] for r in scale_rows if r["action_label"] == "keep_original"}),
        }
    out = {
        "schema_version": "uarcap_u0_recovery_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "n_all_videos_processed": len(all_vids),
        "n_all_action_rows": len(rows),
        "missing_caption_cache_entries": missing_captions,
        "feature_dim": FEATURE_DIM,
        "feature_names": scale_metrics["U1"]["feature_names"],
        "baseline_replay": scale_metrics,
        "action_coverage_by_scale": coverage,
        "assets": {
            "actions_jsonl_gz": str(act_path),
            "actions_jsonl_gz_sha256": hashlib.sha256(act_path.read_bytes()).hexdigest(),
            "pool_audit_jsonl_gz": str(pool_path),
            "pool_audit_jsonl_gz_sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest(),
        },
    }
    (OUT / "U0_RECOVERY_RAW.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("DONE", out["elapsed_sec"], "rows", len(rows), "missing_caps", missing_captions)
    for k, m in scale_metrics.items():
        print(k, m["n_videos"], m["n_rows"], m["n_nonkeep"], "pairs", m["n_pairwise_training_pairs_gt_1e-4"],
              "zero_mae", m["zero_prediction_mae"]["mae_all"],
              "mean_mae", m["oof_fold_mean_baseline"]["mae_all"],
              "med_mae", m["oof_fold_median_baseline"]["mae_all"],
              "text_gain", m["simple_strategy_replay"]["text_similarity_max_to_replaced_slot"]["mean_gain_per_all_video_cider_x100"],
              "vis_gain", m["simple_strategy_replay"]["visual_similarity_max_candidate_visual_sim"]["mean_gain_per_all_video_cider_x100"],
              "dup_nk", m["duplicate_generation_outputs"]["ratio_nonkeep_pairs_identical"],
              "nk_eq_keep", m["duplicate_generation_outputs"]["ratio_nonkeep_equal_to_keep"])


if __name__ == "__main__":
    main()
