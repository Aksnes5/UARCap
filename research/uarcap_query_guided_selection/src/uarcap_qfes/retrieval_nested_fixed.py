"""Fixed strict-membership nested retrieval + §16.1 metadata-vs-order-vs-text diff classifier."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json


def verify_duplicate_caption_embedding_equivalence(
    embeddings: np.ndarray,
    groups: Mapping[str, Sequence[str]],
    id2row: Mapping[str, int],
    atol: float = 0.0,
) -> dict[str, Any]:
    checked = 0
    multi = 0
    divergent: list[dict[str, Any]] = []
    max_diff = 0.0
    for cap, cids in groups.items():
        checked += 1
        if len(cids) <= 1:
            continue
        multi += 1
        ref = np.asarray(embeddings[id2row[cids[0]]], dtype=np.float32)
        gmax = 0.0
        for cid in cids[1:]:
            vec = np.asarray(embeddings[id2row[cid]], dtype=np.float32)
            diff = float(np.max(np.abs(ref - vec)))
            if diff > gmax:
                gmax = diff
        if gmax > max_diff:
            max_diff = gmax
        if gmax > atol:
            divergent.append({"caption": cap, "n_clips": len(cids), "max_abs_diff": gmax})
    return {
        "checked_groups": checked,
        "multi_clip_groups": multi,
        "atol": atol,
        "max_abs_diff": max_diff,
        "exact_equivalence": len(divergent) == 0,
        "n_divergent_groups": len(divergent),
        "divergent_examples": divergent[:10],
    }


def build_strict_scale_groups(
    full_ids: Sequence[str],
    scale_sets: Mapping[str, set[str]],
    id2row: Mapping[str, int],
    brief_captions: Sequence[str],
    topics: Sequence[str],
) -> tuple[
    list[str],
    dict[str, list[str]],
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, list[str]]],
    dict[str, np.ndarray],
]:
    full_groups: dict[str, list[str]] = {}
    order: list[str] = []
    for cid in full_ids:
        cap = brief_captions[id2row[cid]]
        if cap not in full_groups:
            full_groups[cap] = []
            order.append(cap)
        full_groups[cap].append(cid)
    for cap in full_groups:
        full_groups[cap].sort()

    scale_clip_ids: dict[str, dict[str, list[str]]] = {}
    scale_topics: dict[str, dict[str, list[str]]] = {}
    idx_by_scale: dict[str, np.ndarray] = {}
    for s, allowed in scale_sets.items():
        s_clips: dict[str, list[str]] = {}
        s_topics: dict[str, list[str]] = {}
        active: list[int] = []
        for gi, cap in enumerate(order):
            in_s = [c for c in full_groups[cap] if c in allowed]
            if in_s:
                active.append(gi)
                s_clips[cap] = in_s
                s_topics[cap] = sorted({topics[id2row[c]] for c in in_s})
        scale_clip_ids[s] = s_clips
        scale_topics[s] = s_topics
        idx_by_scale[s] = np.asarray(active, dtype=np.int64)
    return order, full_groups, scale_clip_ids, scale_topics, idx_by_scale


def audit_top20_strict_manifest_membership(
    top20_by_query: Mapping[str, Sequence[Mapping[str, Any]]],
    allowed_clip_ids: set[str],
    expected_k: int = 20,
) -> dict[str, Any]:
    total_q = 0
    total_e = 0
    leaked_e = 0
    total_c = 0
    leaked_c = 0
    empty_c = 0
    dup_caps = 0
    short_k = 0
    near_ties = 0
    for _, entries in top20_by_query.items():
        total_q += 1
        if len(entries) < expected_k:
            short_k += 1
        seen: set[str] = set()
        scores: list[float] = []
        for e in entries:
            total_e += 1
            cap = str(e["caption"])
            if cap in seen:
                dup_caps += 1
            seen.add(cap)
            scores.append(float(e["score"]))
            cids = list(e.get("clip_ids", []))
            if not cids:
                empty_c += 1
            total_c += len(cids)
            bad = [c for c in cids if c not in allowed_clip_ids]
            if bad:
                leaked_e += 1
                leaked_c += len(bad)
        for i in range(len(scores) - 1):
            if abs(scores[i] - scores[i + 1]) <= 1e-4:
                near_ties += 1
    passed = leaked_e == 0 and leaked_c == 0 and empty_c == 0 and dup_caps == 0 and short_k == 0
    return {
        "passed": passed,
        "total_queries": total_q,
        "total_entries": total_e,
        "leaked_entries": leaked_e,
        "total_clips": total_c,
        "leaked_clips": leaked_c,
        "empty_clip_entries": empty_c,
        "duplicate_caption_queries": dup_caps,
        "short_k_queries": short_k,
        "fp16_near_tie_adjacent_pairs": near_ties,
    }


def classify_retrieval_repair_impact(
    legacy_top20: Mapping[str, Sequence[Mapping[str, Any]]],
    fixed_top20: Mapping[str, Sequence[Mapping[str, Any]]],
    k: int = 7,
) -> dict[str, Any]:
    """§16.1 repair impact classifier: distinguishes metadata-only vs rank-order vs actual text input change.

    Ensures historical Text-only runs are ONLY re-executed if actual input caption texts changed
    (never blindly recomputing when only out-of-manifest clip_ids metadata changed!).
    """
    keys = sorted(set(legacy_top20) & set(fixed_top20))
    n_meta_only = 0
    n_rank_changed_same_set = 0
    n_topk_text_changed = 0
    for q in keys:
        old_e = legacy_top20[q]
        new_e = fixed_top20[q]
        old_caps_k = [str(e["caption"]) for e in old_e[:k]]
        new_caps_k = [str(e["caption"]) for e in new_e[:k]]
        old_caps_20 = [str(e["caption"]) for e in old_e[:20]]
        new_caps_20 = [str(e["caption"]) for e in new_e[:20]]
        old_meta = [list(e.get("clip_ids", [])) for e in old_e[:20]]
        new_meta = [list(e.get("clip_ids", [])) for e in new_e[:20]]
        if old_caps_k != new_caps_k:
            n_topk_text_changed += 1
        elif old_caps_20 != new_caps_20:
            n_rank_changed_same_set += 1
        elif old_meta != new_meta:
            n_meta_only += 1
    return {
        "n_queries_compared": len(keys),
        "k": k,
        "n_metadata_only_changed": n_meta_only,
        "n_top20_rank_changed_topk_same": n_rank_changed_same_set,
        "n_actual_topk_text_changed": n_topk_text_changed,
        "requires_textonly_rerun": n_topk_text_changed > 0,
        "requires_visual_fusion_rerun": (n_meta_only > 0 or n_topk_text_changed > 0),
    }


def compare_top20_set_vs_rank(
    cand_a: Mapping[str, Sequence[Mapping[str, Any]]],
    cand_b: Mapping[str, Sequence[Mapping[str, Any]]],
    tie_tol: float = 5e-4,
) -> dict[str, Any]:
    keys = sorted(set(cand_a) & set(cand_b))
    top1_eq = 0
    top1_tie = 0
    rank_eq = 0
    set_eq = 0
    ov5 = 0
    ov20 = 0
    for k in keys:
        a = [e["caption"].strip().lower() for e in cand_a[k][:20]]
        b = [e["caption"].strip().lower() for e in cand_b[k][:20]]
        if a and b and a[0] == b[0]:
            top1_eq += 1
        elif a and b and abs(float(cand_a[k][0]["score"]) - float(cand_b[k][0]["score"])) <= tie_tol:
            top1_tie += 1
        if a == b:
            rank_eq += 1
        if set(a) == set(b):
            set_eq += 1
        ov5 += len(set(a[:5]) & set(b[:5]))
        ov20 += len(set(a) & set(b))
    n = len(keys)
    return {
        "n_keys": n,
        "top1_exact": top1_eq,
        "top1_diff_within_fp16_tie": top1_tie,
        "top20_rank_exact": rank_eq,
        "top20_set_exact": set_eq,
        "top5_overlap": f"{ov5}/{5 * n}",
        "top20_overlap": f"{ov20}/{20 * n}",
    }


def retrieve_nested_cpu_reference(
    query_ids: Sequence[str],
    query_vectors: np.ndarray,
    full_ids: Sequence[str],
    scale_sets: Mapping[str, set[str]],
    id2row: Mapping[str, int],
    brief_captions: Sequence[str],
    topics: Sequence[str],
    text_embeddings: np.ndarray,
    topk: int = 20,
    key_prefix: str = "datasets/MSRVTT-v2/videos/",
    key_suffix: str = ".mp4",
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    order, full_groups, scale_clip_ids, scale_topics, idx_by_scale = build_strict_scale_groups(
        full_ids, scale_sets, id2row, brief_captions, topics
    )
    equiv = verify_duplicate_caption_embedding_equivalence(text_embeddings, full_groups, id2row, atol=1e-6)
    if not equiv["exact_equivalence"]:
        raise RuntimeError(f"Duplicate captions diverge in embedding space: {equiv['max_abs_diff']}")
    rep_rows = np.asarray([id2row[full_groups[cap][0]] for cap in order], dtype=np.int64)
    X = np.asarray(text_embeddings[rep_rows], dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Q = np.asarray(query_vectors, dtype=np.float32)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    sc_all = Q @ X.T

    outputs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    audits: dict[str, Any] = {"embedding_equivalence": equiv, "scale_audits": {}}
    for scale, idxs in idx_by_scale.items():
        s_out: dict[str, list[dict[str, Any]]] = {}
        sub = sc_all[:, idxs]
        k_eff = min(topk, len(idxs))
        for qi, qid in enumerate(query_ids):
            ranked = sorted(range(len(idxs)), key=lambda j: (-float(sub[qi, j]), int(idxs[j])))[:k_eff]
            key = f"{key_prefix}{qid}{key_suffix}" if key_prefix or key_suffix else str(qid)
            s_out[key] = [
                {
                    "caption": order[int(idxs[j])],
                    "score": float(sub[qi, j]),
                    "clip_ids": list(scale_clip_ids[scale][order[int(idxs[j])]]),
                    "topics": list(scale_topics[scale][order[int(idxs[j])]]),
                }
                for j in ranked
            ]
        outputs[scale] = s_out
        audits["scale_audits"][scale] = audit_top20_strict_manifest_membership(s_out, scale_sets[scale], expected_k=k_eff)
    return outputs, audits


def run_server_xclip_nested_retrieval(
    csv_path: str | Path,
    emb_path: str | Path,
    qemb_path: str | Path,
    qimg_path: str | Path,
    qids_path: str | Path,
    xclip_dir: str | Path,
    xclip_ckpt: str | Path,
    full_manifest_path: str | Path,
    scale_manifest_paths: Mapping[str, str | Path],
    out_dir: str | Path,
    output_prefix: str = "chain_a",
    batch_size: int = 8,
    chunk_size: int = 100000,
    topk: int = 20,
    key_prefix: str = "datasets/MSRVTT-v2/videos/",
    key_suffix: str = ".mp4",
) -> dict[str, Any]:
    """Server GPU batched prompt-conditioned X-CLIP nested retrieval with strict per-scale clip_ids."""
    import torch
    import torch.nn.functional as F

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(10 ** 9)
    ids, brief, topic = [], [], []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        h = next(r)
        i_id, i_b, i_t = h.index("ID"), h.index("Brief Caption"), h.index("Topic")
        for row in r:
            if row:
                ids.append(row[i_id].strip())
                brief.append(row[i_b].strip())
                topic.append(row[i_t].strip().lower() or "unknown")
    id2row = {c: i for i, c in enumerate(ids)}

    def _read_m(p: str | Path) -> list[str]:
        return [ln.strip().split("\t")[0] for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("clip_id")]

    full_ids = _read_m(full_manifest_path)
    scale_sets = {s: set(_read_m(p)) for s, p in scale_manifest_paths.items()}
    order, full_groups, scale_clip_ids, scale_topics, idx_by_scale = build_strict_scale_groups(
        full_ids, scale_sets, id2row, brief, topic
    )
    E = np.load(emb_path, mmap_mode="r")
    equiv = verify_duplicate_caption_embedding_equivalence(E, full_groups, id2row, atol=1e-5)
    if not equiv["exact_equivalence"]:
        raise RuntimeError(f"Duplicate captions diverge in text embeddings: {equiv['divergent_examples'][:3]}")

    rep_rows = np.asarray([id2row[full_groups[cap][0]] for cap in order], dtype=np.int64)
    X = torch.from_numpy(np.array(E[rep_rows], dtype=np.float16, copy=True)).cuda()
    qids = [ln.strip() for ln in Path(qids_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    Q = F.normalize(torch.from_numpy(np.array(np.load(qemb_path), copy=True)).cuda().float(), dim=1).half()
    QI = torch.from_numpy(np.array(np.load(qimg_path), copy=True)).cuda().half()

    class _NullLog:
        def info(self, msg: Any) -> None:
            pass

    prev = os.getcwd()
    sys.path.insert(0, str(xclip_dir))
    os.chdir(str(xclip_dir))
    try:
        import clip  # noqa: F401
        from models import xclip_all as xclip

        sd = torch.load(str(xclip_ckpt), map_location="cpu")["model"]
        model = xclip.build_model(
            sd, T=16, droppath=0.0, use_checkpoint=False, logger=_NullLog(),
            prompts_alpha=0.1, prompts_layers=2, use_cache=True, mit_layers=1, text_batch_size=0,
        ).cuda().eval()
    finally:
        os.chdir(prev)

    N = X.shape[0]
    scales = list(scale_manifest_paths.keys())
    best = {s: {"v": torch.full((len(qids), topk), -1e9, device="cuda"), "i": torch.zeros((len(qids), topk), dtype=torch.long, device="cuda")} for s in scales}
    chunk_cols: dict[str, dict[int, tuple[Any, int]]] = {s: {} for s in scales}
    for s in scales:
        ids_s = idx_by_scale[s]
        for st in range(0, N, chunk_size):
            lo = int(np.searchsorted(ids_s, st, side="left"))
            hi = int(np.searchsorted(ids_s, st + chunk_size, side="left"))
            if hi > lo:
                chunk_cols[s][st] = (torch.from_numpy((ids_s[lo:hi] - st).astype(np.int64)).cuda(), hi - lo)

    t0 = time.time()
    for qs in range(0, len(qids), batch_size):
        b = min(batch_size, len(qids) - qs)
        qv, img = Q[qs : qs + b], QI[qs : qs + b]
        cur = {s: {"v": torch.full((b, topk), -1e9, device="cuda"), "i": torch.zeros((b, topk), dtype=torch.long, device="cuda")} for s in scales}
        for st in range(0, N, chunk_size):
            xc = X[st : st + chunk_size].unsqueeze(0).expand(b, -1, -1)
            with torch.no_grad(), torch.cuda.amp.autocast():
                tf = xc + model.prompts_generator(xc, img)
                sc = torch.bmm(qv.unsqueeze(1), F.normalize(tf.float(), dim=2).transpose(1, 2)).squeeze(1)
            for s in scales:
                if st not in chunk_cols[s]:
                    continue
                cols_t, n_c = chunk_cols[s][st]
                sub = sc.index_select(1, cols_t)
                v, idx_l = torch.topk(sub, min(topk, n_c), dim=1)
                idx_g = cols_t[idx_l] + st
                av, ai = torch.cat([cur[s]["v"], v], dim=1), torch.cat([cur[s]["i"], idx_g], dim=1)
                cur[s]["v"], sel = torch.topk(av, topk, dim=1)
                cur[s]["i"] = torch.gather(ai, 1, sel)
        for s in scales:
            av = torch.cat([best[s]["v"][qs : qs + b], cur[s]["v"]], dim=1)
            ai = torch.cat([best[s]["i"][qs : qs + b], cur[s]["i"]], dim=1)
            best[s]["v"][qs : qs + b], sel = torch.topk(av, topk, dim=1)
            best[s]["i"][qs : qs + b] = torch.gather(ai, 1, sel)

    receipt: dict[str, Any] = {
        "schema": "uarcap_v3.retrieval_nested_fixed_receipt.v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_queries": len(qids),
        "embedding_equivalence": equiv,
        "scales": {},
    }
    for s in scales:
        out: dict[str, list[dict[str, Any]]] = {}
        for qi, qid in enumerate(qids):
            key = f"{key_prefix}{qid}{key_suffix}" if key_prefix or key_suffix else qid
            out[key] = [
                {
                    "caption": order[gi],
                    "score": float(val),
                    "clip_ids": list(scale_clip_ids[s][order[gi]]),
                    "topics": list(scale_topics[s][order[gi]]),
                }
                for gi, val in zip(best[s]["i"][qi].cpu().tolist(), best[s]["v"][qi].float().cpu().tolist())
            ]
        audit = audit_top20_strict_manifest_membership(out, scale_sets[s], expected_k=topk)
        if not audit["passed"]:
            raise RuntimeError(f"Strict manifest audit FAILED for {s}: {audit}")
        dest = out_path / f"{output_prefix}_{s}_top20.json"
        atomic_write_json(dest, out, indent=1, sort_keys=False)
        receipt["scales"][s] = {"output_path": str(dest), "audit": audit}
    atomic_write_json(out_path / f"{output_prefix}_retrieval_receipt.json", receipt)
    return receipt
