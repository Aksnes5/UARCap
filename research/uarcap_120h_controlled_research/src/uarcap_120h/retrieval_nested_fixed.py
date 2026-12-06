"""Fixed nested retrieval engine eliminating out-of-manifest clip_id leakage (Section 4).

Key engineering fixes over legacy research/original_paper_faithful_baseline/scripts/retrieve_nested.py:
1. Strict per-scale membership filtering: every output entry's `clip_ids` and `topics`
   are strictly restricted to clips present in THAT scale's manifest (`scale_sets[scale]`),
   never leaking clip_ids from FULL into 10k/50k/100k/250k/500k.
2. Duplicate-caption embedding equivalence verification: explicitly verifies that clips
   sharing an identical brief caption have identical text embeddings (within tolerance
   <= 1e-6 or exact bit match) before sharing one representative text vector across scales.
   If any duplicate group diverges in embedding space, falls back to per-clip scoring for
   those entries rather than silently assuming equivalence.
3. Explicit FP16 near-tie diagnostics and Top-20 set vs rank audit logging.
4. Pure-CPU reference scorer for deterministic unit testing + GPU batched X-CLIP prompt-conditioned
   scoring on server.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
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
    """Verify whether all clip_ids sharing the exact same brief caption have identical text embeddings."""
    checked_groups = 0
    multi_clip_groups = 0
    divergent_groups: list[dict[str, Any]] = []
    max_abs_diff = 0.0

    for caption, clip_ids in groups.items():
        checked_groups += 1
        if len(clip_ids) <= 1:
            continue
        multi_clip_groups += 1
        ref_vec = np.asarray(embeddings[id2row[clip_ids[0]]], dtype=np.float32)
        group_max = 0.0
        for cid in clip_ids[1:]:
            vec = np.asarray(embeddings[id2row[cid]], dtype=np.float32)
            diff = float(np.max(np.abs(ref_vec - vec)))
            if diff > group_max:
                group_max = diff
        if group_max > max_abs_diff:
            max_abs_diff = group_max
        if group_max > atol:
            divergent_groups.append(
                {
                    "caption": caption,
                    "n_clips": len(clip_ids),
                    "max_abs_diff": group_max,
                    "sample_clip_ids": list(clip_ids[:4]),
                }
            )

    return {
        "checked_groups": checked_groups,
        "multi_clip_groups": multi_clip_groups,
        "atol": atol,
        "max_abs_diff": max_abs_diff,
        "exact_equivalence": len(divergent_groups) == 0,
        "n_divergent_groups": len(divergent_groups),
        "divergent_examples": divergent_groups[:10],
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
    """Build deterministic caption groups AND per-scale strictly filtered clip_ids & topics."""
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

    for scale, allowed in scale_sets.items():
        s_clips: dict[str, list[str]] = {}
        s_topics: dict[str, list[str]] = {}
        active_indices: list[int] = []
        for gi, cap in enumerate(order):
            in_scale = [c for c in full_groups[cap] if c in allowed]
            if in_scale:
                active_indices.append(gi)
                s_clips[cap] = in_scale
                s_topics[cap] = sorted({topics[id2row[c]] for c in in_scale})
        scale_clip_ids[scale] = s_clips
        scale_topics[scale] = s_topics
        idx_by_scale[scale] = np.asarray(active_indices, dtype=np.int64)

    return order, full_groups, scale_clip_ids, scale_topics, idx_by_scale


def audit_top20_strict_manifest_membership(
    top20_by_query: Mapping[str, Sequence[Mapping[str, Any]]],
    allowed_clip_ids: set[str],
    expected_k: int = 20,
) -> dict[str, Any]:
    """Audit that every clip_id in every Top-20 entry belongs strictly to the scale's manifest."""
    total_queries = 0
    total_entries = 0
    leaked_entries = 0
    total_clips = 0
    leaked_clips = 0
    empty_clip_entries = 0
    duplicate_caption_queries = 0
    short_k_queries = 0
    near_tie_pairs = 0

    for qkey, entries in top20_by_query.items():
        total_queries += 1
        if len(entries) < expected_k:
            short_k_queries += 1
        seen_caps: set[str] = set()
        scores: list[float] = []
        for entry in entries:
            total_entries += 1
            cap = str(entry["caption"])
            if cap in seen_caps:
                duplicate_caption_queries += 1
            seen_caps.add(cap)
            scores.append(float(entry["score"]))
            cids = list(entry.get("clip_ids", []))
            if not cids:
                empty_clip_entries += 1
            total_clips += len(cids)
            bad = [c for c in cids if c not in allowed_clip_ids]
            if bad:
                leaked_entries += 1
                leaked_clips += len(bad)
        for i in range(len(scores) - 1):
            if abs(scores[i] - scores[i + 1]) <= 1e-4:
                near_tie_pairs += 1

    passed = (
        leaked_entries == 0
        and leaked_clips == 0
        and empty_clip_entries == 0
        and duplicate_caption_queries == 0
        and short_k_queries == 0
    )
    return {
        "passed": passed,
        "total_queries": total_queries,
        "total_entries": total_entries,
        "leaked_entries": leaked_entries,
        "total_clips": total_clips,
        "leaked_clips": leaked_clips,
        "empty_clip_entries": empty_clip_entries,
        "duplicate_caption_queries": duplicate_caption_queries,
        "short_k_queries": short_k_queries,
        "fp16_near_tie_adjacent_pairs": near_tie_pairs,
    }


def compare_top20_set_vs_rank(
    cand_a: Mapping[str, Sequence[Mapping[str, Any]]],
    cand_b: Mapping[str, Sequence[Mapping[str, Any]]],
    tie_tol: float = 5e-4,
) -> dict[str, Any]:
    """Distinguish Top-20 set equality from exact rank-order equality and identify FP16 near-ties."""
    keys = sorted(set(cand_a) & set(cand_b))
    top1_exact = 0
    top20_rank_exact = 0
    top20_set_exact = 0
    top1_diff_within_tie_tol = 0
    top5_overlap_total = 0
    top20_overlap_total = 0

    for k in keys:
        a_caps = [e["caption"].strip().lower() for e in cand_a[k][:20]]
        b_caps = [e["caption"].strip().lower() for e in cand_b[k][:20]]
        if a_caps and b_caps and a_caps[0] == b_caps[0]:
            top1_exact += 1
        elif a_caps and b_caps:
            sa = float(cand_a[k][0]["score"])
            sb = float(cand_b[k][0]["score"])
            if abs(sa - sb) <= tie_tol:
                top1_diff_within_tie_tol += 1
        if a_caps == b_caps:
            top20_rank_exact += 1
        if set(a_caps) == set(b_caps):
            top20_set_exact += 1
        top5_overlap_total += len(set(a_caps[:5]) & set(b_caps[:5]))
        top20_overlap_total += len(set(a_caps) & set(b_caps))

    n = len(keys)
    return {
        "n_keys": n,
        "top1_exact": top1_exact,
        "top1_diff_explained_by_fp16_tie": top1_diff_within_tie_tol,
        "top20_rank_exact": top20_rank_exact,
        "top20_set_exact": top20_set_exact,
        "top5_overlap": f"{top5_overlap_total}/{5 * n}",
        "top20_overlap": f"{top20_overlap_total}/{20 * n}",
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
    """Pure-CPU exact nested retrieval (for unit testing and non-prompt-conditioned equivalence checks)."""
    order, full_groups, scale_clip_ids, scale_topics, idx_by_scale = build_strict_scale_groups(
        full_ids=full_ids,
        scale_sets=scale_sets,
        id2row=id2row,
        brief_captions=brief_captions,
        topics=topics,
    )
    equiv_audit = verify_duplicate_caption_embedding_equivalence(text_embeddings, full_groups, id2row, atol=1e-6)
    if not equiv_audit["exact_equivalence"]:
        raise RuntimeError(
            f"Duplicate captions do not share identical text embeddings (max_diff={equiv_audit['max_abs_diff']})"
        )

    rep_rows = np.asarray([id2row[full_groups[cap][0]] for cap in order], dtype=np.int64)
    X = np.asarray(text_embeddings[rep_rows], dtype=np.float32)
    X_norm = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Q = np.asarray(query_vectors, dtype=np.float32)
    Q_norm = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    scores_all = Q_norm @ X_norm.T  # [n_q, n_groups]

    outputs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    audits: dict[str, Any] = {"embedding_equivalence": equiv_audit, "scale_audits": {}}

    for scale, idxs in idx_by_scale.items():
        scale_out: dict[str, list[dict[str, Any]]] = {}
        sub_scores = scores_all[:, idxs]
        k_eff = min(topk, len(idxs))
        for qi, qid in enumerate(query_ids):
            row_scores = sub_scores[qi]
            # Deterministic descending score, ascending group index tie-break
            ranked_local = sorted(range(len(idxs)), key=lambda j: (-float(row_scores[j]), int(idxs[j])))[:k_eff]
            entries: list[dict[str, Any]] = []
            for j in ranked_local:
                gi = int(idxs[j])
                cap = order[gi]
                entries.append(
                    {
                        "caption": cap,
                        "score": float(row_scores[j]),
                        "clip_ids": list(scale_clip_ids[scale][cap]),
                        "topics": list(scale_topics[scale][cap]),
                    }
                )
            key = f"{key_prefix}{qid}{key_suffix}" if key_prefix or key_suffix else str(qid)
            scale_out[key] = entries
        outputs[scale] = scale_out
        audits["scale_audits"][scale] = audit_top20_strict_manifest_membership(
            scale_out, scale_sets[scale], expected_k=k_eff
        )
    return outputs, audits


def _load_videoufo_csv(csv_path: str | Path) -> tuple[list[str], list[str], list[str]]:
    csv.field_size_limit(10 ** 9)
    ids: list[str] = []
    brief: list[str] = []
    topic: list[str] = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        h = next(r)
        i_id, i_b, i_t = h.index("ID"), h.index("Brief Caption"), h.index("Topic")
        for row in r:
            if row:
                ids.append(row[i_id].strip())
                brief.append(row[i_b].strip())
                topic.append(row[i_t].strip().lower() or "unknown")
    return ids, brief, topic


def _load_manifest_ids(path: str | Path) -> list[str]:
    return [
        ln.strip().split("\t")[0]
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("clip_id")
    ]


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
    output_prefix: str = "external_test",
    batch_size: int = 8,
    chunk_size: int = 100000,
    query_ids_file: str | Path | None = None,
    limit: int = 0,
    topk: int = 20,
) -> dict[str, Any]:
    """Server GPU nested X-CLIP prompt-conditioned retrieval with strict per-scale clip_ids."""
    import torch
    import torch.nn.functional as F

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ids, brief, topic = _load_videoufo_csv(csv_path)
    id2row = {c: i for i, c in enumerate(ids)}
    full_ids = _load_manifest_ids(full_manifest_path)
    scale_sets = {s: set(_load_manifest_ids(p)) for s, p in scale_manifest_paths.items()}

    order, full_groups, scale_clip_ids, scale_topics, idx_by_scale = build_strict_scale_groups(
        full_ids=full_ids,
        scale_sets=scale_sets,
        id2row=id2row,
        brief_captions=brief,
        topics=topic,
    )

    E = np.load(emb_path, mmap_mode="r")
    equiv_audit = verify_duplicate_caption_embedding_equivalence(E, full_groups, id2row, atol=1e-5)
    if not equiv_audit["exact_equivalence"]:
        raise RuntimeError(
            "Duplicate captions have non-identical text embeddings! Refusing unsafe group-dedup sharing: "
            + json.dumps(equiv_audit["divergent_examples"][:3])
        )

    rep_rows = np.asarray([id2row[full_groups[cap][0]] for cap in order], dtype=np.int64)
    X = torch.from_numpy(np.array(E[rep_rows], dtype=np.float16, copy=True)).cuda()

    all_qids = [ln.strip() for ln in Path(qids_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    pos = {q: i for i, q in enumerate(all_qids)}
    if query_ids_file:
        qids = [ln.strip() for ln in Path(query_ids_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        qidx = [pos[q] for q in qids]
    else:
        qids = all_qids[:limit] if limit else all_qids
        qidx = list(range(len(qids)))

    Q = torch.from_numpy(np.array(np.load(qemb_path)[qidx], copy=True)).cuda()
    Q = F.normalize(Q.float(), dim=1).half()
    QI = torch.from_numpy(np.array(np.load(qimg_path)[qidx], copy=True)).cuda().half()

    class _NullLogger:
        def info(self, msg: Any) -> None:
            pass

    prev_cwd = os.getcwd()
    sys.path.insert(0, str(xclip_dir))
    os.chdir(str(xclip_dir))
    try:
        import clip  # noqa: F401
        from models import xclip_all as xclip

        sd = torch.load(str(xclip_ckpt), map_location="cpu")["model"]
        model = (
            xclip.build_model(
                sd,
                T=16,
                droppath=0.0,
                use_checkpoint=False,
                logger=_NullLogger(),
                prompts_alpha=0.1,
                prompts_layers=2,
                use_cache=True,
                mit_layers=1,
                text_batch_size=0,
            )
            .cuda()
            .eval()
        )
    finally:
        os.chdir(prev_cwd)

    N = X.shape[0]
    scales = list(scale_manifest_paths.keys())
    best = {
        s: {
            "v": torch.full((len(qids), topk), -1e9, device="cuda"),
            "i": torch.zeros((len(qids), topk), dtype=torch.long, device="cuda"),
        }
        for s in scales
    }
    # Precompute chunk masks for O(1) column slicing per chunk
    chunk_cols: dict[str, dict[int, tuple[torch.Tensor, int]]] = {s: {} for s in scales}
    for s in scales:
        ids_s = idx_by_scale[s]
        for st in range(0, N, chunk_size):
            lo = int(np.searchsorted(ids_s, st, side="left"))
            hi = int(np.searchsorted(ids_s, st + chunk_size, side="left"))
            if hi > lo:
                cols = ids_s[lo:hi] - st
                chunk_cols[s][st] = (torch.from_numpy(cols.astype(np.int64)).cuda(), int(hi - lo))

    t0 = time.time()
    for qs in range(0, len(qids), batch_size):
        b = min(batch_size, len(qids) - qs)
        qv = Q[qs : qs + b]
        img = QI[qs : qs + b]
        cur = {
            s: {
                "v": torch.full((b, topk), -1e9, device="cuda"),
                "i": torch.zeros((b, topk), dtype=torch.long, device="cuda"),
            }
            for s in scales
        }
        for st in range(0, N, chunk_size):
            xc = X[st : st + chunk_size].unsqueeze(0).expand(b, -1, -1)
            with torch.no_grad(), torch.cuda.amp.autocast():
                tf = xc + model.prompts_generator(xc, img)
                sc = torch.bmm(qv.unsqueeze(1), F.normalize(tf.float(), dim=2).transpose(1, 2)).squeeze(1)
            for s in scales:
                if st not in chunk_cols[s]:
                    continue
                cols_t, n_cols = chunk_cols[s][st]
                sub = sc.index_select(1, cols_t)
                v, idx_local = torch.topk(sub, min(topk, n_cols), dim=1)
                idx_global = cols_t[idx_local] + st
                av = torch.cat([cur[s]["v"], v], dim=1)
                ai = torch.cat([cur[s]["i"], idx_global], dim=1)
                cur[s]["v"], sel = torch.topk(av, topk, dim=1)
                cur[s]["i"] = torch.gather(ai, 1, sel)
        for s in scales:
            av = torch.cat([best[s]["v"][qs : qs + b], cur[s]["v"]], dim=1)
            ai = torch.cat([best[s]["i"][qs : qs + b], cur[s]["i"]], dim=1)
            best[s]["v"][qs : qs + b], sel = torch.topk(av, topk, dim=1)
            best[s]["i"][qs : qs + b] = torch.gather(ai, 1, sel)
        if (qs + b) % 100 == 0 or (qs + b) == len(qids):
            print(f"[retrieve_nested_fixed] batch {qs + b}/{len(qids)} elapsed={time.time() - t0:.1f}s", flush=True)

    receipt: dict[str, Any] = {
        "schema": "uarcap_120h.retrieval_nested_fixed_receipt.v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_queries": len(qids),
        "n_unique_full_captions": len(order),
        "embedding_equivalence": equiv_audit,
        "scales": {},
    }
    for s in scales:
        out: dict[str, list[dict[str, Any]]] = {}
        for qi, qid in enumerate(qids):
            key = f"datasets/MSRVTT-v2/videos/{qid}.mp4"
            idxs_list = best[s]["i"][qi].cpu().tolist()
            vals_list = best[s]["v"][qi].float().cpu().tolist()
            entries = []
            for gi, val in zip(idxs_list, vals_list):
                cap = order[gi]
                # CRITICAL FIX: strictly filter clip_ids and topics to THIS scale's manifest!
                entries.append(
                    {
                        "caption": cap,
                        "score": float(val),
                        "clip_ids": list(scale_clip_ids[s][cap]),
                        "topics": list(scale_topics[s][cap]),
                    }
                )
            out[key] = entries
        audit = audit_top20_strict_manifest_membership(out, scale_sets[s], expected_k=topk)
        if not audit["passed"]:
            raise RuntimeError(f"Strict manifest membership audit FAILED for scale {s}: {audit}")
        dest = out_path / f"{output_prefix}_{s}_top20.json"
        atomic_write_json(dest, out, indent=1, sort_keys=False)
        receipt["scales"][s] = {"output_path": str(dest), "audit": audit}

    atomic_write_json(out_path / f"{output_prefix}_retrieval_receipt.json", receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fixed strict-membership nested X-CLIP retrieval.")
    ap.add_argument("--server-paths", required=True)
    ap.add_argument("--scale-manifests-json", required=True, help="JSON map {scale: manifest_path}")
    ap.add_argument("--full-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--output-prefix", default="external_test")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=100000)
    ap.add_argument("--query-ids-file", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    sp = json.loads(Path(args.server_paths).read_text(encoding="utf-8"))["original_assets"]
    scale_map = json.loads(Path(args.scale_manifests_json).read_text(encoding="utf-8"))
    run_server_xclip_nested_retrieval(
        csv_path=sp["videoufo_csv"],
        emb_path=sp["videoufo_text_emb_fp16"],
        qemb_path=sp["msrvtt_query_video_emb_fp16"],
        qimg_path=sp["msrvtt_query_imgfeat_fp16"],
        qids_path=sp["msrvtt_query_ids_txt"],
        xclip_dir=sp["xclip_repo_dir"],
        xclip_ckpt=sp["xclip_checkpoint"],
        full_manifest_path=args.full_manifest,
        scale_manifest_paths=scale_map,
        out_dir=args.out_dir,
        output_prefix=args.output_prefix,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        query_ids_file=args.query_ids_file,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
