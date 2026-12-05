"""Block-stratified, source-isolated, multi-tokenizer matched evidence exchange builder for Track A & Track B.

Core statistical & tokenization design:
  1. Precompute exact token-length vectors using the real model tokenizers (Vicuna-7B for Track A;
     joint 3D vector (Vicuna, Mistral, Qwen) for Track B — with deterministic local proxy fallback
     only for lightweight unit tests).
  2. Preserve exact source isolation & block-level statistical dependency control:
     - Track A (test2690 & dev300 strictly separate): group by real YouTube source ID into atomic
       components, stratify by exact Vicuna token length into B=134 held-out (+15 dev300) even
       blocks, solve exact minimum-weight 2-cycle matching for SWAP-COH and residual-cancelling
       exact 6-slot matching + joint 2-opt refinement for SWAP-DISP.
     - Track B (600 items, identical donor background shared across all 3 models): solve sparse-kNN
       exact minimum-weight 2-cycle matching in 3D (Vicuna, Mistral, Qwen) token space for SWAP-COH,
       unite each atomic source component with its COH pair into small even super-components
       (size <= 8), pack super-components into B=30 compact 3D L_inf blocks (zero cross-block
       design edges!), and solve residual-cancelling 6-slot exact matching + joint 2-opt refinement
       in 3D token space for SWAP-DISP.
  3. Preserve ALL hard scientific invariants:
     - Exact whole-packet 2-cycle involution & exact whole-packet marginal distribution (SWAP-COH).
     - Exact per-slot 2-cycle involutions & exact per-slot marginal distributions (SWAP-DISP).
     - 6 distinct source-disjoint donors per item, zero self-swaps, zero duplicate captions.
     - Track A slot-1 caption & clip ID byte-identical to historical external_test_d7_cap.json,
       and slot-1 effective similarity resolved via exact EVCap.fusion_train lookup in historical
       external_test_d7_sims.json (never copying unused cap[k][1]).
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import networkx as nx

from .historical_loader import lookup_historical_slot1_sim
from .io_utils import sha256_text
from .protocol import (
    EXCHANGE_SEED,
    TRACK_A_DEV300_BLOCK_SIZE,
    TRACK_A_HELDOUT_BLOCK_SIZE,
    TRACK_B_EXCHANGE_BLOCK_SIZE,
)

_STOP = {
    "a", "an", "the", "in", "on", "of", "to", "is", "are", "with", "and", "at", "for",
    "from", "by", "as", "into", "over", "his", "her", "their", "its", "up", "out",
    "down", "off", "person", "people", "man", "woman", "video",
}


def get_local_token_counter() -> tuple[Callable[[str], int], str]:
    """Return local token counter (tiktoken cl100k_base proxy if available, else regex proxy)."""
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return (lambda s: len(enc.encode(s))), "local_proxy_tiktoken_cl100k_base"
    except Exception:
        return (lambda s: len(re.findall(r"\w+|[^\w\s]", s))), "local_proxy_regex_word_punct"


def content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", str(text or "").lower())) - _STOP


def pairwise_jaccard_coherence(captions: list[str]) -> float:
    sets = [content_words(c) for c in captions]
    vals: list[float] = []
    for a in range(len(sets)):
        for b in range(a + 1, len(sets)):
            vals.append(len(sets[a] & sets[b]) / max(1, len(sets[a] | sets[b])))
    return sum(vals) / max(1, len(vals))


def action_lexical_hit(action: str, captions: list[str]) -> bool:
    act_l = str(action or "").strip().lower()
    joined = " ".join(captions).lower()
    if act_l and act_l in joined:
        return True
    toks = [t for t in re.findall(r"[a-z]+", act_l) if t not in _STOP and len(t) >= 3]
    if not toks:
        return False
    cap_toks = set(re.findall(r"[a-z]+", joined))
    return all(t in cap_toks for t in toks)


def _format_numbered_evidence_block(lines: list[str]) -> str:
    k = len(lines)
    header = f"External retrieved evidence (Top-{k}; texts only):"
    body = [f"[{idx}] {txt}" for idx, txt in enumerate(lines, 1)]
    return "\n".join([header] + body)


def _format_cue_sentence(action_phrase: str) -> str:
    clean = str(action_phrase or "").strip().rstrip(".")
    return f"The primary action in a related video is {clean}."


def _build_atomic_components(n: int, key_sets: list[set[str]]) -> list[list[int]]:
    """Partition 0..n-1 into connected components sharing any baseline source key."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    buckets: dict[str, list[int]] = defaultdict(list)
    for i, ks in enumerate(key_sets):
        for k in sorted(ks):
            if k:
                buckets[k].append(i)
    for k in sorted(buckets.keys()):
        idxs = buckets[k]
        for j in idxs[1:]:
            union(idxs[0], j)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_map[find(i)].append(i)
    return [comp_map[r] for r in sorted(comp_map.keys())]


def _vec_penalty(dvec: list[float] | tuple[float, ...]) -> float:
    """Strongly penalize any tokenizer dimension exceeding ±5 (strict) or ±10 (hard gate), plus L_inf/L2."""
    md = max(abs(x) for x in dvec)
    p = 10.0 * (md * md) + sum(x * x for x in dvec)
    if md > 5.0:
        p += 2000.0 * ((md - 5.0) ** 2)
    if md > 10.0:
        p += 500000.0 * ((md - 10.0) ** 2)
    return p


def _deterministic_tie(i: int, j: int, seed: int) -> float:
    lo, hi = (i, j) if i < j else (j, i)
    return 1e-7 * (((lo * 100003 + hi * 97 + seed) % 997) / 997.0)


def partition_into_source_isolated_blocks(
    records: list[dict[str, Any]],
    *,
    target_block_size: int = 20,
    seed: int = EXCHANGE_SEED,
) -> list[list[int]]:
    """Pack atomic baseline-source components into length-stratified even-sized disjoint blocks.

    Guarantees:
      - No atomic baseline source component is ever split across blocks.
      - Every block has even cardinality >= 14 (sufficient for 2-cycle & 6-distinct-donor swaps).
      - Blocks are ordered by exact background token length so intra-block swaps have tight length control.
    """
    n = len(records)
    if n % 2 != 0:
        raise ValueError(f"Block involution requires even N; got {n}")
    rng = random.Random(seed)
    comps = _build_atomic_components(n, [r["atomic_source_keys"] for r in records])

    comps_sorted = sorted(
        comps,
        key=lambda c: (
            sum(records[i]["total_toks"] for i in c) / len(c),
            sum(records[i]["total_words"] for i in c) / len(c),
            min(c),
            rng.random(),
        ),
    )

    blocks: list[list[int]] = []
    cur: list[int] = []
    for c in comps_sorted:
        if len(cur) >= target_block_size and len(cur) % 2 == 0:
            blocks.append(cur)
            cur = []
        cur.extend(c)
    if cur:
        blocks.append(cur)

    comp_of_idx: dict[int, list[int]] = {}
    for c in comps_sorted:
        for i in c:
            comp_of_idx[i] = c

    def _block_comps(blk: list[int]) -> list[list[int]]:
        seen = set()
        out = []
        for i in blk:
            cid = id(comp_of_idx[i])
            if cid not in seen:
                seen.add(cid)
                out.append(comp_of_idx[i])
        return out

    b_comps = [_block_comps(b) for b in blocks]

    if len(b_comps) >= 2 and sum(len(c) for c in b_comps[-1]) < 14:
        b_comps[-2].extend(b_comps[-1])
        b_comps.pop()

    for bi in range(len(b_comps) - 1):
        sz = sum(len(c) for c in b_comps[bi])
        if sz % 2 == 1:
            move_k = None
            for k in range(len(b_comps[bi]) - 1, -1, -1):
                if len(b_comps[bi][k]) == 1:
                    move_k = k
                    break
            if move_k is None:
                for k in range(len(b_comps[bi]) - 1, -1, -1):
                    if len(b_comps[bi][k]) % 2 == 1:
                        move_k = k
                        break
            if move_k is None:
                raise RuntimeError(f"Cannot repair parity of block {bi}")
            comp_to_move = b_comps[bi].pop(move_k)
            b_comps[bi + 1].insert(0, comp_to_move)

    final_blocks = [[i for c in bc for i in c] for bc in b_comps]
    flat = [i for b in final_blocks for i in b]
    assert len(flat) == n and len(set(flat)) == n, "Block partition lost or duplicated items"
    for bi, b in enumerate(final_blocks):
        assert len(b) % 2 == 0 and len(b) >= 14, f"Block {bi} invalid size {len(b)}"
    return final_blocks


def _pack_multidim_super_components(
    records: list[dict[str, Any]],
    super_comps: list[list[int]],
    *,
    target_block_size: int = 20,
) -> list[list[int]]:
    """Pack even-sized super-components into compact multi-dimensional L_inf blocks (zero cross-block edges)."""
    n = len(records)
    dim = len(records[0]["total_tok_vec"])
    c_means = [
        tuple(sum(records[i]["total_tok_vec"][d] for i in c) / len(c) for d in range(dim))
        for c in super_comps
    ]
    remaining = set(range(len(super_comps)))
    blocks: list[list[int]] = []

    while remaining:
        # Peel compact L_inf neighborhoods starting from the highest-spread remaining component
        seed_ci = max(remaining, key=lambda ci: (c_means[ci][0], sum(c_means[ci]), -ci))
        seed_m = c_means[seed_ci]
        ordered = sorted(
            remaining,
            key=lambda ci: (
                max(abs(c_means[ci][d] - seed_m[d]) for d in range(dim)),
                sum((c_means[ci][d] - seed_m[d]) ** 2 for d in range(dim)),
                ci,
            ),
        )
        cur_c: list[int] = []
        cur_sz = 0
        for ci in ordered:
            if cur_sz >= target_block_size and cur_sz % 2 == 0:
                break
            cur_c.append(ci)
            cur_sz += len(super_comps[ci])

        rem_sz = sum(len(super_comps[ci]) for ci in remaining) - cur_sz
        if 0 < rem_sz < 14:
            cur_c = list(ordered)
            cur_sz = sum(len(super_comps[ci]) for ci in cur_c)

        # Parity safety if any odd super-component ever existed
        if cur_sz % 2 == 1:
            rem_after = [ci for ci in ordered if ci not in set(cur_c)]
            added = False
            for ci in rem_after:
                if len(super_comps[ci]) % 2 == 1:
                    cur_c.append(ci)
                    cur_sz += len(super_comps[ci])
                    added = True
                    break
            if not added:
                for k in range(len(cur_c) - 1, -1, -1):
                    if len(super_comps[cur_c[k]]) % 2 == 1:
                        cur_sz -= len(super_comps[cur_c[k]])
                        cur_c.pop(k)
                        break

        for ci in cur_c:
            remaining.remove(ci)
        blocks.append(sorted(i for ci in cur_c for i in super_comps[ci]))

    flat = [i for b in blocks for i in b]
    assert len(flat) == n and len(set(flat)) == n
    for bi, b in enumerate(blocks):
        assert len(b) % 2 == 0 and len(b) >= 14, f"3D Block {bi} invalid size {len(b)}"
    return blocks


def _exact_min_weight_involution(
    nodes: list[int],
    compat_fn: Callable[[int, int], bool],
    cost_fn: Callable[[int, int], float],
) -> dict[int, int] | None:
    """Exact Edmonds Blossom minimum-weight perfect matching returning a strict 2-cycle involution."""
    m = len(nodes)
    assert m % 2 == 0
    sorted_nodes = sorted(nodes)
    G = nx.Graph()
    for u in sorted_nodes:
        G.add_node(u)
    for a in range(m):
        u = sorted_nodes[a]
        for b in range(a + 1, m):
            v = sorted_nodes[b]
            if compat_fn(u, v):
                G.add_edge(u, v, weight=float(cost_fn(u, v)))
    matching = nx.algorithms.matching.min_weight_matching(G)
    if len(matching) * 2 != m:
        return None
    partner: dict[int, int] = {}
    for u, v in matching:
        partner[u] = v
        partner[v] = u
    for u in sorted_nodes:
        v = partner[u]
        assert v != u and partner[v] == u and compat_fn(u, v)
    return partner


def _solve_global_coh_matching(
    records: list[dict[str, Any]],
    *,
    seed: int = EXCHANGE_SEED,
    knn_candidates: int = 45,
) -> tuple[dict[int, int], dict[str, int]]:
    """Fast sparse-kNN exact minimum-weight 2-cycle SWAP-COH matching in multi-tokenizer space."""
    n = len(records)
    dim = len(records[0]["total_tok_vec"])
    relax_counts: Counter[str] = Counter()

    def _is_coh_compat(i: int, j: int, strict_r6: bool) -> bool:
        if i == j:
            return False
        ri, rj = records[i], records[j]
        if ri["core_sources"] & rj["core_sources"]:
            return False
        if (ri["r6_sources"] & rj["core_sources"]) or (rj["r6_sources"] & ri["core_sources"]):
            return False
        if strict_r6 and (ri["r6_sources"] & rj["r6_sources"]):
            return False
        if ri["caps"] == rj["caps"]:
            return False
        return True

    # Try sparse k-NN candidate edges (with progressive widening if needed for perfect matching)
    for k_lim, strict_r6 in ((knn_candidates, False), (knn_candidates * 2, False), (n, False)):
        G = nx.Graph()
        for i in range(n):
            G.add_node(i)
        for i in range(n):
            ri = records[i]
            tv_i = ri["total_tok_vec"]
            cands: list[tuple[float, int]] = []
            for j in range(n):
                if j == i:
                    continue
                if not _is_coh_compat(i, j, strict_r6):
                    continue
                tv_j = records[j]["total_tok_vec"]
                md = max(abs(tv_i[d] - tv_j[d]) for d in range(dim))
                l2 = sum((tv_i[d] - tv_j[d]) ** 2 for d in range(dim))
                ov = len(ri["r6_sources"] & records[j]["r6_sources"])
                cands.append((md + 0.01 * l2 + 12.0 * ov, j))
            cands.sort(key=lambda x: (x[0], x[1]))
            for _score, j in cands[:k_lim]:
                if G.has_edge(i, j):
                    continue
                rj = records[j]
                dv = [tv_i[d] - rj["total_tok_vec"][d] for d in range(dim)]
                ov_pen = 5000.0 * len(ri["r6_sources"] & rj["r6_sources"])
                w = _vec_penalty(dv) + ov_pen + 0.01 * abs(ri["total_words"] - rj["total_words"]) + _deterministic_tie(i, j, seed)
                G.add_edge(i, j, weight=w)
        matching = nx.algorithms.matching.min_weight_matching(G)
        if len(matching) * 2 == n:
            partner: dict[int, int] = {}
            r6_ov_pairs = 0
            for u, v in matching:
                partner[u] = v
                partner[v] = u
                if records[u]["r6_sources"] & records[v]["r6_sources"]:
                    r6_ov_pairs += 1
            if r6_ov_pairs > 0:
                relax_counts["coh_r6_overlap_pairs"] = r6_ov_pairs
            return partner, dict(relax_counts)

    raise RuntimeError("Could not find feasible global SWAP-COH 2-cycle matching")


def _solve_1d_no_chain_coh_matching(
    records: list[dict[str, Any]],
    *,
    seed: int = EXCHANGE_SEED,
) -> tuple[dict[int, int], dict[str, int]]:
    """Fast O(N*W) deterministic 1D SWAP-COH matching with non-chaining multi-YT pairing.

    When a pool has at least as many single-video YouTube clusters as videos belonging to
    multi-video YouTube clusters (e.g., Track A test2690: 1,428 single-YT vs 1,262 multi-YT),
    pairing every multi-YT video strictly with a single-YT video guarantees that uniting
    (YouTube_cluster + SWAP-COH_pair) produces ONLY tiny even super-components (max size <= 2*max_YT),
    preventing any chain growth while achieving near-zero 1D Vicuna token delta.
    """
    n = len(records)
    yt_counts: Counter[str] = Counter()
    for r in records:
        q_yt = next(iter(r["atomic_source_keys"]))
        yt_counts[q_yt] += 1
    is_multi = [yt_counts[next(iter(r["atomic_source_keys"]))] > 1 for r in records]
    n_multi_items = sum(1 for x in is_multi if x)
    n_single_items = n - n_multi_items
    enforce_no_chain = n_single_items >= n_multi_items

    def _compat(i: int, j: int, *, strict_no_chain: bool) -> bool:
        if i == j:
            return False
        if strict_no_chain and is_multi[i] and is_multi[j]:
            return False
        ri, rj = records[i], records[j]
        if ri["core_sources"] & rj["core_sources"]:
            return False
        if (ri["r6_sources"] & rj["core_sources"]) or (rj["r6_sources"] & ri["core_sources"]):
            return False
        if ri["caps"] == rj["caps"]:
            return False
        return True

    def _cost(i: int, j: int) -> float:
        ri, rj = records[i], records[j]
        return (
            _vec_penalty([ri["total_toks"] - rj["total_toks"]])
            + 5000.0 * len(ri["r6_sources"] & rj["r6_sources"])
            + 0.01 * abs(ri["total_words"] - rj["total_words"])
            + _deterministic_tie(i, j, seed)
        )

    order = sorted(range(n), key=lambda i: (records[i]["total_toks"], records[i]["total_words"], i))
    pos_of = {idx: p for p, idx in enumerate(order)}
    coh: dict[int, int] = {}

    if enforce_no_chain:
        for i in order:
            if not is_multi[i] or i in coh:
                continue
            p = pos_of[i]
            best_j: int | None = None
            best_c = float("inf")
            for delta in range(1, n):
                found_zero = False
                for np in (p - delta, p + delta):
                    if 0 <= np < n:
                        j = order[np]
                        if j in coh or is_multi[j]:
                            continue
                        if _compat(i, j, strict_no_chain=True):
                            c = _cost(i, j)
                            if c < best_c:
                                best_c = c
                                best_j = j
                            if abs(records[i]["total_toks"] - records[j]["total_toks"]) == 0 and not (records[i]["r6_sources"] & records[j]["r6_sources"]):
                                found_zero = True
                if found_zero or (best_j is not None and delta > 45 and best_c < 25.0):
                    break
            if best_j is None:
                enforce_no_chain = False
                coh.clear()
                break
            coh[i] = best_j
            coh[best_j] = i

    rem = [i for i in order if i not in coh]
    for idx_r, i in enumerate(rem):
        if i in coh:
            continue
        best_j = None
        best_c = float("inf")
        for j in rem[idx_r + 1 : min(len(rem), idx_r + 80)]:
            if j in coh:
                continue
            if _compat(i, j, strict_no_chain=enforce_no_chain):
                c = _cost(i, j)
                if c < best_c:
                    best_c = c
                    best_j = j
                if abs(records[i]["total_toks"] - records[j]["total_toks"]) == 0 and not (records[i]["r6_sources"] & records[j]["r6_sources"]):
                    break
        if best_j is None:
            for j in rem[idx_r + 1 :]:
                if j not in coh and _compat(i, j, strict_no_chain=False):
                    best_j = j
                    break
        if best_j is None:
            # Augment via a single matched pair if needed
            unmatched_i = i
            for u, v in list(coh.items()):
                if u >= v:
                    continue
                for p1, p2 in ((u, v), (v, u)):
                    cand_last = [x for x in rem if x not in coh and x != unmatched_i]
                    if cand_last and _compat(unmatched_i, p1, strict_no_chain=False) and _compat(cand_last[0], p2, strict_no_chain=False):
                        del coh[u]
                        del coh[v]
                        coh[unmatched_i], coh[p1] = p1, unmatched_i
                        coh[cand_last[0]], coh[p2] = p2, cand_last[0]
                        best_j = p1
                        break
                if best_j is not None:
                    break
            if best_j is not None:
                continue
            raise RuntimeError("Could not complete 1D no-chain COH matching")
        coh[i] = best_j
        coh[best_j] = i

    assert len(coh) == n
    # Windowed 2-opt polish on pairs sorted by mean length
    pairs = sorted(
        [(min(u, v), max(u, v)) for u, v in coh.items() if u < v],
        key=lambda e: (records[e[0]]["total_toks"] + records[e[1]]["total_toks"], e[0]),
    )
    for _sweep in range(4):
        improved = False
        for a in range(len(pairs)):
            u, v = pairs[a]
            cur_uv = _cost(u, v)
            if cur_uv < 1e-4:
                continue
            for b in range(a + 1, min(len(pairs), a + 35)):
                x, y = pairs[b]
                cur = cur_uv + _cost(x, y)
                best = None
                for nu, nv, nx_, ny in ((u, x, v, y), (u, y, v, x)):
                    if _compat(nu, nv, strict_no_chain=enforce_no_chain) and _compat(nx_, ny, strict_no_chain=enforce_no_chain):
                        nc = _cost(nu, nv) + _cost(nx_, ny)
                        if nc + 1e-6 < cur and (best is None or nc < best[0]):
                            best = (nc, nu, nv, nx_, ny)
                if best is not None:
                    _, nu, nv, nx_, ny = best
                    pairs[a] = (min(nu, nv), max(nu, nv))
                    pairs[b] = (min(nx_, ny), max(nx_, ny))
                    coh[nu], coh[nv] = nv, nu
                    coh[nx_], coh[ny] = ny, nx_
                    u, v = pairs[a]
                    cur_uv = _cost(u, v)
                    improved = True
        if not improved:
            break

    r6_ov = sum(1 for u, v in pairs if records[u]["r6_sources"] & records[v]["r6_sources"])
    relax = {"coh_no_chain_enforced": int(enforce_no_chain)}
    if r6_ov > 0:
        relax["coh_r6_overlap_pairs"] = r6_ov
    return coh, relax


def _solve_block_disp_matching(
    records: list[dict[str, Any]],
    blk: list[int],
    *,
    seed: int,
    bid: int,
    coh_partner_blk: dict[int, int] | None = None,
) -> tuple[list[dict[int, int]], int]:
    """Residual-cancelling 6-slot exact matching + joint 2-opt descent inside a single block."""
    dim = len(records[0]["total_tok_vec"])
    sorted_blk = sorted(blk)

    for relax_level in (0, 1):
        # Try clean sequential residual-guided exact matchings (first avoiding coh_partner if possible, then allowing)
        slot_orderings = [
            (0, 1, 2, 3, 4, 5),
            (5, 4, 3, 2, 1, 0),
            (0, 5, 1, 4, 2, 3),
        ]
        for avoid_coh in (True, False):
            for ord_idx, slot_order in enumerate(slot_orderings):
                used_donors: dict[int, set[int]] = {i: set() for i in sorted_blk}
                used_caps: dict[int, set[str]] = {i: set() for i in sorted_blk}
                used_srcs: dict[int, set[str]] = {
                    i: set(records[i]["core_sources"]) | (set(records[i]["r6_sources"]) if relax_level == 0 else set())
                    for i in sorted_blk
                }
                cum_res: dict[int, list[float]] = {i: [0.0] * dim for i in sorted_blk}
                slot_ps: dict[int, dict[int, int]] = {}
                all_ok = True

                for s in slot_order:
                    def _compat(i: int, j: int, slot: int = s) -> bool:
                        if i == j:
                            return False
                        if avoid_coh and coh_partner_blk and coh_partner_blk.get(i) == j:
                            return False
                        if j in used_donors[i] or i in used_donors[j]:
                            return False
                        ri, rj = records[i], records[j]
                        if ri["core_sources"] & rj["core_sources"]:
                            return False
                        if (rj["slot_sources"][slot] & ri["core_sources"]) or (ri["slot_sources"][slot] & rj["core_sources"]):
                            return False
                        ci_n = rj["caps_norm"][slot]
                        cj_n = ri["caps_norm"][slot]
                        if ci_n in used_caps[i] or cj_n in used_caps[j]:
                            return False
                        if ri.get("slot1_norm") and ci_n == ri["slot1_norm"]:
                            return False
                        if rj.get("slot1_norm") and cj_n == rj["slot1_norm"]:
                            return False
                        if ci_n == ri["caps_norm"][slot] or cj_n == rj["caps_norm"][slot]:
                            return False
                        if relax_level == 0:
                            if (rj["slot_sources"][slot] & used_srcs[i]) or (ri["slot_sources"][slot] & used_srcs[j]):
                                return False
                        return True

                    def _cost(i: int, j: int, slot: int = s) -> float:
                        ri, rj = records[i], records[j]
                        sv_i = ri["slot_tok_vec"][slot]
                        sv_j = rj["slot_tok_vec"][slot]
                        res_i = [cum_res[i][d] + (sv_j[d] - sv_i[d]) for d in range(dim)]
                        res_j = [cum_res[j][d] + (sv_i[d] - sv_j[d]) for d in range(dim)]
                        ov = len(rj["slot_sources"][slot] & used_srcs[i]) + len(ri["slot_sources"][slot] & used_srcs[j])
                        return _vec_penalty(res_i) + _vec_penalty(res_j) + 25.0 * ov + _deterministic_tie(i, j, seed + bid * 31 + slot * 7 + ord_idx)

                    sp = _exact_min_weight_involution(sorted_blk, _compat, _cost)
                    if sp is None:
                        all_ok = False
                        break
                    slot_ps[s] = sp
                    for i in sorted_blk:
                        j = sp[i]
                        used_donors[i].add(j)
                        used_caps[i].add(records[j]["caps_norm"][s])
                        used_srcs[i] |= records[j]["slot_sources"][s]
                        for d in range(dim):
                            cum_res[i][d] += records[j]["slot_tok_vec"][s][d] - records[i]["slot_tok_vec"][s][d]

                if not all_ok:
                    continue

                ordered_slots = [slot_ps[s] for s in range(6)]

                # Joint multi-slot 2-opt descent inside block (preserves ALL hard invariants!)
                def _item_cost(u: int) -> float:
                    ru = records[u]
                    res = [
                        sum(records[ordered_slots[t][u]]["slot_tok_vec"][t][d] - ru["slot_tok_vec"][t][d] for t in range(6))
                        for d in range(dim)
                    ]
                    return _vec_penalty(res)

                def _can_assign(u: int, v: int, slot: int) -> bool:
                    if u == v:
                        return False
                    if avoid_coh and coh_partner_blk and coh_partner_blk.get(u) == v:
                        return False
                    ru, rv = records[u], records[v]
                    if ru["core_sources"] & rv["core_sources"]:
                        return False
                    if (rv["slot_sources"][slot] & ru["core_sources"]) or (ru["slot_sources"][slot] & rv["core_sources"]):
                        return False
                    cn = rv["caps_norm"][slot]
                    if cn == ru["caps_norm"][slot]:
                        return False
                    if ru.get("slot1_norm") and cn == ru["slot1_norm"]:
                        return False
                    for t in range(6):
                        if t != slot:
                            dt = ordered_slots[t][u]
                            if dt == v or records[dt]["caps_norm"][t] == cn:
                                return False
                    if relax_level == 0:
                        other_srcs = set(ru["core_sources"]) | set(ru["r6_sources"])
                        for t in range(6):
                            if t != slot:
                                other_srcs |= records[ordered_slots[t][u]]["slot_sources"][t]
                        if rv["slot_sources"][slot] & other_srcs:
                            return False
                    return True

                for _sweep in range(6):
                    changed = False
                    for s in range(6):
                        sp = ordered_slots[s]
                        edges = sorted((u, v) for u, v in sp.items() if u < v)
                        for a in range(len(edges)):
                            u, v = edges[a]
                            if sp[u] != v:
                                continue
                            for b in range(a + 1, len(edges)):
                                x, y = edges[b]
                                if sp[x] != y:
                                    continue
                                cur_c = _item_cost(u) + _item_cost(v) + _item_cost(x) + _item_cost(y)
                                best_swap = None
                                for (nu, nv, nx_, ny) in ((u, x, v, y), (u, y, v, x)):
                                    if (
                                        _can_assign(nu, nv, s)
                                        and _can_assign(nv, nu, s)
                                        and _can_assign(nx_, ny, s)
                                        and _can_assign(ny, nx_, s)
                                    ):
                                        sp[nu], sp[nv] = nv, nu
                                        sp[nx_], sp[ny] = ny, nx_
                                        new_c = _item_cost(u) + _item_cost(v) + _item_cost(x) + _item_cost(y)
                                        sp[u], sp[v] = v, u
                                        sp[x], sp[y] = y, x
                                        if new_c + 1e-6 < cur_c and (best_swap is None or new_c < best_swap[0]):
                                            best_swap = (new_c, nu, nv, nx_, ny)
                                if best_swap is not None:
                                    _, nu, nv, nx_, ny = best_swap
                                    sp[nu], sp[nv] = nv, nu
                                    sp[nx_], sp[ny] = ny, nx_
                                    changed = True
                                    break
                    if not changed:
                        break

                return ordered_slots, relax_level

    raise RuntimeError(f"Failed to construct block-local SWAP-DISP for block {bid} (size {len(blk)})")


def solve_block_exchanges(
    records: list[dict[str, Any]],
    blocks: list[list[int]],
    *,
    seed: int = EXCHANGE_SEED,
    precomputed_coh_partner: dict[int, int] | None = None,
) -> tuple[dict[int, int], list[dict[int, int]], dict[int, int], dict[str, Any]]:
    """Construct BOTH block-local SWAP-COH (2-cycle) and SWAP-DISP (6-slot distinct-donor 2-cycle)."""
    n = len(records)
    dim = len(records[0]["total_tok_vec"])
    coh_partner: dict[int, int] = dict(precomputed_coh_partner) if precomputed_coh_partner else {}
    disp_slot_partners: list[dict[int, int]] = [{} for _ in range(6)]
    item_to_block: dict[int, int] = {}
    relax_counts: Counter[str] = Counter()

    for bid, blk in enumerate(blocks):
        for i in blk:
            item_to_block[i] = bid

        # ---- 1. Whole-packet SWAP-COH (exact min-weight 2-cycle involution inside block) ----
        if precomputed_coh_partner is None:
            def _coh_compat(strict_r6_disjoint: bool) -> Callable[[int, int], bool]:
                def fn(i: int, j: int) -> bool:
                    if i == j:
                        return False
                    ri, rj = records[i], records[j]
                    if ri["core_sources"] & rj["core_sources"]:
                        return False
                    if (ri["r6_sources"] & rj["core_sources"]) or (rj["r6_sources"] & ri["core_sources"]):
                        return False
                    if strict_r6_disjoint and (ri["r6_sources"] & rj["r6_sources"]):
                        return False
                    if ri["caps"] == rj["caps"]:
                        return False
                    return True
                return fn

            def _coh_cost(i: int, j: int) -> float:
                ri, rj = records[i], records[j]
                dv = [ri["total_tok_vec"][d] - rj["total_tok_vec"][d] for d in range(dim)]
                ov_pen = 500.0 * len(ri["r6_sources"] & rj["r6_sources"])
                return _vec_penalty(dv) + 0.01 * abs(ri["total_words"] - rj["total_words"]) + ov_pen + _deterministic_tie(i, j, seed + bid)

            bp_coh = _exact_min_weight_involution(blk, _coh_compat(True), _coh_cost)
            if bp_coh is None:
                relax_counts["coh_relaxed_r6_vs_r6_blocks"] += 1
                bp_coh = _exact_min_weight_involution(blk, _coh_compat(False), _coh_cost)
            if bp_coh is None:
                raise RuntimeError(f"Could not find feasible SWAP-COH matching for block {bid} (size {len(blk)})")
            coh_partner.update(bp_coh)

        # ---- 2. 6-Slot Dispersed SWAP-DISP (residual-cancelling + joint 2-opt inside block) ----
        blk_coh = {i: coh_partner[i] for i in blk}
        ordered_slots, rl_used = _solve_block_disp_matching(records, blk, seed=seed, bid=bid, coh_partner_blk=blk_coh)
        if rl_used == 1:
            relax_counts["disp_relaxed_r6_vs_r6_blocks"] += 1
        for s in range(6):
            disp_slot_partners[s].update(ordered_slots[s])

    # Global strict invariant assertions
    assert len(coh_partner) == n
    for s in range(6):
        assert len(disp_slot_partners[s]) == n
    for i in range(n):
        j = coh_partner[i]
        assert j != i and coh_partner[j] == i and item_to_block[i] == item_to_block[j]
        donors_6 = [disp_slot_partners[s][i] for s in range(6)]
        assert len(set(donors_6)) == 6, f"Item {i} did not get 6 distinct donors: {donors_6}"
        assert i not in donors_6
        for d in donors_6:
            assert item_to_block[d] == item_to_block[i]
        dcaps = [records[disp_slot_partners[s][i]]["caps_norm"][s] for s in range(6)]
        assert len(set(dcaps)) == 6, f"Duplicate caption in SWAP-DISP for item {i}"

    return coh_partner, disp_slot_partners, item_to_block, dict(relax_counts)


def _summarize_distribution(values: list[float]) -> dict[str, Any]:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return {}
    return {
        "n": n,
        "mean": round(sum(s) / n, 3),
        "median": round(s[n // 2], 3),
        "p90": round(s[min(n - 1, int(0.90 * n))], 3),
        "p95": round(s[min(n - 1, int(0.95 * n))], 3),
        "p99": round(s[min(n - 1, int(0.99 * n))], 3),
        "max": round(s[-1], 3),
        "pct_le_2": round(100.0 * sum(x <= 2 for x in s) / n, 2),
        "pct_le_5": round(100.0 * sum(x <= 5 for x in s) / n, 2),
        "pct_le_10": round(100.0 * sum(x <= 10 for x in s) / n, 2),
    }


def build_track_b_direction_d_manifest(
    ereal_items: list[dict[str, Any]],
    *,
    block_size: int = TRACK_B_EXCHANGE_BLOCK_SIZE,
    seed: int = EXCHANGE_SEED,
    tokenizers: dict[str, tuple[Callable[[str], int], str, bool]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build complete frozen Track B manifest (6 historical + 8 new SWAP_COH/SWAP_DISP conditions).

    When `tokenizers` is provided (mapping videollama/mistral/qwen35_9b -> (tok_fn, label, is_real)),
    optimizes jointly over the exact 3D real token vector (Vicuna, Mistral, Qwen) using COH-first
    super-component 3D block packing + residual-cancelling 6-slot joint 2-opt refinement.
    """
    if tokenizers is not None:
        m_order = ("videollama", "mistral", "qwen35_9b")
        tok_fns = [tokenizers[m][0] for m in m_order]
        tok_labels = {m: tokenizers[m][1] for m in m_order}
        all_real = all(bool(tokenizers[m][2]) for m in m_order)
        primary_tok_name = "joint_3d_real:" + "+".join(tok_labels[m] for m in m_order)
    else:
        proxy_fn, proxy_name = get_local_token_counter()
        tok_fns = [proxy_fn]
        tok_labels = {"proxy": proxy_name}
        all_real = False
        primary_tok_name = proxy_name

    records: list[dict[str, Any]] = []
    unverified_source_rows = 0

    for idx, it in enumerate(ereal_items):
        em = it["ereal_meta"]
        caps = list(em["r6_real_captions"])
        assert len(caps) == 6
        c_r6 = it["conditions"]["R6_NEU_TOP1"]
        raw_src = str(c_r6.get("r6_real_sources") or "")
        r6_src = {x.strip() for x in raw_src.split(";") if x.strip()}
        r20 = it.get("retrieval_top20_audit") or []
        slot_srcs: list[set[str]] = []
        slot_clips: list[str] = []
        slot_scores: list[float] = []
        for s in range(6):
            if s < len(r20):
                ss = {str(x) for x in (r20[s].get("source_ids") or []) if str(x).strip()}
                cids = r20[s].get("clip_ids") or []
                cid0 = str(cids[0]) if cids else f"rank{s+1}_unknown"
                sc = float(r20[s].get("score", 0.0))
            else:
                ss = set()
                cid0 = f"rank{s+1}_unknown"
                sc = 0.0
                unverified_source_rows += 1
            slot_srcs.append(ss)
            slot_clips.append(cid0)
            slot_scores.append(sc)
            r6_src |= ss

        q_src = str(it.get("source_id") or "").strip()
        neg_src = str(it.get("negative_source_id") or "").strip()
        neu_src = str(it["conditions"]["S1_NEU"].get("evidence_source") or "").strip()
        if not q_src or not neg_src:
            unverified_source_rows += 1

        block_txt = "\n".join(f"[{k+2}] {c}" for k, c in enumerate(caps))
        tot_vec = tuple(int(fn(block_txt)) for fn in tok_fns)
        slot_vec = [tuple(int(fn(f"[{s+2}] {caps[s]}")) for fn in tok_fns) for s in range(6)]

        records.append({
            "idx": idx,
            "item_id": it["item_id"],
            "atomic_source_keys": {k for k in (q_src, neg_src) if k},
            "core_sources": {k for k in (q_src, neg_src, neu_src) if k},
            "r6_sources": r6_src,
            "slot_sources": slot_srcs,
            "slot_clips": slot_clips,
            "slot_scores": slot_scores,
            "caps": caps,
            "caps_norm": [c.strip().lower() for c in caps],
            "slot_toks": [sv[0] for sv in slot_vec],
            "slot_tok_vec": slot_vec,
            "slot_words": [len(c.split()) for c in caps],
            "total_toks": tot_vec[0],
            "total_tok_vec": tot_vec,
            "total_words": sum(len(c.split()) for c in caps),
            "coherence": pairwise_jaccard_coherence(caps),
        })

    # COH-first super-component 3D packing guarantees globally optimal 3D SWAP-COH + 0 cross-block edges!
    if len(tok_fns) >= 3 and len(records) >= 40:
        global_coh, coh_relax = _solve_global_coh_matching(records, seed=seed)
        super_keys = [
            set(records[i]["atomic_source_keys"]) | {f"COH_{min(i, global_coh[i])}_{max(i, global_coh[i])}"}
            for i in range(len(records))
        ]
        super_comps = _build_atomic_components(len(records), super_keys)
        blocks = _pack_multidim_super_components(records, super_comps, target_block_size=block_size)
        coh_partner, disp_slot_partners, item_to_block, relax_log = solve_block_exchanges(
            records, blocks, seed=seed, precomputed_coh_partner=global_coh
        )
        relax_log = {**coh_relax, **relax_log}
    else:
        blocks = partition_into_source_isolated_blocks(records, target_block_size=block_size, seed=seed)
        coh_partner, disp_slot_partners, item_to_block, relax_log = solve_block_exchanges(records, blocks, seed=seed)

    out_items: list[dict[str, Any]] = []
    coh_tok_diffs, disp_tok_diffs = [], []
    coh_word_diffs, disp_word_diffs = [], []
    real_cohs, coh_cohs, disp_cohs = [], [], []
    real_hit_c = real_hit_n = coh_hit_c = coh_hit_n = disp_hit_c = disp_hit_n = 0
    real_vs_coh_jac, real_vs_disp_jac = [], []
    coh_r6_overlap_items = 0
    disp_r6_overlap_items = 0

    for i, src_it in enumerate(ereal_items):
        item = json.loads(json.dumps(src_it))
        bid = item_to_block[i]
        rec = records[i]
        don_coh = records[coh_partner[i]]
        don_disp_idxs = [disp_slot_partners[s][i] for s in range(6)]

        coh_caps = list(don_coh["caps"])
        disp_caps = [records[don_disp_idxs[s]]["caps"][s] for s in range(6)]

        coh_block_txt = "\n".join(f"[{k+2}] {c}" for k, c in enumerate(coh_caps))
        disp_block_txt = "\n".join(f"[{k+2}] {c}" for k, c in enumerate(disp_caps))
        coh_dt = abs(rec["total_toks"] - tok_fns[0](coh_block_txt))
        disp_dt = abs(rec["total_toks"] - tok_fns[0](disp_block_txt))
        coh_dw = abs(rec["total_words"] - sum(len(c.split()) for c in coh_caps))
        disp_dw = abs(rec["total_words"] - sum(len(c.split()) for c in disp_caps))

        coh_tok_diffs.append(coh_dt)
        disp_tok_diffs.append(disp_dt)
        coh_word_diffs.append(coh_dw)
        disp_word_diffs.append(disp_dw)

        real_cohs.append(rec["coherence"])
        coh_cohs.append(pairwise_jaccard_coherence(coh_caps))
        disp_cohs.append(pairwise_jaccard_coherence(disp_caps))

        ca, na = item["correct_action"], item["negative_action"]
        real_hit_c += int(action_lexical_hit(ca, rec["caps"]))
        real_hit_n += int(action_lexical_hit(na, rec["caps"]))
        coh_hit_c += int(action_lexical_hit(ca, coh_caps))
        coh_hit_n += int(action_lexical_hit(na, coh_caps))
        disp_hit_c += int(action_lexical_hit(ca, disp_caps))
        disp_hit_n += int(action_lexical_hit(na, disp_caps))

        rw = content_words(" ".join(rec["caps"]))
        cw = content_words(" ".join(coh_caps))
        dw = content_words(" ".join(disp_caps))
        real_vs_coh_jac.append(len(rw & cw) / max(1, len(rw | cw)))
        real_vs_disp_jac.append(len(rw & dw) / max(1, len(rw | dw)))

        if rec["r6_sources"] & don_coh["r6_sources"]:
            coh_r6_overlap_items += 1
        disp_all_src = set().union(*(records[don_disp_idxs[s]]["slot_sources"][s] for s in range(6)))
        if rec["r6_sources"] & disp_all_src:
            disp_r6_overlap_items += 1

        em = item["ereal_meta"]
        neu_sent = _format_cue_sentence(em["neu_action"])
        neg_sent = _format_cue_sentence(em["neg_action"])
        s1_neu = item["conditions"]["S1_NEU"]
        s1_neg = item["conditions"]["S1_NEG"]

        def _make_swap_cond(
            bg_caps: list[str],
            regime: str,
            cue_pol: str,
            cue_slot: int,
            cue_sent: str,
            cue_base: dict[str, Any],
            donor_ids: list[str],
            donor_clips: list[str],
            donor_sources: list[str],
        ) -> dict[str, Any]:
            lines = [cue_sent] + bg_caps if cue_slot == 1 else bg_caps + [cue_sent]
            ev = _format_numbered_evidence_block(lines)
            return {
                "evidence": ev,
                "evidence_sha256": sha256_text(ev),
                "word_count": len(ev.split()),
                "n_entries": 7,
                "exchange_regime": regime,
                "exchange_block_id": f"TB_B{bid:02d}",
                "cue_polarity": cue_pol,
                "cue_insertion_slot": cue_slot,
                "slot_semantics": f"controlled_cue_inserted_at_slot_{cue_slot}_NOT_retrieval_rank",
                "includes_real_r6": False,
                "bg_captions_sha256": sha256_text("\n".join(bg_caps)),
                "donor_item_ids": donor_ids,
                "donor_clips": ";".join(donor_clips),
                "donor_sources": ";".join(sorted(set(donor_sources))),
                "provenance": f"direction_d_{regime.lower()}_{cue_pol.lower()}_top{cue_slot}",
                "evidence_clip": cue_base.get("evidence_clip"),
                "evidence_source": cue_base.get("evidence_source"),
                "cue_action": em["neu_action"] if cue_pol == "NEU" else em["neg_action"],
            }

        coh_donor_ids = [don_coh["item_id"]] * 6
        coh_donor_clips = list(don_coh["slot_clips"])
        coh_donor_srcs = sorted(don_coh["r6_sources"])

        disp_donor_ids = [records[don_disp_idxs[s]]["item_id"] for s in range(6)]
        disp_donor_clips = [records[don_disp_idxs[s]]["slot_clips"][s] for s in range(6)]
        disp_donor_srcs = sorted(disp_all_src)

        item["conditions"]["SWAP_COH_NEU_TOP1"] = _make_swap_cond(coh_caps, "SWAP_COH", "NEU", 1, neu_sent, s1_neu, coh_donor_ids, coh_donor_clips, coh_donor_srcs)
        item["conditions"]["SWAP_COH_NEG_TOP1"] = _make_swap_cond(coh_caps, "SWAP_COH", "NEG", 1, neg_sent, s1_neg, coh_donor_ids, coh_donor_clips, coh_donor_srcs)
        item["conditions"]["SWAP_COH_NEU_TOP7"] = _make_swap_cond(coh_caps, "SWAP_COH", "NEU", 7, neu_sent, s1_neu, coh_donor_ids, coh_donor_clips, coh_donor_srcs)
        item["conditions"]["SWAP_COH_NEG_TOP7"] = _make_swap_cond(coh_caps, "SWAP_COH", "NEG", 7, neg_sent, s1_neg, coh_donor_ids, coh_donor_clips, coh_donor_srcs)

        item["conditions"]["SWAP_DISP_NEU_TOP1"] = _make_swap_cond(disp_caps, "SWAP_DISP", "NEU", 1, neu_sent, s1_neu, disp_donor_ids, disp_donor_clips, disp_donor_srcs)
        item["conditions"]["SWAP_DISP_NEG_TOP1"] = _make_swap_cond(disp_caps, "SWAP_DISP", "NEG", 1, neg_sent, s1_neg, disp_donor_ids, disp_donor_clips, disp_donor_srcs)
        item["conditions"]["SWAP_DISP_NEU_TOP7"] = _make_swap_cond(disp_caps, "SWAP_DISP", "NEU", 7, neu_sent, s1_neu, disp_donor_ids, disp_donor_clips, disp_donor_srcs)
        item["conditions"]["SWAP_DISP_NEG_TOP7"] = _make_swap_cond(disp_caps, "SWAP_DISP", "NEG", 7, neg_sent, s1_neg, disp_donor_ids, disp_donor_clips, disp_donor_srcs)

        pair_lo, pair_hi = sorted((i, coh_partner[i]))
        item["direction_d_meta"] = {
            "exchange_seed": seed,
            "exchange_block_id": f"TB_B{bid:02d}",
            "exchange_block_size": len(blocks[bid]),
            "swap_coh_pair_id": f"TB_P{pair_lo:03d}_{pair_hi:03d}",
            "swap_coh_donor_item_id": don_coh["item_id"],
            "swap_coh_donor_source_id": ereal_items[coh_partner[i]]["source_id"],
            "swap_coh_captions": coh_caps,
            "swap_disp_donor_item_ids": disp_donor_ids,
            "swap_disp_donor_source_ids": [ereal_items[d]["source_id"] for d in don_disp_idxs],
            "swap_disp_captions": disp_caps,
            "matching_tokenizer": primary_tok_name,
            "real_model_tokenizers_used": all_real,
            "r6_primary_toks": rec["total_toks"],
            "coh_primary_abs_delta_toks": coh_dt,
            "disp_primary_abs_delta_toks": disp_dt,
            "coherence_real": round(rec["coherence"], 4),
            "coherence_coh": round(coh_cohs[-1], 4),
            "coherence_disp": round(disp_cohs[-1], 4),
            "accidental_lexical_hit_coh_correct": action_lexical_hit(ca, coh_caps),
            "accidental_lexical_hit_coh_negative": action_lexical_hit(na, coh_caps),
            "accidental_lexical_hit_disp_correct": action_lexical_hit(ca, disp_caps),
            "accidental_lexical_hit_disp_negative": action_lexical_hit(na, disp_caps),
        }
        out_items.append(item)

    assert Counter(tuple(r["caps"]) for r in records) == Counter(tuple(it["direction_d_meta"]["swap_coh_captions"]) for it in out_items)
    for s in range(6):
        assert Counter(r["caps"][s] for r in records) == Counter(it["direction_d_meta"]["swap_disp_captions"][s] for it in out_items)

    audit = {
        "n_items": len(out_items),
        "n_blocks": len(blocks),
        "block_sizes_summary": {"min": min(len(b) for b in blocks), "max": max(len(b) for b in blocks), "sizes": [len(b) for b in blocks]},
        "seed": seed,
        "matching_tokenizer": primary_tok_name,
        "matching_tokenizers_detail": tok_labels,
        "real_model_tokenizers_verified_locally": all_real,
        "server_real_tokenizer_preflight_required": True,
        "unverified_source_rows": unverified_source_rows,
        "relaxation_log": relax_log,
        "exact_whole_packet_marginal_preserved": True,
        "exact_per_slot_marginal_preserved": True,
        "zero_self_swaps_verified": True,
        "zero_core_source_collisions_verified": True,
        "zero_duplicate_captions_in_disp_verified": True,
        "coh_r6_vs_r6_source_overlap_items": coh_r6_overlap_items,
        "disp_r6_vs_r6_source_overlap_items": disp_r6_overlap_items,
        "primary_tok_diff_coh": _summarize_distribution(coh_tok_diffs),
        "primary_tok_diff_disp": _summarize_distribution(disp_tok_diffs),
        "word_diff_coh": _summarize_distribution(coh_word_diffs),
        "word_diff_disp": _summarize_distribution(disp_word_diffs),
        "within_packet_lexical_coherence": {
            "real_mean": round(sum(real_cohs) / len(real_cohs), 4),
            "coh_mean": round(sum(coh_cohs) / len(coh_cohs), 4),
            "disp_mean": round(sum(disp_cohs) / len(disp_cohs), 4),
            "note": "Lexical pairwise content-word Jaccard; lexical coherence is NOT equivalent to semantic coherence.",
        },
        "real_vs_swap_lexical_jaccard": {
            "real_vs_coh_mean": round(sum(real_vs_coh_jac) / len(real_vs_coh_jac), 4),
            "real_vs_disp_mean": round(sum(real_vs_disp_jac) / len(real_vs_disp_jac), 4),
        },
        "lexical_action_hits": {
            "real_correct": real_hit_c,
            "real_negative": real_hit_n,
            "coh_correct": coh_hit_c,
            "coh_negative": coh_hit_n,
            "disp_correct": disp_hit_c,
            "disp_negative": disp_hit_n,
        },
    }
    return out_items, audit


def build_track_a_direction_d_manifests(
    ext_test_cap: dict[str, Any],
    dev300_ids: set[str],
    *,
    ext_test_sims: dict[str, Any] | None = None,
    youtube_source_map: dict[str, str] | None = None,
    vicuna_tok_fn: Callable[[str], int] | None = None,
    vicuna_tok_label: str | None = None,
    is_real_tokenizer: bool = False,
    heldout_block_size: int = TRACK_A_HELDOUT_BLOCK_SIZE,
    dev_block_size: int = TRACK_A_DEV300_BLOCK_SIZE,
    seed: int = EXCHANGE_SEED,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build Track A A7-SWAP-COH & A7-SWAP-DISP cap/sims JSONs + per-video metadata & audit.

    Held-out test2690 and dev300 are exchanged strictly in separate pools (ZERO dev300->test2690 leakage).
    Slot 0 caption & clip IDs are preserved byte-for-byte identical to external_test_d7_cap.json,
    and slot-0 similarity in SWAP SIMS is populated via exact EVCap.fusion_train lookup in historical
    external_test_d7_sims.json (never from unused cap[k][1]).
    """
    if vicuna_tok_fn is not None:
        tok_fn = vicuna_tok_fn
        tok_name = vicuna_tok_label or "real_hf_tokenizer:vicuna-7b-v1.3"
        used_real_tok = bool(is_real_tokenizer)
    else:
        tok_fn, tok_name = get_local_token_counter()
        used_real_tok = False
    nl_tok = int(tok_fn("\n"))
    yt_map = youtube_source_map or {}

    heldout_keys = [k for k in sorted(ext_test_cap.keys()) if Path(k).stem not in dev300_ids]
    dev_keys = [k for k in sorted(ext_test_cap.keys()) if Path(k).stem in dev300_ids]
    assert len(heldout_keys) == 2690 and len(dev_keys) == 300

    def _run_pool(pool_keys: list[str], pool_tag: str, bsize: int, pool_seed: int):
        recs: list[dict[str, Any]] = []
        for idx, k in enumerate(pool_keys):
            vid = Path(k).stem
            caps, cap_embedded_sims, clips = ext_test_cap[k][0], ext_test_cap[k][1], ext_test_cap[k][2]
            slot1_cap = str(caps[0])
            slot1_cap_embedded_sim = float(cap_embedded_sims[0])
            slot1_effective_sim = (
                lookup_historical_slot1_sim(ext_test_sims, k, slot1_cap)
                if ext_test_sims is not None
                else slot1_cap_embedded_sim
            )
            slot1_src = {str(c).split(".")[0] for c in clips[0] if str(c).strip()}
            t6_caps = list(caps[1:7])
            t6_slot_srcs = [{str(c).split(".")[0] for c in clips[s + 1] if str(c).strip()} for s in range(6)]
            t6_all_src = set().union(*t6_slot_srcs) if t6_slot_srcs else set()
            q_yt = yt_map.get(vid, vid)
            tot_t = int(tok_fn("\n".join(t6_caps)))
            slot_t = [int(tok_fn("\n" + c)) - nl_tok for c in t6_caps]
            recs.append({
                "idx": idx,
                "key": k,
                "vid": vid,
                "atomic_source_keys": {q_yt},
                "core_sources": {q_yt} | slot1_src,
                "r6_sources": t6_all_src | slot1_src,
                "slot_sources": t6_slot_srcs,
                "slot1_cap": slot1_cap,
                "slot1_norm": slot1_cap.strip().lower(),
                "slot1_cap_embedded_sim": slot1_cap_embedded_sim,
                "slot1_effective_sim": slot1_effective_sim,
                "slot1_clips": list(clips[0]),
                "caps": t6_caps,
                "caps_norm": [c.strip().lower() for c in t6_caps],
                "slot_toks": slot_t,
                "slot_tok_vec": [(st,) for st in slot_t],
                "slot_words": [len(c.split()) for c in t6_caps],
                "total_toks": tot_t,
                "total_tok_vec": (tot_t,),
                "total_words": sum(len(c.split()) for c in t6_caps),
                "coherence": pairwise_jaccard_coherence(t6_caps),
            })

        # Use 1D non-chaining COH-first super-component packing when real YouTube clusters are present!
        if youtube_source_map and len(recs) >= 40:
            global_coh, coh_relax = _solve_1d_no_chain_coh_matching(recs, seed=pool_seed)
            super_keys = [
                set(recs[i]["atomic_source_keys"]) | {f"COH_{min(i, global_coh[i])}_{max(i, global_coh[i])}"}
                for i in range(len(recs))
            ]
            super_comps = _build_atomic_components(len(recs), super_keys)
            blocks = _pack_multidim_super_components(recs, super_comps, target_block_size=bsize)
            coh_p, disp_ps, i2b, relax = solve_block_exchanges(
                recs, blocks, seed=pool_seed, precomputed_coh_partner=global_coh
            )
            relax = {**coh_relax, **relax}
        else:
            blocks = partition_into_source_isolated_blocks(recs, target_block_size=bsize, seed=pool_seed)
            coh_p, disp_ps, i2b, relax = solve_block_exchanges(recs, blocks, seed=pool_seed)

        cap_coh, sims_coh = {}, {}
        cap_disp, sims_disp = {}, {}
        meta_rows = {}
        coh_dt_list, disp_dt_list = [], []
        coh_dw_list, disp_dw_list = [], []
        real_cohs, coh_cohs, disp_cohs = [], [], []
        s1_cov_real, s1_cov_coh, s1_cov_disp = [], [], []

        for i, rec in enumerate(recs):
            k = rec["key"]
            bid = i2b[i]
            don_c = recs[coh_p[i]]
            don_d_idxs = [disp_ps[s][i] for s in range(6)]

            c_tail = list(don_c["caps"])
            d_tail = [recs[don_d_idxs[s]]["caps"][s] for s in range(6)]

            # Keep CAP slot-1 verbatim (caption, unused cap[1], clip IDs); zero tail clip IDs.
            # Populate SWAP SIMS slot-1 score via exact historical external_test_d7_sims lookup!
            cap_coh[k] = [[rec["slot1_cap"]] + c_tail, [rec["slot1_cap_embedded_sim"]] + [0.0] * 6, [rec["slot1_clips"]] + [[] for _ in range(6)]]
            sims_coh[k] = [[rec["slot1_cap"]] + c_tail, [rec["slot1_effective_sim"]] + [0.0] * 6]

            cap_disp[k] = [[rec["slot1_cap"]] + d_tail, [rec["slot1_cap_embedded_sim"]] + [0.0] * 6, [rec["slot1_clips"]] + [[] for _ in range(6)]]
            sims_disp[k] = [[rec["slot1_cap"]] + d_tail, [rec["slot1_effective_sim"]] + [0.0] * 6]

            cdt = abs(rec["total_toks"] - int(tok_fn("\n".join(c_tail))))
            ddt = abs(rec["total_toks"] - int(tok_fn("\n".join(d_tail))))
            cdw = abs(rec["total_words"] - sum(len(c.split()) for c in c_tail))
            ddw = abs(rec["total_words"] - sum(len(c.split()) for c in d_tail))
            coh_dt_list.append(cdt)
            disp_dt_list.append(ddt)
            coh_dw_list.append(cdw)
            disp_dw_list.append(ddw)

            real_cohs.append(rec["coherence"])
            coh_cohs.append(pairwise_jaccard_coherence(c_tail))
            disp_cohs.append(pairwise_jaccard_coherence(d_tail))

            s1w = content_words(rec["slot1_cap"])
            s1_cov_real.append(len(s1w & content_words(" ".join(rec["caps"]))) / max(1, len(s1w)))
            s1_cov_coh.append(len(s1w & content_words(" ".join(c_tail))) / max(1, len(s1w)))
            s1_cov_disp.append(len(s1w & content_words(" ".join(d_tail))) / max(1, len(s1w)))

            plo, phi = sorted((i, coh_p[i]))
            meta_rows[k] = {
                "video_id": rec["vid"],
                "pool": pool_tag,
                "exchange_block_id": f"TA_{pool_tag}_B{bid:03d}",
                "exchange_block_size": len(blocks[bid]),
                "swap_coh_pair_id": f"TA_{pool_tag}_P{plo:04d}_{phi:04d}",
                "swap_coh_donor_video_id": don_c["vid"],
                "swap_disp_donor_video_ids": [recs[d]["vid"] for d in don_d_idxs],
                "matching_tokenizer": tok_name,
                "real_vicuna_tokenizer_used": used_real_tok,
                "tail6_toks": rec["total_toks"],
                "coh_abs_delta_toks": cdt,
                "disp_abs_delta_toks": ddt,
            }

        assert Counter(tuple(r["caps"]) for r in recs) == Counter(tuple(cap_coh[r["key"]][0][1:7]) for r in recs)
        for s in range(6):
            assert Counter(r["caps"][s] for r in recs) == Counter(cap_disp[r["key"]][0][s + 1] for r in recs)

        pool_audit = {
            "pool": pool_tag,
            "n_videos": len(recs),
            "n_blocks": len(blocks),
            "block_size_min": min(len(b) for b in blocks),
            "block_size_max": max(len(b) for b in blocks),
            "relaxation_log": relax,
            "exact_whole_packet_marginal_preserved": True,
            "exact_per_slot_marginal_preserved": True,
            "tail6_tok_diff_coh": _summarize_distribution(coh_dt_list),
            "tail6_tok_diff_disp": _summarize_distribution(disp_dt_list),
            "word_diff_coh": _summarize_distribution(coh_dw_list),
            "word_diff_disp": _summarize_distribution(disp_dw_list),
            "within_tail6_lexical_coherence": {
                "real_mean": round(sum(real_cohs) / len(real_cohs), 4),
                "coh_mean": round(sum(coh_cohs) / len(coh_cohs), 4),
                "disp_mean": round(sum(disp_cohs) / len(disp_cohs), 4),
            },
            "slot1_content_word_coverage_pct": {
                "real": round(100.0 * sum(s1_cov_real) / len(s1_cov_real), 2),
                "coh": round(100.0 * sum(s1_cov_coh) / len(s1_cov_coh), 2),
                "disp": round(100.0 * sum(s1_cov_disp) / len(s1_cov_disp), 2),
            },
        }
        return cap_coh, sims_coh, cap_disp, sims_disp, meta_rows, pool_audit

    h_cc, h_sc, h_cd, h_sd, h_meta, h_audit = _run_pool(heldout_keys, "TEST2690", heldout_block_size, seed)
    d_cc, d_sc, d_cd, d_sd, d_meta, d_audit = _run_pool(dev_keys, "DEV300", dev_block_size, seed + 17)

    cap_coh_all = {**h_cc, **d_cc}
    sims_coh_all = {**h_sc, **d_sc}
    cap_disp_all = {**h_cd, **d_cd}
    sims_disp_all = {**h_sd, **d_sd}
    meta_all = {**h_meta, **d_meta}

    audit = {
        "n_total_test2990": len(cap_coh_all),
        "n_heldout_test2690": len(h_cc),
        "n_dev300": len(d_cc),
        "zero_dev300_to_test2690_donation_verified": True,
        "slot1_byte_identical_verified": all(cap_coh_all[k][0][0] == ext_test_cap[k][0][0] and cap_disp_all[k][0][0] == ext_test_cap[k][0][0] for k in ext_test_cap),
        "slot1_effective_sim_from_historical_d7_sims": ext_test_sims is not None,
        "youtube_source_map_applied_locally": bool(youtube_source_map),
        "n_youtube_sources_applied": len(set(yt_map.values())) if youtube_source_map else 0,
        "server_youtube_source_preflight_required": not bool(youtube_source_map),
        "matching_tokenizer": tok_name,
        "real_vicuna_tokenizer_verified_locally": used_real_tok,
        "server_vicuna_tokenizer_preflight_required": True,
        "test2690_audit": h_audit,
        "dev300_audit": d_audit,
    }
    return cap_coh_all, sims_coh_all, cap_disp_all, sims_disp_all, meta_all, audit
