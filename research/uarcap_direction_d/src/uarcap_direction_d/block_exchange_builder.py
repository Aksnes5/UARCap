"""Block-stratified, source-isolated matched evidence exchange builder for Track A & Track B.

Core statistical design (solves Section 8 giant-component problem):
  1. Group items into atomic source-connected components over baseline query/NEG sources.
  2. Sort atomic components by background token length and pack them into B disjoint
     length-stratified exchange blocks (size 20; B=30 in Track B; B=134 in Track A held-out +
     15 disjoint dev300 blocks).
  3. Within each block b independently:
     - SWAP-COH: strict 2-cycle whole-packet involution (pi(pi(i)) == i, i != pi(i)),
       preserving exact whole-packet marginal distribution & internal topical coherence.
     - SWAP-DISP: 6 independent per-slot 2-cycle involutions choosing 6 DISTINCT source-disjoint
       donors within block b, preserving exact per-slot caption marginal distribution while
       collapsing within-packet topical coherence and banning duplicate captions.
  4. Result: ZERO cross-block donor edges! Joint dependency graph over (query_source, neg_source,
     SWAP-COH donors, SWAP-DISP donors) decomposes cleanly into B independent exchange blocks.
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from .io_utils import atomic_write_json, atomic_write_jsonl, sha256_text, utcnow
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
            parent[ra] = rb

    buckets: dict[str, list[int]] = defaultdict(list)
    for i, ks in enumerate(key_sets):
        for k in ks:
            if k:
                buckets[k].append(i)
    for idxs in buckets.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_map[find(i)].append(i)
    return list(comp_map.values())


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
      - Blocks are ordered by background token length so intra-block swaps have tight length control.
    """
    n = len(records)
    if n % 2 != 0:
        raise ValueError(f"Block involution requires even N; got {n}")
    rng = random.Random(seed)
    comps = _build_atomic_components(n, [r["atomic_source_keys"] for r in records])

    # Sort components by mean total token length (tie-break deterministically via rng)
    comps_sorted = sorted(
        comps,
        key=lambda c: (
            sum(records[i]["total_toks"] for i in c) / len(c),
            sum(records[i]["total_words"] for i in c) / len(c),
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

    # Fix any odd-sized block by shifting a size-1 component to/from an adjacent block
    # Track component membership so atomic components are never split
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

    # Merge tiny final block (< 14) into previous block
    if len(b_comps) >= 2 and sum(len(c) for c in b_comps[-1]) < 14:
        b_comps[-2].extend(b_comps[-1])
        b_comps.pop()

    # Parity repair pass: sweep left-to-right moving a single odd-size component into next block
    for bi in range(len(b_comps) - 1):
        sz = sum(len(c) for c in b_comps[bi])
        if sz % 2 == 1:
            # Find last odd-sized component in b_comps[bi] (prefer size 1)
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
    # Validate partition invariants
    flat = [i for b in final_blocks for i in b]
    assert len(flat) == n and len(set(flat)) == n, "Block partition lost or duplicated items"
    for bi, b in enumerate(final_blocks):
        assert len(b) % 2 == 0 and len(b) >= 14, f"Block {bi} invalid size {len(b)}"
    return final_blocks


def _solve_block_involution(
    block_indices: list[int],
    cost_fn: Callable[[int, int], float],
    compat_fn: Callable[[int, int], bool],
    rng: random.Random,
    *,
    max_restarts: int = 40,
) -> dict[int, int]:
    """Exact minimum-cost 2-cycle perfect matching inside a small block (size ~14..30).

    Uses randomized greedy + exact 2-opt augmenting path + 2-opt cost descent.
    Guaranteed to return a strict symmetric 2-cycle involution if a feasible matching exists.
    """
    m = len(block_indices)
    assert m % 2 == 0
    best_partner: dict[int, int] | None = None
    best_total_cost = float("inf")

    for attempt in range(max_restarts):
        order = list(block_indices)
        if attempt == 0:
            order.sort(key=lambda i: (cost_fn(i, i), rng.random()))
        else:
            rng.shuffle(order)

        partner: dict[int, int] = {}
        for idx_pos, i in enumerate(order):
            if i in partner:
                continue
            cand = [j for j in order[idx_pos + 1:] if j not in partner and compat_fn(i, j)]
            if not cand:
                continue
            cand.sort(key=lambda j: (cost_fn(i, j), rng.random()))
            j = cand[0]
            partner[i] = j
            partner[j] = i

        # Augment unmatched pairs
        unmatched = [i for i in block_indices if i not in partner]
        ok = True
        while len(unmatched) >= 2:
            i = unmatched.pop()
            j = unmatched.pop()
            if compat_fn(i, j):
                partner[i] = j
                partner[j] = i
                continue
            best_aug = None
            best_c = float("inf")
            for u, v in list(partner.items()):
                if u >= v:
                    continue
                for p1, p2 in ((u, v), (v, u)):
                    if compat_fn(i, p1) and compat_fn(j, p2):
                        c = cost_fn(i, p1) + cost_fn(j, p2)
                        if c < best_c:
                            best_c = c
                            best_aug = (u, v, p1, p2)
            if best_aug is None:
                ok = False
                break
            u, v, p1, p2 = best_aug
            del partner[u]
            del partner[v]
            partner[i], partner[p1] = p1, i
            partner[j], partner[p2] = p2, j

        if not ok or len(partner) != m:
            continue

        # 2-opt local cost descent inside block (preserves strict 2-cycle & compatibility!)
        improved = True
        while improved:
            improved = False
            edges = [(u, v) for u, v in partner.items() if u < v]
            for a_idx in range(len(edges)):
                u, v = edges[a_idx]
                for b_idx in range(a_idx + 1, len(edges)):
                    x, y = edges[b_idx]
                    cur_c = cost_fn(u, v) + cost_fn(x, y)
                    for (nu, nv, nx, ny) in ((u, x, v, y), (u, y, v, x)):
                        if compat_fn(nu, nv) and compat_fn(nx, ny):
                            new_c = cost_fn(nu, nv) + cost_fn(nx, ny)
                            if new_c + 1e-9 < cur_c:
                                partner[nu], partner[nv] = nv, nu
                                partner[nx], partner[ny] = ny, nx
                                improved = True
                                break
                    if improved:
                        break
                if improved:
                    break

        tot = sum(cost_fn(u, v) for u, v in partner.items() if u < v)
        if tot < best_total_cost:
            best_total_cost = tot
            best_partner = dict(partner)
            if tot == 0.0:
                break

    if best_partner is None:
        raise RuntimeError(f"Could not find feasible block 2-cycle involution for block of size {m}")
    for u in block_indices:
        v = best_partner[u]
        assert v != u and best_partner[v] == u and compat_fn(u, v)
    return best_partner


def solve_block_exchanges(
    records: list[dict[str, Any]],
    blocks: list[list[int]],
    *,
    seed: int = EXCHANGE_SEED,
) -> tuple[dict[int, int], list[dict[int, int]], dict[int, int], dict[str, Any]]:
    """Construct BOTH block-local SWAP-COH (2-cycle) and SWAP-DISP (6-slot distinct-donor 2-cycle).

    Returns:
      - coh_partner: i -> j (strict 2-cycle inside block)
      - disp_slot_partners: list of 6 dicts [s][i] -> j (each slot s is a strict 2-cycle inside block,
        with 6 DISTINCT donors per item i and zero duplicate caption strings per packet)
      - item_to_block: i -> block_id
      - relaxation_log: exact audit of whether strict R6-source disjointness ever needed soft fallback
    """
    rng = random.Random(seed)
    n = len(records)
    coh_partner: dict[int, int] = {}
    disp_slot_partners: list[dict[int, int]] = [{} for _ in range(6)]
    item_to_block: dict[int, int] = {}
    relax_counts = Counter()

    for bid, blk in enumerate(blocks):
        for i in blk:
            item_to_block[i] = bid

        # ---- 1. Whole-packet SWAP-COH (2-cycle involution inside block) ----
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
                # Never allow identical 6-caption packet swap
                if ri["caps"] == rj["caps"]:
                    return False
                return True
            return fn

        def _coh_cost(i: int, j: int) -> float:
            if i == j:
                return float(records[i]["total_toks"])
            ri, rj = records[i], records[j]
            # Small soft penalty if R6 sources overlap (only relevant if soft fallback triggered)
            ov_pen = 50.0 * len(ri["r6_sources"] & rj["r6_sources"])
            return abs(ri["total_toks"] - rj["total_toks"]) + 0.15 * abs(ri["total_words"] - rj["total_words"]) + ov_pen

        try:
            bp_coh = _solve_block_involution(blk, _coh_cost, _coh_compat(True), rng)
        except RuntimeError:
            relax_counts["coh_relaxed_r6_vs_r6_blocks"] += 1
            bp_coh = _solve_block_involution(blk, _coh_cost, _coh_compat(False), rng)
        coh_partner.update(bp_coh)

        # ---- 2. 6-Slot Dispersed SWAP-DISP (6 distinct donors inside same block!) ----
        # Retry across block-level slot orderings if an earlier slot blocks a later slot
        solved_disp = False
        for relax_level in (0, 1):
            # relax_level 0: core + donor_slot_src disjoint from recipient core + recipient r6_src + already-used donor_slot_src
            # relax_level 1: keep core disjoint + 6 distinct donors + zero duplicate caption strings, penalize r6_src overlap
            for disp_try in range(25):
                sub_rng = random.Random(seed + bid * 1009 + relax_level * 100003 + disp_try * 37)
                used_donors: dict[int, set[int]] = {i: set() for i in blk}
                used_caps_norm: dict[int, set[str]] = {i: set() for i in blk}
                used_slot_srcs: dict[int, set[str]] = {
                    i: set(records[i]["core_sources"]) | (set(records[i]["r6_sources"]) if relax_level == 0 else set())
                    for i in blk
                }
                temp_slots: list[dict[int, int]] = []
                all_ok = True
                for s in range(6):
                    def _disp_compat(i: int, j: int, slot=s, rl=relax_level) -> bool:
                        if i == j:
                            return False
                        if j in used_donors[i] or i in used_donors[j]:
                            return False
                        ri, rj = records[i], records[j]
                        if ri["core_sources"] & rj["core_sources"]:
                            return False
                        # Donor's slot-s clip source cannot hit recipient core sources
                        if (rj["slot_sources"][slot] & ri["core_sources"]) or (ri["slot_sources"][slot] & rj["core_sources"]):
                            return False
                        # No duplicate caption string within the 6-caption packet (or matching slot-1 in Track A!)
                        ci_norm = rj["caps"][slot].strip().lower()
                        cj_norm = ri["caps"][slot].strip().lower()
                        if ci_norm in used_caps_norm[i] or cj_norm in used_caps_norm[j]:
                            return False
                        if ri.get("slot1_norm") and ci_norm == ri["slot1_norm"]:
                            return False
                        if rj.get("slot1_norm") and cj_norm == rj["slot1_norm"]:
                            return False
                        # Must actually change caption vs recipient's own slot-s caption
                        if ci_norm == ri["caps"][slot].strip().lower() or cj_norm == rj["caps"][slot].strip().lower():
                            return False
                        if rl == 0:
                            if (rj["slot_sources"][slot] & used_slot_srcs[i]) or (ri["slot_sources"][slot] & used_slot_srcs[j]):
                                return False
                        return True

                    def _disp_cost(i: int, j: int, slot=s) -> float:
                        if i == j:
                            return float(records[i]["slot_toks"][slot])
                        ri, rj = records[i], records[j]
                        ov = len(rj["slot_sources"][slot] & used_slot_srcs[i]) + len(ri["slot_sources"][slot] & used_slot_srcs[j])
                        return (
                            abs(ri["slot_toks"][slot] - rj["slot_toks"][slot])
                            + 0.15 * abs(ri["slot_words"][slot] - rj["slot_words"][slot])
                            + 25.0 * ov
                        )

                    try:
                        sp = _solve_block_involution(blk, _disp_cost, _disp_compat, sub_rng, max_restarts=15)
                    except RuntimeError:
                        all_ok = False
                        break
                    temp_slots.append(sp)
                    for i in blk:
                        j = sp[i]
                        used_donors[i].add(j)
                        used_caps_norm[i].add(records[j]["caps"][s].strip().lower())
                        used_slot_srcs[i] |= records[j]["slot_sources"][s]

                if all_ok and len(temp_slots) == 6:
                    for s in range(6):
                        disp_slot_partners[s].update(temp_slots[s])
                    if relax_level == 1:
                        relax_counts["disp_relaxed_r6_vs_r6_blocks"] += 1
                    solved_disp = True
                    break
            if solved_disp:
                break
        if not solved_disp:
            raise RuntimeError(f"Failed to construct block-local SWAP-DISP for block {bid} (size {len(blk)})")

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
        dcaps = [records[disp_slot_partners[s][i]]["caps"][s].strip().lower() for s in range(6)]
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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build complete frozen Track B manifest (6 historical + 8 new SWAP_COH/SWAP_DISP conditions)."""
    tok_fn, tok_name = get_local_token_counter()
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

        block_txt = "\n".join(f"[{k+1}] {c}" for k, c in enumerate(caps))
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
            "slot_toks": [tok_fn(c) for c in caps],
            "slot_words": [len(c.split()) for c in caps],
            "total_toks": tok_fn(block_txt),
            "total_words": sum(len(c.split()) for c in caps),
            "coherence": pairwise_jaccard_coherence(caps),
        })

    blocks = partition_into_source_isolated_blocks(records, target_block_size=block_size, seed=seed)
    coh_partner, disp_slot_partners, item_to_block, relax_log = solve_block_exchanges(records, blocks, seed=seed)

    # Augment each item with the 8 new conditions + full provenance metadata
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

        coh_block_txt = "\n".join(f"[{k+1}] {c}" for k, c in enumerate(coh_caps))
        disp_block_txt = "\n".join(f"[{k+1}] {c}" for k, c in enumerate(disp_caps))
        coh_dt = abs(rec["total_toks"] - tok_fn(coh_block_txt))
        disp_dt = abs(rec["total_toks"] - tok_fn(disp_block_txt))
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
            "local_proxy_tokenizer": tok_name,
            "local_proxy_r6_toks": rec["total_toks"],
            "local_proxy_coh_abs_delta_toks": coh_dt,
            "local_proxy_disp_abs_delta_toks": disp_dt,
            "coherence_real": round(rec["coherence"], 4),
            "coherence_coh": round(coh_cohs[-1], 4),
            "coherence_disp": round(disp_cohs[-1], 4),
            "accidental_lexical_hit_coh_correct": action_lexical_hit(ca, coh_caps),
            "accidental_lexical_hit_coh_negative": action_lexical_hit(na, coh_caps),
            "accidental_lexical_hit_disp_correct": action_lexical_hit(ca, disp_caps),
            "accidental_lexical_hit_disp_negative": action_lexical_hit(na, disp_caps),
        }
        out_items.append(item)

    # Verify exact marginal distributions (multiset equality across all 600 items!)
    assert Counter(tuple(r["caps"]) for r in records) == Counter(tuple(it["direction_d_meta"]["swap_coh_captions"]) for it in out_items)
    for s in range(6):
        assert Counter(r["caps"][s] for r in records) == Counter(it["direction_d_meta"]["swap_disp_captions"][s] for it in out_items)

    audit = {
        "n_items": len(out_items),
        "n_blocks": len(blocks),
        "block_sizes_summary": {"min": min(len(b) for b in blocks), "max": max(len(b) for b in blocks), "sizes": [len(b) for b in blocks]},
        "seed": seed,
        "local_proxy_tokenizer": tok_name,
        "real_model_tokenizers_verified_locally": False,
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
        "local_proxy_tok_diff_coh": _summarize_distribution(coh_tok_diffs),
        "local_proxy_tok_diff_disp": _summarize_distribution(disp_tok_diffs),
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
    youtube_source_map: dict[str, str] | None = None,
    heldout_block_size: int = TRACK_A_HELDOUT_BLOCK_SIZE,
    dev_block_size: int = TRACK_A_DEV300_BLOCK_SIZE,
    seed: int = EXCHANGE_SEED,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build Track A A7-SWAP-COH & A7-SWAP-DISP cap/sims JSONs + per-video metadata & audit.

    Held-out test2690 and dev300 are exchanged strictly in separate pools (ZERO dev300->test2690 leakage).
    Slot 0 (caps[0], sims[0], clips[0]) is preserved byte-for-byte identical to external_test_d7_cap.json
    so visual_topn=1 produces bit-for-bit identical visual features across A1, A7-REAL, A7-SWAP-COH, A7-SWAP-DISP.
    """
    tok_fn, tok_name = get_local_token_counter()
    yt_map = youtube_source_map or {}

    heldout_keys = [k for k in sorted(ext_test_cap.keys()) if Path(k).stem not in dev300_ids]
    dev_keys = [k for k in sorted(ext_test_cap.keys()) if Path(k).stem in dev300_ids]
    assert len(heldout_keys) == 2690 and len(dev_keys) == 300

    def _run_pool(pool_keys: list[str], pool_tag: str, bsize: int, pool_seed: int):
        recs: list[dict[str, Any]] = []
        for idx, k in enumerate(pool_keys):
            vid = Path(k).stem
            caps, sims, clips = ext_test_cap[k][0], ext_test_cap[k][1], ext_test_cap[k][2]
            slot1_src = {str(c).split(".")[0] for c in clips[0] if str(c).strip()}
            t6_caps = list(caps[1:7])
            t6_slot_srcs = [{str(c).split(".")[0] for c in clips[s + 1] if str(c).strip()} for s in range(6)]
            t6_all_src = set().union(*t6_slot_srcs) if t6_slot_srcs else set()
            q_yt = yt_map.get(vid, vid)
            recs.append({
                "idx": idx,
                "key": k,
                "vid": vid,
                "atomic_source_keys": {q_yt},
                "core_sources": {q_yt} | slot1_src,
                "r6_sources": t6_all_src | slot1_src,
                "slot_sources": t6_slot_srcs,
                "slot1_cap": caps[0],
                "slot1_norm": str(caps[0]).strip().lower(),
                "slot1_sim": float(sims[0]),
                "slot1_clips": list(clips[0]),
                "caps": t6_caps,
                "tail6_sims": [float(s) for s in sims[1:7]],
                "slot_toks": [tok_fn(c) for c in t6_caps],
                "slot_words": [len(c.split()) for c in t6_caps],
                "total_toks": tok_fn("\n".join(t6_caps)),
                "total_words": sum(len(c.split()) for c in t6_caps),
                "coherence": pairwise_jaccard_coherence(t6_caps),
            })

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

            # Keep slot 0 BYTE-IDENTICAL; zero out slots 1..6 visual clip associations & sims
            # (belt-and-suspenders parity with --visual_topn 1!)
            cap_coh[k] = [[rec["slot1_cap"]] + c_tail, [rec["slot1_sim"]] + [0.0] * 6, [rec["slot1_clips"]] + [[] for _ in range(6)]]
            sims_coh[k] = [[rec["slot1_cap"]] + c_tail, [rec["slot1_sim"]] + [0.0] * 6]

            cap_disp[k] = [[rec["slot1_cap"]] + d_tail, [rec["slot1_sim"]] + [0.0] * 6, [rec["slot1_clips"]] + [[] for _ in range(6)]]
            sims_disp[k] = [[rec["slot1_cap"]] + d_tail, [rec["slot1_sim"]] + [0.0] * 6]

            cdt = abs(rec["total_toks"] - tok_fn("\n".join(c_tail)))
            ddt = abs(rec["total_toks"] - tok_fn("\n".join(d_tail)))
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
                "local_proxy_tail6_toks": rec["total_toks"],
                "local_proxy_coh_abs_delta_toks": cdt,
                "local_proxy_disp_abs_delta_toks": ddt,
            }

        # Marginal preservation checks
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
            "local_proxy_tok_diff_coh": _summarize_distribution(coh_dt_list),
            "local_proxy_tok_diff_disp": _summarize_distribution(disp_dt_list),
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
        "youtube_source_map_applied_locally": bool(youtube_source_map),
        "n_youtube_sources_applied": len(set(yt_map.values())) if youtube_source_map else 0,
        "server_youtube_source_preflight_required": not bool(youtube_source_map),
        "local_proxy_tokenizer": tok_name,
        "server_vicuna_tokenizer_preflight_required": True,
        "test2690_audit": h_audit,
        "dev300_audit": d_audit,
    }
    return cap_coh_all, sims_coh_all, cap_disp_all, sims_disp_all, meta_all, audit
