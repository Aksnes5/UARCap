"""Independent seeded nested VideoUFO manifest chain generator & auditor (P4-A & P4-B)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from .atomic_io import atomic_write_json, atomic_write_text


def seeded_hash(value: str, seed: str) -> str:
    payload = value if not seed else f"{seed}:{value}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_videoufo_metadata_rows(csv_path: str | Path) -> list[tuple[str, str, str, str]]:
    csv.field_size_limit(10 ** 9)
    rows: list[tuple[str, str, str, str]] = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        i_id = header.index("ID")
        i_t = header.index("Topic")
        i_b = header.index("Brief Caption")
        for row in reader:
            if not row:
                continue
            cid = row[i_id].strip()
            topic = row[i_t].strip().lower() or "unknown"
            src = cid.rsplit(".", 1)[0]
            brief = row[i_b].strip()
            rows.append((cid, src, topic, brief))
    return rows


def build_seeded_topic_orders(
    rows: Sequence[tuple[str, str, str, str]],
    chain_seed: str,
) -> dict[str, list[tuple[str, str, str]]]:
    by_topic: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for cid, src, topic, brief in rows:
        by_topic[topic].append((cid, src, brief))
    orders: dict[str, list[tuple[str, str, str]]] = {}
    for topic, items in by_topic.items():
        by_source: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for cid, src, brief in items:
            by_source[src].append((cid, brief))
        sources = sorted(by_source.keys(), key=lambda s: seeded_hash(s, chain_seed))
        for src in sources:
            by_source[src].sort(key=lambda x: seeded_hash(x[0], chain_seed))
        ordered: list[tuple[str, str, str]] = []
        max_len = max(len(by_source[src]) for src in sources)
        for k in range(max_len):
            for src in sources:
                if k < len(by_source[src]):
                    cid, brief = by_source[src][k]
                    ordered.append((cid, src, brief))
        if len(ordered) != len(items):
            raise RuntimeError(f"Topic {topic} ordering mismatch: {len(ordered)} != {len(items)}")
        orders[topic] = ordered
    return orders


def allocate_proportional_largest_remainder(total: int | None, topic_sizes: dict[str, int]) -> dict[str, int]:
    n_total = sum(topic_sizes.values())
    if total is None:
        return dict(topic_sizes)
    if total > n_total:
        raise ValueError(f"Requested scale {total} > corpus size {n_total}")
    raw = {t: total * n / n_total for t, n in topic_sizes.items()}
    alloc = {t: int(v) for t, v in raw.items()}
    rem = total - sum(alloc.values())
    for t in sorted(raw, key=lambda x: (-(raw[x] - alloc[x]), x))[:rem]:
        alloc[t] += 1
    for t in alloc:
        alloc[t] = min(alloc[t], topic_sizes[t])
    while sum(alloc.values()) < total:
        for t in sorted(topic_sizes, key=lambda x: (-(topic_sizes[x] - alloc[x]), x)):
            if alloc[t] < topic_sizes[t]:
                alloc[t] += 1
                if sum(alloc.values()) == total:
                    break
    assert sum(alloc.values()) == total
    return alloc


def generate_nested_chain(
    rows: Sequence[tuple[str, str, str, str]],
    chain_id: str,
    chain_seed: str,
    levels: Sequence[int | None],
    out_dir: str | Path,
    source_csv_label: str = "",
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    orders = build_seeded_topic_orders(rows, chain_seed=chain_seed)
    topic_sizes = {t: len(o) for t, o in orders.items()}
    full_set = {r[0] for r in rows}

    numeric = [lv for lv in levels if lv is not None]
    if numeric != sorted(numeric) or len(set(numeric)) != len(numeric):
        raise ValueError(f"Levels must be strictly increasing unique integers: {levels}")

    stats: dict[str, Any] = {
        "schema": "uarcap_v3.nested_chain_stats.v1",
        "chain_id": chain_id,
        "chain_seed": chain_seed,
        "source_csv": source_csv_label,
        "total_clips": len(rows),
        "total_sources": len({r[1] for r in rows}),
        "total_topics": len(topic_sizes),
        "strictly_nested_verified": True,
        "levels": {},
    }
    prev_ids: set[str] = set()
    for level in levels:
        name = "full" if level is None else (f"{level // 1000}k" if level % 1000 == 0 else str(level))
        alloc = allocate_proportional_largest_remainder(level, topic_sizes)
        selected: list[tuple[str, str, str, str]] = []
        for topic in sorted(orders):
            for cid, src, brief in orders[topic][: alloc[topic]]:
                selected.append((cid, src, topic, brief))
        ids = [c for c, _, _, _ in selected]
        idset = set(ids)
        if len(idset) != len(ids):
            raise RuntimeError(f"Duplicate clip_ids in {chain_id}/{name}")
        if not prev_ids.issubset(idset) or not idset.issubset(full_set):
            raise RuntimeError(f"Nesting violation in {chain_id}/{name}")
        prev_ids = idset

        tsv_lines = ["clip_id\tsource_id\ttopic"] + [f"{c}\t{s}\t{t}" for c, s, t, _ in selected]
        mpath = out / f"clips_{chain_id}_{name}.tsv"
        atomic_write_text(mpath, "\n".join(tsv_lines) + "\n")
        srcs = {s for _, s, _, _ in selected}
        briefs = {b for _, _, _, b in selected}
        hh = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        stats["levels"][name] = {
            "manifest_path": str(mpath),
            "clips": len(ids),
            "unique_sources": len(srcs),
            "avg_clips_per_source": round(len(ids) / max(1, len(srcs)), 4),
            "unique_brief_caption_groups": len(briefs),
            "caption_dedup_ratio": round(len(briefs) / max(1, len(ids)), 6),
            "n_topics_present": sum(1 for v in alloc.values() if v > 0),
            "topic_counts": {t: alloc[t] for t in sorted(alloc) if alloc[t] > 0},
            "sha256_clip_ids": hh,
        }
    atomic_write_json(out / f"chain_{chain_id}_stats.json", stats)
    return stats


def verify_nested_chain_files(manifest_paths_ascending: Sequence[str | Path]) -> dict[str, Any]:
    prev_ids: set[str] = set()
    report = []
    for path in manifest_paths_ascending:
        lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines or not lines[0].startswith("clip_id"):
            raise ValueError(f"Invalid header in {path}")
        ids = [ln.split("\t")[0] for ln in lines[1:]]
        idset = set(ids)
        if len(idset) != len(ids):
            raise ValueError(f"Duplicate clip_ids in {path}")
        if not prev_ids.issubset(idset):
            raise ValueError(f"Strict nesting violated at {path}: {len(prev_ids - idset)} missing")
        report.append({"path": str(path), "n_clips": len(ids), "nested_from_prev": True})
        prev_ids = idset
    return {"strictly_nested": True, "levels": report}


def compute_chain_independence_audit(chain_manifests: dict[str, str | Path]) -> dict[str, Any]:
    sets = {
        k: {ln.split("\t")[0] for ln in Path(p).read_text(encoding="utf-8").splitlines()[1:] if ln.strip()}
        for k, p in chain_manifests.items()
    }
    names = sorted(sets)
    pairs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = len(sets[a] & sets[b])
            union = len(sets[a] | sets[b])
            pairs[f"{a}__vs__{b}"] = {"intersection": inter, "union": union, "jaccard": round(inter / max(1, union), 6)}
    return {"chains": names, "sizes": {k: len(v) for k, v in sets.items()}, "pairwise": pairs}
