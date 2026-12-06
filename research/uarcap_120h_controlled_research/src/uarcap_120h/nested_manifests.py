"""Independent nested VideoUFO corpus chain generator (P3 & Reserve A).

Inherits the exact deterministic source-balanced per-topic round-robin and
largest-remainder proportional topic allocation rule from scripts/build_manifests.py,
parameterized by an explicit chain seed so each chain is an independent realization
strictly nested under FULL without re-downloading or re-extracting any VideoUFO features.
"""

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
    """Return list of (clip_id, source_id, topic, brief_caption) from VideoUFO.csv."""
    csv.field_size_limit(10 ** 9)
    rows: list[tuple[str, str, str, str]] = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx_id = header.index("ID")
        idx_topic = header.index("Topic")
        idx_brief = header.index("Brief Caption")
        for row in reader:
            if not row:
                continue
            clip_id = row[idx_id].strip()
            topic = row[idx_topic].strip().lower() or "unknown"
            source_id = clip_id.rsplit(".", 1)[0]
            brief = row[idx_brief].strip()
            rows.append((clip_id, source_id, topic, brief))
    return rows


def build_seeded_topic_orders(
    rows: Sequence[tuple[str, str, str, str]],
    chain_seed: str,
) -> dict[str, list[tuple[str, str, str]]]:
    """Per-topic deterministic source-balanced round-robin ordering with seeded SHA-256."""
    by_topic: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for clip_id, source_id, topic, brief in rows:
        by_topic[topic].append((clip_id, source_id, brief))

    orders: dict[str, list[tuple[str, str, str]]] = {}
    for topic, items in by_topic.items():
        by_source: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for clip_id, source_id, brief in items:
            by_source[source_id].append((clip_id, brief))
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
            raise RuntimeError(f"Topic {topic} round-robin count mismatch: {len(ordered)} != {len(items)}")
        orders[topic] = ordered
    return orders


def allocate_proportional_largest_remainder(total: int | None, topic_sizes: dict[str, int]) -> dict[str, int]:
    """Exact port of scripts/build_manifests.py::allocate."""
    n_total = sum(topic_sizes.values())
    if total is None:
        return dict(topic_sizes)
    if total > n_total:
        raise ValueError(f"Requested scale {total} exceeds corpus size {n_total}")
    raw = {t: total * n / n_total for t, n in topic_sizes.items()}
    alloc = {t: int(v) for t, v in raw.items()}
    rem = total - sum(alloc.values())
    order = sorted(raw, key=lambda t: (-(raw[t] - alloc[t]), t))
    for t in order[:rem]:
        alloc[t] += 1
    for t in alloc:
        alloc[t] = min(alloc[t], topic_sizes[t])
    while sum(alloc.values()) < total:
        for t in sorted(topic_sizes, key=lambda x: (-(topic_sizes[x] - alloc[x]), x)):
            if alloc[t] < topic_sizes[t]:
                alloc[t] += 1
                if sum(alloc.values()) == total:
                    break
    if sum(alloc.values()) != total:
        raise RuntimeError(f"Allocation sum mismatch: {sum(alloc.values())} != {total}")
    return alloc


def generate_nested_chain(
    rows: Sequence[tuple[str, str, str, str]],
    chain_id: str,
    chain_seed: str,
    levels: Sequence[int | None],
    out_dir: str | Path,
    source_csv_label: str = "",
) -> dict[str, Any]:
    """Build strictly nested manifests and comprehensive corpus audit metadata."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    orders = build_seeded_topic_orders(rows, chain_seed=chain_seed)
    topic_sizes = {t: len(o) for t, o in orders.items()}
    full_clip_set = {r[0] for r in rows}

    # Ensure strictly ascending levels ending with optional None (FULL)
    numeric_levels = [lv for lv in levels if lv is not None]
    if numeric_levels != sorted(numeric_levels) or len(set(numeric_levels)) != len(numeric_levels):
        raise ValueError(f"Levels must be strictly increasing unique sizes, got: {levels}")

    stats: dict[str, Any] = {
        "schema": "uarcap_120h.nested_chain_stats.v1",
        "chain_id": chain_id,
        "chain_seed": chain_seed,
        "source_csv": source_csv_label,
        "total_clips": len(rows),
        "total_sources": len({r[1] for r in rows}),
        "total_topics": len(topic_sizes),
        "strictly_nested_verified": True,
        "levels": {},
    }

    previous_ids: set[str] = set()
    for level in levels:
        name = "full" if level is None else (f"{level // 1000}k" if level % 1000 == 0 else str(level))
        alloc = allocate_proportional_largest_remainder(level, topic_sizes)
        selected: list[tuple[str, str, str, str]] = []
        for topic in sorted(orders):
            for clip_id, source_id, brief in orders[topic][: alloc[topic]]:
                selected.append((clip_id, source_id, topic, brief))

        ids = [c for c, _, _, _ in selected]
        expected_n = len(rows) if level is None else level
        if len(ids) != expected_n:
            raise RuntimeError(f"Scale {name} expected {expected_n} clips, got {len(ids)}")
        idset = set(ids)
        if len(idset) != len(ids):
            raise RuntimeError(f"Duplicate clip_ids detected in {chain_id}/{name}")
        if not previous_ids.issubset(idset):
            raise RuntimeError(f"Strict nesting violated at {chain_id}/{name}")
        if not idset.issubset(full_clip_set):
            raise RuntimeError(f"Out-of-corpus clip_id detected at {chain_id}/{name}")
        previous_ids = idset

        tsv_lines = ["clip_id\tsource_id\ttopic"]
        for clip_id, source_id, topic, _ in selected:
            tsv_lines.append(f"{clip_id}\t{source_id}\t{topic}")
        manifest_path = out / f"clips_{chain_id}_{name}.tsv"
        atomic_write_text(manifest_path, "\n".join(tsv_lines) + "\n")

        srcs = {s for _, s, _, _ in selected}
        brief_groups = {b for _, _, _, b in selected}
        hh = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        stats["levels"][name] = {
            "manifest_path": str(manifest_path),
            "clips": len(ids),
            "unique_sources": len(srcs),
            "avg_clips_per_source": round(len(ids) / max(1, len(srcs)), 4),
            "unique_brief_caption_groups": len(brief_groups),
            "caption_dedup_ratio": round(len(brief_groups) / max(1, len(ids)), 6),
            "n_topics_present": sum(1 for v in alloc.values() if v > 0),
            "topic_counts": {t: alloc[t] for t in sorted(alloc) if alloc[t] > 0},
            "sha256_clip_ids": hh,
        }

    atomic_write_json(out / f"chain_{chain_id}_stats.json", stats)
    return stats


def verify_nested_chain_files(manifest_paths_ascending: Sequence[str | Path]) -> dict[str, Any]:
    """Independently verify strict nesting and uniqueness across ordered manifest TSV files."""
    prev_ids: set[str] = set()
    report: list[dict[str, Any]] = []
    for path in manifest_paths_ascending:
        p = Path(path)
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines or not lines[0].startswith("clip_id"):
            raise ValueError(f"Invalid manifest header in {p}")
        ids = [ln.split("\t")[0] for ln in lines[1:]]
        idset = set(ids)
        if len(idset) != len(ids):
            raise ValueError(f"Duplicate clip_ids in {p}")
        if not prev_ids.issubset(idset):
            missing = len(prev_ids - idset)
            raise ValueError(f"Nesting violated at {p}: {missing} clips from smaller scale missing")
        report.append({"path": str(p), "n_clips": len(ids), "nested_from_prev": True})
        prev_ids = idset
    return {"strictly_nested": True, "levels": report}


def compute_chain_independence_audit(
    chain_manifests_by_name: dict[str, str | Path],
) -> dict[str, Any]:
    """Compute pairwise Jaccard overlap between same-scale manifests from different chains."""
    sets: dict[str, set[str]] = {}
    for name, path in chain_manifests_by_name.items():
        lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        sets[name] = {ln.split("\t")[0] for ln in lines[1:]}
    names = sorted(sets)
    pairs: dict[str, Any] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = len(sets[a] & sets[b])
            union = len(sets[a] | sets[b])
            pairs[f"{a}__vs__{b}"] = {
                "intersection": inter,
                "union": union,
                "jaccard": round(inter / max(1, union), 6),
                "overlap_fraction_of_a": round(inter / max(1, len(sets[a])), 6),
            }
    return {"chains": names, "sizes": {k: len(v) for k, v in sets.items()}, "pairwise": pairs}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build independent seeded nested VideoUFO manifests.")
    ap.add_argument("--csv", required=True, help="Path to VideoUFO.csv")
    ap.add_argument("--chain-id", required=True, help="Chain identifier, e.g. chain_b")
    ap.add_argument("--chain-seed", required=True, help="Deterministic SHA-256 seed string")
    ap.add_argument("--scales", default="10000,100000,500000", help="Comma-separated numeric scales")
    ap.add_argument("--include-full", action="store_true")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    levels: list[int | None] = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    if args.include_full:
        levels.append(None)
    rows = load_videoufo_metadata_rows(args.csv)
    stats = generate_nested_chain(
        rows=rows,
        chain_id=args.chain_id,
        chain_seed=args.chain_seed,
        levels=levels,
        out_dir=args.out_dir,
        source_csv_label=str(args.csv),
    )
    print(json.dumps({"chain_id": stats["chain_id"], "levels": list(stats["levels"].keys())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
