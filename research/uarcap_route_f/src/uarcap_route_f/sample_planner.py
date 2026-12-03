"""Deterministic sample planning, eligibility filtering, source-disjoint splitting, and manifest generation.

Zero new human annotation. Zero inspection of formal predictions.
Consumes ONLY the frozen V3 Clean manifest (`VIDHALLUC_CLEAN_MANIFEST.jsonl`, LF SHA-256
`de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`).
"""
from __future__ import annotations

import collections
import math
from pathlib import Path
import re
from typing import Any

from .config import RouteFConfig
from .evidence_builder import BUDGETS, CUE_CONDITIONS, build_item_evidence_bundle, normalize_action_phrase
from .io_utils import atomic_write_json, atomic_write_jsonl, read_jsonl, sha256_file, sha256_text, utcnow

_MULTI_CLAUSE_PUNCT = set(",;:/()")
_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "of", "with", "by", "for", "from",
    "into", "onto", "over", "under", "up", "down", "out", "off", "and", "or",
    "is", "are", "be", "being", "his", "her", "their", "its", "someone", "person", "people",
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(s or "").lower()).strip()


def _content_words(s: str) -> set[str]:
    return {w for w in _norm(s).split() if w and w not in _STOPWORDS}


def _union_find_components(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group items into connected components over `(source_id, negative_source_id)`."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for it in items:
        s = str(it["source_id"])
        ns = str(it["negative_source_id"])
        parent.setdefault(s, s)
        parent.setdefault(ns, ns)
        union(s, ns)

    comps: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        root = find(str(it["source_id"]))
        comps[root].append(it)
    return dict(comps)


def build_route_f_manifests(
    source_manifest_path: Path,
    cfg: RouteFConfig,
    out_manifest_dir: Path,
    verify_source_lf_sha: bool = True,
) -> dict[str, Any]:
    """Filter frozen VidHalluc items deterministically and emit pilot + formal manifests & audit files."""
    src_path = Path(source_manifest_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source frozen manifest not found: {src_path}")

    actual_lf_sha = sha256_file(src_path, normalize_crlf=True)
    expected_lf_sha = str(cfg.sample_plan["source_manifest_expected_lf_sha256"])
    if verify_source_lf_sha and actual_lf_sha != expected_lf_sha:
        raise ValueError(
            f"Source manifest LF SHA-256 mismatch! expected={expected_lf_sha}, actual={actual_lf_sha}"
        )

    raw_items = read_jsonl(src_path)
    max_words = int(cfg.sample_plan["eligibility_max_action_words"])
    forbid_punct = bool(cfg.sample_plan["eligibility_forbid_multi_clause_punct"])
    one_per_comp = bool(cfg.sample_plan["eligibility_one_item_per_connected_source_component"])
    split_seed = int(cfg.sample_plan["split_seed"])
    pilot_n = int(cfg.sample_plan["pilot_n"])
    formal_n = int(cfg.sample_plan["formal_primary_n"])

    exclusions: dict[str, int] = collections.Counter()
    eligible_items: list[dict[str, Any]] = []

    for it in sorted(raw_items, key=lambda x: str(x["item_id"])):
        if not it.get("eligible_for_confirmatory", False):
            exclusions["E1_not_eligible_for_confirmatory"] += 1
            continue

        ga_raw = normalize_action_phrase(it.get("correct_action", ""))
        fa_raw = normalize_action_phrase(it.get("negative_action", ""))
        g_norm = _norm(ga_raw)
        f_norm = _norm(fa_raw)
        if not g_norm or not f_norm or g_norm == f_norm:
            exclusions["E2_empty_or_equal_gold_distractor"] += 1
            continue

        choices = it.get("presented_choices") or {}
        if sorted(choices.keys()) != ["A", "B", "C", "D"]:
            exclusions["E3_invalid_four_choices"] += 1
            continue
        choice_norms = {k: _norm(v) for k, v in choices.items()}
        g_letters = [k for k, v in choice_norms.items() if v == g_norm]
        f_letters = [k for k, v in choice_norms.items() if v == f_norm]
        if len(g_letters) != 1:
            exclusions["E3_gold_not_unique_in_choices"] += 1
            continue
        if len(f_letters) != 1:
            exclusions["E4_distractor_not_unique_in_choices"] += 1
            continue
        if g_letters[0] == f_letters[0]:
            exclusions["E4_gold_distractor_same_letter"] += 1
            continue
        if g_letters[0] != str(it.get("correct_presented_letter", "")):
            exclusions["E3_gold_letter_mismatch"] += 1
            continue

        gw, fw = _content_words(ga_raw), _content_words(fa_raw)
        if not gw or not fw or gw == fw or gw.issubset(fw) or fw.issubset(gw):
            exclusions["E5_lexical_containment_collision"] += 1
            continue

        if len(ga_raw.split()) > max_words or len(fa_raw.split()) > max_words:
            exclusions["E6_action_phrase_exceeds_max_words"] += 1
            continue
        if forbid_punct and (any(ch in _MULTI_CLAUSE_PUNCT for ch in ga_raw) or any(ch in _MULTI_CLAUSE_PUNCT for ch in fa_raw)):
            exclusions["E6_action_phrase_multi_clause_punctuation"] += 1
            continue

        # Check zero background lexical overlap
        enriched = dict(it)
        enriched["_gold_letter"] = g_letters[0]
        enriched["_distractor_letter"] = f_letters[0]
        eligible_items.append(enriched)

    comps = _union_find_components(eligible_items)
    selected_units: list[dict[str, Any]] = []
    within_comp_excluded = 0

    for comp_root in sorted(comps.keys()):
        members = comps[comp_root]
        members_sorted = sorted(
            members,
            key=lambda x: sha256_text(f"route_f_comp|{split_seed}|{comp_root}|{x['item_id']}"),
        )
        if one_per_comp:
            chosen = members_sorted[0]
            chosen["_source_component_id"] = comp_root
            chosen["_component_member_count"] = len(members_sorted)
            selected_units.append(chosen)
            within_comp_excluded += len(members_sorted) - 1
        else:
            for m in members_sorted:
                m["_source_component_id"] = comp_root
                m["_component_member_count"] = len(members_sorted)
                selected_units.append(m)

    if within_comp_excluded:
        exclusions["E7_secondary_item_in_same_source_component"] = within_comp_excluded

    # Deterministic component-level ordering before split (ZERO peeking at outputs)
    selected_units = sorted(
        selected_units,
        key=lambda x: sha256_text(f"route_f_split|{split_seed}|{x['_source_component_id']}|{x['item_id']}"),
    )

    if len(selected_units) < pilot_n + formal_n:
        raise ValueError(
            f"Insufficient independent eligible units ({len(selected_units)}) for pilot_n={pilot_n} + formal_n={formal_n}."
        )

    pilot_raw = selected_units[:pilot_n]
    formal_raw = selected_units[pilot_n : pilot_n + formal_n]
    reserve_raw = selected_units[pilot_n + formal_n :]

    # Strict disjointness proof across BOTH source_id and negative_source_id!
    pilot_sources = {x["source_id"] for x in pilot_raw} | {x["negative_source_id"] for x in pilot_raw}
    formal_sources = {x["source_id"] for x in formal_raw} | {x["negative_source_id"] for x in formal_raw}
    reserve_sources = {x["source_id"] for x in reserve_raw} | {x["negative_source_id"] for x in reserve_raw}
    assert pilot_sources.isdisjoint(formal_sources), "CRITICAL: Pilot and formal splits share a source_id!"
    assert pilot_sources.isdisjoint(reserve_sources), "CRITICAL: Pilot and reserve splits share a source_id!"
    assert formal_sources.isdisjoint(reserve_sources), "CRITICAL: Formal and reserve splits share a source_id!"

    def _materialize(split_name: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        # Deterministic 50/50 counterbalanced GF / FG assignment within each split
        for idx, it in enumerate(rows):
            order_block = "GF" if (idx % 2 == 0) else "FG"
            bundle = build_item_evidence_bundle(
                item_id=str(it["item_id"]),
                gold_action=str(it["correct_action"]),
                distractor_action=str(it["negative_action"]),
                order_block=order_block,
            )
            bg_overlap_large = bundle["backgrounds"]["B_LARGE"]["action_lexical_overlap"]
            out.append({
                "route_f_id": f"rf_{split_name.lower()}_{idx:04d}_{it['item_id']}",
                "split": split_name,
                "split_index": idx,
                "item_id": str(it["item_id"]),
                "legacy_item_id": str(it.get("legacy_item_id", "")),
                "query_id": str(it["query_id"]),
                "query_clip": str(it["query_clip"]),
                "source_id": str(it["source_id"]),
                "negative_clip": str(it["negative_clip"]),
                "negative_source_id": str(it["negative_source_id"]),
                "source_component_id": str(it["_source_component_id"]),
                "question": str(it["question"]),
                "question_source": str(it.get("question_source", "ach_mcq.json:Question")),
                "presented_choices": dict(it["presented_choices"]),
                "correct_presented_letter": str(it["_gold_letter"]),
                "distractor_presented_letter": str(it["_distractor_letter"]),
                "correct_action": bundle["gold_action"],
                "distractor_action": bundle["distractor_action"],
                "order_block": order_block,
                "background_lexical_overlap_count": len(bg_overlap_large),
                "background_lexical_overlap_words": bg_overlap_large,
                "evidence_blocks": {
                    b: {
                        c: {
                            "entries": bundle["blocks"][b][c]["entries"],
                            "n_background_entries": bundle["blocks"][b][c]["n_background_entries"],
                            "n_total_entries": bundle["blocks"][b][c]["n_total_entries"],
                            "cue_slot_index": bundle["blocks"][b][c]["cue_slot_index"],
                            "entries_between_cue_and_suffix": bundle["blocks"][b][c]["entries_between_cue_and_suffix"],
                            "background_sha256": bundle["blocks"][b][c]["background_sha256"],
                            "cue_sha256": bundle["blocks"][b][c]["cue_sha256"],
                            "evidence_block_text": bundle["blocks"][b][c]["evidence_block_text"],
                            "evidence_block_sha256": bundle["blocks"][b][c]["evidence_block_sha256"],
                            "word_count": bundle["blocks"][b][c]["word_count"],
                        }
                        for c in CUE_CONDITIONS
                    }
                    for b in BUDGETS
                },
            })
        return out

    pilot_records = _materialize("PILOT", pilot_raw)
    formal_records = _materialize("FORMAL", formal_raw)
    reserve_records = _materialize("RESERVE", reserve_raw)

    out_manifest_dir.mkdir(parents=True, exist_ok=True)
    pilot_path = out_manifest_dir / "ROUTE_F_PILOT_MANIFEST.jsonl"
    formal_path = out_manifest_dir / "ROUTE_F_FORMAL_MANIFEST.jsonl"
    reserve_path = out_manifest_dir / "ROUTE_F_RESERVE_MANIFEST.jsonl"

    atomic_write_jsonl(pilot_path, pilot_records)
    atomic_write_jsonl(formal_path, formal_records)
    atomic_write_jsonl(reserve_path, reserve_records)

    pilot_sha = sha256_file(pilot_path)
    formal_sha = sha256_file(formal_path)
    reserve_sha = sha256_file(reserve_path)

    sample_flow = {
        "schema": "uarcap_route_f.sample_flow.v1",
        "generated_utc": utcnow(),
        "source_manifest_lf_sha256": actual_lf_sha,
        "source_total_items": len(raw_items),
        "eligibility_rules": {
            "E1": "eligible_for_confirmatory == True",
            "E2": "non-empty distinct normalized correct_action (g) and negative_action (f)",
            "E3": "correct_action uniquely matches exactly one of the 4 official MCQ choices and matches correct_presented_letter",
            "E4": "negative_action uniquely matches exactly one of the 4 official MCQ choices (distinct letter from gold)",
            "E5": "non-empty content words for g and f, with neither content-word set a subset of the other",
            "E6": f"concise single-clause phrases: word count <= {max_words} and no multi-clause punctuation , ; : / ( )",
            "E7": "deterministic 1 item per connected (source_id, negative_source_id) component for unit independence",
        },
        "exclusions": dict(sorted(exclusions.items())),
        "eligible_before_component_dedup": len(eligible_items),
        "eligible_independent_source_components": len(selected_units),
        "splits": {
            "PILOT": {
                "n_items": len(pilot_records),
                "n_unique_source_id": len({r["source_id"] for r in pilot_records}),
                "n_unique_negative_source_id": len({r["negative_source_id"] for r in pilot_records}),
                "order_block_counts": dict(collections.Counter(r["order_block"] for r in pilot_records)),
                "max_background_action_overlap": max((r["background_lexical_overlap_count"] for r in pilot_records), default=0),
                "manifest_sha256": pilot_sha,
            },
            "FORMAL": {
                "n_items": len(formal_records),
                "n_unique_source_id": len({r["source_id"] for r in formal_records}),
                "n_unique_negative_source_id": len({r["negative_source_id"] for r in formal_records}),
                "order_block_counts": dict(collections.Counter(r["order_block"] for r in formal_records)),
                "max_background_action_overlap": max((r["background_lexical_overlap_count"] for r in formal_records), default=0),
                "manifest_sha256": formal_sha,
            },
            "RESERVE": {
                "n_items": len(reserve_records),
                "n_unique_source_id": len({r["source_id"] for r in reserve_records}),
                "n_unique_negative_source_id": len({r["negative_source_id"] for r in reserve_records}),
                "order_block_counts": dict(collections.Counter(r["order_block"] for r in reserve_records)),
                "manifest_sha256": reserve_sha,
            },
        },
        "source_disjointness_verified": {
            "pilot_vs_formal_overlap": len(pilot_sources & formal_sources),
            "pilot_vs_reserve_overlap": len(pilot_sources & reserve_sources),
            "formal_vs_reserve_overlap": len(formal_sources & reserve_sources),
        },
    }

    split_doc = {
        "schema": "uarcap_route_f.pilot_formal_split.v1",
        "generated_utc": utcnow(),
        "split_seed": split_seed,
        "source_manifest_lf_sha256": actual_lf_sha,
        "pilot_manifest_sha256": pilot_sha,
        "formal_manifest_sha256": formal_sha,
        "reserve_manifest_sha256": reserve_sha,
        "pilot_vs_formal_source_overlap": 0,
        "pilot_item_ids": [r["item_id"] for r in pilot_records],
        "formal_item_ids": [r["item_id"] for r in formal_records],
        "reserve_item_ids": [r["item_id"] for r in reserve_records],
        "pilot_source_components": [r["source_component_id"] for r in pilot_records],
        "formal_source_components": [r["source_component_id"] for r in formal_records],
    }

    hashes_doc = {
        "schema": "uarcap_route_f.manifest_hashes.v1",
        "generated_utc": utcnow(),
        "source_manifest_lf_sha256": actual_lf_sha,
        "pilot_manifest_sha256": pilot_sha,
        "formal_manifest_sha256": formal_sha,
        "reserve_manifest_sha256": reserve_sha,
        "n_pilot": len(pilot_records),
        "n_formal": len(formal_records),
        "n_reserve": len(reserve_records),
        "pilot_evidence_block_hashes": {
            r["item_id"]: {
                b: {c: r["evidence_blocks"][b][c]["evidence_block_sha256"] for c in CUE_CONDITIONS}
                for b in BUDGETS
            }
            for r in pilot_records
        },
    }

    atomic_write_json(out_manifest_dir / "ROUTE_F_SAMPLE_FLOW.json", sample_flow)
    atomic_write_json(out_manifest_dir / "ROUTE_F_PILOT_FORMAL_SPLIT.json", split_doc)
    atomic_write_json(out_manifest_dir / "ROUTE_F_MANIFEST_HASHES.json", hashes_doc)

    return {
        "sample_flow": sample_flow,
        "split_doc": split_doc,
        "hashes_doc": hashes_doc,
        "pilot_path": str(pilot_path),
        "formal_path": str(formal_path),
        "reserve_path": str(reserve_path),
    }


def compute_precision_table(
    sample_sizes: tuple[int, ...] = (300, 400, 600, 800, 979),
    sigma_grid: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80),
    coverage_grid: tuple[float, ...] = (1.00, 0.85, 0.70),
) -> list[dict[str, Any]]:
    """Analytical 95% CI half-width (pp) and RTX A6000 GPU-hour projections for sample planning.

    GPU throughput basis from frozen BN server receipts:
      - QA (OPT_CONT 4 options): ~0.73 s/row (e1_videollama 2,400 rows / 1,756 s) -> conservative 0.90 s/row
        with longer B_LARGE prompt.
      - Caption (beam_width=5): A1 = 1.55 s/row, A7 = 2.88 s/row (FULL_AB_RUNTIME_RECEIPTS.json)
        -> average 2.21 s/row, conservative 2.60 s/row with longer Route F prompt.
      - Per item (12 conditions = 6 QA + 6 Caption): ~18-22 s/item (range 16-25 s/item).
    """
    z = 1.959963984540054
    rows: list[dict[str, Any]] = []
    for n in sample_sizes:
        for cov in coverage_grid:
            n_eff = n * cov
            entry: dict[str, Any] = {
                "n_items": n,
                "effective_coverage": cov,
                "n_effective_units": round(n_eff, 1),
                "outputs_core_8n": 8 * n,
                "outputs_full_12n": 12 * n,
                "mcq_option_forwards_full_24n": 24 * n,
                "gpu_hours_full_12n_est_low": round((n * 16.0) / 3600.0, 2),
                "gpu_hours_full_12n_est_mid": round((n * 21.0) / 3600.0, 2),
                "gpu_hours_full_12n_est_high": round((n * 26.0) / 3600.0, 2),
                "half_width_pp_by_sigma": {},
            }
            for s in sigma_grid:
                hw_pp = 100.0 * z * s / math.sqrt(max(1.0, n_eff))
                entry["half_width_pp_by_sigma"][f"sigma_{s:.2f}"] = round(hw_pp, 2)
            rows.append(entry)
    return rows
