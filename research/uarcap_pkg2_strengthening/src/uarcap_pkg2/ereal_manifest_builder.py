"""Deterministic frozen manifest builder & validator for E-Real (G6-A)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, read_jsonl, sha256_file, sha256_text, utcnow

EREAL_CONDITIONS: tuple[str, ...] = (
    "S1_NEU",
    "S1_NEG",
    "R6_NEU_TOP1",
    "R6_NEG_TOP1",
    "R6_NEU_TOP7",
    "R6_NEG_TOP7",
)

EREAL_MIXED_CONDITIONS: tuple[str, ...] = (
    "R6_NEU_TOP1",
    "R6_NEG_TOP1",
    "R6_NEU_TOP7",
    "R6_NEG_TOP7",
)

EREAL_SINGLE_CONDITIONS: tuple[str, ...] = (
    "S1_NEU",
    "S1_NEG",
)

_ACTION_RE = re.compile(r"the primary action is\s+(.+?)\s*\.?\s*$", re.IGNORECASE)
_RANK_LINE_RE = re.compile(r"^\[(\d+)\]\s+(.+)$")


def extract_controlled_action(p0_evidence: str) -> str:
    m = _ACTION_RE.search(str(p0_evidence or "").strip())
    if not m:
        raise ValueError(f"Could not extract controlled action from P0 evidence: {p0_evidence!r}")
    return m.group(1).strip().rstrip(".")


def extract_top6_real_captions(r7_evidence: str) -> list[str]:
    captions: list[str] = []
    for line in str(r7_evidence or "").splitlines():
        m = _RANK_LINE_RE.match(line.strip())
        if m:
            captions.append(m.group(2).strip())
    if len(captions) < 6:
        raise ValueError(f"Expected >= 6 real VideoUFO captions in R7 evidence; found {len(captions)}")
    return captions[:6]


def format_cue_sentence(action_phrase: str) -> str:
    clean = str(action_phrase or "").strip().rstrip(".")
    if not clean:
        raise ValueError("Empty action_phrase")
    return f"The primary action in a related video is {clean}."


def format_numbered_evidence_block(lines: list[str]) -> str:
    k = len(lines)
    header = f"External retrieved evidence (Top-{k}; texts only):"
    body = [f"[{idx}] {txt}" for idx, txt in enumerate(lines, 1)]
    return "\n".join([header] + body)


def build_ereal_item(src_item: dict[str, Any]) -> dict[str, Any]:
    """Augment one frozen E1_600 item with the 6 wrapper-matched E-Real conditions."""
    item = json.loads(json.dumps(src_item))
    conds = item["conditions"]

    neu_src = conds["NEU"]
    neg_src = conds["NEG"]
    r7_src = conds["R7"]

    neu_action = extract_controlled_action(neu_src["evidence"])
    neg_action = extract_controlled_action(neg_src["evidence"])
    r6_captions = extract_top6_real_captions(r7_src["evidence"])
    r6_sha = sha256_text("\n".join(r6_captions))

    audit_top6 = (item.get("retrieval_top20_audit") or [])[:6]
    if len(audit_top6) < 6:
        raise ValueError(f"Item {item['item_id']} missing retrieval_top20_audit Top-6 entries")
    r6_clips = ";".join(
        str((c.get("clip_ids") or [f"rank{c.get('rank')}"])[0]) for c in audit_top6
    )
    r6_sources = ";".join(
        sorted({str(s) for c in audit_top6 for s in (c.get("source_ids") or [])})
    )
    top1_real_clip = str((audit_top6[0].get("clip_ids") or ["unknown"])[0])
    top1_real_score = float(audit_top6[0].get("score", 0.0))

    neu_sent = format_cue_sentence(neu_action)
    neg_sent = format_cue_sentence(neg_action)

    pres = item["presented_choices"]
    neg_norm = str(item["negative_action"]).strip().lower()
    dist_letter = None
    for let in ("A", "B", "C", "D"):
        if str(pres.get(let, "")).strip().lower() == neg_norm:
            dist_letter = let
            break

    def _make_cond(
        lines: list[str],
        cue_polarity: str,
        cue_slot: int,
        is_mixed: bool,
        cue_src_dict: dict[str, Any],
    ) -> dict[str, Any]:
        ev_text = format_numbered_evidence_block(lines)
        return {
            "evidence": ev_text,
            "evidence_sha256": sha256_text(ev_text),
            "word_count": len(ev_text.split()),
            "n_entries": len(lines),
            "cue_polarity": cue_polarity,
            "cue_insertion_slot": cue_slot,
            "slot_semantics": (
                "single_sentence_wrapper_matched_baseline"
                if not is_mixed
                else f"controlled_cue_inserted_at_slot_{cue_slot}_NOT_retrieval_rank"
            ),
            "includes_real_r6": is_mixed,
            "r6_real_captions_sha256": r6_sha if is_mixed else None,
            "r6_real_clips": r6_clips if is_mixed else None,
            "r6_real_sources": r6_sources if is_mixed else None,
            "top1_real_clip": top1_real_clip,
            "top1_real_score": top1_real_score,
            "provenance": (
                f"ereal_wrapper_matched_s1_{cue_polarity.lower()}"
                if not is_mixed
                else f"ereal_r6_plus_{cue_polarity.lower()}_insert_slot_{cue_slot}"
            ),
            "evidence_clip": cue_src_dict.get("evidence_clip"),
            "evidence_source": cue_src_dict.get("evidence_source"),
            "cue_action": neu_action if cue_polarity == "NEU" else neg_action,
            "real_background_caveat": (
                "Real VideoUFO Top-6 captions may contain supporting, irrelevant, or conflicting cues; NOT assumed neutral."
                if is_mixed
                else None
            ),
        }

    conds["S1_NEU"] = _make_cond([neu_sent], "NEU", 1, False, neu_src)
    conds["S1_NEG"] = _make_cond([neg_sent], "NEG", 1, False, neg_src)
    conds["R6_NEU_TOP1"] = _make_cond([neu_sent] + r6_captions, "NEU", 1, True, neu_src)
    conds["R6_NEG_TOP1"] = _make_cond([neg_sent] + r6_captions, "NEG", 1, True, neg_src)
    conds["R6_NEU_TOP7"] = _make_cond(r6_captions + [neu_sent], "NEU", 7, True, neu_src)
    conds["R6_NEG_TOP7"] = _make_cond(r6_captions + [neg_sent], "NEG", 7, True, neg_src)

    item["ereal_meta"] = {
        "r6_real_captions": r6_captions,
        "r6_real_captions_sha256": r6_sha,
        "top1_real_clip": top1_real_clip,
        "top1_real_score": top1_real_score,
        "neu_action": neu_action,
        "neg_action": neg_action,
        "distractor_presented_letter": dist_letter,
        "historical_p0_neu_sha256": sha256_text(neu_src["evidence"]),
        "historical_p0_neg_sha256": sha256_text(neg_src["evidence"]),
    }
    item["available_conditions"] = sorted(set(list(item.get("available_conditions") or []) + list(EREAL_CONDITIONS)))
    return item


def validate_ereal_manifest(items: list[dict[str, Any]], expected_n: int | None = None) -> dict[str, Any]:
    """Verify all 7 Section-5 input controls across every manifest item."""
    if expected_n is not None and len(items) != expected_n:
        raise ValueError(f"Expected {expected_n} items; got {len(items)}")

    seen_ids: set[str] = set()
    query_sources: set[str] = set()
    neg_sources: set[str] = set()
    top1_clips: set[str] = set()
    word_diffs_mixed: list[int] = []
    word_diffs_single: list[int] = []
    kw_match_count = 0

    for it in items:
        iid = str(it["item_id"])
        if iid in seen_ids:
            raise ValueError(f"Duplicate item_id: {iid}")
        seen_ids.add(iid)
        query_sources.add(str(it["source_id"]))
        neg_sources.add(str(it["negative_source_id"]))
        top1_clips.add(str(it["ereal_meta"]["top1_real_clip"]))
        if it["ereal_meta"]["distractor_presented_letter"] in ("A", "B", "C", "D"):
            kw_match_count += 1

        c = it["conditions"]
        for cname in EREAL_CONDITIONS:
            if cname not in c or not c[cname].get("evidence"):
                raise ValueError(f"Missing condition {cname} on {iid}")

        r6_hashes = {c[k]["r6_real_captions_sha256"] for k in EREAL_MIXED_CONDITIONS}
        if len(r6_hashes) != 1 or None in r6_hashes:
            raise ValueError(f"R6 real caption hash mismatch across 4 mixed conditions on {iid}")

        r6_ref = it["ereal_meta"]["r6_real_captions"]
        for k in ("R6_NEU_TOP1", "R6_NEG_TOP1"):
            lines = [ln.split("] ", 1)[1] for ln in c[k]["evidence"].splitlines()[1:]]
            if len(lines) != 7 or lines[1:] != r6_ref:
                raise ValueError(f"TOP1 real-caption order violation on {iid} {k}")
        for k in ("R6_NEU_TOP7", "R6_NEG_TOP7"):
            lines = [ln.split("] ", 1)[1] for ln in c[k]["evidence"].splitlines()[1:]]
            if len(lines) != 7 or lines[:6] != r6_ref:
                raise ValueError(f"TOP7 real-caption order violation on {iid} {k}")

        for k in ("S1_NEG", "R6_NEG_TOP1", "R6_NEG_TOP7"):
            if c[k]["evidence_source"] != c["NEG"]["evidence_source"]:
                raise ValueError(f"NEG source mismatch on {iid} {k}")
        for k in ("S1_NEU", "R6_NEU_TOP1", "R6_NEU_TOP7"):
            if c[k]["evidence_source"] != c["NEU"]["evidence_source"]:
                raise ValueError(f"NEU source mismatch on {iid} {k}")

        if c["R6_NEG_TOP1"]["word_count"] != c["R6_NEG_TOP7"]["word_count"]:
            raise ValueError(f"TOP1 vs TOP7 NEG word count mismatch on {iid}")
        if c["R6_NEU_TOP1"]["word_count"] != c["R6_NEU_TOP7"]["word_count"]:
            raise ValueError(f"TOP1 vs TOP7 NEU word count mismatch on {iid}")

        word_diffs_mixed.append(abs(c["R6_NEG_TOP1"]["word_count"] - c["R6_NEU_TOP1"]["word_count"]))
        word_diffs_single.append(abs(c["S1_NEG"]["word_count"] - c["S1_NEU"]["word_count"]))

    return {
        "n_items": len(items),
        "n_conditions": len(EREAL_CONDITIONS),
        "total_rows_per_model": len(items) * len(EREAL_CONDITIONS),
        "n_unique_query_sources": len(query_sources),
        "n_unique_neg_sources": len(neg_sources),
        "n_unique_top1_real_clips": len(top1_clips),
        "n_items_with_neg_in_options_kw": kw_match_count,
        "max_abs_word_diff_neg_vs_neu_mixed": max(word_diffs_mixed) if word_diffs_mixed else 0,
        "mean_abs_word_diff_neg_vs_neu_mixed": round(sum(word_diffs_mixed) / max(1, len(word_diffs_mixed)), 3),
        "max_abs_word_diff_neg_vs_neu_single": max(word_diffs_single) if word_diffs_single else 0,
        "all_seven_controls_passed": True,
    }


def generate_ereal_manifests(
    source_e1_manifest: Path,
    out_dir: Path,
    smoke_n: int = 30,
) -> dict[str, Any]:
    """Build deterministic frozen 600-item formal + 30-item smoke manifests and metadata."""
    src_items = read_jsonl(source_e1_manifest)
    if len(src_items) != 600:
        raise ValueError(f"Expected 600 items in E1_MANIFEST.jsonl; got {len(src_items)}")

    formal_items = [build_ereal_item(r) for r in src_items]
    formal_audit = validate_ereal_manifest(formal_items, expected_n=600)

    step = len(formal_items) // smoke_n
    smoke_items = [formal_items[i * step] for i in range(smoke_n)]
    smoke_audit = validate_ereal_manifest(smoke_items, expected_n=smoke_n)

    out_dir.mkdir(parents=True, exist_ok=True)
    formal_path = out_dir / "EREAL_600_MANIFEST.jsonl"
    smoke_path = out_dir / "EREAL_SMOKE30_MANIFEST.jsonl"

    with formal_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in formal_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with smoke_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in smoke_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "schema": "uarcap_pkg2.ereal_manifest_meta.v1",
        "generated_utc": utcnow(),
        "source_e1_manifest_sha256": sha256_file(source_e1_manifest, normalize_lf=True),
        "formal_manifest": formal_path.name,
        "formal_manifest_sha256": sha256_file(formal_path, normalize_lf=True),
        "smoke_manifest": smoke_path.name,
        "smoke_manifest_sha256": sha256_file(smoke_path, normalize_lf=True),
        "conditions": list(EREAL_CONDITIONS),
        "mixed_conditions": list(EREAL_MIXED_CONDITIONS),
        "wrapper_matched_single_conditions": list(EREAL_SINGLE_CONDITIONS),
        "formal_audit": formal_audit,
        "smoke_audit": smoke_audit,
        "design_notes": [
            "TOP1 and TOP7 indicate controlled cue insertion slot (position 1 vs position 7), NOT retrieval rank.",
            "S1_NEU and S1_NEG use the exact same numbered wrapper as R6_* conditions to eliminate prompt-wrapper confounding vs historical unnumbered P0.",
            "Real VideoUFO Top-6 captions are unverified natural retrieved captions and are NOT assumed neutral background.",
        ],
    }
    atomic_write_json(out_dir / "EREAL_MANIFEST_META.json", meta)
    return meta
