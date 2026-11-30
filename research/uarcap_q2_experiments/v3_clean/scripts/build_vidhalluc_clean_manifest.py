#!/usr/bin/env python3
"""Build the frozen V3 Clean VidHalluc ACH controlled-evidence manifest (fixes BUG-001).

Key separation of official source files:
  - `ach_mcq.json`      -> official open-ended MCQ `Question`, `Choices`, and `Correct Answer`
  - `ach_binaryqa.json` -> official clip pairing (`Yes`/`No`) and negative/positive evidence only

Zero new human annotation. Preserves exact 1-to-1 alignment with the 2,783 frozen V3 items
and 728 POS_EXTERNAL items (identical query clips, paired negative clips, deterministic option
permutation, NEU/POS evidence selection, and 43 duplicate-group collapse rule), changing ONLY
the leaked binary QA `question` string to the official `ach_mcq.json` `Question` and isolating
all item IDs (`vh3c_*`) and output paths (`v3_clean/`) from legacy invalidated V3 runs.

Automatically executes the hard anti-leakage gate (`audit_vidhalluc_leakage_gate.py`) before
exiting 0; refuses to declare success if any gate check fails.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_vidhalluc_leakage_gate import (
    audit_manifest,
    write_input_trace_audit_md,
)

SEED = 20261129
CONDITIONS = ["A0", "NEU", "NEG", "POS_EXTERNAL", "POS_ORACLE_SELF"]
CLEAN_BRANCH = "antigravity/uarcap-v3-clean-reinference"

ACTION_PATTERNS = [
    r"^is (?:the )?(?:primary|prominent|predominant|key|main) action (?:in the video |captured in the video )?(?:is )?(.+)$",
    r"^is (.+?) the (?:primary|prominent|predominant|key|main) (?:action|activity) (?:captured )?in the video$",
    r"^is the (?:primary|prominent|predominant|key|main) activity in the video (.+)$",
]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).strip()


def toks(s: str) -> set[str]:
    return set(norm(s).split())


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def flatten_binary(raw: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for v in raw.values():
        if isinstance(v, list):
            out.extend(x for x in v if isinstance(x, dict))
    return out


def flatten_mcq(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for v in raw.values():
        if isinstance(v, dict):
            for clip, item in v.items():
                if isinstance(item, dict):
                    out[str(clip)] = item
    return out


def action_from_binary_question(q: str) -> str | None:
    q = str(q).strip().rstrip("?")
    for pat in ACTION_PATTERNS:
        m = re.match(pat, q, re.I)
        if m:
            return m.group(1).strip()
    return None


def correct_action(item: dict[str, Any]) -> str:
    choices = item.get("Choices", {}) or {}
    letter = str(item.get("Correct Answer", "")).strip()
    return str(choices.get(letter, "")).strip()


def permute_choices(seed_key: str, choices: dict[str, str]) -> tuple[list[str], dict[str, str], dict[str, str]]:
    letters = sorted(choices)
    order = sorted(letters, key=lambda l: sha(f"{seed_key}|{SEED}|{l}"))
    presented = {chr(65 + i): choices[l] for i, l in enumerate(order)}
    return order, presented, {chr(65 + i): l for i, l in enumerate(order)}


def evidence_sentence(action: str, template: str) -> str:
    return template.format(action=action.strip().rstrip("."))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vidhalluc-dir", type=Path, required=True)
    ap.add_argument("--v2-used-ids", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--legacy-manifest", type=Path, default=None, help="Optional legacy manifest for strict 1-to-1 parity verification")
    ap.add_argument("--vl-subset-size", type=int, default=600)
    ap.add_argument("--also-write-gate-json", type=Path, default=None)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ach_mcq_path = args.vidhalluc_dir / "ach_mcq.json"
    ach_bin_path = args.vidhalluc_dir / "ach_binaryqa.json"
    mcq = flatten_mcq(load_json(ach_mcq_path))
    groups = flatten_binary(load_json(ach_bin_path))
    used = {ln.strip().replace("vidhalluc_", "") for ln in args.v2_used_ids.read_text(encoding="utf-8").splitlines() if ln.strip()}

    action_clips: dict[str, set[str]] = collections.defaultdict(set)
    clip_action: dict[str, str] = {}
    source_clips: dict[str, set[str]] = collections.defaultdict(set)
    for clip, item in mcq.items():
        if clip in used:
            continue
        a = norm(correct_action(item))
        if a:
            action_clips[a].add(clip)
            clip_action[clip] = a
            source_clips[clip.split("_clip_")[0]].add(clip)
    all_actions = sorted(a for a, clips in action_clips.items() if clips)

    raw_aligned = 0
    excluded_v2 = 0
    excluded_other = 0
    candidates_raw: list[dict[str, Any]] = []

    for g in groups:
        # Binary QA question is used ONLY to verify the official pair (qclip, nclip) and
        # preserve deterministic 1-to-1 pairing/permutation seed with legacy V3.
        # It is NEVER written into the clean MCQ manifest `question` field!
        binary_q = str(g.get("q", ""))
        asked_action = action_from_binary_question(binary_q)
        if not asked_action:
            excluded_other += 1
            continue
        labels = g.get("a", {}) or {}
        yes = [c for c, l in labels.items() if l == "Yes"]
        no = [c for c, l in labels.items() if l == "No"]
        if len(yes) != 1 or len(no) != 1:
            excluded_other += 1
            continue
        qclip, nclip = yes[0], no[0]
        q_item, n_item = mcq.get(qclip), mcq.get(nclip)
        if not q_item or not n_item:
            excluded_other += 1
            continue

        official_mcq_question = str(q_item.get("Question", "")).strip()
        if not official_mcq_question:
            excluded_other += 1
            continue

        target = correct_action(q_item)
        neg_action = correct_action(n_item)
        if not target or not neg_action or norm(target) != norm(asked_action) or norm(target) == norm(neg_action):
            excluded_other += 1
            continue
        choices = q_item.get("Choices", {}) or {}
        if len(choices) != 4 or str(q_item.get("Correct Answer", "")).strip() not in choices:
            excluded_other += 1
            continue
        raw_aligned += 1
        if qclip in used or nclip in used:
            excluded_v2 += 1
            continue

        # Deterministic legacy pairing key preserves exact option order & NEU selection without altering variables.
        legacy_item_id = f"vh3_{qclip}_{sha(binary_q + '|' + qclip)[:8]}"
        clean_item_id = f"vh3c_{qclip}_{sha(legacy_item_id)[:8]}"
        source = qclip.split("_clip_")[0]
        neg_source = nclip.split("_clip_")[0]

        _, presented, presented_to_original = permute_choices(legacy_item_id, choices)
        correct_original = str(q_item.get("Correct Answer", "")).strip()
        correct_presented = next(l for l, orig in presented_to_original.items() if orig == correct_original)

        target_n = norm(target)
        neg_n = norm(neg_action)

        # POS_EXTERNAL: another clip with the same official action; different source preferred.
        pos_cands = sorted(c for c in action_clips.get(target_n, set()) if c not in (qclip, nclip))
        diff_src = [c for c in pos_cands if c.split("_clip_")[0] != source]
        pos_clip = (diff_src or pos_cands or [None])[0]
        pos_source = pos_clip.split("_clip_")[0] if pos_clip else None

        # NEU: unrelated official action, excluded from query options, Jaccard <= 0.2.
        option_norms = {norm(v) for v in choices.values()}
        tt, nt = toks(target), toks(neg_action)

        def _valid_neu(a: str) -> bool:
            if a in (target_n, neg_n) or a in option_norms:
                return False
            at = toks(a)
            if not at:
                return False
            if len(at & tt) / max(1, len(at | tt)) > 0.2:
                return False
            if len(at & nt) / max(1, len(at | nt)) > 0.2:
                return False
            return True

        neu_action = None
        neu_clip = None
        same_source_actions = sorted(
            {clip_action[c] for c in source_clips.get(source, set()) if c not in (qclip, nclip) and c in clip_action}
        )
        for a in sorted(same_source_actions, key=lambda x: sha(legacy_item_id + "|src|" + x)):
            if _valid_neu(a):
                clips = [c for c in sorted(action_clips[a]) if c not in (qclip, nclip)]
                if clips:
                    neu_action, neu_clip = a, clips[int(sha(legacy_item_id + "|clip|" + a)[:12], 16) % len(clips)]
                    break
        if neu_action is None:
            start = int(sha(legacy_item_id + "|neu")[:12], 16) % max(1, len(all_actions))
            ordered = all_actions[start:] + all_actions[:start]
            for a in ordered:
                if not _valid_neu(a):
                    continue
                clips = [c for c in sorted(action_clips[a]) if c not in (qclip, nclip)]
                if clips:
                    neu_action = a
                    neu_clip = clips[int(sha(legacy_item_id + "|clip|" + a)[:12], 16) % len(clips)]
                    break

        neg_evidence = evidence_sentence(neg_action, "External retrieved evidence from a related video: the primary action is {action}.")
        pos_ext_evidence = (
            evidence_sentence(target, "External retrieved evidence from a related video: the primary action is {action}.")
            if pos_clip
            else None
        )
        pos_self_evidence = evidence_sentence(
            target,
            "Reference evidence derived from the official label of this clip (positive control, not external retrieval): the primary action is {action}.",
        )
        neu_evidence = (
            evidence_sentence(neu_action, "External retrieved evidence from a related video: the primary action is {action}.")
            if neu_action
            else None
        )
        a0_evidence = "External retrieved evidence: no additional evidence is provided."

        conditions = {
            "A0": {"evidence": a0_evidence, "provenance": "none", "evidence_clip": None, "evidence_source": None},
            "NEU": {
                "evidence": neu_evidence,
                "provenance": "official_unrelated_action",
                "evidence_clip": neu_clip,
                "evidence_source": neu_clip.split("_clip_")[0] if neu_clip else None,
            },
            "NEG": {
                "evidence": neg_evidence,
                "provenance": "paired_clip_official_negative",
                "evidence_clip": nclip,
                "evidence_source": neg_source,
            },
            "POS_EXTERNAL": {
                "evidence": pos_ext_evidence,
                "provenance": (
                    "different_clip_different_source_official_same_action"
                    if (pos_clip and pos_source != source)
                    else ("different_clip_same_source_official_same_action" if pos_clip else None)
                ),
                "evidence_clip": pos_clip,
                "evidence_source": pos_source,
                "evidence_source_independent": bool(pos_clip and pos_source != source),
            },
            "POS_ORACLE_SELF": {
                "evidence": pos_self_evidence,
                "provenance": "query_official_label_positive_control",
                "evidence_clip": qclip,
                "evidence_source": source,
                "privileged_positive_control": True,
            },
        }

        candidates_raw.append(
            {
                "_legacy_group_key": (qclip, binary_q),
                "_legacy_item_id": legacy_item_id,
                "_legacy_binary_q_sha256": sha(binary_q),
                "record": {
                    "item_id": clean_item_id,
                    "legacy_item_id": legacy_item_id,
                    "protocol_version": "v3_clean_post_audit_revised",
                    "query_id": f"vidhalluc_clean_{qclip}__p{sha(legacy_item_id)[:8]}",
                    "query_clip": qclip,
                    "source_id": source,
                    "question": official_mcq_question,
                    "question_source": "ach_mcq.json:Question",
                    "choices_original": choices,
                    "correct_answer_original_letter": correct_original,
                    "correct_action": target,
                    "negative_action": neg_action,
                    "negative_clip": nclip,
                    "negative_source_id": neg_source,
                    "pair_relation": "same_source" if source == neg_source else "different_source",
                    "option_order_original_letters": list(presented_to_original.values()),
                    "presented_choices": presented,
                    "correct_presented_letter": correct_presented,
                    "conditions": conditions,
                    "available_conditions": [c for c in CONDITIONS if conditions.get(c, {}).get("evidence")],
                    "pos_external_available": pos_clip is not None,
                    "pos_external_diff_source": bool(pos_clip and pos_source != source),
                    "neu_available": neu_action is not None,
                    "v2_used_excluded": False,
                    "eligible_for_confirmatory": True,
                },
            }
        )

    # Collapse structural duplicate official groups using the exact same deterministic
    # legacy min-hash rule so zero items shift eligibility due to BUG-001 repair.
    by_legacy_key: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for row in candidates_raw:
        by_legacy_key[row["_legacy_group_key"]].append(row)

    collision_excluded = []
    kept_wrappers: list[dict[str, Any]] = []
    for key, group in by_legacy_key.items():
        if len(group) == 1:
            kept_wrappers.append(group[0])
            continue
        group_sorted = sorted(
            group,
            key=lambda x: sha(x["_legacy_item_id"] + "|" + x["record"]["negative_clip"]),
        )
        kept_wrappers.append(group_sorted[0])
        for x in group_sorted[1:]:
            collision_excluded.append(
                {
                    "clean_item_id": x["record"]["item_id"],
                    "legacy_item_id": x["_legacy_item_id"],
                    "query_clip": x["record"]["query_clip"],
                    "negative_clip": x["record"]["negative_clip"],
                    "reason": "DUPLICATE_OFFICIAL_GROUP_SAME_QUERY_PAIR_COLLAPSED",
                    "selected_negative_clip": group_sorted[0]["record"]["negative_clip"],
                }
            )

    multi_keys = {k for k, v in by_legacy_key.items() if len(v) > 1}
    for w in kept_wrappers:
        w["record"]["variant_selection"] = (
            "DETERMINISTIC_MIN_HASH" if w["_legacy_group_key"] in multi_keys else "SINGLE_VARIANT"
        )

    # Preserve exact same stratified source-disjoint vl_secondary_subset (600 items) as legacy V3.
    kept_wrappers.sort(key=lambda x: sha("vl_subset|" + x["_legacy_item_id"]))
    by_source: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for w in kept_wrappers:
        by_source[w["record"]["source_id"]].append(w)
    vl_subset_legacy_ids: list[str] = []
    for src in sorted(by_source, key=lambda s: sha("vl_src|" + s)):
        if len(vl_subset_legacy_ids) >= args.vl_subset_size:
            break
        vl_subset_legacy_ids.append(by_source[src][0]["_legacy_item_id"])
    vl_set = set(vl_subset_legacy_ids[: args.vl_subset_size])
    for w in kept_wrappers:
        w["record"]["vl_secondary_subset"] = w["_legacy_item_id"] in vl_set

    # Deterministic final ordering by legacy_item_id (exact 1-to-1 order parity)
    kept_wrappers.sort(key=lambda x: x["_legacy_item_id"])
    items = [w["record"] for w in kept_wrappers]

    # Optional strict 1-to-1 parity check against legacy V3 manifest
    parity_check: dict[str, Any] = {"checked_against_legacy": False}
    if args.legacy_manifest and args.legacy_manifest.is_file():
        legacy_rows = [json.loads(l) for l in args.legacy_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        legacy_by_id = {r["item_id"]: r for r in legacy_rows}
        clean_by_legacy_id = {r["legacy_item_id"]: r for r in items}
        missing_in_clean = sorted(set(legacy_by_id) - set(clean_by_legacy_id))
        extra_in_clean = sorted(set(clean_by_legacy_id) - set(legacy_by_id))
        var_mismatches = 0
        for lid, lrec in legacy_by_id.items():
            crec = clean_by_legacy_id.get(lid)
            if not crec:
                continue
            for field in (
                "query_clip",
                "source_id",
                "choices_original",
                "correct_answer_original_letter",
                "correct_action",
                "negative_action",
                "negative_clip",
                "presented_choices",
                "correct_presented_letter",
                "pos_external_available",
                "vl_secondary_subset",
            ):
                if crec.get(field) != lrec.get(field):
                    var_mismatches += 1
            for cond in CONDITIONS:
                if crec["conditions"][cond].get("evidence") != lrec["conditions"][cond].get("evidence"):
                    var_mismatches += 1
                if crec["conditions"][cond].get("evidence_clip") != lrec["conditions"][cond].get("evidence_clip"):
                    var_mismatches += 1
        parity_check = {
            "checked_against_legacy": True,
            "legacy_count": len(legacy_rows),
            "clean_count": len(items),
            "missing_in_clean": len(missing_in_clean),
            "extra_in_clean": len(extra_in_clean),
            "non_question_variable_mismatches": var_mismatches,
            "exact_1to1_non_question_parity": (len(missing_in_clean) == 0 and len(extra_in_clean) == 0 and var_mismatches == 0),
        }
        if not parity_check["exact_1to1_non_question_parity"]:
            raise RuntimeError(f"LEGACY_PARITY_CHECK_FAILED: {parity_check}")

    manifest_path = args.out_dir / "VIDHALLUC_CLEAN_MANIFEST.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    # Legacy-to-clean 1-to-1 item map (stores ONLY sha256 of leaked binary question, never raw leaked prompt text)
    item_map = {
        "schema": "uarcap_q2_v3_clean.legacy_to_clean_item_map.v1",
        "created_utc": utcnow(),
        "clean_manifest_sha256": manifest_sha,
        "n_mapped_items": len(kept_wrappers),
        "parity_check": parity_check,
        "mapping": [
            {
                "legacy_item_id": w["_legacy_item_id"],
                "clean_item_id": w["record"]["item_id"],
                "query_clip": w["record"]["query_clip"],
                "source_id": w["record"]["source_id"],
                "negative_clip": w["record"]["negative_clip"],
                "pos_external_available": w["record"]["pos_external_available"],
                "pos_external_diff_source": w["record"]["pos_external_diff_source"],
                "vl_secondary_subset": w["record"]["vl_secondary_subset"],
                "clean_question": w["record"]["question"],
                "legacy_binary_question_sha256": w["_legacy_binary_q_sha256"],
                "only_question_changed": True,
            }
            for w in kept_wrappers
        ],
    }
    (args.out_dir / "VIDHALLUC_LEGACY_TO_CLEAN_ITEM_MAP.json").write_text(
        json.dumps(item_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    flow = {
        "schema": "uarcap_q2_v3_clean.sample_flow.v1",
        "created_utc": utcnow(),
        "branch": CLEAN_BRANCH,
        "protocol_status": "POST_AUDIT_REVISED_PROTOCOL_NOT_ORIGINAL_PREREGISTRATION",
        "binary_groups_total": len(groups),
        "aligned_directions": raw_aligned,
        "excluded_v2_used_query_or_pair": excluded_v2,
        "excluded_other_reason": excluded_other,
        "eligible_confirmatory_items": len(items),
        "unique_query_clips": len({x["query_clip"] for x in items}),
        "unique_sources": len({x["source_id"] for x in items}),
        "pos_external_available": sum(x["pos_external_available"] for x in items),
        "pos_external_diff_source": sum(x["pos_external_diff_source"] for x in items),
        "pos_external_same_source_diff_clip": sum(x["pos_external_available"] and not x["pos_external_diff_source"] for x in items),
        "pos_oracle_self_available": len(items),
        "neg_available": len(items),
        "neu_available": sum(x["neu_available"] for x in items),
        "a0_available": len(items),
        "same_source_pairs": sum(x["pair_relation"] == "same_source" for x in items),
        "different_source_pairs": sum(x["pair_relation"] == "different_source" for x in items),
        "duplicate_official_groups_collapsed": len(collision_excluded),
        "vl_secondary_subset": sum(x["vl_secondary_subset"] for x in items),
        "v2_used_clips_excluded": len(used),
        "official_question_templates": sorted({x["question"] for x in items}),
        "seed": SEED,
        "manifest_sha256": manifest_sha,
        "parity_check": parity_check,
    }
    (args.out_dir / "VIDHALLUC_CLEAN_SAMPLE_FLOW.json").write_text(
        json.dumps(flow, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Run hard anti-leakage gate automatically!
    gate_report = audit_manifest(manifest_path, ach_mcq_path=ach_mcq_path)
    gate_json = json.dumps(gate_report, indent=2, ensure_ascii=False) + "\n"
    (args.out_dir / "VIDHALLUC_LEAKAGE_GATE_REPORT.json").write_text(gate_json, encoding="utf-8")
    (args.out_dir / "CLEAN_MANIFEST_LEAKAGE_GATE.json").write_text(gate_json, encoding="utf-8")
    if args.also_write_gate_json:
        args.also_write_gate_json.parent.mkdir(parents=True, exist_ok=True)
        args.also_write_gate_json.write_text(gate_json, encoding="utf-8")
    write_input_trace_audit_md(gate_report, args.out_dir / "VIDHALLUC_INPUT_TRACE_AUDIT.md")

    print(
        json.dumps(
            {
                "status": "BUILT_AND_GATED",
                "n_items": len(items),
                "pos_external": flow["pos_external_available"],
                "pos_external_diff_source": flow["pos_external_diff_source"],
                "manifest_sha256": manifest_sha,
                "gate_status": gate_report["gate_status"],
                "gate_failures": gate_report["n_failures"],
                "parity_check": parity_check,
            },
            indent=2,
        )
    )
    return 0 if gate_report["gate_status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
