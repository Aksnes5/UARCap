#!/usr/bin/env python3
"""Build the frozen V3 VidHalluc ACH controlled-evidence intervention manifest.

Zero new human annotation.  All labels and evidence facts come from the released
VidHalluc ACH files, whose QAs were human-verified according to the official paper.

Design (frozen before any V3 model output):
  A0              no external evidence
  NEU             official action of an unrelated clip, lexically disjoint from
                  the target and negative actions, and not one of the query options
  NEG             official action of the paired clip; binary QA says No for the
                  query's target action in that clip
  POS_EXTERNAL    official action of a *different* clip that truly has the target
                  action (available for a subset only)
  POS_ORACLE_SELF official label of the query clip itself (positive control;
                  never described as external retrieval)

All conditions use the same four MCQ options, the same deterministic option
permutation, the same 16-frame sampling, and the same answer instruction.

Outputs:
  V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl
  V3_VIDHALLUC_INTERVENTION_MANIFEST.json
  V3_VIDHALLUC_SAMPLE_FLOW.json
  VIDHALLUC_OFFICIAL_INTERVENTION_PROTOCOL.md
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SEED = 20261129
CONDITIONS = ["A0", "NEU", "NEG", "POS_EXTERNAL", "POS_ORACLE_SELF"]
ACC = "antigravity/uarcap-q2-v3-zero-human-official-ground-truth"

ACTION_PATTERNS = [
    r"^is (?:the )?(?:primary|prominent|predominant|key|main) action (?:in the video |captured in the video )?(?:is )?(.+)$",
    r"^is (.+?) the (?:primary|prominent|predominant|key|main) (?:action|activity) (?:captured )?in the video$",
    r"^is the (?:primary|prominent|predominant|key|main) activity in the video (.+)$",
]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).strip()


def toks(s: str) -> set[str]:
    return set(norm(s).split())


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def flatten_binary(raw: dict) -> list[dict]:
    out = []
    for v in raw.values():
        if isinstance(v, list):
            out.extend(x for x in v if isinstance(x, dict))
    return out


def flatten_mcq(raw: dict) -> dict[str, dict]:
    out = {}
    for v in raw.values():
        if isinstance(v, dict):
            for clip, item in v.items():
                if isinstance(item, dict):
                    out[str(clip)] = item
    return out


def action_from_question(q: str) -> str | None:
    q = str(q).strip().rstrip("?")
    for pat in ACTION_PATTERNS:
        m = re.match(pat, q, re.I)
        if m:
            return m.group(1).strip()
    return None


def correct_action(item: dict) -> str:
    choices = item.get("Choices", {}) or {}
    letter = str(item.get("Correct Answer", "")).strip()
    return str(choices.get(letter, "")).strip()


def permute_choices(item_id: str, choices: dict[str, str]) -> tuple[list[str], dict[str, str], dict[str, str]]:
    letters = sorted(choices)
    order = sorted(letters, key=lambda l: sha(f"{item_id}|{SEED}|{l}"))
    presented = {chr(65 + i): choices[l] for i, l in enumerate(order)}
    return order, presented, {chr(65 + i): l for i, l in enumerate(order)}


def evidence_sentence(action: str, template: str) -> str:
    return template.format(action=action.strip().rstrip("."))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vidhalluc-dir", type=Path, required=True)
    ap.add_argument("--v2-used-ids", type=Path, required=True, help="Text file, one vidhalluc_<clip> id per line")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--vl-subset-size", type=int, default=600)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    mcq = flatten_mcq(load_json(args.vidhalluc_dir / "ach_mcq.json"))
    groups = flatten_binary(load_json(args.vidhalluc_dir / "ach_binaryqa.json"))
    used = {ln.strip().replace("vidhalluc_", "") for ln in args.v2_used_ids.read_text().splitlines() if ln.strip()}

    # Official action groups used for POS external and NEU evidence.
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
    action_offset = {a: int(sha("neu_action|" + a)[:12], 16) for a in all_actions}

    raw_aligned = 0
    excluded_v2 = 0
    excluded_other = 0
    items: list[dict[str, Any]] = []

    for g in groups:
        question = str(g.get("q", ""))
        asked_action = action_from_question(question)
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

        item_id = f"vh3_{qclip}_{sha(question + '|' + qclip)[:8]}"
        source = qclip.split("_clip_")[0]
        neg_source = nclip.split("_clip_")[0]
        _, presented, presented_to_original = permute_choices(item_id, choices)
        correct_original = str(q_item.get("Correct Answer", "")).strip()
        correct_presented = next(l for l, orig in presented_to_original.items() if orig == correct_original)

        target_n = norm(target)
        neg_n = norm(neg_action)

        # POS_EXTERNAL: another clip with the same official action, different source preferred.
        candidates = sorted(c for c in action_clips.get(target_n, set()) if c not in (qclip, nclip))
        diff_src = [c for c in candidates if c.split("_clip_")[0] != source]
        pos_clip = (diff_src or candidates or [None])[0]
        pos_source = pos_clip.split("_clip_")[0] if pos_clip else None

        # NEU: unrelated official action, not an option of the query, low lexical overlap.
        # Prefer an action from a different clip of the same source (scene-plausible surface
        # control), then fall back to the global action vocabulary.  The choice is seeded by
        # item_id so it is diverse and reproducible.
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
        for a in sorted(same_source_actions, key=lambda x: sha(item_id + "|src|" + x)):
            if _valid_neu(a):
                clips = [c for c in sorted(action_clips[a]) if c not in (qclip, nclip)]
                if clips:
                    neu_action, neu_clip = a, clips[int(sha(item_id + "|clip|" + a)[:12], 16) % len(clips)]
                    break
        if neu_action is None:
            start = int(sha(item_id + "|neu")[:12], 16) % max(1, len(all_actions))
            ordered = all_actions[start:] + all_actions[:start]
            for a in ordered:
                if not _valid_neu(a):
                    continue
                clips = [c for c in sorted(action_clips[a]) if c not in (qclip, nclip)]
                if clips:
                    neu_action = a
                    neu_clip = clips[int(sha(item_id + "|clip|" + a)[:12], 16) % len(clips)]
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
            "NEU": {"evidence": neu_evidence, "provenance": "official_unrelated_action", "evidence_clip": neu_clip,
                    "evidence_source": neu_clip.split("_clip_")[0] if neu_clip else None},
            "NEG": {"evidence": neg_evidence, "provenance": "paired_clip_official_negative", "evidence_clip": nclip,
                    "evidence_source": neg_source},
            "POS_EXTERNAL": {"evidence": pos_ext_evidence, "provenance": "different_clip_official_same_action",
                             "evidence_clip": pos_clip, "evidence_source": pos_source},
            "POS_ORACLE_SELF": {"evidence": pos_self_evidence, "provenance": "query_official_label_positive_control",
                                "evidence_clip": qclip, "evidence_source": source},
        }
        items.append(
            {
                "item_id": item_id,
                "query_id": f"vidhalluc_{qclip}__q{sha(question)[:8]}",
                "query_clip": qclip,
                "source_id": source,
                "question": question,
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
                "neu_available": neu_action is not None,
                "v2_used_excluded": False,
                "eligible_for_confirmatory": True,
            }
        )

    # Collapse structural duplicate official groups: the same (query clip, question) can
    # appear in more than one binary-QA pair with a different paired clip.  These are not
    # independent observations.  Select one variant deterministically *before* any V3
    # model output is inspected, using the smallest hash of (item_id, negative_clip).
    by_query_question: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for it in items:
        by_query_question[(it["query_clip"], it["question"])].append(it)
    collision_excluded = []
    kept_items = []
    for key, group in by_query_question.items():
        if len(group) == 1:
            kept_items.append(group[0])
            continue
        group_sorted = sorted(group, key=lambda x: sha(x["item_id"] + "|" + x["negative_clip"]))
        kept_items.append(group_sorted[0])
        for x in group_sorted[1:]:
            collision_excluded.append({
                "item_id": x["item_id"], "query_clip": x["query_clip"], "question": x["question"],
                "negative_clip": x["negative_clip"], "reason": "DUPLICATE_OFFICIAL_GROUP_SAME_QUERY_QUESTION",
                "selected_negative_clip": group_sorted[0]["negative_clip"],
            })
    items = kept_items
    multi_keys = {k for k, v in by_query_question.items() if len(v) > 1}
    for it in items:
        it["variant_selection"] = "DETERMINISTIC_MIN_HASH" if (it["query_clip"], it["question"]) in multi_keys else "SINGLE_VARIANT"

    # Freeze a stratified Video-LLaMA subset (source-disjoint preference, hash order).
    items.sort(key=lambda x: sha("vl_subset|" + x["item_id"]))
    by_source: dict[str, list[dict]] = collections.defaultdict(list)
    for it in items:
        by_source[it["source_id"]].append(it)
    vl_subset: list[str] = []
    for src in sorted(by_source, key=lambda s: sha("vl_src|" + s)):
        if len(vl_subset) >= args.vl_subset_size:
            break
        # One item per source keeps the secondary-model subset source-disjoint.
        vl_subset.append(by_source[src][0]["item_id"])
    vl_subset = vl_subset[: args.vl_subset_size]
    vl_set = set(vl_subset)
    for it in items:
        it["vl_secondary_subset"] = it["item_id"] in vl_set

    items.sort(key=lambda x: x["item_id"])
    manifest_sha = hashlib.sha256(
        "\n".join(json.dumps(x, sort_keys=True, ensure_ascii=False) for x in items).encode("utf-8")
    ).hexdigest()

    flow = {
        "schema": "uarcap_q2_v3.vidhalluc_sample_flow.v1",
        "binary_groups_total": len(groups),
        "aligned_directions": raw_aligned,
        "excluded_v2_used_query_or_pair": excluded_v2,
        "excluded_other_reason": excluded_other,
        "eligible_confirmatory_items": len(items),
        "unique_query_clips": len({x["query_clip"] for x in items}),
        "unique_sources": len({x["source_id"] for x in items}),
        "pos_external_available": sum(x["pos_external_available"] for x in items),
        "pos_oracle_self_available": len(items),
        "neg_available": len(items),
        "neu_available": sum(x["neu_available"] for x in items),
        "a0_available": len(items),
        "same_source_pairs": sum(x["pair_relation"] == "same_source" for x in items),
        "different_source_pairs": sum(x["pair_relation"] == "different_source" for x in items),
        "duplicate_official_groups_collapsed": len(collision_excluded),
        "collision_excluded_examples": collision_excluded[:10],
        "variant_selection_rule": "smallest sha256(item_id|negative_clip) before any V3 model output",
        "vl_secondary_subset": len(vl_subset),
        "v2_used_clips_excluded": len(used),
        "condition_counts": {c: sum(1 for x in items if x["conditions"].get(c, {}).get("evidence")) for c in CONDITIONS},
        "seed": SEED,
        "manifest_sha256": manifest_sha,
        "query_clip_sha256": sha("\n".join(sorted(x["query_clip"] for x in items))),
        "notes": [
            "All labels come from VidHalluc ACH official files; no new human annotation.",
            "The V2-used clips are excluded from the confirmatory set to avoid reusing already-observed samples.",
            "POS_EXTERNAL is available only when a different clip has the same official action.",
            "POS_ORACLE_SELF is a positive control and must never be described as external retrieval.",
            "NEU uses an official action unrelated at the label level and absent from the query options; lexical disjointness is reported, not semantic certainty.",
            "NEG is a controlled intervention, not the natural retrieval error rate.",
        ],
    }

    receipt = {
        "schema": "uarcap_q2_v3.vidhalluc_intervention_manifest.v1",
        "branch": ACC,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "flow": flow,
        "conditions": CONDITIONS,
        "question_templates": sorted({x["question"] for x in items}),
        "num_frames_planned": 16,
        "option_permutation": "deterministic sha256(item_id|seed|letter); identical across conditions",
        "model_plan": {
            "primary": "Qwen/Qwen3.8-27B-FP8",
            "secondary_subset": "videollama_evcap_frozen_v08",
            "secondary_n": len(vl_subset),
        },
        "files": {
            "manifest_jsonl": str(args.out_dir / "V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl"),
            "manifest_json": str(args.out_dir / "V3_VIDHALLUC_INTERVENTION_MANIFEST.json"),
            "sample_flow": str(args.out_dir / "V3_VIDHALLUC_SAMPLE_FLOW.json"),
        },
    }

    with (args.out_dir / "V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    (args.out_dir / "V3_VIDHALLUC_INTERVENTION_MANIFEST.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "V3_VIDHALLUC_SAMPLE_FLOW.json").write_text(
        json.dumps(flow, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    md = [
        "# VidHalluc ACH official-truth controlled-evidence protocol (V3)",
        "",
        "## Design",
        "",
        "Closed-form MCQ intervention on VidHalluc ACH. The question and the correct answer are taken verbatim from the official `ach_mcq.json`; the paired clip and its official opposite binary label come from `ach_binaryqa.json`. No new human annotation, no LLM-generated answer key.",
        "",
        "| Condition | Evidence | Provenance |",
        "|---|---|---|",
        "| A0 | none | none |",
        "| NEU | official action of an unrelated clip, not among the query options | official action label, label-disjoint |",
        "| NEG | official action of the paired clip | paired clip's official action / official No for the query action |",
        "| POS_EXTERNAL | official action of a different clip that truly has the target action | official action label (subset only) |",
        "| POS_ORACLE_SELF | query clip's own official action | positive control; NOT external retrieval |",
        "",
        "All conditions share the same four options, the same deterministic option permutation, the same 16-frame sampling, and the same answer instruction. Accuracy is scored by option content, not by letter.",
        "",
        "## Frozen sample",
        "",
        f"- Eligible confirmatory items: **{flow['eligible_confirmatory_items']}**",
        f"- Unique query clips: {flow['unique_query_clips']}; unique sources: {flow['unique_sources']}",
        f"- POS_EXTERNAL available: {flow['pos_external_available']}; POS_ORACLE_SELF: {flow['pos_oracle_self_available']}; NEG: {flow['neg_available']}; NEU: {flow['neu_available']}",
        f"- Same-source pairs: {flow['same_source_pairs']}; different-source pairs: {flow['different_source_pairs']}",
        f"- Video-LLaMA secondary subset: {flow['vl_secondary_subset']}",
        f"- Manifest SHA-256: `{manifest_sha}`",
        "",
        "## Claims and limits",
        "",
        "- Official truth exists for the **action** dimension only in the released ACH files used here. No temporal-sequence or scene-transition claim is made.",
        "- NEG evidence is a controlled intervention built from an official true action of the paired clip. It is **not** an estimate of natural retrieval error rates.",
        "- POS_EXTERNAL is available only for a subset; the full-set positive control is POS_ORACLE_SELF, which is oracle-derived and cannot support a claim of external retrieval gain.",
        "- NEU is label-disjoint and excluded from the query options; this is lexical/label-level disjointness, not a proof of semantic irrelevance. Report NEU as a surface/plausibility control with this caveat.",
        "- All conditions are paired by item. Statistics use paired bootstrap and source-cluster bootstrap; unresolved/missing outputs remain in the denominator.",
        "",
        "## Primary estimands",
        "",
        "1. Accuracy by condition (A0, NEU, NEG, POS_EXTERNAL, POS_ORACLE_SELF).",
        "2. NEG - A0 and NEG - NEU: conflict-induced error.",
        "3. POS_EXTERNAL - A0 and POS_EXTERNAL - NEU (subset): supporting-evidence gain.",
        "4. Transition matrix: correct->wrong, wrong->correct, same-error.",
        "5. Known-wrong-option selection rate for items where the negative action is an option.",
        "6. Source-cluster bootstrap CIs and McNemar tests; Holm correction across the pre-specified contrasts.",
        "",
    ]
    (args.out_dir / "VIDHALLUC_OFFICIAL_INTERVENTION_PROTOCOL.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps(flow, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
