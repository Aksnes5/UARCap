#!/usr/bin/env python3
"""V3 official ground-truth audit for CaReBench and VidHalluc.

This script inspects the *released files themselves* and records what the official
papers/repositories state about provenance.  It never upgrades a field to
"independent truth" merely because a dataset is public.

Outputs
-------
<out>/OFFICIAL_GROUND_TRUTH_AUDIT.md
<out>/OFFICIAL_GROUND_TRUTH_FIELD_MAP.json
<out>/official_ground_truth_audit.json

Usage
-----
python3 audit_official_ground_truth.py \
  --carebench-meta /home/bn/uarcap_q2_runtime/data/carebench/json/metadata.json \
  --carebench-video-dir /home/bn/uarcap_q2_runtime/data/carebench/videos \
  --vidhalluc-dir /home/bn/uarcap_q2_runtime/data/vidhalluc \
  --formal-manifest /home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/FORMAL_CAREBENCH_ANALYSIS_MANIFEST.json \
  --out /home/bn/uarcap_q2_runtime/v3/protocol
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).strip()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


QUESTION_ACTION_PATTERNS = [
    r"^is (?:the )?(?:primary|prominent|predominant|key|main) action (?:in the video |captured in the video )?(?:is )?(.+)$",
    r"^is (.+?) the (?:primary|prominent|predominant|key|main) (?:action|activity) (?:captured )?in the video$",
    r"^is the (?:primary|prominent|predominant|key|main) activity in the video (.+)$",
]


def action_from_question(q: str) -> str | None:
    q = str(q).strip().rstrip("?")
    for pat in QUESTION_ACTION_PATTERNS:
        m = re.match(pat, q, re.I)
        if m:
            return m.group(1).strip()
    return None


def flatten_binary(raw: dict) -> list[dict]:
    out: list[dict] = []
    for v in raw.values():
        if isinstance(v, list):
            out.extend(x for x in v if isinstance(x, dict))
        elif isinstance(v, dict):
            out.extend(x for x in v.values() if isinstance(x, dict))
    return out


def flatten_mcq(raw: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for v in raw.values():
        if isinstance(v, dict):
            for clip, item in v.items():
                if isinstance(item, dict):
                    out[str(clip)] = item
    return out


def audit_carebench(meta_path: Path, video_dir: Path, formal_manifest_path: Path | None) -> dict:
    meta = load_json(meta_path)
    fields = sorted({k for row in meta for k in row})
    videos = {p.name for p in video_dir.glob("*.mp4")}
    missing = [row.get("video") for row in meta if row.get("video") not in videos]

    def has_list(field: str) -> int:
        return sum(1 for row in meta if isinstance(row.get(field), list) and row.get(field))

    lens = {
        field: [len(str(row.get(field, "")).split()) for row in meta if row.get(field)]
        for field in ("caption", "spatial_caption", "temporal_caption")
    }
    event_counts = [len(row["events"]) for row in meta if isinstance(row.get("events"), list)]
    object_counts = [len(row["objects"]) for row in meta if isinstance(row.get("objects"), list)]
    categories = collections.Counter(row.get("category", "") for row in meta)

    formal: dict[str, Any] = {}
    if formal_manifest_path and formal_manifest_path.is_file():
        manifest = load_json(formal_manifest_path)
        sel = list(manifest.get("selected_query_ids", []))
        val = list(manifest.get("e2_validation_set", {}).get("validation_query_ids", []))
        main = list(manifest.get("formal_main_excluding_validation_ids", []))
        formal = {
            "n_selected": len(sel),
            "n_validation": len(val),
            "n_main_excluding_validation": len(main),
            "validation_disjoint_from_main": not (set(main) & set(val)),
            "validation_is_subset_of_selected": set(val) <= set(sel),
            "n_eligible_pool": manifest.get("n_eligible_pool"),
            "n_after_parent_dedup": manifest.get("n_after_parent_dedup"),
            "parent_isolation_verified": manifest.get("parent_isolation_verified"),
            "n_pilot_excluded": manifest.get("n_pilot_excluded"),
        }

    return {
        "path": str(meta_path),
        "sha256": sha256_file(meta_path),
        "n_videos": len(meta),
        "fields": fields,
        "n_video_files_present": len(videos),
        "missing_video_files": missing[:20],
        "n_missing_video_files": len(missing),
        "n_with_events_list": has_list("events"),
        "n_with_objects_list": has_list("objects"),
        "caption_words": _dist(lens["caption"]),
        "spatial_caption_words": _dist(lens["spatial_caption"]),
        "temporal_caption_words": _dist(lens["temporal_caption"]),
        "events_per_video": _dist(event_counts),
        "objects_per_video": _dist(object_counts),
        "category_counts": dict(categories),
        "formal_manifest": formal,
    }


def _dist(xs: list[int]) -> dict:
    if not xs:
        return {"n": 0}
    xs = sorted(xs)
    return {
        "n": len(xs),
        "min": xs[0],
        "median": statistics.median(xs),
        "max": xs[-1],
        "mean": round(sum(xs) / len(xs), 2),
    }


def audit_vidhalluc(vh_dir: Path) -> dict:
    mcq_path = vh_dir / "ach_mcq.json"
    bqa_path = vh_dir / "ach_binaryqa.json"
    mcq_raw = load_json(mcq_path)
    bqa_raw = load_json(bqa_path)
    mcq = flatten_mcq(mcq_raw)
    groups = flatten_binary(bqa_raw)

    q_counts = collections.Counter(g.get("q", "") for g in groups)
    label_counts = collections.Counter(lab for g in groups for lab in g.get("a", {}).values())
    clips_per_group = collections.Counter(len(g.get("a", {})) for g in groups)
    pair_dirs = collections.Counter()
    same_source_pairs = 0
    for g in groups:
        clips = list(g.get("a", {}))
        if len(clips) == 2:
            yt = {c.split("_clip_")[0] for c in clips}
            if len(yt) == 1:
                same_source_pairs += 1
                pair_dirs["same_source"] += 1
            else:
                pair_dirs["different_source"] += 1

    questions_with_both = sum(
        1
        for q in q_counts
        if any(l == "Yes" for g in groups if g.get("q") == q for l in g.get("a", {}).values())
        and any(l == "No" for g in groups if g.get("q") == q for l in g.get("a", {}).values())
    )

    def correct_action(item: dict) -> str:
        ch = item.get("Choices", {}) or {}
        letter = str(item.get("Correct Answer", "")).strip()
        return str(ch.get(letter, "")).strip()

    mcq_action = {clip: correct_action(item) for clip, item in mcq.items() if correct_action(item)}
    action_clip_count = collections.Counter(norm_text(a) for a in mcq_action.values())

    aligned = 0
    neg_is_query_option = 0
    pos_other_clip = 0
    parse_fail = 0
    join_examples = []
    for g in groups:
        action = action_from_question(g.get("q", ""))
        if not action:
            parse_fail += 1
            continue
        yes = [c for c, l in g.get("a", {}).items() if l == "Yes"]
        no = [c for c, l in g.get("a", {}).items() if l == "No"]
        if len(yes) != 1 or len(no) != 1:
            continue
        qc, nc = yes[0], no[0]
        qa = norm_text(mcq_action.get(qc, ""))
        na = norm_text(mcq_action.get(nc, ""))
        if norm_text(action) != qa or qa == na:
            continue
        aligned += 1
        choices = [norm_text(v) for v in (mcq.get(qc, {}).get("Choices", {}) or {}).values()]
        if na in choices:
            neg_is_query_option += 1
        if action_clip_count.get(qa, 0) > 1:
            pos_other_clip += 1
        if len(join_examples) < 3:
            join_examples.append(
                {
                    "question": g["q"],
                    "yes_clip": qc,
                    "yes_action": mcq_action.get(qc),
                    "no_clip": nc,
                    "no_action": mcq_action.get(nc),
                }
            )

    video_dir = vh_dir / "videos" / "ACH"
    disk_clips = {p.stem for p in video_dir.glob("*.mp4")} if video_dir.is_dir() else set()
    mcq_on_disk = sum(1 for c in mcq if c in disk_clips)
    bqa_on_disk = sum(1 for g in groups for c in g.get("a", {}) if c in disk_clips)

    n_choices = collections.Counter(len(item.get("Choices", {}) or {}) for item in mcq.values())
    question_templates = collections.Counter(item.get("Question", "") for item in mcq.values())

    return {
        "mcq_path": str(mcq_path),
        "mcq_sha256": sha256_file(mcq_path),
        "bqa_path": str(bqa_path),
        "bqa_sha256": sha256_file(bqa_path),
        "n_mcq_items": len(mcq),
        "n_mcq_unique_clips": len({c for c in mcq}),
        "n_mcq_unique_question_strings": len(question_templates),
        "mcq_question_templates_top": question_templates.most_common(8),
        "mcq_choices_per_item": dict(n_choices),
        "n_binary_groups": len(groups),
        "n_binary_unique_questions": len(q_counts),
        "binary_clips_per_group": dict(clips_per_group),
        "binary_label_counts": dict(label_counts),
        "n_questions_with_both_labels": questions_with_both,
        "pair_source_relation": dict(pair_dirs),
        "n_same_source_pairs": same_source_pairs,
        "n_action_parse_failures": parse_fail,
        "n_label_mcq_aligned_groups": aligned,
        "n_neg_action_is_query_mcq_option": neg_is_query_option,
        "n_pos_other_same_action_clip_available": pos_other_clip,
        "join_examples": join_examples,
        "n_videos_on_disk": len(disk_clips),
        "n_mcq_clips_on_disk": mcq_on_disk,
        "n_binary_clip_occurrences_on_disk": bqa_on_disk,
        "n_carebench_like_spatial_temporal_labels": 0,
        "available_task_dimensions": ["action"],
    }


def build_field_map(care_audit: dict, vh_audit: dict) -> dict:
    """Field-level provenance map.  Qualifications are conservative."""
    return {
        "schema": "uarcap_q2_v3.official_ground_truth_field_map.v1",
        "created_by": "v3/scripts/audit_official_ground_truth.py",
        "principle": (
            "A field is marked INDEPENDENT_GROUND_TRUTH only when the official paper/repository "
            "states human annotation/verification and the released value is a closed-form label. "
            "Reference descriptions are never treated as exhaustive fact truth."
        ),
        "datasets": {
            "CaReBench": {
                "official_sources": [
                    "https://arxiv.org/pdf/2501.00513",
                    "https://github.com/MCG-NJU/CaReBench",
                    "https://huggingface.co/datasets/MCG-NJU/CaReBench",
                ],
                "official_protocol_notes": [
                    "Paper Sec. 3.2: two annotators independently caption each video; experts refine and merge; Stage-II separates spatial and temporal descriptions.",
                    "Paper Sec. 3.4.2: CapST extracts events from temporal captions and objects from spatial captions, then uses an LLM NLI judge for recall/precision.",
                    "Official repository does not ship a locally runnable CapST implementation; tasks/captioning.py calls an Azure GPT endpoint via utils/dream_gpt.py. A local judge is therefore a LOCALLY_REPRODUCED_CAPST, not the official GPT-4 CapST.",
                ],
                "fields": {
                    "video": {"provenance": "official_identifier", "truth_eligible": False, "role": "join_key"},
                    "category": {"provenance": "official_taxonomy", "truth_eligible": False, "role": "stratification"},
                    "subcategory": {"provenance": "official_taxonomy", "truth_eligible": False, "role": "stratification"},
                    "caption": {
                        "provenance": "human_annotated_and_expert_merged",
                        "truth_eligible": "REFERENCE_ONLY",
                        "role": "caption_reference",
                        "qualification": "Human-written reference, but not an exhaustive inventory of all facts in the video; absence from the caption is NOT evidence of hallucination.",
                    },
                    "spatial_caption": {
                        "provenance": "human_annotated_spatial_subset_expert_separated",
                        "truth_eligible": "REFERENCE_ONLY",
                        "role": "spatial_reference",
                        "qualification": "Describes static objects/attributes; not exhaustive and not a closed-form fact label.",
                    },
                    "temporal_caption": {
                        "provenance": "human_annotated_temporal_subset_expert_separated",
                        "truth_eligible": "REFERENCE_ONLY",
                        "role": "temporal_reference",
                        "qualification": "Describes dynamic events; not exhaustive and not a closed-form fact label.",
                    },
                    "events": {
                        "provenance": "released_metadata_element_list; extraction model/provenance not stated as human-verified in the official repo",
                        "truth_eligible": "REFERENCE_SCAFFOLD_ONLY",
                        "role": "capst_reference_elements",
                        "qualification": "Treated as reference elements for CapST-style recall; NOT independent fact truth and NOT human-certified.",
                    },
                    "objects": {
                        "provenance": "released_metadata_element_list; extraction model/provenance not stated as human-verified in the official repo",
                        "truth_eligible": "REFERENCE_SCAFFOLD_ONLY",
                        "role": "capst_reference_elements",
                        "qualification": "Treated as reference elements for CapST-style precision; NOT independent fact truth and NOT human-certified.",
                    },
                },
            },
            "VidHalluc-ACH": {
                "official_sources": [
                    "https://arxiv.org/pdf/2412.03735",
                    "https://github.com/CyL97/VidHalluc",
                    "https://people-robots.github.io/vidhalluc",
                ],
                "official_protocol_notes": [
                    "Paper Sec. 3.1: video pairs filtered by semantic/visual similarity; GPT-4 extracts actions/scenes; human reviewers remove unclear/multi-action/identical-action pairs.",
                    "Paper Sec. 3.1: nine participants verified/refined QAs; 939 ACH questions were modified; reported automatic-QA accuracy 88.76% after verification.",
                    "Paper Sec. 3.2: binary QA asks the same question about both paired videos; the model should answer Yes for the clip containing the action and No for the other. Accuracy requires both answers correct.",
                    "Paper Sec. 3.2: in MCQ, one incorrect option is the action in the other video of the pair; the other two are GPT-4o-generated plausible same-scene actions. Human verification checks that the action in the question matches the video.",
                    "No official train/test split is released for ACH; the full released set is an evaluation benchmark. Any analysis subset must be frozen before observing V3 results.",
                ],
                "fields": {
                    "ach_mcq.Question": {"provenance": "auto_generated_then_human_verified", "truth_eligible": False, "role": "prompt"},
                    "ach_mcq.Choices": {
                        "provenance": "one paired-video action + two GPT-4o plausible actions + correct action",
                        "truth_eligible": "OPTION_SET_ONLY",
                        "role": "closed_form_options",
                        "qualification": "Distractors are not certified absent from the query video except the paired-video action, which is the official action of the other clip.",
                    },
                    "ach_mcq.Correct Answer": {
                        "provenance": "human_verified_action_label",
                        "truth_eligible": "INDEPENDENT_GROUND_TRUTH",
                        "role": "closed_form_answer_key",
                        "qualification": "Official action label for the clip; human QA verification reported at 88.76% automatic-QA accuracy after corrections, not a guarantee of 100% correctness.",
                    },
                    "ach_binaryqa.q": {"provenance": "auto_generated_then_human_verified", "truth_eligible": False, "role": "prompt"},
                    "ach_binaryqa.a[clip]": {
                        "provenance": "human_verified_binary_label",
                        "truth_eligible": "INDEPENDENT_GROUND_TRUTH",
                        "role": "closed_form_yes_no_key",
                        "qualification": "Yes/No labels are official and paired; the paired clip's opposite label is usable as provenance-grounded conflicting evidence.",
                    },
                    "paired_other_clip_action": {
                        "provenance": "official_action_of_other_video_in_pair",
                        "truth_eligible": "INDEPENDENT_GROUND_TRUTH_FOR_OTHER_CLIP",
                        "role": "negative_evidence_source",
                        "qualification": "It is a true action of the other clip and an official No for the query question; using it as NEG evidence is a controlled intervention, not a natural-retrieval error rate.",
                    },
                },
            },
        },
        "audit_counts": {"carebench": care_audit, "vidhalluc": vh_audit},
    }


def render_markdown(care: dict, vh: dict, fm: dict) -> str:
    lines = []
    lines.append("# Official Ground-Truth Audit (V3, zero new human annotation)\n")
    lines.append("Generated by `v3/scripts/audit_official_ground_truth.py` from the released files, the official papers, and the official repositories.\n")
    lines.append("## 1. What can be used as independent truth\n")
    lines.append("| Dataset | Field | Status | Use in V3 |\n|---|---|---|---|")
    lines.append("| VidHalluc ACH | MCQ `Correct Answer` | INDEPENDENT_GROUND_TRUTH (human-verified action label) | Closed-form MCQ accuracy for RQ2 |")
    lines.append("| VidHalluc ACH | binary QA `Yes/No` per clip | INDEPENDENT_GROUND_TRUTH (human-verified paired labels) | Closed-form Yes/No accuracy; paired POS/NEG evidence construction |")
    lines.append("| VidHalluc ACH | paired other-clip action | TRUE OF THE OTHER CLIP, official | NEG evidence (controlled intervention), not natural retrieval |")
    lines.append("| CaReBench | `caption`, `spatial_caption`, `temporal_caption` | REFERENCE_ONLY (human-written, not exhaustive) | Caption metrics and CapST-style reference consistency |")
    lines.append("| CaReBench | `events`, `objects` | REFERENCE_SCAFFOLD_ONLY | CapST-style element recall/precision, never fact truth |")
    lines.append("")
    lines.append("**No CaReBench field is an exhaustive fact oracle.** A caption can omit a true fact; therefore absence from a reference caption is not hallucination. CaReBench is used for reference consistency (RQ1), not for a true hallucination rate.")
    lines.append("")
    lines.append("**VidHalluc ACH is action-only in the released files.** We did not download/verify TSH or STH. V3 therefore makes no official-truth claim about temporal-sequence or scene-transition hallucination from VidHalluc.")
    lines.append("")
    lines.append("## 2. CaReBench audit\n")
    lines.append(f"- Metadata SHA-256: `{care['sha256']}`")
    lines.append(f"- Videos: {care['n_videos']} metadata rows; {care['n_video_files_present']} MP4 files present; {care['n_missing_video_files']} missing.")
    lines.append(f"- Caption word counts: {care['caption_words']}")
    lines.append(f"- Spatial caption word counts: {care['spatial_caption_words']}")
    lines.append(f"- Temporal caption word counts: {care['temporal_caption_words']}")
    lines.append(f"- Events per video: {care['events_per_video']}; objects per video: {care['objects_per_video']}")
    lines.append(f"- Category counts: {care['category_counts']}")
    if care.get("formal_manifest"):
        lines.append(f"- Frozen formal manifest: {json.dumps(care['formal_manifest'], ensure_ascii=False)}")
    lines.append("")
    lines.append("### CapST status\n")
    lines.append("The official repository does **not** contain a runnable CapST metric implementation. `tasks/captioning.py` calls an Azure GPT endpoint; the metric prompts and scoring live in `utils/dream_gpt.py`. V3 implements the official prompts and scoring with a local judge and labels the result `LOCALLY_REPRODUCED_CAPST`, separate from any `OFFICIAL_CAPST` number. Traditional metrics (BLEU/METEOR/ROUGE-L/CIDEr/SPICE) are computed with the official `pycocoevalcap` implementation from the existing local copy.\n")
    lines.append("## 3. VidHalluc ACH audit\n")
    lines.append(f"- MCQ file SHA-256: `{vh['mcq_sha256']}`; binary QA SHA-256: `{vh['bqa_sha256']}`")
    lines.append(f"- MCQ items: {vh['n_mcq_items']}; unique clips: {vh['n_mcq_unique_clips']}; unique question strings: {vh['n_mcq_unique_question_strings']} (templates: {vh['mcq_question_templates_top']}).")
    lines.append(f"- Binary QA groups: {vh['n_binary_groups']}; unique questions: {vh['n_binary_unique_questions']}; clips per group: {vh['binary_clips_per_group']}; labels: {vh['binary_label_counts']}.")
    lines.append(f"- Questions with both Yes and No labels: {vh['n_questions_with_both_labels']}.")
    lines.append(f"- Pair source relation: {vh['pair_source_relation']}.")
    lines.append(f"- MCQ labels that agree with binary QA / MCQ true action: {vh['n_label_mcq_aligned_groups']} aligned groups.")
    lines.append(f"- In aligned groups, paired negative action is one of the query MCQ options: {vh['n_neg_action_is_query_mcq_option']}.")
    lines.append(f"- Another clip with the same true action exists (external POS evidence): {vh['n_pos_other_same_action_clip_available']}.")
    lines.append(f"- Videos on disk: {vh['n_videos_on_disk']}; MCQ clips present: {vh['n_mcq_clips_on_disk']}; binary clip occurrences present: {vh['n_binary_clip_occurrences_on_disk']}.")
    lines.append(f"- Official task dimensions available locally: {vh['available_task_dimensions']}.")
    lines.append("")
    lines.append("Join examples:\n")
    for ex in vh["join_examples"]:
        lines.append(f"- `{ex['question']}` | Yes: `{ex['yes_clip']}` ({ex['yes_action']}) | No: `{ex['no_clip']}` ({ex['no_action']})")
    lines.append("")
    lines.append("## 4. Protocol consequences\n")
    lines.append("1. CaReBench supports RQ1 (reference consistency and spatial/temporal expression), not a true hallucination rate.")
    lines.append("2. VidHalluc ACH supports RQ2 with closed-form official truth (action dimension only).")
    lines.append("3. POS evidence is external only when another clip has the same official action; when no such clip exists, the query's own official label is an oracle positive control, labelled `POS_ORACLE_SELF` and never called external retrieval.")
    lines.append("4. NEG evidence uses the paired clip's official action/No label. It is a controlled intervention; it must not be reported as the natural retrieval error rate.")
    lines.append("5. No field is used to certify arbitrary open-ended atomic facts. The V2 1,442-fact human adjudication is withdrawn from the confirmatory claim chain and retained as exploratory machine-assisted evidence.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carebench-meta", type=Path, required=True)
    ap.add_argument("--carebench-video-dir", type=Path, required=True)
    ap.add_argument("--vidhalluc-dir", type=Path, required=True)
    ap.add_argument("--formal-manifest", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    care = audit_carebench(args.carebench_meta, args.carebench_video_dir, args.formal_manifest)
    vh = audit_vidhalluc(args.vidhalluc_dir)
    receipt = {
        "schema": "uarcap_q2_v3.official_ground_truth_audit.v1",
        "carebench": care,
        "vidhalluc": vh,
    }
    field_map = build_field_map(care, vh)

    (args.out / "official_ground_truth_audit.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "OFFICIAL_GROUND_TRUTH_FIELD_MAP.json").write_text(
        json.dumps(field_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "OFFICIAL_GROUND_TRUTH_AUDIT.md").write_text(
        render_markdown(care, vh, field_map), encoding="utf-8"
    )
    print(json.dumps({"ok": True, "out": str(args.out), "carebench": care["n_videos"], "vidhalluc_groups": vh["n_binary_groups"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
