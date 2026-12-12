"""Recover frozen P9 VidHalluc shared600 assets from verified Direction D / v3_clean provenance.

NEVER constructs a new random 600-item sample. Uses ONLY the frozen 600-item manifest
`EREAL_DIRECTION_D_600_MANIFEST.jsonl` (expected SHA256:
`f9bb0a7b0a97e512fbdbe7f6c328a4477a939aff25f93b060222ac943c3ea720`), whose verbatim source is
official VidHalluc `ach_mcq.json` (`protocol_version: v3_clean_post_audit_revised`).

Outputs produced:
1. `track_b_shared600_manifest.json` — lossless V3 P9 manifest (`question_id`, `real_bg6`, `query_clip`,
   plus full `v3_clean` item provenance).
2. `ach_mcq_shared600.json` — 600 official ACH-MCQ ground-truth records aligned 1-to-1 by `item_id`.
3. `shared600_clip_ids.txt` — canonical sorted list of 598 unique `query_clip` video IDs for X-CLIP extraction.
4. `export_p9_arms_to_v3_clean_jsonl()` — converts V3 QFES/Random/A3 filtered arms into a leakage-gate-ready
   `v3_clean_post_audit_revised` JSONL manifest consumable directly by `run_vidhalluc_mcq_{mistral,qwen}_clean.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

FROZEN_SHARED600_MANIFEST_SHA256 = (
    "f9bb0a7b0a97e512fbdbe7f6c328a4477a939aff25f93b060222ac943c3ea720"
)
EXPECTED_N_ITEMS = 600
EXPECTED_N_UNIQUE_CLIPS = 598

HISTORICAL_SERVER_PATHS: dict[str, str] = {
    "python_bin_modern_vlm": "/home/bn/frozen200_venv_20261108/bin/python",
    "vidhalluc_video_dir": "/home/bn/uarcap_q2_runtime/data/vidhalluc/videos/ACH",
    "vidhalluc_official_ach_mcq_json": "/home/bn/uarcap_q2_runtime/data/vidhalluc/ach_mcq.json",
    "direction_d_shared600_jsonl": (
        "/home/bn/uarcap_direction_d_deploy/research/uarcap_direction_d/manifests/"
        "EREAL_DIRECTION_D_600_MANIFEST.jsonl"
    ),
    "v3_mistral_script": (
        "/home/bn/uarcap_q2_v3_clean_deploy/research/uarcap_q2_experiments/v3_clean/scripts/"
        "run_vidhalluc_mcq_mistral_clean.py"
    ),
    "v3_qwen_script": (
        "/home/bn/uarcap_q2_v3_clean_deploy/research/uarcap_q2_experiments/v3_clean/scripts/"
        "run_vidhalluc_mcq_qwen_clean.py"
    ),
    "mistral_model_path": (
        "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Jnh_rag/models/"
        "Mistral-Small-3.2-24B-Instruct-2506-FP8"
    ),
    "qwen35_9b_model_path": "/home/bn/uarcap_q2_runtime/models/Qwen3.5-9B",
    "frozen_ereal_mistral_preds": "/home/bn/uarcap_pkg2_runtime/formal/ereal_mistral/predictions.jsonl",
    "frozen_ereal_qwen35_9b_preds": "/home/bn/uarcap_pkg2_runtime/formal/ereal_qwen35_9b/predictions.jsonl",
    "frozen_ereal_videollama_preds": "/home/bn/uarcap_pkg2_runtime/formal/ereal_videollama/predictions.jsonl",
}


def sha256_file_bytes(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file_lf(path: str | Path) -> str:
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def validate_frozen_shared600_jsonl(
    jsonl_path: str | Path,
    require_exact_frozen_sha: bool = True,
) -> dict[str, Any]:
    """Validate structural integrity, official GT presence, and exact provenance of shared600."""
    p = Path(jsonl_path)
    if not p.exists():
        return {"valid": False, "reasons": [f"FILE_NOT_FOUND:{p}"]}

    raw_sha = sha256_file_bytes(p)
    lf_sha = sha256_file_lf(p)
    rows = read_jsonl(p)
    reasons: list[str] = []

    if require_exact_frozen_sha and FROZEN_SHARED600_MANIFEST_SHA256 not in {raw_sha, lf_sha}:
        reasons.append(
            f"SHA256_MISMATCH:expected={FROZEN_SHARED600_MANIFEST_SHA256},got_lf={lf_sha}"
        )
    if len(rows) != EXPECTED_N_ITEMS:
        reasons.append(f"ITEM_COUNT_MISMATCH:expected={EXPECTED_N_ITEMS},got={len(rows)}")

    item_ids: set[str] = set()
    clips: set[str] = set()
    missing_fields = 0
    bad_bg6 = 0
    bad_gt = 0
    orig_letter_dist: Counter[str] = Counter()
    pres_letter_dist: Counter[str] = Counter()
    protocol_versions: Counter[str] = Counter()
    question_sources: Counter[str] = Counter()

    for r in rows:
        iid = str(r.get("item_id", ""))
        clip = str(r.get("query_clip", ""))
        if not iid or not clip or not r.get("question"):
            missing_fields += 1
        item_ids.add(iid)
        clips.add(clip)
        protocol_versions[str(r.get("protocol_version", ""))] += 1
        question_sources[str(r.get("question_source", ""))] += 1

        orig_ans = str(r.get("correct_answer_original_letter", "")).strip().upper()
        pres_ans = str(r.get("correct_presented_letter", "")).strip().upper()
        choices_orig = r.get("choices_original", {})
        choices_pres = r.get("presented_choices", {})
        if orig_ans not in {"A", "B", "C", "D"} or pres_ans not in {"A", "B", "C", "D"}:
            bad_gt += 1
        elif choices_orig.get(orig_ans) != choices_pres.get(pres_ans):
            bad_gt += 1
        orig_letter_dist[orig_ans] += 1
        pres_letter_dist[pres_ans] += 1

        bg6 = r.get("ereal_meta", {}).get("r6_real_captions", [])
        if not isinstance(bg6, list) or len(bg6) < 1:
            bad_bg6 += 1

    if len(item_ids) != len(rows):
        reasons.append(f"DUPLICATE_ITEM_IDS:{len(rows) - len(item_ids)}")
    if missing_fields:
        reasons.append(f"MISSING_REQUIRED_FIELDS:{missing_fields}")
    if bad_gt:
        reasons.append(f"GT_ALIGNMENT_ERRORS:{bad_gt}")
    if bad_bg6:
        reasons.append(f"MISSING_REAL_BG6_CAPTIONS:{bad_bg6}")

    return {
        "valid": len(reasons) == 0,
        "source_path": str(p),
        "raw_sha256": raw_sha,
        "lf_sha256": lf_sha,
        "matches_frozen_sha256": FROZEN_SHARED600_MANIFEST_SHA256 in {raw_sha, lf_sha},
        "n_items": len(rows),
        "n_unique_item_ids": len(item_ids),
        "n_unique_clips": len(clips),
        "protocol_versions": dict(protocol_versions),
        "question_sources": dict(question_sources),
        "original_correct_letter_distribution": dict(sorted(orig_letter_dist.items())),
        "presented_correct_letter_distribution": dict(sorted(pres_letter_dist.items())),
        "reasons": reasons,
    }


def recover_shared600_assets(
    source_jsonl: str | Path,
    out_dir: str | Path,
    require_exact_frozen_sha: bool = True,
) -> dict[str, Any]:
    """Convert frozen `EREAL_DIRECTION_D_600_MANIFEST.jsonl` into P9 V3 JSON/GT/clip-ID assets."""
    audit = validate_frozen_shared600_jsonl(
        source_jsonl, require_exact_frozen_sha=require_exact_frozen_sha
    )
    if not audit["valid"]:
        raise ValueError(f"Frozen shared600 validation failed: {audit['reasons']}")

    rows = read_jsonl(source_jsonl)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    track_b_items: list[dict[str, Any]] = []
    ach_mcq_items: list[dict[str, Any]] = []
    clip_ids_set: set[str] = set()

    for r in rows:
        iid = str(r["item_id"])
        clip = str(r["query_clip"])
        clip_ids_set.add(clip)
        bg6 = [str(c) for c in r["ereal_meta"]["r6_real_captions"]]

        track_b_items.append(
            {
                "question_id": iid,
                "item_id": iid,
                "legacy_item_id": r.get("legacy_item_id"),
                "query_id": r.get("query_id"),
                "query_clip": clip,
                "source_id": r.get("source_id"),
                "protocol_version": r.get("protocol_version"),
                "question": r["question"],
                "question_source": r.get("question_source"),
                "choices_original": r["choices_original"],
                "correct_answer_original_letter": r["correct_answer_original_letter"],
                "presented_choices": r["presented_choices"],
                "correct_presented_letter": r["correct_presented_letter"],
                "option_order_original_letters": r.get("option_order_original_letters"),
                "correct_action": r.get("correct_action"),
                "negative_action": r.get("negative_action"),
                "negative_clip": r.get("negative_clip"),
                "negative_source_id": r.get("negative_source_id"),
                "pair_relation": r.get("pair_relation"),
                "real_bg6": bg6,
                "conditions_base": r.get("conditions", {}),
                "ereal_meta": r.get("ereal_meta", {}),
            }
        )

        ach_mcq_items.append(
            {
                "question_id": iid,
                "item_id": iid,
                "query_clip": clip,
                "source_id": r.get("source_id"),
                "question": r["question"],
                "question_source": r.get("question_source", "ach_mcq.json:Question"),
                "choices_original": r["choices_original"],
                "correct_answer_original_letter": r["correct_answer_original_letter"],
                "presented_choices": r["presented_choices"],
                "correct_presented_letter": r["correct_presented_letter"],
                "answer": r["correct_presented_letter"],
                "ground_truth": r["correct_presented_letter"],
                "correct_action": r.get("correct_action"),
                "negative_action": r.get("negative_action"),
            }
        )

    sorted_clips = sorted(clip_ids_set)
    track_b_path = out / "track_b_shared600_manifest.json"
    ach_mcq_path = out / "ach_mcq_shared600.json"
    clips_path = out / "shared600_clip_ids.txt"
    receipt_path = out / "SHARED600_RECOVERY_RECEIPT.json"

    track_b_payload = {
        "schema": "uarcap_v3.track_b_shared600_manifest.v1",
        "source_manifest_path": str(source_jsonl),
        "source_manifest_lf_sha256": audit["lf_sha256"],
        "n_items": len(track_b_items),
        "n_unique_clips": len(sorted_clips),
        "items": track_b_items,
    }
    ach_mcq_payload = {
        "schema": "uarcap_v3.ach_mcq_shared600.v1",
        "gt_provenance": "Official VidHalluc ach_mcq.json verbatim fields frozen in v3_clean shared600",
        "source_manifest_lf_sha256": audit["lf_sha256"],
        "n_items": len(ach_mcq_items),
        "items": ach_mcq_items,
    }

    track_b_path.write_text(json.dumps(track_b_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    ach_mcq_path.write_text(json.dumps(ach_mcq_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    clips_path.write_text("\n".join(sorted_clips) + "\n", encoding="utf-8")

    receipt = {
        "schema": "uarcap_v3.shared600_recovery_receipt.v1",
        "source_audit": audit,
        "outputs": {
            "track_b_shared600_manifest.json": {
                "path": str(track_b_path),
                "sha256": sha256_file_bytes(track_b_path),
            },
            "ach_mcq_shared600.json": {
                "path": str(ach_mcq_path),
                "sha256": sha256_file_bytes(ach_mcq_path),
            },
            "shared600_clip_ids.txt": {
                "path": str(clips_path),
                "sha256": sha256_file_bytes(clips_path),
                "n_clips": len(sorted_clips),
            },
        },
        "zero_new_human_annotation": True,
        "no_new_random_sampling": True,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    return receipt


def _extract_official_choices_map(entry: Mapping[str, Any]) -> dict[str, str]:
    """Normalize official `ach_mcq.json` option fields (`Choices` dict or `A`/`B`/`C`/`D` keys)."""
    raw = entry.get("Choices", entry.get("choices", entry.get("options")))
    if isinstance(raw, Mapping):
        return {str(k).strip().upper(): str(v).strip() for k, v in raw.items() if str(k).strip().upper() in {"A", "B", "C", "D"}}
    direct = {
        letter: str(entry[letter]).strip()
        for letter in ("A", "B", "C", "D")
        if letter in entry and entry[letter] is not None
    }
    return direct


def cross_check_against_official_ach_mcq(
    recovered_ach_mcq_path: str | Path,
    official_ach_mcq_path: str | Path,
) -> dict[str, Any]:
    """Server-side verifier checking 100% verbatim agreement with official `ach_mcq.json` (G08).

    Fixes G08 (P1): verifies verbatim Question, ALL 4 option strings (A/B/C/D), AND original
    correct answer letter — modifying any option string now fails verification!
    """
    rec = json.loads(Path(recovered_ach_mcq_path).read_text(encoding="utf-8"))
    off = json.loads(Path(official_ach_mcq_path).read_text(encoding="utf-8"))

    # Official ach_mcq.json may be keyed by clip_id or list of dicts with video/clip key
    off_by_clip: dict[str, list[dict[str, Any]]] = {}
    if isinstance(off, dict):
        for k, v in off.items():
            if isinstance(v, dict):
                off_by_clip.setdefault(str(k), []).append(v)
            elif isinstance(v, list):
                off_by_clip.setdefault(str(k), []).extend(v)
    elif isinstance(off, list):
        for entry in off:
            clip = str(entry.get("video", entry.get("video_id", entry.get("clip", ""))))
            off_by_clip.setdefault(clip, []).append(entry)

    n_checked = 0
    n_exact_match = 0
    mismatches: list[dict[str, Any]] = []
    for item in rec.get("items", []):
        n_checked += 1
        clip = str(item["query_clip"])
        cands = off_by_clip.get(clip, [])
        rec_choices = {
            str(k).strip().upper(): str(v).strip()
            for k, v in (item.get("choices_original") or {}).items()
            if str(k).strip().upper() in {"A", "B", "C", "D"}
        }
        matched = False
        for c in cands:
            q_off = str(c.get("Question", c.get("question", ""))).strip()
            ans_off = str(c.get("Correct Answer", c.get("answer", ""))).strip().upper()
            off_choices = _extract_official_choices_map(c)
            if (
                q_off == str(item["question"]).strip()
                and ans_off == str(item["correct_answer_original_letter"]).strip().upper()
                and len(off_choices) == 4
                and off_choices == rec_choices
            ):
                matched = True
                break
        if matched:
            n_exact_match += 1
        else:
            mismatches.append({"item_id": item["item_id"], "query_clip": clip})

    return {
        "passed": n_checked > 0 and len(mismatches) == 0,
        "n_checked": n_checked,
        "n_exact_match": n_exact_match,
        "n_mismatches": len(mismatches),
        "mismatch_examples": mismatches[:10],
        "verified_all_four_options": True,
    }


def export_recovered_ach_mcq_to_official_nested_schema(
    recovered_ach_mcq_path: str | Path,
    out_nested_path: str | Path,
) -> dict[str, Any]:
    """Export recovered `ach_mcq_shared600.json` to official nested `{clip_id: {Question, Choices, Correct Answer}}`
    schema compatible with historical `audit_vidhalluc_leakage_gate.py` C5 checks (G07).
    """
    rec = json.loads(Path(recovered_ach_mcq_path).read_text(encoding="utf-8"))
    nested: dict[str, list[dict[str, Any]]] = {}
    for item in rec.get("items", []):
        clip = str(item["query_clip"])
        nested.setdefault(clip, []).append(
            {
                "item_id": item["item_id"],
                "Question": item["question"],
                "Choices": dict(item["choices_original"]),
                "Correct Answer": item["correct_answer_original_letter"],
            }
        )
    # Collapse single-question clips to dict (matching official ach_mcq.json layout)
    compact: dict[str, Any] = {
        clip: (entries[0] if len(entries) == 1 else entries)
        for clip, entries in sorted(nested.items())
    }
    out_p = Path(out_nested_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(compact, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"out_path": str(out_p), "n_clips": len(compact), "sha256": sha256_file_bytes(out_p)}


def _format_v3_clean_evidence_block(
    cue_sentence: str,
    bg_captions: Sequence[str],
) -> str:
    """Format evidence string matching `R6_NEU_TOP7` / `R6_NEG_TOP7` v3_clean convention."""
    lines = [str(cue_sentence).strip()] + [str(c).strip() for c in bg_captions if str(c).strip()]
    numbered = " ".join(f"({i + 1}) {c}" for i, c in enumerate(lines))
    return f"External retrieved evidence: {numbered}"


def export_p9_arms_to_v3_clean_jsonl(
    p9_qfes_manifest_path: str | Path,
    source_v3_clean_jsonl: str | Path,
    out_jsonl: str | Path,
) -> dict[str, Any]:
    """Attach V3 filtered arms (`{arm}_NEU`, `{arm}_NEG`) onto the frozen v3_clean JSONL manifest.

    Preserves every anti-leakage field of `EREAL_DIRECTION_D_600_MANIFEST.jsonl` so production
    `run_vidhalluc_mcq_{mistral,qwen}_clean.py` passes its 19-check leakage gate without changes.
    """
    p9_man = json.loads(Path(p9_qfes_manifest_path).read_text(encoding="utf-8"))
    by_qid = {str(it["question_id"]): it for it in p9_man.get("items", [])}
    arms = list(p9_man.get("arms", []))
    base_rows = read_jsonl(source_v3_clean_jsonl)

    out_rows: list[dict[str, Any]] = []
    added_conditions: list[str] = []
    for arm in arms:
        added_conditions.extend([f"{arm}_NEU", f"{arm}_NEG"])

    for row in base_rows:
        iid = str(row["item_id"])
        if iid not in by_qid:
            raise KeyError(f"Item {iid} missing from P9 QFES manifest {p9_qfes_manifest_path}")
        new_row = json.loads(json.dumps(row))
        neu_cue = str(row["conditions"]["NEU"]["evidence"]).replace("External retrieved evidence:", "").strip()
        neg_cue = str(row["conditions"]["NEG"]["evidence"]).replace("External retrieved evidence:", "").strip()
        for arm in arms:
            caps = list(by_qid[iid]["v3_filtered_arms"][arm]["captions"])
            for tag, cue in [("NEU", neu_cue), ("NEG", neg_cue)]:
                cname = f"{arm}_{tag}"
                new_row["conditions"][cname] = {
                    "evidence": _format_v3_clean_evidence_block(cue, caps),
                    "provenance": f"uarcap_v3_p9_{arm}_{tag.lower()}",
                    "evidence_clip": row["conditions"][tag].get("evidence_clip"),
                    "evidence_source": row["conditions"][tag].get("evidence_source"),
                    "n_filtered_bg_captions": len(caps),
                }
                if cname not in new_row["available_conditions"]:
                    new_row["available_conditions"].append(cname)
        out_rows.append(new_row)

    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
        encoding="utf-8",
    )
    return {
        "out_jsonl": str(out_p),
        "n_items": len(out_rows),
        "added_conditions": added_conditions,
        "sha256": sha256_file_bytes(out_p),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Recover frozen P9 VidHalluc shared600 assets.")
    ap.add_argument("--source-jsonl", required=True, help="Path to EREAL_DIRECTION_D_600_MANIFEST.jsonl")
    ap.add_argument("--out-dir", required=True, help="Output directory for recovered JSON/GT/clip IDs")
    ap.add_argument("--official-ach-mcq", default=None, help="Optional official ach_mcq.json for verbatim cross-check")
    ap.add_argument("--allow-custom-sha", action="store_true", help="Only for synthetic CPU unit tests")
    args = ap.parse_args(argv)

    receipt = recover_shared600_assets(
        args.source_jsonl,
        args.out_dir,
        require_exact_frozen_sha=not args.allow_custom_sha,
    )
    if args.official_ach_mcq:
        cc = cross_check_against_official_ach_mcq(
            Path(args.out_dir) / "ach_mcq_shared600.json",
            args.official_ach_mcq,
        )
        receipt["official_ach_mcq_crosscheck"] = cc
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        # Fixes G08 (P1): exit non-zero whenever official verbatim cross-check fails!
        return 0 if cc["passed"] else 2
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
