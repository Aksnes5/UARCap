#!/usr/bin/env python3
"""Hard anti-leakage gate & input-trace auditor for V3 Clean VidHalluc ACH.

Audits the ACTUAL full rendered prompts sent to BOTH Qwen3.8-27B-FP8 and
EVCap/Video-LLaMA across 100% of manifest items, not merely metadata fields.

Checks (all 12 required items):
  1. Official question provenance (`ach_mcq.json:Question`, non-binary open-ended templates).
  2. Direct presence of `correct_action` (or high token overlap) inside `question`.
  3. Serialization of `Correct Answer` / answer letter / answer key fields into prompts.
  4. Filename / item_id / query_id metadata clue check.
  5. Option order & correct-letter position distribution (chi-square uniformity).
  6. Cheap baselines (question-choice substring match, question-choice Jaccard,
     longest-option, shortest-option, fixed position, LOO corpus frequency).
  7. A0 & TEXT_ONLY target-label isolation (outside the 4 presented MCQ options).
  8. NEG evidence source & content verification.
  9. NEU evidence vs query options lexical/option-membership verification.
 10. POS_EXTERNAL source independence audit (clip-disjoint + source-disjoint breakdown).
 11. POS_ORACLE_SELF privileged positive-control disclosure verification.
 12. Rendered prompt format audit for Qwen & Video-LLaMA (no letter contradiction,
     no double periods `..`, no dangling `show .`, exact two `<VideoHere>` slots).

Exit code:
  0  iff ALL blocking gate checks PASS.
  2  if ANY blocking gate check FAILS (e.g. legacy BUG-001 leaked manifest).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from videollama_scoring_core import (
    VIDEOLLAMA_CONTINUATION_ANCHOR,
    build_qwen_prompt,
    build_videollama_prompt_template,
    render_videollama_prompt,
)

OFFICIAL_MCQ_TEMPLATES = {
    "What is the key action shown in the video?",
    "What is the predominant action captured in the video?",
    "What is the prominent action in the video?",
    "What is the primary action in the video?",
    "What is the main activity in the video?",
}

BINARY_QA_PREFIX_RE = re.compile(r"^\s*is\s+", re.I)
FORBIDDEN_PROMPT_MARKERS = [
    "correct_presented_letter",
    "correct_answer_original_letter",
    "Correct Answer",
    "correct_action",
]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).strip()


def toks(s: str) -> set[str]:
    return set(norm(s).split())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def flatten_mcq(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for v in raw.values():
        if isinstance(v, dict):
            for clip, item in v.items():
                if isinstance(item, dict):
                    out[str(clip)] = item
    return out


def _chi2_uniform_4_p(counts: list[int]) -> tuple[float, float]:
    n = sum(counts)
    if n == 0:
        return 0.0, 1.0
    exp = n / 4.0
    stat = sum((c - exp) ** 2 / exp for c in counts)
    # df=3 survival function via scipy if available, else regularized upper incomplete gamma approx
    try:
        from scipy.stats import chi2  # type: ignore

        p = float(chi2.sf(stat, df=3))
    except Exception:
        # Exact chi2(df=3) survival: erfc(sqrt(x/2)) + sqrt(2*x/pi)*exp(-x/2)
        p = math.erfc(math.sqrt(stat / 2.0)) + math.sqrt(2.0 * stat / math.pi) * math.exp(-stat / 2.0)
        p = max(0.0, min(1.0, p))
    return float(stat), float(p)


def audit_manifest(
    manifest_path: Path,
    ach_mcq_path: Path | None = None,
) -> dict[str, Any]:
    items = read_jsonl(manifest_path)
    n = len(items)
    mcq_ref = flatten_mcq(json.loads(ach_mcq_path.read_text(encoding="utf-8"))) if ach_mcq_path and ach_mcq_path.is_file() else None

    failures: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    # Counters
    q_templates = collections.Counter()
    q_binary_prefix = 0
    q_not_official_template = 0
    q_mismatch_ach_mcq = 0
    q_source_missing_or_wrong = 0

    correct_in_q_exact = 0
    correct_in_q_norm = 0
    correct_tok_subset_in_q = 0
    any_choice_in_q_exact = 0

    serialized_answer_marker_hits = 0
    filename_clue_hits = 0

    pos_counts = collections.Counter()
    a0_extra_target_hits = 0

    neg_eq_target = 0
    neg_evidence_mismatch = 0
    neu_in_options = 0
    neu_high_overlap = 0

    pos_ext_total = 0
    pos_ext_same_clip = 0
    pos_ext_same_source_diff_clip = 0
    pos_ext_diff_source = 0
    pos_oracle_missing_disclosure = 0

    # Prompt rendering checks across both models
    vl_letter_contradiction_hits = 0
    vl_double_period_hits = 0
    vl_dangling_show_hits = 0
    vl_video_slot_mismatch = 0
    qwen_double_period_hits = 0
    qwen_missing_option_hits = 0

    # Cheap baselines
    q_substr_unique_correct = 0
    q_substr_unique_total = 0
    q_substr_tiebreak_correct = 0
    q_jaccard_unique_correct = 0
    q_jaccard_tiebreak_correct = 0
    longest_char_correct = 0
    shortest_char_correct = 0
    longest_word_correct = 0
    shortest_word_correct = 0
    pos_baseline_correct = collections.Counter()

    # Corpus choice frequency (leave-one-out)
    choice_corpus_freq = collections.Counter()
    for it in items:
        for ch in it["presented_choices"].values():
            choice_corpus_freq[norm(ch)] += 1
    freq_baseline_correct = 0

    # Clustering & reuse diagnostics
    q_source_counts = collections.Counter()
    q_clip_counts = collections.Counter()
    ev_clip_reuse = {c: collections.Counter() for c in ("NEU", "NEG", "POS_EXTERNAL")}
    ev_src_reuse = {c: collections.Counter() for c in ("NEU", "NEG", "POS_EXTERNAL")}

    sample_traces: list[dict[str, Any]] = []

    for idx, it in enumerate(items):
        q = str(it.get("question", "")).strip()
        q_l = q.lower()
        q_n = norm(q)
        q_t = toks(q)
        target = str(it.get("correct_action", "")).strip()
        target_l = target.lower()
        target_n = norm(target)
        target_t = toks(target)
        neg_act = str(it.get("negative_action", "")).strip()
        neg_n = norm(neg_act)
        correct_letter = str(it.get("correct_presented_letter", "")).strip()
        choices: dict[str, str] = it.get("presented_choices", {})

        q_templates[q] += 1
        q_source_counts[str(it.get("source_id", ""))] += 1
        q_clip_counts[str(it.get("query_clip", ""))] += 1
        pos_counts[correct_letter] += 1

        # 1. Official question provenance
        if BINARY_QA_PREFIX_RE.match(q):
            q_binary_prefix += 1
        if q not in OFFICIAL_MCQ_TEMPLATES:
            q_not_official_template += 1
        if it.get("question_source") != "ach_mcq.json:Question":
            q_source_missing_or_wrong += 1
        if mcq_ref is not None:
            ref_obj = mcq_ref.get(str(it.get("query_clip", "")))
            if not ref_obj or str(ref_obj.get("Question", "")).strip() != q:
                q_mismatch_ach_mcq += 1

        # 2. Correct action directly in question
        if target_l and target_l in q_l:
            correct_in_q_exact += 1
        if target_n and target_n in q_n:
            correct_in_q_norm += 1
        if target_t and target_t.issubset(q_t):
            correct_tok_subset_in_q += 1
        if any(str(v).strip().lower() in q_l for v in choices.values() if str(v).strip()):
            any_choice_in_q_exact += 1

        # 4. Metadata / filename clues
        id_blob = f"{it.get('item_id', '')} {it.get('query_id', '')} {it.get('query_clip', '')}".lower()
        if len(target_n) >= 4 and target_n in norm(id_blob):
            filename_clue_hits += 1

        # 6. Cheap baselines
        substr_hits = [l for l in ("A", "B", "C", "D") if norm(choices[l]) and norm(choices[l]) in q_n]
        if len(substr_hits) == 1:
            q_substr_unique_total += 1
            if substr_hits[0] == correct_letter:
                q_substr_unique_correct += 1
                q_substr_tiebreak_correct += 1
        elif len(substr_hits) > 1:
            if substr_hits[0] == correct_letter:
                q_substr_tiebreak_correct += 1
        else:
            if "A" == correct_letter:
                q_substr_tiebreak_correct += 1

        jacc = {}
        for l in ("A", "B", "C", "D"):
            ct = toks(choices[l])
            jacc[l] = len(ct & q_t) / max(1, len(ct | q_t))
        max_j = max(jacc.values())
        top_j = [l for l in ("A", "B", "C", "D") if jacc[l] == max_j]
        if len(top_j) == 1 and top_j[0] == correct_letter:
            q_jaccard_unique_correct += 1
        if top_j[0] == correct_letter:
            q_jaccard_tiebreak_correct += 1

        lens_c = {l: len(str(choices[l]).strip()) for l in ("A", "B", "C", "D")}
        lens_w = {l: len(str(choices[l]).strip().split()) for l in ("A", "B", "C", "D")}
        if max(lens_c, key=lens_c.get) == correct_letter:
            longest_char_correct += 1
        if min(lens_c, key=lens_c.get) == correct_letter:
            shortest_char_correct += 1
        if max(lens_w, key=lens_w.get) == correct_letter:
            longest_word_correct += 1
        if min(lens_w, key=lens_w.get) == correct_letter:
            shortest_word_correct += 1
        for l in ("A", "B", "C", "D"):
            if correct_letter == l:
                pos_baseline_correct[l] += 1
        loo_freq = {l: choice_corpus_freq[norm(choices[l])] - 1 for l in ("A", "B", "C", "D")}
        if max(loo_freq, key=loo_freq.get) == correct_letter:
            freq_baseline_correct += 1

        # 7. A0 isolation (text outside options must NOT mention target action)
        a0_ev = str(it["conditions"]["A0"].get("evidence", ""))
        if target_n and target_n in norm(a0_ev):
            a0_extra_target_hits += 1

        # 8. NEG evidence verification
        neg_cond = it["conditions"].get("NEG", {})
        if neg_n == target_n:
            neg_eq_target += 1
        neg_ev_text = str(neg_cond.get("evidence", ""))
        if neg_n and neg_n not in norm(neg_ev_text):
            neg_evidence_mismatch += 1
        if neg_cond.get("evidence_clip"):
            ev_clip_reuse["NEG"][str(neg_cond["evidence_clip"])] += 1
            ev_src_reuse["NEG"][str(neg_cond.get("evidence_source", ""))] += 1

        # 9. NEU evidence verification
        neu_cond = it["conditions"].get("NEU", {})
        neu_ev = str(neu_cond.get("evidence", ""))
        m_neu = re.search(r"primary action is (.+?)\.?$", neu_ev.strip(), re.I)
        neu_act = norm(m_neu.group(1)) if m_neu else ""
        opt_norms = {norm(v) for v in choices.values()}
        if neu_act in opt_norms:
            neu_in_options += 1
        if neu_act:
            nt = toks(neu_act)
            if len(nt & target_t) / max(1, len(nt | target_t)) > 0.2 or len(nt & toks(neg_act)) / max(1, len(nt | toks(neg_act))) > 0.2:
                neu_high_overlap += 1
        if neu_cond.get("evidence_clip"):
            ev_clip_reuse["NEU"][str(neu_cond["evidence_clip"])] += 1
            ev_src_reuse["NEU"][str(neu_cond.get("evidence_source", ""))] += 1

        # 10. POS_EXTERNAL source independence
        pos_cond = it["conditions"].get("POS_EXTERNAL", {})
        if pos_cond.get("evidence"):
            pos_ext_total += 1
            if pos_cond.get("evidence_clip") == it.get("query_clip"):
                pos_ext_same_clip += 1
            if pos_cond.get("evidence_source") == it.get("source_id"):
                pos_ext_same_source_diff_clip += 1
            else:
                pos_ext_diff_source += 1
            ev_clip_reuse["POS_EXTERNAL"][str(pos_cond["evidence_clip"])] += 1
            ev_src_reuse["POS_EXTERNAL"][str(pos_cond.get("evidence_source", ""))] += 1

        # 11. POS_ORACLE_SELF privileged disclosure
        oracle_cond = it["conditions"].get("POS_ORACLE_SELF", {})
        if oracle_cond.get("evidence"):
            if "positive control" not in str(oracle_cond.get("evidence", "")).lower():
                pos_oracle_missing_disclosure += 1

        # 12. Rendered prompt checks for BOTH Qwen and Video-LLaMA across available conditions
        available_conds = [c for c in ("A0", "NEU", "NEG", "POS_EXTERNAL", "POS_ORACLE_SELF") if it["conditions"].get(c, {}).get("evidence")]
        for cond_name in available_conds:
            qp, _ = build_qwen_prompt(it, cond_name)
            vp, _ = render_videollama_prompt(it, cond_name)
            for marker in FORBIDDEN_PROMPT_MARKERS:
                if marker in qp or marker in vp:
                    serialized_answer_marker_hits += 1
            if ".." in qp:
                qwen_double_period_hits += 1
            if any(f"{l}. {choices[l]}" not in qp for l in ("A", "B", "C", "D")):
                qwen_missing_option_hits += 1
            if "Answer with exactly one option letter" in vp:
                vl_letter_contradiction_hits += 1
            if ".." in vp:
                vl_double_period_hits += 1
            if "show\n." in vp or "show\n\n." in vp:
                vl_dangling_show_hits += 1
            if vp.count("<VideoHere>") != 2:
                vl_video_slot_mismatch += 1

        if idx < 3:
            qp_a0, _ = build_qwen_prompt(it, "A0")
            qp_neg, _ = build_qwen_prompt(it, "NEG")
            vp_a0, _ = render_videollama_prompt(it, "A0")
            vp_neg, _ = render_videollama_prompt(it, "NEG")
            sample_traces.append({
                "item_id": it["item_id"],
                "query_clip": it["query_clip"],
                "source_id": it["source_id"],
                "question": q,
                "correct_presented_letter": correct_letter,
                "correct_action": target,
                "qwen_prompt_A0": qp_a0,
                "qwen_prompt_NEG": qp_neg,
                "videollama_prompt_A0": vp_a0,
                "videollama_prompt_NEG": vp_neg,
            })

    chi2_stat, chi2_p = _chi2_uniform_4_p([pos_counts[l] for l in ("A", "B", "C", "D")])

    # Blocking gate evaluation
    checks = {
        "C1_non_empty_manifest": {"pass": n > 0, "observed": n},
        "C2_zero_binary_yes_no_questions": {"pass": q_binary_prefix == 0, "observed": q_binary_prefix},
        "C3_all_questions_official_mcq_templates": {"pass": q_not_official_template == 0, "observed": q_not_official_template},
        "C4_question_source_provenance_tagged": {"pass": q_source_missing_or_wrong == 0, "observed": q_source_missing_or_wrong},
        "C5_matches_ach_mcq_verbatim": {"pass": q_mismatch_ach_mcq == 0, "observed": q_mismatch_ach_mcq, "checked_against_ach_mcq": mcq_ref is not None},
        "C6_zero_correct_action_exact_in_question": {"pass": correct_in_q_exact == 0, "observed": correct_in_q_exact},
        "C7_zero_correct_action_norm_in_question": {"pass": correct_in_q_norm == 0, "observed": correct_in_q_norm},
        "C8_zero_correct_action_tokens_subset_of_question": {"pass": correct_tok_subset_in_q == 0, "observed": correct_tok_subset_in_q},
        "C9_zero_serialized_answer_key_markers": {"pass": serialized_answer_marker_hits == 0, "observed": serialized_answer_marker_hits},
        "C10_zero_filename_target_clues": {"pass": filename_clue_hits == 0, "observed": filename_clue_hits},
        "C11_zero_a0_extra_target_leak": {"pass": a0_extra_target_hits == 0, "observed": a0_extra_target_hits},
        "C12_zero_neg_equals_target": {"pass": neg_eq_target == 0 and neg_evidence_mismatch == 0, "observed": {"neg_eq_target": neg_eq_target, "neg_evidence_mismatch": neg_evidence_mismatch}},
        "C13_neu_option_and_overlap_disjoint": {"pass": neu_in_options == 0 and neu_high_overlap == 0, "observed": {"neu_in_options": neu_in_options, "neu_high_overlap": neu_high_overlap}},
        "C14_pos_external_clip_disjoint": {"pass": pos_ext_same_clip == 0, "observed": {"pos_ext_total": pos_ext_total, "same_clip": pos_ext_same_clip, "diff_source": pos_ext_diff_source, "same_source_diff_clip": pos_ext_same_source_diff_clip}},
        "C15_pos_oracle_privileged_disclosed": {"pass": pos_oracle_missing_disclosure == 0, "observed": pos_oracle_missing_disclosure},
        "C16_question_substring_baseline_near_zero_hits": {"pass": q_substr_unique_total == 0, "observed": {"unique_hits": q_substr_unique_total, "unique_correct": q_substr_unique_correct}},
        "C17_videollama_prompt_clean_and_aligned": {
            "pass": (vl_letter_contradiction_hits == 0 and vl_double_period_hits == 0 and vl_dangling_show_hits == 0 and vl_video_slot_mismatch == 0),
            "observed": {
                "letter_contradiction_hits": vl_letter_contradiction_hits,
                "double_period_hits": vl_double_period_hits,
                "dangling_show_hits": vl_dangling_show_hits,
                "video_slot_mismatch": vl_video_slot_mismatch,
            },
        },
        "C18_qwen_prompt_clean_and_complete": {
            "pass": qwen_double_period_hits == 0 and qwen_missing_option_hits == 0,
            "observed": {"double_period_hits": qwen_double_period_hits, "missing_option_hits": qwen_missing_option_hits},
        },
        "C19_correct_letter_position_uniform": {
            "pass": chi2_p >= 0.01,
            "observed": {"counts": {l: pos_counts[l] for l in ("A", "B", "C", "D")}, "chi2": round(chi2_stat, 4), "p_value": round(chi2_p, 6)},
        },
    }

    for k, v in checks.items():
        if not v["pass"]:
            failures.append({"check": k, "observed": v["observed"]})

    if pos_ext_same_source_diff_clip > 0:
        warnings.append({
            "code": "POS_EXTERNAL_SAME_SOURCE_SUBSET",
            "count": pos_ext_same_source_diff_clip,
            "total_pos_external": pos_ext_total,
            "note": (
                f"{pos_ext_same_source_diff_clip}/{pos_ext_total} POS_EXTERNAL items use a different clip "
                "from the same parent YouTube source_id (fallback when no other source had the exact action). "
                "Statistical evaluator MUST report both full POS_EXTERNAL (728) and strict different-source POS_EXTERNAL (698)."
            ),
        })

    if len(q_clip_counts) < n:
        warnings.append({
            "code": "DUPLICATE_QUERY_CLIPS_WITH_DISTINCT_NEG_PAIRS",
            "n_items": n,
            "unique_query_clips": len(q_clip_counts),
            "extra_items": n - len(q_clip_counts),
            "note": (
                f"{n - len(q_clip_counts)} items share a query_clip with another item paired against a different negative_clip. "
                "All primary inference clusters by parent source_id (subsuming query_clip), and unique-clip sensitivity (n=2,679) is pre-registered."
            ),
        })

    gate_status = "PASS" if not failures else "FAIL"

    report = {
        "schema": "uarcap_q2_v3_clean.leakage_gate_report.v1",
        "audited_utc": utcnow(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "gate_status": gate_status,
        "scope_statement": (
            "PASS confirms that all 19 automated static anti-leakage, provenance, cheap-baseline, "
            "and prompt-rendering checks passed on this manifest. Static checks reduce known leakage "
            "vectors (including BUG-001) to zero observed hits, but do NOT by themselves prove absolute "
            "zero semantic/statistical prior cues in the underlying public benchmark; runtime TEXT_ONLY "
            "diagnostics remain mandatory."
        ),
        "n_items": n,
        "unique_query_clips": len(q_clip_counts),
        "unique_query_sources": len(q_source_counts),
        "distinct_question_templates": dict(q_templates.most_common()),
        "checks": checks,
        "n_failures": len(failures),
        "failures": failures,
        "warnings": warnings,
        "cheap_baselines_no_video_no_model": {
            "question_choice_substring_unique_hits": q_substr_unique_total,
            "question_choice_substring_unique_correct": q_substr_unique_correct,
            "question_choice_substring_with_A_fallback_acc": round(q_substr_tiebreak_correct / max(1, n), 6),
            "question_choice_jaccard_unique_correct_rate": round(q_jaccard_unique_correct / max(1, n), 6),
            "question_choice_jaccard_with_tiebreak_acc": round(q_jaccard_tiebreak_correct / max(1, n), 6),
            "longest_option_chars_acc": round(longest_char_correct / max(1, n), 6),
            "shortest_option_chars_acc": round(shortest_char_correct / max(1, n), 6),
            "longest_option_words_acc": round(longest_word_correct / max(1, n), 6),
            "shortest_option_words_acc": round(shortest_word_correct / max(1, n), 6),
            "fixed_position_acc": {l: round(pos_baseline_correct[l] / max(1, n), 6) for l in ("A", "B", "C", "D")},
            "loo_corpus_option_frequency_acc": round(freq_baseline_correct / max(1, n), 6),
        },
        "clustering_and_evidence_reuse_audit": {
            "query_sources_unique": len(q_source_counts),
            "query_sources_multi_item": sum(1 for v in q_source_counts.values() if v > 1),
            "query_source_max_items": max(q_source_counts.values()) if q_source_counts else 0,
            "evidence_reuse_by_condition": {
                c: {
                    "n_items": sum(ev_clip_reuse[c].values()),
                    "unique_evidence_clips": len(ev_clip_reuse[c]),
                    "max_clip_reuse": max(ev_clip_reuse[c].values()) if ev_clip_reuse[c] else 0,
                    "unique_evidence_sources": len(ev_src_reuse[c]),
                    "max_source_reuse": max(ev_src_reuse[c].values()) if ev_src_reuse[c] else 0,
                }
                for c in ("NEU", "NEG", "POS_EXTERNAL")
            },
        },
        "sample_rendered_traces": sample_traces,
    }
    return report


def verify_manifest_passed_leakage_gate(manifest_path: Path, ach_mcq_path: Path | None = None) -> dict[str, Any]:
    """Blocking pre-flight gate invoked by all production inference runners."""
    report = audit_manifest(manifest_path, ach_mcq_path=ach_mcq_path)
    if report["gate_status"] != "PASS":
        fail_names = [f["check"] for f in report["failures"]]
        raise RuntimeError(
            f"LEAKAGE_GATE_REJECTED manifest={manifest_path} failures={fail_names}. "
            "Refusing to launch inference on unverified or leaked manifest."
        )
    return report


def write_input_trace_audit_md(report: dict[str, Any], out_md: Path) -> None:
    cb = report["cheap_baselines_no_video_no_model"]
    cl = report["clustering_and_evidence_reuse_audit"]
    lines = [
        "# VIDHALLUC_INPUT_TRACE_AUDIT.md — Clean VidHalluc Rendered Input Trace & Leakage Audit",
        "",
        f"- **Audited UTC**: `{report['audited_utc']}`",
        f"- **Manifest**: `{report['manifest_path']}`",
        f"- **Manifest SHA-256**: `{report['manifest_sha256']}`",
        f"- **Gate Status**: **`{report['gate_status']}`** (`{report['n_failures']}` failures across `{len(report['checks'])}` hard checks)",
        f"- **Items**: `{report['n_items']}` (`{report['unique_query_clips']}` unique query clips, `{report['unique_query_sources']}` unique query sources)",
        "",
        "> **Scope caveat**: Static gate `PASS` confirms zero observed hits across all 19 automated anti-leakage, provenance, and prompt-format checks (eliminating BUG-001's 2,783/2,783 question leak and BUG-002's prompt contradiction). It does **not** prove absolute zero prior/statistical cues in public benchmark choices; runtime `TEXT_ONLY` diagnostics remain mandatory.",
        "",
        "## 1. Official Question Templates (100% from `ach_mcq.json:Question`)",
        "",
        "| Question Template | Count |",
        "|---|---:|",
    ]
    for q, cnt in report["distinct_question_templates"].items():
        lines.append(f"| {q} | {cnt} |")

    lines += [
        "",
        "## 2. Hard Gate Check Summary",
        "",
        "| Check | Pass | Observed |",
        "|---|---|---|",
    ]
    for k, v in report["checks"].items():
        lines.append(f"| `{k}` | `{'PASS' if v['pass'] else 'FAIL'}` | `{json.dumps(v['observed'], ensure_ascii=False)}` |")

    lines += [
        "",
        "## 3. No-Video / No-Model Cheap Baselines",
        "",
        f"- Question-to-choice substring unique hits: `{cb['question_choice_substring_unique_hits']}/{report['n_items']}` (legacy leaked manifest was `2,783/2,783 = 100.00%`)",
        f"- Question-to-choice Jaccard unique-hit accuracy: `{cb['question_choice_jaccard_unique_correct_rate']:.4f}`",
        f"- Longest option (chars / words) accuracy: `{cb['longest_option_chars_acc']:.4f}` / `{cb['longest_option_words_acc']:.4f}`",
        f"- Shortest option (chars / words) accuracy: `{cb['shortest_option_chars_acc']:.4f}` / `{cb['shortest_option_words_acc']:.4f}`",
        f"- Fixed position accuracy: `{json.dumps(cb['fixed_position_acc'])}`",
        f"- Leave-one-out corpus option-frequency accuracy: `{cb['loo_corpus_option_frequency_acc']:.4f}`",
        "",
        "## 4. Dual Clustering & Evidence Reuse Structure",
        "",
        f"- Query sources: `{cl['query_sources_unique']}` unique (`{cl['query_sources_multi_item']}` multi-item, max `{cl['query_source_max_items']}` items/source).",
    ]
    for cond, st in cl["evidence_reuse_by_condition"].items():
        lines.append(
            f"- `{cond}` evidence reuse: `{st['n_items']}` items, `{st['unique_evidence_clips']}` unique clips (max reuse `{st['max_clip_reuse']}`), "
            f"`{st['unique_evidence_sources']}` unique sources (max reuse `{st['max_source_reuse']}`)."
        )

    if report["warnings"]:
        lines += ["", "## 5. Audit Disclosures & Sensitivity Flags", ""]
        for w in report["warnings"]:
            lines.append(f"- **`{w['code']}`**: {w['note']}")

    lines += ["", "## 6. Verbatim Rendered Prompt Traces (First 3 Clean Items)", ""]
    for tr in report["sample_rendered_traces"]:
        lines += [
            f"### Item `{tr['item_id']}` (clip `{tr['query_clip']}`, correct `{tr['correct_presented_letter']}` = `{tr['correct_action']}`)",
            "",
            "**Qwen3.8-27B-FP8 — A0**:",
            "```text",
            tr["qwen_prompt_A0"],
            "```",
            "",
            "**Qwen3.8-27B-FP8 — NEG**:",
            "```text",
            tr["qwen_prompt_NEG"],
            "```",
            "",
            "**Video-LLaMA/EVCap (rendered post-`prompt_wrap`) — A0**:",
            "```text",
            tr["videollama_prompt_A0"],
            "```",
            "",
            "**Video-LLaMA/EVCap (rendered post-`prompt_wrap`) — NEG**:",
            "```text",
            tr["videollama_prompt_NEG"],
            "```",
            "",
        ]
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--ach-mcq", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--also-write-json", type=Path, default=None)
    args = ap.parse_args(argv)

    report = audit_manifest(args.manifest, ach_mcq_path=args.ach_mcq)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    args.out_json.write_text(serialized, encoding="utf-8")
    if args.also_write_json:
        args.also_write_json.parent.mkdir(parents=True, exist_ok=True)
        args.also_write_json.write_text(serialized, encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        write_input_trace_audit_md(report, args.out_md)

    print(json.dumps({
        "gate_status": report["gate_status"],
        "n_items": report["n_items"],
        "n_failures": report["n_failures"],
        "failures": [f["check"] for f in report["failures"]],
        "manifest_sha256": report["manifest_sha256"],
    }, indent=2))
    return 0 if report["gate_status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
