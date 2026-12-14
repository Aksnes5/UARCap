"""Execution, Sharding, Split Re-Scoring, and Verified Historical Model Inference Adapters (V3.0).

Fixes implemented per independent review (P0-1, P0-5, P0-6, P1-1, P1-2):
- P0-1: Restores the EXACT verified historical inference contract from `eval_textonly_original.py`
  (70.792), `eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py`, and
  `eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5_msvd.py`:
  `make_data_loader -> consecutive image_id dedup -> minimal subset filter -> rearrange ->
  model.encode_img -> model.prompt_wrap -> BOS embed concat -> search.beam_search`.
  ZERO `model.generate()` and ZERO `MSRVTTDataset` assumptions!
- P0-5: `run_p6_fusion_invariance_probe_server` executes real `fusion_train` on CUDA for the same
  video & visual candidates under Original vs QFES text, asserting BOTH `max_abs_diff == 0.0` AND
  strict non-zero visual tensor loading (`min_tensor_l2_norm > 1e-4`).
- P0-6: Full cryptographic fingerprint includes real `checkpoint_sha256`, complete model/decoding
  config, exact `sample_ids` set, `prompt_sha256`, `code_version`, and rendered captions.
  All reuse paths (`SKIPPED_VALIDATED`) verify/recompute `METRICS_SPLITS.json` on CPU without
  re-running GPU inference and NEVER return missing metrics or default CIDEr to `0.0`.
- P1-1: Real P7 MSVD `test670` captioning scoring and real P9 VidHalluc ACH-MCQ ground-truth
  accuracy verification (`score_vidhalluc_predictions`).
- P1-2: Emits sample-level progress heartbeats (`samples_done`, `total_expected`, `last_image_id`)
  during long inference so the Watchdog distinguishes active GPU inference from stalls.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .asset_reuse import IdenticalInputPredictionRegistry, validate_prediction_file
from .atomic_io import (
    append_jsonl_fsync,
    atomic_write_json,
    canonical_model_text_input_fingerprint,
    load_json,
    sha256_file,
    sha256_file_lf,
    sha256_json,
    utc_now_iso,
)
from .constants import (
    INFERENCE_CONFIG_ID_EVALMODE_AUDIT,
    INFERENCE_CONFIG_ID_FAITHFUL,
    INFERENCE_CONFIG_ID_FUSION_DECOUPLED,
    INFERENCE_CONFIG_ID_MSVD_DECOUPLED,
    PROTOCOL_VERSION,
)
from .fusion_and_cross_dataset import (
    DecoupledFusionAdapter,
    validate_msvd_authentic_config,
    verify_decoupled_visual_invariance_tensors,
)
from .reranking import rouge_l_sentence_f1_historical_d


# ---------------------------------------------------------------------------
# Shard Verification, Promotion, and Invariance Gate
# ---------------------------------------------------------------------------

def run_shard_invariance_check(
    uninterrupted_rows: Sequence[Mapping[str, Any]],
    resumed_rows: Sequence[Mapping[str, Any]],
    expected_ids: set[str] | None = None,
    min_unique_ids: int = 1,
) -> dict[str, Any]:
    """Assert exact 1-to-1 string match between uninterrupted decoding and mid-run resumed shard decoding.

    Fixes D02 (P1): rejects duplicate IDs, unequal raw row counts, or missing expected IDs so a
    collapsed 1-unique-ID input can never pass SP02.
    """
    reasons: list[str] = []
    map_u: dict[str, str] = {}
    dup_u = 0
    for r in uninterrupted_rows:
        img = str(r["image_name"])
        if img in map_u:
            dup_u += 1
        map_u[img] = str(r["prediction"])

    map_r: dict[str, str] = {}
    dup_r = 0
    for r in resumed_rows:
        img = str(r["image_name"])
        if img in map_r:
            dup_r += 1
        map_r[img] = str(r["prediction"])

    if dup_u > 0:
        reasons.append(f"DUPLICATE_IDS_UNINTERRUPTED:{dup_u}")
    if dup_r > 0:
        reasons.append(f"DUPLICATE_IDS_RESUMED:{dup_r}")
    if len(uninterrupted_rows) != len(resumed_rows):
        reasons.append(f"RAW_ROW_COUNT_MISMATCH:{len(uninterrupted_rows)}!={len(resumed_rows)}")

    all_ids = sorted(set(map_u) | set(map_r))
    if len(all_ids) < max(1, int(min_unique_ids)):
        reasons.append(f"INSUFFICIENT_UNIQUE_IDS:{len(all_ids)}<{min_unique_ids}")
    if expected_ids is not None and set(all_ids) != set(expected_ids):
        reasons.append(f"EXPECTED_IDS_MISMATCH:missing={len(expected_ids - set(all_ids))},extra={len(set(all_ids) - expected_ids)}")

    mismatches: list[dict[str, Any]] = []
    matched = 0
    for img in all_ids:
        pu = map_u.get(img)
        pr = map_r.get(img)
        if pu is not None and pr is not None and pu == pr:
            matched += 1
        else:
            mismatches.append({"image_name": img, "uninterrupted": pu, "resumed": pr})
    if mismatches:
        reasons.append(f"PREDICTION_MISMATCHES:{len(mismatches)}")

    passed = (
        len(reasons) == 0
        and len(all_ids) > 0
        and len(mismatches) == 0
        and len(map_u) == len(map_r) == len(uninterrupted_rows) == len(resumed_rows)
    )
    return {
        "passed": passed,
        "n_raw_uninterrupted": len(uninterrupted_rows),
        "n_raw_resumed": len(resumed_rows),
        "n_duplicate_uninterrupted": dup_u,
        "n_duplicate_resumed": dup_r,
        "n_total": len(all_ids),
        "n_matched": matched,
        "n_mismatched": len(mismatches),
        "reasons": reasons,
        "mismatches_sample": mismatches[:5],
        "recommended_recovery_mode": "SHARD_RESUME_VERIFIED" if passed else "TASK_LEVEL_ATOMIC_ONLY",
    }


def merge_and_verify_shards(
    shards_dir: str | Path,
    expected_ids: set[str],
    out_pred_path: str | Path,
    ordered_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Merge JSONL shard files and atomically promote ONLY if 100% complete, non-empty, and uncorrupted."""
    sdir = Path(shards_dir)
    if not sdir.exists():
        return {"promoted": False, "reasons": ["SHARDS_DIR_NOT_FOUND"]}

    shard_files = sorted(sdir.glob("*.jsonl"))
    if not shard_files:
        return {"promoted": False, "reasons": ["NO_SHARD_FILES"]}

    records: dict[str, dict[str, Any]] = {}
    corrupt_lines = 0
    duplicate_ids = 0
    empty_preds = 0
    reasons: list[str] = []

    for sf in shard_files:
        for line_no, raw_line in enumerate(sf.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            ln = raw_line.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                corrupt_lines += 1
                reasons.append(f"CORRUPT_JSON:{sf.name}:{line_no}")
                continue
            if not isinstance(obj, dict) or "image_name" not in obj or "prediction" not in obj:
                corrupt_lines += 1
                reasons.append(f"MALFORMED_RECORD:{sf.name}:{line_no}")
                continue
            img = str(obj["image_name"])
            pred = str(obj["prediction"]).strip()
            if not pred:
                empty_preds += 1
                continue
            if img in records:
                duplicate_ids += 1
                if records[img]["prediction"] != pred:
                    reasons.append(f"CONFLICTING_DUPLICATE_PRED:{img}")
                continue
            records[img] = {
                "split": str(obj.get("split", "valid")),
                "image_name": img,
                "captions": obj.get("captions", []),
                "prediction": pred,
            }

    missing = expected_ids - set(records)
    extra = set(records) - expected_ids
    if corrupt_lines:
        reasons.append(f"CORRUPT_LINES:{corrupt_lines}")
    if empty_preds:
        reasons.append(f"EMPTY_PREDICTIONS:{empty_preds}")
    if missing:
        reasons.append(f"MISSING_IDS:{len(missing)}")
    if extra:
        reasons.append(f"EXTRA_IDS:{len(extra)}")

    if reasons:
        return {
            "promoted": False,
            "n_shards": len(shard_files),
            "n_valid_unique": len(records),
            "n_missing": len(missing),
            "n_corrupt_lines": corrupt_lines,
            "n_duplicate_ids": duplicate_ids,
            "reasons": reasons,
        }

    id_order = list(ordered_ids) if ordered_ids else sorted(expected_ids)
    final_rows = [records[img] for img in id_order if img in records]
    atomic_write_json(out_pred_path, final_rows, indent=2, sort_keys=False)
    pred_sha = sha256_file(out_pred_path)
    return {
        "promoted": True,
        "output_path": str(out_pred_path),
        "prediction_sha256": pred_sha,
        "n_shards": len(shard_files),
        "n_rows": len(final_rows),
        "reasons": [],
    }


# ---------------------------------------------------------------------------
# Split-Aware Re-Scoring & Reuse Transaction Integrity (P0-6)
# ---------------------------------------------------------------------------

def _local_cpu_proxy_scores(
    preds_by_id: Mapping[str, str],
    refs_by_id: Mapping[str, Sequence[str]],
    query_ids: Sequence[str],
) -> dict[str, Any]:
    """Deterministic lightweight CPU scorer ONLY for Windows unit/dry-run testing."""
    per_sample_cider: dict[str, float] = {}
    per_sample_rouge: dict[str, float] = {}
    for q in query_ids:
        hyp = preds_by_id.get(q, "").strip().lower()
        refs = [r.strip().lower() for r in refs_by_id.get(q, []) if r.strip()]
        if not hyp or not refs:
            per_sample_cider[q] = 0.0
            per_sample_rouge[q] = 0.0
            continue
        r_scores = [rouge_l_sentence_f1_historical_d(hyp, ref) for ref in refs]
        h_cnt = Counter(hyp.split())
        ov_scores = []
        for ref in refs:
            r_cnt = Counter(ref.split())
            inter = sum((h_cnt & r_cnt).values())
            denom = max(1, sum(h_cnt.values()) + sum(r_cnt.values()))
            ov_scores.append(2.0 * inter / float(denom))
        per_sample_rouge[q] = float(max(r_scores))
        per_sample_cider[q] = float(np.mean(ov_scores)) * 1.25
    mean_c = float(np.mean(list(per_sample_cider.values()))) if per_sample_cider else 0.0
    mean_r = float(np.mean(list(per_sample_rouge.values()))) if per_sample_rouge else 0.0
    return {
        "evaluator": "local_cpu_proxy_not_official_cider",
        "n_queries": len(query_ids),
        "CIDEr": round(mean_c, 6),
        "CIDEr_x100": round(mean_c * 100.0, 4),
        "ROUGE_L": round(mean_r, 6),
        "per_sample_cider": per_sample_cider,
        "per_sample_rouge_l": per_sample_rouge,
    }


_TRUSTED_SPLIT_EVALUATORS = frozenset({"official_pycocoevalcap", "local_cpu_proxy_not_official_cider"})


def _compute_split_refs_sha256(
    refs_by_id: Mapping[str, Sequence[str]],
    split_id_lists: Mapping[str, Sequence[str]],
) -> str:
    all_qids = sorted({str(q) for qids in split_id_lists.values() for q in qids})
    canonical = {q: [str(r) for r in refs_by_id.get(q, [])] for q in all_qids if q in refs_by_id}
    return sha256_json(canonical)


def _compute_split_ids_sha256(qids: Sequence[str]) -> str:
    return sha256_json([str(q) for q in qids])


def rescore_predictions_by_splits(
    pred_path: str | Path,
    refs_by_id: Mapping[str, Sequence[str]],
    split_id_lists: Mapping[str, Sequence[str]],
    official_scorer_fn: Callable[[Mapping[str, str], Mapping[str, Sequence[str]], Sequence[str]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute split-separated metrics (test2990, dev300, test2690, or test670) from a verified prediction file."""
    rows = load_json(pred_path)
    preds_by_id = {str(r["image_name"]): str(r["prediction"]) for r in rows}
    # If refs_by_id is empty, extract GT captions embedded by original EVCap prediction schema ("captions")
    effective_refs: dict[str, list[str]] = {k: list(v) for k, v in refs_by_id.items()}
    if not effective_refs:
        for r in rows:
            caps = r.get("captions")
            if isinstance(caps, list) and caps:
                effective_refs[str(r["image_name"])] = [str(c) for c in caps]

    scorer = official_scorer_fn if official_scorer_fn is not None else _local_cpu_proxy_scores
    expected_eval = getattr(scorer, "_expected_evaluator", None)
    if expected_eval is None and scorer is _local_cpu_proxy_scores:
        expected_eval = "local_cpu_proxy_not_official_cider"
    splits_out: dict[str, Any] = {}
    split_ids_shas: dict[str, str] = {}
    for split_name, qids in split_id_lists.items():
        sp_res = dict(scorer(preds_by_id, effective_refs, qids))
        sp_sha = _compute_split_ids_sha256(qids)
        sp_res.setdefault("split_ids_sha256", sp_sha)
        splits_out[split_name] = sp_res
        split_ids_shas[split_name] = sp_sha

    return {
        "schema": "uarcap_v3.split_metrics.v2",
        "generated_utc": utc_now_iso(),
        "prediction_path": str(pred_path),
        "prediction_sha256": sha256_file(pred_path),
        "evaluator_expected": expected_eval,
        "refs_sha256": _compute_split_refs_sha256(effective_refs, split_id_lists),
        "split_ids_sha256": split_ids_shas,
        "splits": splits_out,
    }


def ensure_verified_split_metrics(
    pred_path: str | Path,
    metrics_path: str | Path,
    refs_by_id: Mapping[str, Sequence[str]] | None,
    split_id_lists: Mapping[str, Sequence[str]] | None,
    official_scorer_fn: Callable[[Mapping[str, str], Mapping[str, Sequence[str]], Sequence[str]], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Guarantee reuse paths NEVER return missing, forged, or mismatched metrics (P0-6, E02).

    Fixes E02 (P0): cached `metrics_path` is reused ONLY if:
      1. `prediction_sha256` matches `sha256_file(pred_path)`;
      2. every requested split has finite numeric `CIDEr_x100`, matching `n_queries`, AND complete
         `per_sample_cider` covering the EXACT requested `qids` set;
      3. `evaluator` is in `_TRUSTED_SPLIT_EVALUATORS` and matches the requested scorer identity;
      4. `split_ids_sha256` (when present) matches ordered `qids` and `refs_sha256` (when `refs_by_id`
         is provided or recorded) matches canonical GT references.
    Otherwise rescored cleanly on CPU WITHOUT re-running GPU inference.
    """
    if not split_id_lists:
        return load_json(metrics_path) if Path(metrics_path).exists() else None

    pred_sha = sha256_file(pred_path)
    mp = Path(metrics_path)
    scorer = official_scorer_fn if official_scorer_fn is not None else _local_cpu_proxy_scores
    expected_eval = getattr(scorer, "_expected_evaluator", None)
    if expected_eval is None and scorer is _local_cpu_proxy_scores:
        expected_eval = "local_cpu_proxy_not_official_cider"
    expected_refs_sha = _compute_split_refs_sha256(refs_by_id, split_id_lists) if refs_by_id else None

    if mp.exists():
        try:
            existing = load_json(mp)
            splits_map = existing.get("splits", {})
            refs_ok = (
                expected_refs_sha is None
                or existing.get("refs_sha256") == expected_refs_sha
            )

            def _split_valid(sn: str, qids: Sequence[str]) -> bool:
                sp = splits_map.get(sn)
                if not isinstance(sp, Mapping):
                    return False
                ev_name = str(sp.get("evaluator", ""))
                if ev_name not in _TRUSTED_SPLIT_EVALUATORS:
                    return False
                if expected_eval is not None and ev_name != expected_eval:
                    return False
                val = sp.get("CIDEr_x100")
                if not isinstance(val, (int, float)) or not np.isfinite(float(val)):
                    return False
                if int(sp.get("n_queries", -1)) != len(qids):
                    return False
                ps = sp.get("per_sample_cider")
                if not isinstance(ps, Mapping) or set(str(k) for k in ps.keys()) != {str(q) for q in qids}:
                    return False
                if not all(isinstance(v, (int, float)) and np.isfinite(float(v)) for v in ps.values()):
                    return False
                rec_sp_sha = sp.get("split_ids_sha256") or (existing.get("split_ids_sha256") or {}).get(sn)
                if rec_sp_sha is not None and rec_sp_sha != _compute_split_ids_sha256(qids):
                    return False
                return True

            all_ok = (
                existing.get("prediction_sha256") == pred_sha
                and refs_ok
                and all(_split_valid(sn, qids) for sn, qids in split_id_lists.items())
            )
            if all_ok:
                return existing
        except Exception:
            pass

    rescored = rescore_predictions_by_splits(
        pred_path=pred_path,
        refs_by_id=refs_by_id or {},
        split_id_lists=split_id_lists,
        official_scorer_fn=official_scorer_fn,
    )
    atomic_write_json(mp, rescored)
    return rescored


def require_split_cider_x100(eval_result: Mapping[str, Any], split_name: str) -> float:
    """Strict extractor forbidding silent 0.0 fallback when split metrics are missing (P0-6)."""
    ms = eval_result.get("metrics_splits")
    if not isinstance(ms, Mapping):
        raise RuntimeError(f"MISSING_METRICS_SPLITS: split='{split_name}' missing from evaluation result!")
    sp = ms.get("splits", {}).get(split_name)
    if not isinstance(sp, Mapping) or "CIDEr_x100" not in sp:
        raise RuntimeError(f"MISSING_SPLIT_CIDER: split='{split_name}' has no CIDEr_x100 score!")
    val = float(sp["CIDEr_x100"])
    if not np.isfinite(val):
        raise RuntimeError(f"NON_FINITE_SPLIT_CIDER: split='{split_name}' value={val}")
    return val


def build_official_pycocoevalcap_scorer(cocoeval_dir: str | Path | None = None) -> Callable[
    [Mapping[str, str], Mapping[str, Sequence[str]], Sequence[str]], dict[str, Any]
]:
    """Build real Ubuntu server pycocoevalcap scorer returning corpus + per-sample CIDEr/ROUGE_L/METEOR/BLEU-1..4."""
    if cocoeval_dir is not None and str(cocoeval_dir) not in sys.path:
        sys.path.insert(0, str(cocoeval_dir))

    def _score(
        preds_by_id: Mapping[str, str],
        refs_by_id: Mapping[str, Sequence[str]],
        query_ids: Sequence[str],
    ) -> dict[str, Any]:
        from pycocoevalcap.bleu.bleu import Bleu  # type: ignore
        from pycocoevalcap.cider.cider import Cider  # type: ignore
        from pycocoevalcap.meteor.meteor import Meteor  # type: ignore
        from pycocoevalcap.rouge.rouge import Rouge  # type: ignore
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer  # type: ignore

        gts = {q: [{"caption": str(r)} for r in refs_by_id[q]] for q in query_ids if q in refs_by_id}
        res = {q: [{"caption": str(preds_by_id[q])}] for q in query_ids if q in preds_by_id and q in gts}
        if not res:
            raise RuntimeError(f"pycocoevalcap received 0 overlapping queries out of {len(query_ids)} requested!")

        tok = PTBTokenizer()
        gts_tok_raw = tok.tokenize(gts)
        res_tok_raw = tok.tokenize(res)

        # Fixes E09 (P1): pass identically ordered dicts (`ordered_q`) into every pycocoevalcap scorer
        # so the scorer's internal `res.keys()` iteration order is guaranteed identical to `ordered_q`
        # even when `query_ids` is passed in arbitrary shuffled order!
        ordered_q = sorted(set(res_tok_raw.keys()) & set(gts_tok_raw.keys()))
        gts_tok = OrderedDict((q, gts_tok_raw[q]) for q in ordered_q)
        res_tok = OrderedDict((q, res_tok_raw[q]) for q in ordered_q)
        if list(gts_tok.keys()) != ordered_q or list(res_tok.keys()) != ordered_q:
            raise RuntimeError("INTERNAL_KEY_ORDER_INVARIANT_VIOLATED")

        out: dict[str, Any] = {"evaluator": "official_pycocoevalcap", "n_queries": len(ordered_q)}

        bleu_score, _ = Bleu(4).compute_score(gts_tok, res_tok)
        for idx, bname in enumerate(("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4")):
            out[bname] = round(float(bleu_score[idx]), 6)

        cider_score, cider_per = Cider().compute_score(gts_tok, res_tok)
        if len(cider_per) != len(ordered_q):
            raise RuntimeError(f"CIDEr per-sample length mismatch: {len(cider_per)} != {len(ordered_q)}")
        out["CIDEr"] = round(float(cider_score), 6)
        out["CIDEr_x100"] = round(float(cider_score) * 100.0, 4)
        out["per_sample_cider"] = {q: float(v) for q, v in zip(ordered_q, cider_per)}

        rouge_score, rouge_per = Rouge().compute_score(gts_tok, res_tok)
        if len(rouge_per) != len(ordered_q):
            raise RuntimeError(f"ROUGE_L per-sample length mismatch: {len(rouge_per)} != {len(ordered_q)}")
        out["ROUGE_L"] = round(float(rouge_score), 6)
        out["per_sample_rouge_l"] = {q: float(v) for q, v in zip(ordered_q, rouge_per)}

        try:
            meteor_score, meteor_per = Meteor().compute_score(gts_tok, res_tok)
            if len(meteor_per) != len(ordered_q):
                raise RuntimeError(f"METEOR per-sample length mismatch: {len(meteor_per)} != {len(ordered_q)}")
            out["METEOR"] = round(float(meteor_score), 6)
            out["per_sample_meteor"] = {q: float(v) for q, v in zip(ordered_q, meteor_per)}
        except Exception as exc:
            out["METEOR_error"] = str(exc)

        return out

    _score._expected_evaluator = "official_pycocoevalcap"  # type: ignore[attr-defined]
    return _score


# ---------------------------------------------------------------------------
# Real P9 VidHalluc Official Ground-Truth ACH-MCQ Scorer (P1-1)
# ---------------------------------------------------------------------------

def score_vidhalluc_predictions(
    pred_jsonl_path: str | Path,
    ach_mcq_gt_path: str | Path,
    expected_conditions: Sequence[str] | None = None,
    expected_n_per_condition: int | None = None,
) -> dict[str, Any]:
    """Evaluate VidHalluc ACH-MCQ predictions strictly against independent frozen official GT (G04).

    Fixes G04 (P0):
    - NEVER trusts row-embedded `correct_presented_letter` or `ground_truth` as the scoring authority;
      the independent `ach_mcq_gt_path` file is the sole source of truth.
    - Rejects (`ValueError`) ANY unknown item missing from official GT, ANY duplicate
      `(question_id, condition)` row, or ANY row whose embedded GT label contradicts official GT.
    - Optionally validates exact expected conditions and exact item counts per condition.
    """
    gt_raw = load_json(ach_mcq_gt_path)
    gt_items = gt_raw.get("items", gt_raw) if isinstance(gt_raw, dict) else gt_raw
    gt_by_qid: dict[str, str] = {}
    if isinstance(gt_items, list):
        for it in gt_items:
            qid = str(it.get("question_id", it.get("item_id", it.get("id", ""))))
            ans = str(
                it.get(
                    "correct_presented_letter",
                    it.get("answer", it.get("ground_truth", it.get("gt_answer", it.get("Correct Answer", "")))),
                )
            ).strip().upper()
            if qid and ans:
                if qid in gt_by_qid and gt_by_qid[qid] != ans:
                    raise ValueError(f"CONFLICTING_OFFICIAL_GT_FOR_QID:{qid}")
                gt_by_qid[qid] = ans
    elif isinstance(gt_items, dict):
        for qid, val in gt_items.items():
            if isinstance(val, dict):
                ans = str(
                    val.get(
                        "correct_presented_letter",
                        val.get("answer", val.get("ground_truth", val.get("Correct Answer", ""))),
                    )
                ).strip().upper()
            else:
                ans = str(val).strip().upper()
            if ans:
                gt_by_qid[str(qid)] = ans

    if not gt_by_qid:
        raise ValueError(f"EMPTY_OFFICIAL_GT_FILE:{ach_mcq_gt_path}")

    preds = [json.loads(ln) for ln in Path(pred_jsonl_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not preds:
        raise RuntimeError(f"Empty VidHalluc prediction file: {pred_jsonl_path}")

    by_cond: dict[str, list[int]] = {}
    per_item_correct: dict[str, int] = {}
    seen_pairs: set[tuple[str, str]] = set()
    n_parse_fail = 0
    option_pred_counts: dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0, "INVALID": 0}
    option_gt_counts: dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0, "OTHER": 0}

    for idx, row in enumerate(preds):
        qid = str(row.get("question_id", row.get("item_id", row.get("id", "")))).strip()
        cond = str(row.get("condition", row.get("cue_condition", "ALL"))).strip()
        if not qid or qid not in gt_by_qid:
            raise ValueError(f"UNMATCHED_VIDHALLUC_QID:row={idx},qid='{qid}' not found in official GT {ach_mcq_gt_path}")

        pair = (qid, cond)
        if pair in seen_pairs:
            raise ValueError(f"DUPLICATE_VIDHALLUC_ITEM_CONDITION:qid='{qid}',condition='{cond}'")
        seen_pairs.add(pair)

        gt_ans = gt_by_qid[qid]
        # Verify any row-embedded GT label does not contradict frozen official GT
        for emb_key in ("correct_presented_letter", "ground_truth"):
            emb_val = row.get(emb_key)
            if emb_val is not None and str(emb_val).strip():
                if str(emb_val).strip().upper() != gt_ans:
                    raise ValueError(
                        f"CONTRADICTORY_ROW_GT:qid='{qid}',field='{emb_key}',row='{emb_val}',official_gt='{gt_ans}'"
                    )

        pred_raw = row.get(
            "predicted_answer",
            row.get("pred_answer", row.get("parsed_letter", row.get("prediction", ""))),
        )
        pred_ans = str(pred_raw if pred_raw is not None else "").strip().upper()
        if pred_ans in {"A", "B", "C", "D"}:
            option_pred_counts[pred_ans] += 1
        else:
            option_pred_counts["INVALID"] += 1
            n_parse_fail += 1
        option_gt_counts[gt_ans if gt_ans in {"A", "B", "C", "D"} else "OTHER"] += 1
        ok = int(pred_ans == gt_ans)
        by_cond.setdefault(cond, []).append(ok)
        per_item_correct[f"{qid}__{cond}"] = ok

    if expected_conditions is not None:
        exp_c = set(expected_conditions)
        got_c = set(by_cond.keys())
        if got_c != exp_c:
            raise ValueError(f"VIDHALLUC_CONDITIONS_MISMATCH:expected={sorted(exp_c)},got={sorted(got_c)}")
    if expected_n_per_condition is not None:
        bad_counts = {c: len(v) for c, v in by_cond.items() if len(v) != int(expected_n_per_condition)}
        if bad_counts:
            raise ValueError(f"VIDHALLUC_CONDITION_COUNT_MISMATCH:expected={expected_n_per_condition},got={bad_counts}")

    total_scored = sum(len(v) for v in by_cond.values())
    if total_scored == 0:
        raise RuntimeError("Zero VidHalluc predictions matched official ground-truth labels!")

    cond_acc = {
        c: {"n": len(vals), "n_correct": sum(vals), "accuracy": round(sum(vals) / float(len(vals)), 6)}
        for c, vals in sorted(by_cond.items())
    }
    overall_correct = sum(sum(v) for v in by_cond.values())
    return {
        "schema": "uarcap_v3.vidhalluc_metrics.v2",
        "generated_utc": utc_now_iso(),
        "prediction_path": str(pred_jsonl_path),
        "prediction_sha256": sha256_file(pred_jsonl_path),
        "official_gt_path": str(ach_mcq_gt_path),
        "official_gt_sha256": sha256_file(ach_mcq_gt_path),
        "independent_gt_enforced": True,
        "n_scored": total_scored,
        "n_unmatched_gt": 0,
        "n_parse_fail": n_parse_fail,
        "parse_valid_rate": round(1.0 - (n_parse_fail / float(total_scored)), 6),
        "option_pred_distribution": option_pred_counts,
        "option_gt_distribution": option_gt_counts,
        "overall_accuracy": round(overall_correct / float(total_scored), 6),
        "by_condition": cond_acc,
        "per_item_correct": per_item_correct,
        "cross_task_disclaimer": (
            "Official VidHalluc ACH-MCQ ground-truth accuracy on representative VLMs; "
            "cross-task generalization ONLY and NOT direct EVCap captioning factuality."
        ),
    }


# ---------------------------------------------------------------------------
# Server Prompt-Conditioned X-CLIP Local Span Scorer (P2 / P3 / P7 / P9)
# ---------------------------------------------------------------------------

def make_clip_tokenize_compat(tokenize_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt the frozen X-CLIP tokenizer to the ``truncate=`` contract used by QFES.

    The X-CLIP fork shipped with the frozen baseline (``X-CLIP/clip/clip.py``) exposes::

        tokenize(texts, context_length=77, cut=False)

    while the QFES adapter (and upstream OpenAI CLIP, from which the call was written)
    uses ``truncate=``.  Calling the X-CLIP function with ``truncate=True`` therefore
    raises ``TypeError``.  A plain ``cut=True`` is NOT a faithful substitute: it drops
    ``<|endoftext|>`` from truncated sequences, and ``XCLIP.encode_text`` pools at
    ``text.argmax(dim=-1)`` (the EOT id is the largest vocab id), so a truncated
    sequence would be pooled at an arbitrary high-id token instead of the sequence end.

    This wrapper reproduces the exact semantics of OpenAI CLIP ``truncate=True``:
    keep the first ``context_length`` tokens (BOS included) and force the final
    position to ``<|endoftext|>``.  Sequences at or below the limit are untouched, so
    the wrapper is bit-identical to the project's frozen X-CLIP text-embedding
    pipeline (``context_length=77, cut=True``) for all non-truncated evidence spans.
    """
    try:
        params = inspect.signature(tokenize_fn).parameters
    except (TypeError, ValueError):
        params = {}

    if "truncate" in params:
        # Native OpenAI-CLIP-style signature: delegate unchanged.
        return tokenize_fn
    if "cut" not in params:
        raise TypeError(
            "Unsupported CLIP tokenizer signature: neither 'truncate' nor 'cut' is "
            f"accepted by {tokenize_fn!r}"
        )

    # EOT is the second token of the empty-text encoding: [SOT, EOT, 0, ...].
    eot_id = int(tokenize_fn([""], context_length=77)[0, 1])

    def _is_context_length_overflow_error(exc: RuntimeError) -> bool:
        msg = str(exc).lower()
        return any(tok in msg for tok in ("too long", "context length", "exceed", "context_length"))

    def _compat_tokenize(
        texts: Any,
        context_length: int = 77,
        truncate: bool = False,
        **kwargs: Any,
    ) -> Any:
        if int(context_length) < 2:
            raise ValueError(f"context_length must be >= 2 to hold [SOT, EOT], got {context_length}")
        if isinstance(texts, str):
            texts = [texts]
        text_list = list(texts)
        if not truncate:
            # Identical to OpenAI CLIP truncate=False: overlong input raises.
            return tokenize_fn(text_list, context_length=context_length, **kwargs)
        out = tokenize_fn(text_list, context_length=context_length, cut=True, **kwargs)
        for i, text in enumerate(text_list):
            try:
                # Probe the untruncated length; overlong input raises a context-length RuntimeError.
                tokenize_fn([text], context_length=context_length, **kwargs)
            except RuntimeError as exc:
                # Fixes C05 (P2): re-raise unrelated RuntimeErrors instead of swallowing them!
                if not _is_context_length_overflow_error(exc):
                    raise
                # OpenAI truncate=True keeps BOS and forces the final slot to EOT.
                out[i, -1] = eot_id
        return out

    _compat_tokenize.__wrapped__ = tokenize_fn  # type: ignore[attr-defined]
    return _compat_tokenize


_CANONICAL_DATASET_VIDEO_DIRS = frozenset({"datasets/MSVD/videos", "datasets/MSRVTT-v2/videos"})


def build_query_key_index(
    qids: Sequence[str],
    key_prefix: str = "",
    key_suffix: str = "",
) -> tuple[dict[str, int], dict[str, int]]:
    """Build collision-free exact-key and stem alias lookup maps for X-CLIP query banks (G01).

    Fixes G01 (P1):
    - Duplicate literal IDs (e.g. ``["v", "v"]``) are withheld from BOTH ``key_to_idx`` and
      ``stem_to_idx`` so ambiguous duplicates can never silently overwrite earlier rows.
    - Ambiguous stems across multiple paths are withheld from ``stem_to_idx``.
    """
    literal_counts: Counter[str] = Counter()
    literal_raw: dict[str, int] = {}
    stem_counts: Counter[str] = Counter()
    stem_raw: dict[str, int] = {}

    for i, qid in enumerate(qids):
        literal_counts[qid] += 1
        literal_raw[qid] = i
        if key_prefix or key_suffix:
            prefixed = f"{key_prefix}{qid}{key_suffix}"
            literal_counts[prefixed] += 1
            literal_raw[prefixed] = i
        stem = Path(qid).stem
        stem_counts[stem] += 1
        stem_raw[stem] = i

    key_to_idx = {k: idx for k, idx in literal_raw.items() if literal_counts[k] == 1}
    stem_to_idx = {s: idx for s, idx in stem_raw.items() if stem_counts[s] == 1}
    return key_to_idx, stem_to_idx


def resolve_query_key_index(
    query_key: str,
    key_to_idx: Mapping[str, int],
    stem_to_idx: Mapping[str, int] | None = None,
    allowed_dir_prefixes: set[str] | frozenset[str] | None = None,
) -> int | None:
    """Resolve exact unique key first, then namespace-safe collision-free stem alias (G01).

    Prevents cross-dataset/foreign-directory collisions (e.g. ``other/v.mp4`` never resolves to
    bare ``v`` or ``datasets/MSRVTT-v2/videos/v.mp4``), while preserving legitimate dataset-path
    aliases like ``datasets/MSVD/videos/<stem>.avi`` -> ``<stem>``.
    """
    if query_key in key_to_idx:
        return int(key_to_idx[query_key])
    if stem_to_idx:
        norm_q = query_key.replace("\\", "/")
        stem = Path(norm_q).stem
        if stem in stem_to_idx:
            target_idx = int(stem_to_idx[stem])
            if "/" not in norm_q:
                return target_idx
            q_parent = Path(norm_q).parent.as_posix().rstrip("/")
            # Collect any directory parents already bound to target_idx in key_to_idx
            bound_parents = {
                Path(k.replace("\\", "/")).parent.as_posix().rstrip("/")
                for k, v in key_to_idx.items()
                if int(v) == target_idx and "/" in k.replace("\\", "/")
            }
            if bound_parents:
                if q_parent in bound_parents:
                    return target_idx
                return None
            allowed = allowed_dir_prefixes if allowed_dir_prefixes is not None else _CANONICAL_DATASET_VIDEO_DIRS
            if q_parent in allowed:
                return target_idx
            return None
    return None


class ServerXClipSpanScorer:
    """Prompt-conditioned X-CLIP local span relevance scorer running on Ubuntu GPU."""

    def __init__(
        self,
        xclip_dir: str | Path,
        xclip_ckpt: str | Path,
        qemb_path: str | Path,
        qimg_path: str | Path,
        qids_path: str | Path,
        key_prefix: str = "datasets/MSRVTT-v2/videos/",
        key_suffix: str = ".mp4",
        device: str = "cuda",
    ) -> None:
        import torch
        import torch.nn.functional as F

        self.device = device
        self.key_prefix = key_prefix
        self.key_suffix = key_suffix
        qids = [ln.strip() for ln in Path(qids_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.key_to_idx, self._stem_to_idx = build_query_key_index(
            qids, key_prefix=key_prefix, key_suffix=key_suffix
        )

        self.Q = F.normalize(torch.from_numpy(np.array(np.load(qemb_path), copy=True)).to(device).float(), dim=1).half()
        self.QI = torch.from_numpy(np.array(np.load(qimg_path), copy=True)).to(device).half()
        self._text_cache: dict[str, Any] = {}

        class _NullLog:
            def info(self, msg: Any) -> None:
                pass

        prev = os.getcwd()
        sys.path.insert(0, str(xclip_dir))
        os.chdir(str(xclip_dir))
        try:
            import clip  # type: ignore
            from models import xclip_all as xclip  # type: ignore

            self._clip_tokenize = make_clip_tokenize_compat(clip.tokenize)
            sd = torch.load(str(xclip_ckpt), map_location="cpu")["model"]
            # Source of truth for the frozen X-CLIP text context length (77). Read before
            # build_model(), which deletes this key from the state dict.
            self._clip_context_length = int(sd["positional_embedding"].shape[0])
            self.model = xclip.build_model(
                sd, T=16, droppath=0.0, use_checkpoint=False, logger=_NullLog(),
                prompts_alpha=0.1, prompts_layers=2, use_cache=True, mit_layers=1, text_batch_size=0,
            ).to(device).eval()
        finally:
            os.chdir(prev)

    def has_query_key(self, query_key: str) -> bool:
        return resolve_query_key_index(query_key, self.key_to_idx, self._stem_to_idx) is not None

    def _encode_texts_cached(self, texts: Sequence[str], batch_size: int = 256) -> Any:
        import torch

        missing = [t for t in texts if t not in self._text_cache]
        if missing:
            for st in range(0, len(missing), batch_size):
                chunk = missing[st : st + batch_size]
                toks = self._clip_tokenize(
                    chunk, context_length=self._clip_context_length, truncate=True
                ).to(self.device)
                with torch.no_grad(), torch.cuda.amp.autocast():
                    emb = self.model.encode_text(toks)
                for txt, vec in zip(chunk, emb):
                    self._text_cache[txt] = vec.detach().half()
        return torch.stack([self._text_cache[t] for t in texts], dim=0)

    def make_query_scorer(self, query_key: str) -> Callable[[Sequence[str]], list[float]]:
        import torch
        import torch.nn.functional as F

        qi = resolve_query_key_index(query_key, self.key_to_idx, self._stem_to_idx)
        if qi is None:
            raise KeyError(f"Query key not found in X-CLIP query bank: {query_key}")
        qv = self.Q[qi : qi + 1]
        img = self.QI[qi : qi + 1]

        def _score_texts(texts: Sequence[str]) -> list[float]:
            if not texts:
                return []
            xc = self._encode_texts_cached(texts).unsqueeze(0)
            with torch.no_grad(), torch.cuda.amp.autocast():
                tf = xc + self.model.prompts_generator(xc, img)
                sc = torch.bmm(qv.unsqueeze(1), F.normalize(tf.float(), dim=2).transpose(1, 2)).squeeze(0).squeeze(0)
            return [float(x) for x in sc.float().cpu().tolist()]

        return _score_texts


# ---------------------------------------------------------------------------
# Verified Historical EVCap Original Inference Loop & Loaders (P0-1)
# ---------------------------------------------------------------------------

def make_evcap_loader_args(
    device: str = "cuda:0",
    bs: int = 1,
    max_num_frames: int = 16,
    num_workers: int = 1,
) -> argparse.Namespace:
    """Exact argparse.Namespace contract required by `dataset.msrvtt.vl_dataloader.make_data_loader`."""
    return argparse.Namespace(
        device=device,
        bs=bs,
        epochs=1,
        num_workers=num_workers,
        max_num_frames=max_num_frames,
        img_res=224,
        on_memory=False,
        img_feature_dim=512,
        debug_speed=False,
        load_video_feature=True,
        random_seed=42,
    )


def run_evcap_original_inference_loop(
    dataloader: Any,
    model: Any,
    tokenizer: Any,
    beam_search_fn: Callable[..., list[str]],
    rearrange_fn: Callable[..., Any],
    device: str,
    beam_width: int = 5,
    mode: str = "textonly",  # "textonly" | "fusion"
    expected_ids: set[str] | None = None,
    already_done_ids: set[str] | None = None,
    on_row_fn: Callable[[dict[str, Any]], None] | None = None,
    heartbeat_fn: Callable[[int, int, str], None] | None = None,
    heartbeat_every: int = 15,
    autocast_ctx_fn: Callable[[], Any] | None = None,
    make_bos_fn: Callable[[int, Any], Any] | None = None,
    cat_bos_prompt_fn: Callable[[Any, Any], Any] | None = None,
) -> list[dict[str, Any]]:
    """Faithful port of `eval_textonly_original.py` & `eval_*_fusion_gate_prompt5*.py` decoding loops (P0-1).

    Preserves:
    - Exact consecutive `image_id` deduplication (`if idx == 0: temp = image_id elif image_id == temp: continue`)
    - Minimal subset filter (`expected_ids`) applied BEFORE GPU transfer / encode_img / RNG consumption
    - Exact `rearrange(image, 'b f c h w -> (b f) c h w') -> encode_img -> prompt_wrap -> BOS concat -> beam_search`
    - Sample-level progress heartbeat without touching global RNG state.
    """
    import contextlib

    def _default_autocast() -> Any:
        import torch

        return torch.cuda.amp.autocast(enabled=True)

    def _default_make_bos(batch_size: int, ref_tensor: Any) -> Any:
        import torch

        return (torch.ones([batch_size, 1], device=ref_tensor.device) * tokenizer.bos_token_id).long()

    def _default_cat(bos_emb: Any, prompt_emb: Any) -> Any:
        import torch

        return torch.cat([bos_emb, prompt_emb], dim=1)

    ctx_fn = autocast_ctx_fn or _default_autocast
    bos_fn = make_bos_fn or _default_make_bos
    cat_fn = cat_bos_prompt_fn or _default_cat
    done_set = set(already_done_ids) if already_done_ids else set()

    predicts: list[dict[str, Any]] = []
    temp_id: str | None = None
    total_expected = len(expected_ids) if expected_ids is not None else 0

    for idx, item in enumerate(dataloader):
        image_id = item["image_id"]
        captions = item["text_input"]
        if captions and isinstance(captions[0], (list, tuple)) and len(captions[0]) == 1:
            captions = [cap[0] for cap in captions]
        if isinstance(image_id, (list, tuple)) and len(image_id) == 1:
            image_id = image_id[0]
        image_id = str(image_id)

        # Exact consecutive deduplication matching eval_textonly_original.py L60-65 & MSVD L57-62
        if idx == 0:
            temp_id = image_id
        elif image_id == temp_id:
            continue
        else:
            temp_id = image_id

        # Minimal subset filter (applied BEFORE moving to GPU or calling model/RNG!)
        if expected_ids is not None and image_id not in expected_ids:
            continue
        if image_id in done_set:
            continue

        image = item["image"].to(device) if hasattr(item["image"], "to") else item["image"]
        with (ctx_fn() if ctx_fn else contextlib.nullcontext()):
            image = rearrange_fn(image, "b f c h w -> (b f) c h w")
            if mode == "textonly":
                qform_all_proj, atts_qform_all_proj = model.encode_img(image, [image_id])
                prompt_embeds, _ = model.prompt_wrap(qform_all_proj, atts_qform_all_proj, model.prompt_list, [image_id])
            elif mode == "fusion":
                qform_all_proj, atts_qform_all_proj, video_proj = model.encode_img(image, [image_id], None, bs=1)
                prompt_embeds, _ = model.prompt_wrap(qform_all_proj, atts_qform_all_proj, model.prompt_list, [image_id], video_proj)
            else:
                raise ValueError(f"Unsupported EVCap inference mode: {mode}")

            tokenizer.padding_side = "right"
            batch_size = qform_all_proj.shape[0]
            bos = bos_fn(batch_size, image)
            bos_embeds = model.llama_model.model.embed_tokens(bos)
            embeddings = cat_fn(bos_embeds, prompt_embeds)
            sentence_list = beam_search_fn(
                embeddings=embeddings,
                tokenizer=tokenizer,
                beam_width=beam_width,
                model=model.llama_model,
            )
            sentence = str(sentence_list[0]).strip()

        row = {
            "split": "valid",
            "image_name": image_id,
            "captions": list(captions) if isinstance(captions, (list, tuple)) else [str(captions)],
            "prediction": sentence,
        }
        predicts.append(row)
        done_set.add(image_id)
        if on_row_fn is not None:
            on_row_fn(row)
        if heartbeat_fn is not None and (len(predicts) % max(1, heartbeat_every) == 0 or len(done_set) == total_expected):
            heartbeat_fn(len(done_set), total_expected, image_id)

        if expected_ids is not None and len(done_set) >= len(expected_ids):
            break

    return predicts


def _set_faithful_seeds(seed: int = 42) -> None:
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_local_vicuna_model_dir(
    server_paths: Mapping[str, Any] | None = None,
    deploy_dir: str | Path | None = None,
    *,
    explicit_llama_model_dir: str | Path | None = None,
    require_exists: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Resolve the certified local Vicuna-7B-v1.3 directory without ever triggering HuggingFace downloads.

    Fixes P6 blocker (`OSError: Can't load tokenizer for 'vicuna-7b-v1.3'`):
    `load_fusion_or_msvd_evcap_faithful` previously hardcoded relative `llama_model="vicuna-7b-v1.3"` after
    `os.chdir(fusion_deploy_dir)`, which lacked a `./vicuna-7b-v1.3` directory under offline mode
    (`HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`).

    Resolution priority:
      1. Explicit `explicit_llama_model_dir` if supplied
      2. Certified `server_paths["original_assets"]["vicuna_tokenizer_dir"]` (or top-level `vicuna_tokenizer_dir`)
      3. `Path(deploy_dir) / "vicuna-7b-v1.3"` if it exists locally

    Preserves `'7b' in path_str.lower()` check because EVCap's `__init__` uses `'7b' in llama_model` to
    select `download/videollama/baseline_2_7B_Pretrained.pth`.
    """
    candidates: list[tuple[str, Path]] = []
    if explicit_llama_model_dir:
        candidates.append(("explicit_arg", Path(explicit_llama_model_dir)))
    if isinstance(server_paths, Mapping):
        assets = server_paths.get("original_assets") or {}
        if isinstance(assets, Mapping) and assets.get("vicuna_tokenizer_dir"):
            candidates.append(("server_paths.original_assets.vicuna_tokenizer_dir", Path(str(assets["vicuna_tokenizer_dir"]))))
        if server_paths.get("vicuna_tokenizer_dir"):
            candidates.append(("server_paths.vicuna_tokenizer_dir", Path(str(server_paths["vicuna_tokenizer_dir"]))))
    if deploy_dir is not None:
        candidates.append(("deploy_dir_relative_fallback", Path(deploy_dir) / "vicuna-7b-v1.3"))

    chosen_src = "unverified_fallback"
    chosen_path: Path | None = None
    for src, cand in candidates:
        if cand.is_dir():
            chosen_src = src
            chosen_path = cand.resolve()
            break

    if chosen_path is None:
        if require_exists:
            tried = [f"{s}:{p}" for s, p in candidates]
            raise FileNotFoundError(
                "Offline Vicuna-7B-v1.3 local directory not found (online download forbidden). "
                f"Checked: {tried}"
            )
        if candidates:
            chosen_src, chosen_path = candidates[0][0], candidates[0][1]
        else:
            chosen_path = Path("vicuna-7b-v1.3")

    resolved_str = str(chosen_path)
    tok_model = chosen_path / "tokenizer.model"
    cfg_json = chosen_path / "config.json"
    provenance = {
        "resolution_source": chosen_src,
        "llama_model_dir": resolved_str,
        "exists": chosen_path.is_dir(),
        "contains_7b_substring": "7b" in resolved_str.lower(),
        "has_tokenizer_model": tok_model.is_file(),
        "has_config_json": cfg_json.is_file(),
        "tokenizer_model_sha256": sha256_file(tok_model) if tok_model.is_file() else None,
        "offline_local_only": True,
    }
    return resolved_str, provenance


def load_textonly_evcap_faithful(
    deploy_dir: str | Path,
    ckpt_path: str | Path,
    ext_path: str | Path,
    prompt_path: str | Path,
    k: int,
    eval_mode: bool = False,
    device: str = "cuda:0",
    llama_model_dir: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate & load Text-only EVCap matching `eval_textonly_original.py` L122-162 verbatim."""
    import torch

    resolved_llama, llama_prov = resolve_local_vicuna_model_dir(
        deploy_dir=deploy_dir,
        explicit_llama_model_dir=llama_model_dir,
        require_exists=(llama_model_dir is not None),
    )

    prev_cwd = os.getcwd()
    dpath = str(Path(deploy_dir))
    if dpath not in sys.path:
        sys.path.insert(0, dpath)
    os.chdir(dpath)
    try:
        from models.evcap_fix_video_llama_xclip_msrvtt_no_txtQFormer_smallcap_quality import EVCap  # type: ignore

        model = EVCap(
            ext_path=str(ext_path),
            vit_model="eva_clip_g",
            q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
            img_size=224,
            drop_path_rate=0,
            use_grad_checkpoint=False,
            vit_precision="fp16",
            freeze_vit=True,
            freeze_qformer=True,
            num_query_token=32,
            num_query_token_txt=8,
            topn=int(k),
            llama_model=resolved_llama,
            prompt_path=str(prompt_path),
            prompt_template="###Human: {} ###Assistant: ",
            max_txt_len=128,
            end_sym="\n",
            low_resource=False,
            device_8bit=0,
            bs=1,
            frames=16,
            retriever=True,
            num_video_query_token=32,
            freeze_video_qformer=True,
        )
        state = torch.load(str(ckpt_path), map_location=device)
        raw_sd = state["model"] if isinstance(state, dict) and "model" in state else state
        new_sd = OrderedDict((kk[7:] if kk.startswith("module.") else kk, vv) for kk, vv in raw_sd.items())
        load_res = model.load_state_dict(new_sd, strict=False)
        model.to(device)
        if eval_mode:
            model.eval()
    finally:
        os.chdir(prev_cwd)

    missing_keys = list(getattr(load_res, "missing_keys", []))
    unexpected_keys = list(getattr(load_res, "unexpected_keys", []))
    return model, {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "prompt_path": str(prompt_path),
        "prompt_sha256": sha256_file_lf(prompt_path),
        "llama_model_provenance": llama_prov,
        "model_eval_called": bool(eval_mode),
        "n_missing_keys": len(missing_keys),
        "n_unexpected_keys": len(unexpected_keys),
        "missing_keys_sample": missing_keys[:20],
        "unexpected_keys_sample": unexpected_keys[:20],
    }


def load_fusion_or_msvd_evcap_faithful(
    deploy_dir: str | Path,
    dataset_name: str,  # "msrvtt" | "msvd"
    ckpt_path: str | Path,
    visual_ext_path: str | Path,
    visual_sims_path: str | Path,
    video_feature_dir: str | Path,
    prompt_path: str | Path,
    k: int,
    visual_topn: int | None = None,
    device: str = "cuda:0",
    llama_model_dir: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate & load MSR-VTT Fusion or MSVD Fusion EVCap matching exact verified prompt5 scripts."""
    import torch

    resolved_llama, llama_prov = resolve_local_vicuna_model_dir(
        deploy_dir=deploy_dir,
        explicit_llama_model_dir=llama_model_dir,
        require_exists=True,
    )

    prev_cwd = os.getcwd()
    dpath = str(Path(deploy_dir))
    if dpath not in sys.path:
        sys.path.insert(0, dpath)
    os.chdir(dpath)
    try:
        if dataset_name == "msvd":
            from models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5_msvd import EVCap  # type: ignore

            model = EVCap(
                ext_path=str(visual_ext_path),
                vit_model="eva_clip_g",
                q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
                img_size=224,
                drop_path_rate=0,
                use_grad_checkpoint=False,
                vit_precision="fp16",
                freeze_vit=True,
                freeze_qformer=True,
                num_query_token=32,
                num_query_token_txt=8,
                topn=int(k),
                llama_model=resolved_llama,
                prompt_path=str(prompt_path),
                prompt_template="###Human: {} ###Assistant: ",
                max_txt_len=128,
                end_sym="\n",
                low_resource=False,
                device_8bit=0,
                bs=1,
                frames=16,
                retriever=True,
                num_video_query_token=32,
                freeze_video_qformer=True,
                freeze_qformer_txt=True,
                load_video_feature=True,
                sim_scores_path=str(visual_sims_path),
                video_feature_dir=str(video_feature_dir),
                use_fusion=True,
                deterministic=True,
            )
        else:
            from models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5 import EVCap  # type: ignore

            model = EVCap(
                ext_path=str(visual_ext_path),
                vit_model="eva_clip_g",
                q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
                img_size=224,
                drop_path_rate=0,
                use_grad_checkpoint=False,
                vit_precision="fp16",
                freeze_vit=True,
                freeze_qformer=True,
                num_query_token=32,
                num_query_token_txt=8,
                topn=int(k),
                text_topn=int(k),
                visual_topn=int(visual_topn if visual_topn is not None else k),
                llama_model=resolved_llama,
                prompt_path=str(prompt_path),
                prompt_template="###Human: {} ###Assistant: ",
                max_txt_len=128,
                end_sym="\n",
                low_resource=False,
                device_8bit=0,
                bs=1,
                frames=16,
                retriever=True,
                num_video_query_token=32,
                freeze_video_qformer=True,
                freeze_qformer_txt=True,
                load_video_feature=True,
                share_query_tokens=True,
                freeze_llm=True,
                sim_scores_path=str(visual_sims_path),
                video_feature_dir=str(video_feature_dir),
                use_fusion=True,
                deterministic=True,
                external_features=False,
                no_retrieval=False,
            )
        state = torch.load(str(ckpt_path), map_location=device)
        raw_sd = state["model"] if isinstance(state, dict) and "model" in state else state
        new_sd = OrderedDict((kk[7:] if kk.startswith("module.") else kk, vv) for kk, vv in raw_sd.items())
        load_res = model.load_state_dict(new_sd, strict=False)
        model.to(device)
    finally:
        os.chdir(prev_cwd)

    missing_keys = list(getattr(load_res, "missing_keys", []))
    unexpected_keys = list(getattr(load_res, "unexpected_keys", []))
    return model, {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "prompt_path": str(prompt_path),
        "prompt_sha256": sha256_file_lf(prompt_path),
        "llama_model_provenance": llama_prov,
        "n_missing_keys": len(missing_keys),
        "n_unexpected_keys": len(unexpected_keys),
        "missing_keys_sample": missing_keys[:20],
        "unexpected_keys_sample": unexpected_keys[:20],
    }


# ---------------------------------------------------------------------------
# Real Server GPU Fusion Visual Invariance Probe (P0-5)
# ---------------------------------------------------------------------------

def run_p6_fusion_invariance_probe_server(
    visual_ext_path: str | Path,
    visual_sims_path: str | Path,
    qfes_text_ext_path: str | Path,
    video_feature_dir: str | Path,
    server_paths: Mapping[str, Any],
    k: int = 7,
    n_probe_videos: int = 10,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Execute REAL CUDA `fusion_train` comparing Original text vs Decoupled QFES text on identical videos (P0-5)."""
    import torch

    assets = server_paths["original_assets"]
    deploy_dir = Path(assets["fusion_deploy_dir"])
    vis_ext = load_json(visual_ext_path)
    vis_sims = load_json(visual_sims_path)
    qfes_ext = load_json(qfes_text_ext_path)

    # Pick videos where QFES ACTUALLY altered the Top-k captions
    candidate_ids = [
        q for q in sorted(set(vis_ext) & set(qfes_ext))
        if list(vis_ext[q][0][:k]) != list(qfes_ext[q][0][:k])
    ][:n_probe_videos]
    if not candidate_ids:
        return {"passed": False, "reason": "NO_QUERIES_WITH_FILTERED_TEXT_CHANGE"}

    llama_dir, llama_prov = resolve_local_vicuna_model_dir(server_paths, deploy_dir=deploy_dir, require_exists=True)
    model_orig, load_audit = load_fusion_or_msvd_evcap_faithful(
        deploy_dir=deploy_dir,
        dataset_name="msrvtt",
        ckpt_path=assets["fusion_checkpoint"],
        visual_ext_path=visual_ext_path,
        visual_sims_path=visual_sims_path,
        video_feature_dir=video_feature_dir,
        prompt_path=assets["fusion_prompt"],
        k=k,
        visual_topn=k,
        device=device,
        llama_model_dir=llama_dir,
    )
    # Capture original fusion_train BEFORE wrapping with DecoupledFusionAdapter on same weights
    # (Using identical model weights guarantees zero weight initialization drift!)
    dummy_vh = torch.zeros((1, 32, 768), device=device, dtype=torch.float32)
    dummy_vha = torch.ones((1, 32), device=device, dtype=torch.long)

    class _OrigProxy:
        def __init__(self, m: Any, orig_fn: Any) -> None:
            self._m = m
            self._fn = orig_fn

        def fusion_train(self, vh: Any, vha: Any, image_id: Any, td: Any) -> Any:
            self._m.cap = vis_ext
            self._m.sims_scores = vis_sims
            with torch.no_grad():
                return self._fn(vh, vha, image_id, td)

    orig_fn_ref = model_orig.fusion_train
    orig_proxy = _OrigProxy(model_orig, orig_fn_ref)
    DecoupledFusionAdapter(
        model_orig, visual_ext_map=vis_ext, visual_sims_map=vis_sims, text_ext_map=qfes_ext, visual_topn=k, text_topn=k
    ).install()

    samples = [
        {
            "image_id": qid,
            "video_hidden": dummy_vh,
            "video_hidden_atts": dummy_vha,
            "orig_captions": list(vis_ext[qid][0][:k]),
            "qfes_captions": list(qfes_ext[qid][0][:k]),
        }
        for qid in candidate_ids
    ]
    res = verify_decoupled_visual_invariance_tensors(
        model_orig=orig_proxy,
        model_qfes_decoupled=model_orig,
        sample_inputs=samples,
        visual_topn=k,
    )
    res["llama_model_provenance"] = llama_prov
    res["load_audit"] = load_audit
    del model_orig
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# Formal Server Execution Adapters (Text-Only, Decoupled Fusion/MSVD, VidHalluc)
# ---------------------------------------------------------------------------

def run_textonly_eval_server(
    task_id: str,
    ext_path: str | Path,
    out_dir: str | Path,
    k: int,
    server_paths: Mapping[str, Any],
    expected_ids: set[str],
    ordered_ids: Sequence[str],
    prompt_override_path: str | Path | None = None,
    config_id: str = INFERENCE_CONFIG_ID_FAITHFUL,
    shard_resume_enabled: bool = False,
    registry: IdenticalInputPredictionRegistry | None = None,
    refs_by_id: Mapping[str, Sequence[str]] | None = None,
    split_id_lists: Mapping[str, Sequence[str]] | None = None,
    heartbeat_fn: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run formal Text-only EVCap inference via verified original `make_data_loader` + `beam_search` contract."""
    t0 = time.monotonic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "generated_captions.json"
    receipt_path = out / "RUN_RECEIPT.json"
    metrics_path = out / "METRICS_SPLITS.json"

    assets = server_paths["original_assets"]
    ckpt_path = Path(assets["textonly_checkpoint"])
    ckpt_sha = sha256_file(ckpt_path)
    prompt_path = Path(prompt_override_path) if prompt_override_path else Path(assets["prompt_original"])
    ext_data = load_json(ext_path) if k > 0 else {qid: [[], [], []] for qid in ordered_ids}
    prompt_sha = sha256_file_lf(prompt_path)
    eval_mode = config_id == INFERENCE_CONFIG_ID_EVALMODE_AUDIT
    model_details = {
        "architecture": "evcap_no_txtQFormer_smallcap_quality",
        "eval_mode": eval_mode,
        "beam_width": 5,
        "max_num_frames": 16,
        "random_seed": 42,
    }
    fp = canonical_model_text_input_fingerprint(
        ext_payload=ext_data,
        k=k,
        prompt_sha256=prompt_sha,
        model_config_id=config_id,
        checkpoint_sha256=ckpt_sha,
        sample_ids=ordered_ids,
        model_config_details=model_details,
        code_version=PROTOCOL_VERSION,
    )

    scorer = build_official_pycocoevalcap_scorer(Path(assets["cocoeval_script"]).parent) if split_id_lists else None

    # 1. Reuse existing validated output on disk + GUARANTEE metrics_splits is verified/computed! (P0-6)
    if pred_path.exists() and receipt_path.exists():
        rec = load_json(receipt_path)
        val = validate_prediction_file(
            pred_path,
            expected_ids=expected_ids,
            expected_receipt=rec,
            required_config_id=config_id,
            required_model_sha=ckpt_sha,
            required_input_fingerprint=fp,
        )
        if val["valid"]:
            ms = ensure_verified_split_metrics(pred_path, metrics_path, refs_by_id, split_id_lists, scorer)
            return {
                "status": "SKIPPED_VALIDATED",
                "reused_local_disk": True,
                "receipt": rec,
                "validation": val,
                "metrics_splits": ms,
                "elapsed_h": 0.0,
            }

    # 2. Check cross-config identical-input prediction registry + GUARANTEE metrics_splits! (P0-6)
    if registry is not None:
        hit = registry.try_reuse(fp, pred_path, expected_ids=expected_ids)
        if hit is not None:
            rec = {
                "schema": "uarcap_v3.run_receipt.v1",
                "task_id": task_id,
                "generated_utc": utc_now_iso(),
                "inference_config_id": config_id,
                "checkpoint_sha256": ckpt_sha,
                "k": k,
                "input_text_fingerprint": fp,
                "prediction_sha256": hit["prediction_sha256"],
                "identical_input_reuse": hit,
            }
            atomic_write_json(receipt_path, rec)
            ms = ensure_verified_split_metrics(pred_path, metrics_path, refs_by_id, split_id_lists, scorer)
            return {
                "status": "SKIPPED_VALIDATED",
                "reused_via_registry": True,
                "receipt": rec,
                "metrics_splits": ms,
                "elapsed_h": 0.0,
            }

    # 3. Execute real GPU inference via verified original EVCap loop (P0-1)
    import torch
    from einops import rearrange  # type: ignore

    _set_faithful_seeds(42)
    deploy_dir = Path(server_paths["legacy_baseline_deploy"])
    actual_ext = Path(ext_path)
    if k == 0 and not actual_ext.exists():
        actual_ext = out / "k0_empty_ext.json"
        atomic_write_json(actual_ext, ext_data)

    llama_dir, _ = resolve_local_vicuna_model_dir(server_paths, deploy_dir=deploy_dir, require_exists=False)
    model, load_audit = load_textonly_evcap_faithful(
        deploy_dir=deploy_dir,
        ckpt_path=ckpt_path,
        ext_path=actual_ext,
        prompt_path=prompt_path,
        k=max(0, k),
        eval_mode=eval_mode,
        device="cuda:0",
        llama_model_dir=llama_dir if Path(llama_dir).is_dir() else None,
    )

    prev_cwd = os.getcwd()
    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))
    os.chdir(str(deploy_dir))
    try:
        from dataset.msrvtt.vl_dataloader import make_data_loader  # type: ignore
        from search import beam_search  # type: ignore

        loader_args = make_evcap_loader_args(device="cuda:0", bs=1, max_num_frames=16, num_workers=1)
        test_dataloader, _ = make_data_loader(loader_args, str(assets["test_yaml_16frames"]), None, is_distributed=False, is_train=False)

        shards_dir = out / "shards"
        shard_file = shards_dir / "shard_0000.jsonl"
        done_ids: set[str] = set()
        if shard_resume_enabled and shard_file.exists():
            for ln in shard_file.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    done_ids.add(str(json.loads(ln)["image_name"]))

        with torch.no_grad():
            rows = run_evcap_original_inference_loop(
                dataloader=test_dataloader,
                model=model,
                tokenizer=model.llama_tokenizer,
                beam_search_fn=beam_search,
                rearrange_fn=rearrange,
                device="cuda:0",
                beam_width=5,
                mode="textonly",
                expected_ids=expected_ids,
                already_done_ids=done_ids if shard_resume_enabled else None,
                on_row_fn=(lambda r: append_jsonl_fsync(shard_file, r)) if shard_resume_enabled else None,
                heartbeat_fn=heartbeat_fn,
            )
    finally:
        os.chdir(prev_cwd)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if shard_resume_enabled:
        promo = merge_and_verify_shards(shards_dir, expected_ids=expected_ids, out_pred_path=pred_path, ordered_ids=ordered_ids)
        if not promo["promoted"]:
            raise RuntimeError(f"Shard merge/promotion failed for {task_id}: {promo['reasons']}")
        pred_sha = promo["prediction_sha256"]
    else:
        by_id = {r["image_name"]: r for r in rows}
        ordered_rows = [by_id[q] for q in ordered_ids if q in by_id]
        atomic_write_json(pred_path, ordered_rows, indent=2, sort_keys=False)
        pred_sha = sha256_file(pred_path)

    val = validate_prediction_file(pred_path, expected_ids=expected_ids)
    if not val["valid"]:
        raise RuntimeError(f"Prediction validation failed for {task_id}: {val['reasons']}")

    elapsed_h = (time.monotonic() - t0) / 3600.0
    receipt = {
        "schema": "uarcap_v3.run_receipt.v1",
        "task_id": task_id,
        "generated_utc": utc_now_iso(),
        "inference_config_id": config_id,
        "checkpoint_sha256": ckpt_sha,
        "k": k,
        "ext_path": str(actual_ext),
        "ext_sha256": sha256_file(actual_ext),
        "input_text_fingerprint": fp,
        "prediction_sha256": pred_sha,
        "elapsed_gpu_hours": round(elapsed_h, 5),
        "shard_resume_enabled": bool(shard_resume_enabled),
        "load_audit": load_audit,
        "validation": val,
    }
    atomic_write_json(receipt_path, receipt)
    if registry is not None:
        registry.register(fp, task_id, pred_path, pred_sha)

    ms = ensure_verified_split_metrics(pred_path, metrics_path, refs_by_id, split_id_lists, scorer)
    return {"status": "COMPLETE_VERIFIED", "receipt": receipt, "validation": val, "metrics_splits": ms, "elapsed_h": elapsed_h}


def run_decoupled_fusion_eval_server(
    task_id: str,
    visual_ext_path: str | Path,
    visual_sims_path: str | Path,
    text_ext_path: str | Path,
    out_dir: str | Path,
    k: int,
    dataset_name: str,  # "msrvtt" | "msvd"
    server_paths: Mapping[str, Any],
    expected_ids: set[str],
    ordered_ids: Sequence[str],
    refs_by_id: Mapping[str, Sequence[str]] | None = None,
    split_id_lists: Mapping[str, Sequence[str]] | None = None,
    heartbeat_fn: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run P6 (MSR-VTT Fusion) or P7 (MSVD Authentic top3 Fusion) via verified original prompt5 loop + DecoupledFusionAdapter."""
    import torch
    from einops import rearrange  # type: ignore

    t0 = time.monotonic()
    assets = server_paths["original_assets"]
    if dataset_name == "msvd":
        ckpt_path = Path(assets["msvd_checkpoint"])
        auth = validate_msvd_authentic_config(ckpt_path, trained_budget_k=3, eval_budgets=(1, 3, 5), require_exists=True)
        if not auth["valid"]:
            raise RuntimeError(auth["reason"])
        yaml_path = Path(assets["msvd_test_yaml"])
        config_id = INFERENCE_CONFIG_ID_MSVD_DECOUPLED
        feature_dir = Path(assets["msvd_indomain_feature_dir"]) if ("msvd_orig" in task_id or "indomain" in task_id) else Path(assets["fusion_videoufo_feature_dir"])
    else:
        ckpt_path = Path(assets["fusion_checkpoint"])
        yaml_path = Path(assets["test_yaml_16frames"])
        config_id = INFERENCE_CONFIG_ID_FUSION_DECOUPLED
        feature_dir = Path(assets["fusion_msrvtt_feature_dir"]) if "msrvtt_orig" in task_id else Path(assets["fusion_videoufo_feature_dir"])

    prompt_path = Path(assets["fusion_prompt"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "generated_captions.json"
    receipt_path = out / "RUN_RECEIPT.json"
    metrics_path = out / "METRICS_SPLITS.json"

    ckpt_sha = sha256_file(ckpt_path)
    prompt_sha = sha256_file_lf(prompt_path)
    vis_ext = load_json(visual_ext_path)
    vis_sims = load_json(visual_sims_path)
    txt_ext = load_json(text_ext_path)
    # Fixes G12 (P1): bind visual_sims_sha256 AND feature_dir manifest digest into run fingerprint
    vis_sims_sha = sha256_file(visual_sims_path)
    feat_entries = (
        sorted((p.name, int(p.stat().st_size)) for p in feature_dir.iterdir() if p.is_file())
        if feature_dir.exists()
        else []
    )
    feature_dir_manifest_sha = sha256_json(
        {"feature_dir": str(feature_dir), "n_files": len(feat_entries), "entries": feat_entries}
    )
    fp = canonical_model_text_input_fingerprint(
        ext_payload=txt_ext,
        k=k,
        prompt_sha256=prompt_sha,
        model_config_id=config_id,
        checkpoint_sha256=ckpt_sha,
        sample_ids=ordered_ids,
        model_config_details={
            "dataset": dataset_name,
            "visual_ext_sha256": sha256_file(visual_ext_path),
            "visual_sims_sha256": vis_sims_sha,
            "feature_dir_manifest_sha256": feature_dir_manifest_sha,
            "beam_width": 5,
        },
        code_version=PROTOCOL_VERSION,
    )
    scorer = build_official_pycocoevalcap_scorer(Path(assets["cocoeval_script"]).parent) if split_id_lists else None

    if pred_path.exists() and receipt_path.exists():
        rec = load_json(receipt_path)
        val = validate_prediction_file(
            pred_path, expected_ids=expected_ids, expected_receipt=rec, required_config_id=config_id, required_model_sha=ckpt_sha, required_input_fingerprint=fp
        )
        if val["valid"]:
            ms = ensure_verified_split_metrics(pred_path, metrics_path, refs_by_id, split_id_lists, scorer)
            return {"status": "SKIPPED_VALIDATED", "reused_local_disk": True, "receipt": rec, "validation": val, "metrics_splits": ms, "elapsed_h": 0.0}

    _set_faithful_seeds(42)
    deploy_dir = Path(assets["fusion_deploy_dir"])
    llama_dir, _ = resolve_local_vicuna_model_dir(server_paths, deploy_dir=deploy_dir, require_exists=True)
    model, load_audit = load_fusion_or_msvd_evcap_faithful(
        deploy_dir=deploy_dir,
        dataset_name=dataset_name,
        ckpt_path=ckpt_path,
        visual_ext_path=visual_ext_path,
        visual_sims_path=visual_sims_path,
        video_feature_dir=feature_dir,
        prompt_path=prompt_path,
        k=k,
        visual_topn=k,
        device="cuda:0",
        llama_model_dir=llama_dir,
    )
    DecoupledFusionAdapter(model, visual_ext_map=vis_ext, visual_sims_map=vis_sims, text_ext_map=txt_ext, visual_topn=k, text_topn=k).install()

    prev_cwd = os.getcwd()
    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))
    os.chdir(str(deploy_dir))
    try:
        from dataset.msrvtt.vl_dataloader import make_data_loader  # type: ignore
        from search import beam_search  # type: ignore

        loader_args = make_evcap_loader_args(device="cuda:0", bs=1, max_num_frames=16, num_workers=1)
        test_dataloader, _ = make_data_loader(loader_args, str(yaml_path), None, is_distributed=False, is_train=False)

        with torch.no_grad():
            rows = run_evcap_original_inference_loop(
                dataloader=test_dataloader,
                model=model,
                tokenizer=model.llama_tokenizer,
                beam_search_fn=beam_search,
                rearrange_fn=rearrange,
                device="cuda:0",
                beam_width=5,
                mode="fusion",
                expected_ids=expected_ids,
                heartbeat_fn=heartbeat_fn,
            )
    finally:
        os.chdir(prev_cwd)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    by_id = {r["image_name"]: r for r in rows}
    ordered_rows = [by_id[q] for q in ordered_ids if q in by_id]
    atomic_write_json(pred_path, ordered_rows, indent=2, sort_keys=False)
    val = validate_prediction_file(pred_path, expected_ids=expected_ids)
    if not val["valid"]:
        raise RuntimeError(f"Decoupled fusion validation failed for {task_id}: {val['reasons']}")

    elapsed_h = (time.monotonic() - t0) / 3600.0
    receipt = {
        "schema": "uarcap_v3.fusion_run_receipt.v1",
        "task_id": task_id,
        "dataset": dataset_name,
        "generated_utc": utc_now_iso(),
        "inference_config_id": config_id,
        "checkpoint_sha256": ckpt_sha,
        "input_text_fingerprint": fp,
        "decoupled_visual_branch_enforced": True,
        "k": k,
        "visual_ext_sha256": sha256_file(visual_ext_path),
        "visual_sims_sha256": vis_sims_sha,
        "feature_dir_manifest_sha256": feature_dir_manifest_sha,
        "text_ext_sha256": sha256_file(text_ext_path),
        "prediction_sha256": sha256_file(pred_path),
        "elapsed_gpu_hours": round(elapsed_h, 5),
        "load_audit": load_audit,
        "validation": val,
    }
    atomic_write_json(receipt_path, receipt)
    ms = ensure_verified_split_metrics(pred_path, metrics_path, refs_by_id, split_id_lists, scorer)
    return {"status": "COMPLETE_VERIFIED", "receipt": receipt, "validation": val, "metrics_splits": ms, "elapsed_h": elapsed_h}


def detect_vidhalluc_runner_cli(script_path: str | Path) -> str:
    """Detect whether a VidHalluc runner expects production v3_clean CLI (`--out-dir`/`--conditions`)
    or legacy adapter CLI (`--evidence-arm`/`--output`).
    """
    try:
        txt = Path(script_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "legacy_arm_output"
    if "--out-dir" in txt and "--conditions" in txt:
        return "v3_clean_out_dir_conditions"
    return "legacy_arm_output"


def build_vidhalluc_runner_command(
    py_vlm: str,
    script: Path,
    model_key: str,
    model_path: Path,
    manifest_path: Path,
    evidence_arm: str,
    out_dir: Path,
    pred_out: Path,
    video_dir: Path | None = None,
    ach_mcq_path: Path | None = None,
) -> tuple[list[str], Path]:
    """Construct exact subprocess command and expected output JSONL path for P9 VidHalluc runners."""
    cli_mode = detect_vidhalluc_runner_cli(script)
    if cli_mode == "v3_clean_out_dir_conditions":
        run_subdir = out_dir / f"{model_key}_{evidence_arm}_v3clean_run"
        cmd = [
            str(py_vlm),
            str(script),
            "--model-path", str(model_path),
            "--manifest", str(manifest_path),
            "--out-dir", str(run_subdir),
            "--conditions", f"{evidence_arm}_NEU,{evidence_arm}_NEG",
        ]
        if video_dir is not None and video_dir.exists():
            cmd.extend(["--video-dir", str(video_dir)])
        if ach_mcq_path is not None and ach_mcq_path.exists():
            cmd.extend(["--ach-mcq", str(ach_mcq_path)])
        if model_key == "qwen35_9b":
            # Prevent v3_clean Qwen runner from defaulting to Qwen3.8-27B-FP8 + fp8 quantization.
            cmd.extend(["--model-id", "Qwen/Qwen3.5-9B", "--quantization", ""])
        elif model_key in {"mistral", "mistral24b"}:
            cmd.extend(["--model-id", "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8"])
        return cmd, run_subdir / "predictions.jsonl"

    cmd = [
        str(py_vlm),
        str(script),
        "--model-path", str(model_path),
        "--manifest", str(manifest_path),
        "--evidence-arm", str(evidence_arm),
        "--output", str(pred_out),
    ]
    return cmd, pred_out


def run_vidhalluc_eval_server(
    task_id: str,
    model_key: str,
    evidence_arm: str,
    manifest_path: str | Path,
    out_dir: str | Path,
    server_paths: Mapping[str, Any],
) -> dict[str, Any]:
    """Run P9 VidHalluc ACH-MCQ factuality arm + score against official ground-truth labels (P1-1)."""
    t0 = time.monotonic()
    assets = server_paths["original_assets"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    py_vlm = server_paths["python_bin_modern_vlm"]
    if model_key in {"mistral", "mistral24b"}:
        script = Path(assets["v3_mistral_script"])
        model_path = Path(assets["mistral_model_path"])
    elif model_key == "qwen35_9b":
        script = Path(assets["v3_qwen_script"])
        model_path = Path(assets["qwen35_9b_model_path"])
    else:
        raise ValueError(f"Unsupported P9 model_key: {model_key}")

    gt_path = Path(assets["vidhalluc_ach_mcq_json"])
    if not (script.exists() and model_path.exists() and Path(manifest_path).exists() and gt_path.exists()):
        return {
            "status": "BLOCKED_BY_ASSET",
            "reason": f"Missing P9 VidHalluc asset: script={script.exists()}, model={model_path.exists()}, manifest={Path(manifest_path).exists()}, gt={gt_path.exists()}",
            "elapsed_h": 0.0,
        }

    pred_out = out / f"{model_key}_{evidence_arm}_predictions.jsonl"
    metrics_out = out / "METRICS_VIDHALLUC.json"
    receipt_out = out / "RUN_RECEIPT.json"
    vid_dir_raw = assets.get("vidhalluc_video_dir")
    vid_dir = Path(vid_dir_raw) if vid_dir_raw else None
    cli_mode = detect_vidhalluc_runner_cli(script)
    cmd, actual_pred_path = build_vidhalluc_runner_command(
        py_vlm=str(py_vlm),
        script=script,
        model_key=model_key,
        model_path=model_path,
        manifest_path=Path(manifest_path),
        evidence_arm=str(evidence_arm),
        out_dir=out,
        pred_out=pred_out,
        video_dir=vid_dir,
        ach_mcq_path=gt_path,
    )
    expected_conds = [f"{evidence_arm}_NEU", f"{evidence_arm}_NEG"] if cli_mode == "v3_clean_out_dir_conditions" else None
    gt_loaded = load_json(gt_path)
    gt_n_items = len(gt_loaded.get("items", gt_loaded)) if isinstance(gt_loaded, (dict, list)) else None
    p9_fingerprint = sha256_json(
        {
            "schema": "uarcap_v3.p9_run_fingerprint.v1",
            "model_key": str(model_key),
            "model_path": str(model_path),
            "script_sha256": sha256_file(script),
            "evidence_arm": str(evidence_arm),
            "manifest_sha256": sha256_file(manifest_path),
            "gt_sha256": sha256_file(gt_path),
            "runner_cli_mode": cli_mode,
            "expected_conditions": expected_conds,
            "protocol_version": PROTOCOL_VERSION,
        }
    )

    # Fixes G05 (P0): NEVER reuse existing predictions solely on `pred_out.exists()`.
    # Require an intact RUN_RECEIPT matching full P9 fingerprint + prediction_sha256 + strict GT score check!
    reused_valid = False
    if pred_out.exists() and receipt_out.exists():
        try:
            prev_rec = load_json(receipt_out)
            if (
                prev_rec.get("p9_run_fingerprint") == p9_fingerprint
                and prev_rec.get("prediction_sha256") == sha256_file(pred_out)
            ):
                vh_metrics = score_vidhalluc_predictions(
                    pred_out,
                    gt_path,
                    expected_conditions=expected_conds,
                    expected_n_per_condition=gt_n_items if expected_conds else None,
                )
                atomic_write_json(metrics_out, vh_metrics)
                reused_valid = True
        except Exception:
            reused_valid = False

    if not reused_valid:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not actual_pred_path.exists():
            raise RuntimeError(f"P9 runner failed (rc={proc.returncode}): {proc.stderr[-500:]}")
        if actual_pred_path != pred_out:
            shutil.copy2(actual_pred_path, pred_out)
        # Mandatory real ground-truth accuracy verification (never completes on mere line count!)
        vh_metrics = score_vidhalluc_predictions(
            pred_out,
            gt_path,
            expected_conditions=expected_conds,
            expected_n_per_condition=gt_n_items if expected_conds else None,
        )
        atomic_write_json(metrics_out, vh_metrics)

    elapsed_h = 0.0 if reused_valid else (time.monotonic() - t0) / 3600.0
    receipt = {
        "schema": "uarcap_v3.vidhalluc_run_receipt.v2",
        "task_id": task_id,
        "model_key": model_key,
        "evidence_arm": evidence_arm,
        "runner_cli_mode": cli_mode,
        "p9_run_fingerprint": p9_fingerprint,
        "manifest_sha256": sha256_file(manifest_path),
        "official_gt_sha256": sha256_file(gt_path),
        "reused_local_disk": reused_valid,
        "n_scored": vh_metrics["n_scored"],
        "n_parse_fail": vh_metrics.get("n_parse_fail", 0),
        "overall_accuracy": vh_metrics["overall_accuracy"],
        "prediction_sha256": vh_metrics["prediction_sha256"],
        "elapsed_gpu_hours": round(elapsed_h, 5),
        "cross_task_disclaimer": vh_metrics["cross_task_disclaimer"],
    }
    atomic_write_json(receipt_out, receipt)
    return {
        "status": "SKIPPED_VALIDATED" if reused_valid else "COMPLETE_VERIFIED",
        "reused_local_disk": reused_valid,
        "receipt": receipt,
        "metrics_vidhalluc": vh_metrics,
        "elapsed_h": elapsed_h,
    }
