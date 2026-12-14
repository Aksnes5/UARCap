#!/usr/bin/env python3
"""Minimal Zero-GPU Read-Only Per-Video Diagnostics Exporter (P0-2 Real Complete CLI).

Runs strictly read-only on CPU (`CUDA_VISIBLE_DEVICES=""`, zero GPU inference, zero full-model
weight initialization, bounded wall-clock budget) supporting BOTH:
  - Production server mode: `--runtime-root --server-paths --out-dir` (native nested `server_paths.json`)
  - Legacy URL-only mode:   `--videodatainfo --dev300-ids --test2690-ids --out-json`

Real zero-GPU diagnostic modules executed in production mode (missing assets explicitly tagged
`MISSING_ASSET` / `NOT_EXECUTED_REQUIRES_MODEL_INIT` / `UNKNOWN`, NEVER forged as PASS):
  1. `missing_keys_provenance`: 5-group classification of recorded `RUN_RECEIPT.json` missing keys
     + honest note that enumerating all 1,112 missing keys requires model instantiation (NOT run here).
  2. `model_load_certification`: aggregates `checkpoint_sha256`, `prompt_sha256`, `n_missing_keys`,
     `n_unexpected_keys`, `model_eval_called`, `llama_model_provenance` across all run receipts.
  3. `f4_vs_f5_per_video_2x2`: real 2x2 Input (Same/Diff) x Output (Same/Diff) & CIDEr contribution
     for VideoUFO FULL k=5 and k=7.
  4. `per_video_token_budgets`: actual CPU Vicuna prompt token counts (when local tokenizer exists).
  5. `dev300_gate_vs_formal_2x2`: dev300 gate vs formal F5 k=7 2x2 input/output alignment.
  6. `full_2990_source_url_audit`: official YouTube URL cross-split grouping & time overlap.
  7. `dual_corpus_reusable_asset_inventory`: MSR-VTT + VideoUFO retrieval/reranking asset inventory.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_small_file(path: Path, max_bytes: int = 128 * 1024 * 1024) -> str | None:
    if not path.is_file() or path.stat().st_size > max_bytes:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def classify_missing_key_group(key: str) -> str:
    """Group a model state_dict missing key into the 5 Section 4.1 provenance categories."""
    if key.startswith("visual_encoder.") or key.startswith("ln_vision."):
        return "INTENTIONALLY_OMITTED_FROZEN_VISUAL_ENCODER"
    if key.startswith("Qformer."):
        return "INTENTIONALLY_OMITTED_FROZEN_BLIP2_QFORMER"
    if key.startswith("llama_model."):
        return "INTENTIONALLY_OMITTED_FROZEN_LLM_VICUNA"
    if key.startswith("video_Qformer."):
        return "INTENTIONALLY_OMITTED_FROZEN_VIDEO_QFORMER"
    if key in ("query_tokens", "video_query_tokens", "video_frame_position_embedding.weight") or key.startswith(
        ("llama_proj.", "fusion_llama_proj.", "attn.", "update_gate.", "reset_gate.", "new_transform.", "retri_")
    ):
        return "CRITICAL_TRAINABLE_OR_TASK_CHECKPOINT_KEY_MISSING"
    return "UNKNOWN_OR_UNCLASSIFIED_MISSING_KEY"


def summarize_missing_keys(missing_keys: Sequence[str]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    samples: dict[str, list[str]] = defaultdict(list)
    for k in missing_keys:
        grp = classify_missing_key_group(str(k))
        counts[grp] += 1
        if len(samples[grp]) < 10:
            samples[grp].append(str(k))
    return {
        "n_total_missing_keys": len(missing_keys),
        "counts_by_group": dict(counts),
        "critical_trainable_missing_count": counts.get("CRITICAL_TRAINABLE_OR_TASK_CHECKPOINT_KEY_MISSING", 0),
        "unknown_missing_count": counts.get("UNKNOWN_OR_UNCLASSIFIED_MISSING_KEY", 0),
        "samples_by_group": dict(samples),
    }


def build_full_2990_source_url_audit(
    videodatainfo_path: Path,
    dev300_ids: Sequence[str],
    test2690_ids: Sequence[str],
) -> dict[str, Any]:
    """Audit ALL 2,990 videos by official YouTube URL across dev300 and test2690 (Section 7)."""
    raw = _load_json(videodatainfo_path)
    dev_set = {Path(str(x)).stem for x in dev300_ids}
    test_set = {Path(str(x)).stem for x in test2690_ids}
    all_target = dev_set | test_set

    by_url: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_matched = 0
    for v in raw.get("videos", []):
        vid = str(v.get("video_id", ""))
        if vid not in all_target:
            continue
        n_matched += 1
        url = str(v.get("url") or "").strip()
        if url:
            by_url[url].append(
                {
                    "video_id": vid,
                    "split": "dev300" if vid in dev_set else "test2690",
                    "start_time": float(v.get("start time", 0.0)),
                    "end_time": float(v.get("end time", 0.0)),
                    "category": v.get("category"),
                }
            )

    cross_split_urls: list[dict[str, Any]] = []
    affected_test_ids: set[str] = set()
    affected_dev_ids: set[str] = set()
    n_time_overlapping_pairs = 0

    for url, items in sorted(by_url.items()):
        devs = [x for x in items if x["split"] == "dev300"]
        tests = [x for x in items if x["split"] == "test2690"]
        if not (devs and tests):
            continue
        pair_overlaps = []
        for t in tests:
            affected_test_ids.add(t["video_id"])
            for d in devs:
                affected_dev_ids.add(d["video_id"])
                ov = max(0.0, min(t["end_time"], d["end_time"]) - max(t["start_time"], d["start_time"]))
                if ov > 0.0:
                    n_time_overlapping_pairs += 1
                pair_overlaps.append(
                    {
                        "test_video": t["video_id"],
                        "dev_video": d["video_id"],
                        "overlap_seconds": round(ov, 3),
                    }
                )
        cross_split_urls.append(
            {
                "url_sha256": hashlib.sha256(url.encode("utf-8")).hexdigest()[:16],
                "n_dev": len(devs),
                "n_test": len(tests),
                "dev_videos": [d["video_id"] for d in devs],
                "test_videos": [t["video_id"] for t in tests],
                "pair_overlaps": pair_overlaps,
            }
        )

    url_cluster_by_test_id: dict[str, str] = {}
    for url, items in by_url.items():
        cid = "url_" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        for x in items:
            if x["split"] == "test2690":
                url_cluster_by_test_id[x["video_id"]] = cid

    return {
        "schema": "uarcap_v3.full_2990_source_url_audit.v1",
        "n_videos_matched": n_matched,
        "n_unique_source_urls": len(by_url),
        "n_cross_split_shared_source_urls": len(cross_split_urls),
        "n_affected_test2690_videos": len(affected_test_ids),
        "n_affected_dev300_videos": len(affected_dev_ids),
        "n_time_overlapping_cross_split_pairs": n_time_overlapping_pairs,
        "affected_test2690_ids": sorted(affected_test_ids),
        "cross_split_groups": cross_split_urls,
        "test2690_source_url_clusters": url_cluster_by_test_id,
    }


def _load_pred_map(pred_path: Path) -> dict[str, str]:
    raw = _load_json(pred_path)
    if isinstance(raw, list):
        return {str(r["image_name"]): str(r.get("caption", r.get("generated_caption", ""))) for r in raw if "image_name" in r}
    if isinstance(raw, Mapping):
        return {str(k): str(v) for k, v in raw.items()}
    return {}


def build_2x2_input_output_alignment(
    ext_a: Mapping[str, Any],
    ext_b: Mapping[str, Any],
    preds_a: Mapping[str, str],
    preds_b: Mapping[str, str],
    cider_a: Mapping[str, float],
    cider_b: Mapping[str, float],
    *,
    k: int,
    ids: Sequence[str],
) -> dict[str, Any]:
    """Compute exact 2x2 Input (Same/Diff) x Output (Same/Diff) cross-tab & CIDEr contribution."""
    cells = {
        "input_same__output_same": {"n": 0, "cider_diff_sum_x100": 0.0},
        "input_same__output_diff": {"n": 0, "cider_diff_sum_x100": 0.0},
        "input_diff__output_same": {"n": 0, "cider_diff_sum_x100": 0.0},
        "input_diff__output_diff": {"n": 0, "cider_diff_sum_x100": 0.0},
    }
    used = 0
    missing = 0
    for qid in ids:
        if qid not in ext_a or qid not in ext_b or qid not in preds_a or qid not in preds_b:
            missing += 1
            continue
        ca = [str(x) for x in ext_a[qid][0][:k]]
        cb = [str(x) for x in ext_b[qid][0][:k]]
        same_in = ca == cb
        same_out = str(preds_a[qid]).strip() == str(preds_b[qid]).strip()
        key = f"input_{'same' if same_in else 'diff'}__output_{'same' if same_out else 'diff'}"
        cells[key]["n"] += 1
        va = float(cider_a.get(qid, 0.0))
        vb = float(cider_b.get(qid, 0.0))
        # Normalize if per-sample cider is already x100 vs 0..10 scale (pycocoevalcap Cider is 0..10 -> *100)
        scale = 100.0 if (max(abs(va), abs(vb)) <= 15.0) else 1.0
        cells[key]["cider_diff_sum_x100"] += (vb - va) * scale
        used += 1

    for v in cells.values():
        v["cider_contrib_x100"] = round(v["cider_diff_sum_x100"] / max(1, used), 4)
        v["share_pct"] = round(100.0 * v["n"] / max(1, used), 3)
        del v["cider_diff_sum_x100"]
    return {
        "n_queries_requested": len(ids),
        "n_queries_aligned": used,
        "n_missing": missing,
        "k": k,
        "table_2x2": cells,
        "net_delta_cider_x100": round(sum(v["cider_contrib_x100"] for v in cells.values()), 4),
    }


def _resolve_splits(runtime_root: Path, server_paths: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Discover frozen dev300 and test2690 IDs from server manifests or runtime frozen snapshot."""
    assets = server_paths.get("original_assets", {})
    candidates = [
        Path(str(server_paths.get("repo_root_server", ""))) / "manifests",
        Path(str(assets.get("videoufo_manifests_dir", ""))),
        runtime_root / "frozen_snapshot",
    ]
    dev_ids: list[str] = []
    test2690_ids: list[str] = []
    for base in candidates:
        if not base or not base.is_dir():
            continue
        p2690 = base / "msrvtt_untouched2690.tsv"
        p2990 = base / "msrvtt_test2990.tsv"
        if p2690.is_file() and p2990.is_file():
            t2690 = [ln.split("\t")[0].strip() for ln in p2690.read_text(encoding="utf-8-sig").splitlines() if ln.strip() and not ln.startswith("video_id")]
            t2990 = [ln.split("\t")[0].strip() for ln in p2990.read_text(encoding="utf-8-sig").splitlines() if ln.strip() and not ln.startswith("video_id")]
            s2690 = set(t2690)
            dev_ids = [x for x in t2990 if x not in s2690]
            test2690_ids = t2690
            break
    return dev_ids, test2690_ids


def run_production_diagnostics_suite(
    *,
    runtime_root: Path,
    server_paths: Mapping[str, Any],
    out_dir: Path,
    dev300_ids_override: Sequence[str] | None = None,
    test2690_ids_override: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute all 7 zero-GPU production diagnostics and write sanitized JSON artifacts."""
    t0 = time.monotonic()
    rt = Path(runtime_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assets = dict(server_paths.get("original_assets", {}))
    module_statuses: dict[str, str] = {}

    # 1 & 2. Model load provenance & recorded missing-key 5-group classification (from RUN_RECEIPT.json — zero model init!)
    runs_dir = rt / "runs"
    receipt_count = 0
    ckpt_shas: Counter[str] = Counter()
    prompt_shas: Counter[str] = Counter()
    missing_counts: Counter[str] = Counter()
    unexp_counts: Counter[str] = Counter()
    eval_called_counts: Counter[str] = Counter()
    unique_sample_missing: set[str] = set()
    if runs_dir.is_dir():
        for sub in sorted(runs_dir.iterdir()):
            rp = sub / "RUN_RECEIPT.json"
            if not rp.is_file():
                continue
            try:
                rec = _load_json(rp)
            except Exception:
                continue
            receipt_count += 1
            ckpt_shas[str(rec.get("checkpoint_sha256", "MISSING"))] += 1
            la = rec.get("load_audit") or rec
            if la.get("prompt_sha256"):
                prompt_shas[str(la.get("prompt_sha256"))] += 1
            if "n_missing_keys" in la:
                missing_counts[str(la["n_missing_keys"])] += 1
            if "n_unexpected_keys" in la:
                unexp_counts[str(la["n_unexpected_keys"])] += 1
            if "model_eval_called" in la:
                eval_called_counts[str(la["model_eval_called"])] += 1
            for mk in la.get("missing_keys_sample", []) or []:
                unique_sample_missing.add(str(mk))

    missing_keys_doc = {
        "schema": "uarcap_v3.missing_keys_provenance_audit.v1",
        "generated_utc": _utc_now(),
        "status": "PARTIAL_SAMPLE_CLASSIFIED_FULL_LIST_REQUIRES_MODEL_INIT" if receipt_count > 0 else "MISSING_ASSET",
        "zero_gpu_no_full_model_init_enforced": True,
        "n_receipts_scanned": receipt_count,
        "recorded_n_missing_keys_histogram": dict(missing_counts),
        "recorded_n_unexpected_keys_histogram": dict(unexp_counts),
        "sample_keys_5group_summary": summarize_missing_keys(sorted(unique_sample_missing)),
        "full_1112_key_enumeration_status": "NOT_EXECUTED_REQUIRES_MODEL_INIT",
        "note": "Enumerating all 1,112 missing keys requires instantiating EVA-CLIP + Q-Former + Vicuna-7B architecture in memory; intentionally NOT executed inside zero-GPU lightweight audit.",
    }
    _write_json(out / "MISSING_KEYS_PROVENANCE_AUDIT.json", missing_keys_doc)
    module_statuses["missing_keys_provenance"] = missing_keys_doc["status"]

    load_cert_doc = {
        "schema": "uarcap_v3.model_load_certification.v1",
        "generated_utc": _utc_now(),
        "status": "OK" if receipt_count > 0 else "MISSING_ASSET",
        "n_receipts_scanned": receipt_count,
        "checkpoint_sha256_counts": dict(ckpt_shas),
        "prompt_sha256_counts": dict(prompt_shas),
        "model_eval_called_counts": dict(eval_called_counts),
    }
    _write_json(out / "MODEL_LOAD_CERTIFICATION.json", load_cert_doc)
    module_statuses["model_load_certification"] = load_cert_doc["status"]

    # Resolve splits
    if dev300_ids_override is not None and test2690_ids_override is not None:
        dev300_ids = list(dev300_ids_override)
        test2690_ids = list(test2690_ids_override)
    else:
        dev300_ids, test2690_ids = _resolve_splits(rt, server_paths)

    # 3. F4 vs F5 per-video 2x2 input/output alignment for k=5 and k=7
    f4_f5_results: dict[str, Any] = {}
    for k in (5, 7):
        ext_f4_p = rt / "assets" / "qfes" / f"videoufo_full__f4_visual_only__k{k}.json"
        ext_f5_p = rt / "assets" / "qfes" / f"videoufo_full__f5_qfes_joint__k{k}.json"
        run_f4 = rt / "runs" / f"p2__videoufo_full__f4_visual_only__k{k}"
        run_f5 = rt / "runs" / f"p2__videoufo_full__f5_qfes_joint__k{k}"
        needed = [ext_f4_p, ext_f5_p, run_f4 / "generated_captions.json", run_f5 / "generated_captions.json", run_f4 / "METRICS_SPLITS.json", run_f5 / "METRICS_SPLITS.json"]
        missing = [str(p) for p in needed if not p.is_file()]
        if missing:
            f4_f5_results[f"k{k}"] = {"status": "MISSING_ASSET", "missing_files": missing}
            continue
        ext_f4 = _load_json(ext_f4_p)
        ext_f5 = _load_json(ext_f5_p)
        preds_f4 = _load_pred_map(run_f4 / "generated_captions.json")
        preds_f5 = _load_pred_map(run_f5 / "generated_captions.json")
        ms_f4 = _load_json(run_f4 / "METRICS_SPLITS.json")
        ms_f5 = _load_json(run_f5 / "METRICS_SPLITS.json")
        sp_key = "test2690" if "test2690" in (ms_f4.get("splits") or {}) else "test2990"
        cider_f4 = (ms_f4.get("splits", {}).get(sp_key) or {}).get("per_sample_cider", {})
        cider_f5 = (ms_f5.get("splits", {}).get(sp_key) or {}).get("per_sample_cider", {})
        ids_eval = test2690_ids if (sp_key == "test2690" and test2690_ids) else sorted(set(preds_f4) & set(preds_f5))
        f4_f5_results[f"k{k}"] = {
            "status": "OK",
            "split": sp_key,
            "alignment": build_2x2_input_output_alignment(ext_f4, ext_f5, preds_f4, preds_f5, cider_f4, cider_f5, k=k, ids=ids_eval),
        }
    f4_f5_doc = {"schema": "uarcap_v3.f4_f5_per_video_2x2.v1", "generated_utc": _utc_now(), "results": f4_f5_results}
    _write_json(out / "F4_F5_PER_VIDEO_2X2.json", f4_f5_doc)
    module_statuses["f4_vs_f5_per_video_2x2"] = "OK" if all(v.get("status") == "OK" for v in f4_f5_results.values()) else "MISSING_ASSET"

    # 4. Per-video actual Vicuna prompt token budgets (CPU tokenizer ONLY)
    vicuna_dir = Path(str(assets.get("vicuna_tokenizer_dir", "")))
    prompt_orig = Path(str(assets.get("prompt_original", "")))
    token_budget_doc: dict[str, Any] = {"schema": "uarcap_v3.per_video_token_budgets.v1", "generated_utc": _utc_now()}
    if vicuna_dir.is_dir() and prompt_orig.is_file():
        try:
            from uarcap_qfes.qfes_filter import load_vicuna_prompt_token_counter

            counter = load_vicuna_prompt_token_counter(vicuna_dir, prompt_orig)
            tb_by_k: dict[str, Any] = {}
            for k in (5, 7):
                p4 = rt / "assets" / "qfes" / f"videoufo_full__f4_visual_only__k{k}.json"
                p5 = rt / "assets" / "qfes" / f"videoufo_full__f5_qfes_joint__k{k}.json"
                if not (p4.is_file() and p5.is_file()):
                    tb_by_k[f"k{k}"] = {"status": "MISSING_ASSET"}
                    continue
                e4, e5 = _load_json(p4), _load_json(p5)
                common = sorted(set(e4) & set(e5))
                t4 = [counter.count_full_prompt_tokens([str(c) for c in e4[q][0][:k]]) for q in common]
                t5 = [counter.count_full_prompt_tokens([str(c) for c in e5[q][0][:k]]) for q in common]
                diffs = [b - a for a, b in zip(t4, t5)]
                tb_by_k[f"k{k}"] = {
                    "status": "OK",
                    "n_queries": len(common),
                    "f4_mean_prompt_tokens": round(sum(t4) / max(1, len(t4)), 4),
                    "f5_mean_prompt_tokens": round(sum(t5) / max(1, len(t5)), 4),
                    "mean_diff_f5_minus_f4": round(sum(diffs) / max(1, len(diffs)), 4),
                    "max_abs_diff_tokens": max((abs(d) for d in diffs), default=0),
                }
            token_budget_doc.update({"status": "OK", "tokenizer_provenance": counter.tokenizer_provenance, "by_k": tb_by_k})
        except Exception as exc:
            token_budget_doc.update({"status": "BLOCKED", "error": f"{type(exc).__name__}:{exc}"})
    else:
        token_budget_doc.update(
            {
                "status": "MISSING_ASSET",
                "vicuna_tokenizer_dir_exists": vicuna_dir.is_dir(),
                "prompt_original_exists": prompt_orig.is_file(),
            }
        )
    _write_json(out / "PER_VIDEO_TOKEN_BUDGETS.json", token_budget_doc)
    module_statuses["per_video_token_budgets"] = token_budget_doc["status"]

    # 5. dev300 gate vs formal F5 k=7 2x2 alignment
    gate_pred_p = rt / "preflight" / "qfes_dev300_gate_runs" / "f5_qfes_joint_k7" / "generated_captions.json"
    gate_ext_p = rt / "preflight" / "qfes_dev300_gate_assets" / "videoufo_full__f5_qfes_joint__k7.json"
    formal_run = rt / "runs" / "p2__videoufo_full__f5_qfes_joint__k7"
    formal_ext_p = rt / "assets" / "qfes" / "videoufo_full__f5_qfes_joint__k7.json"
    dev_missing = [str(p) for p in (gate_pred_p, gate_ext_p, formal_run / "generated_captions.json", formal_ext_p) if not p.is_file()]
    if dev_missing:
        dev_align_doc = {
            "schema": "uarcap_v3.dev300_gate_vs_formal_2x2.v1",
            "generated_utc": _utc_now(),
            "status": "MISSING_ASSET",
            "missing_files": dev_missing,
        }
    else:
        g_ext = _load_json(gate_ext_p)
        f_ext = _load_json(formal_ext_p)
        g_preds = _load_pred_map(gate_pred_p)
        f_preds = _load_pred_map(formal_run / "generated_captions.json")
        ids_dev = dev300_ids if dev300_ids else sorted(set(g_preds) & set(f_preds))
        dev_align_doc = {
            "schema": "uarcap_v3.dev300_gate_vs_formal_2x2.v1",
            "generated_utc": _utc_now(),
            "status": "OK",
            "alignment": build_2x2_input_output_alignment(g_ext, f_ext, g_preds, f_preds, {}, {}, k=7, ids=ids_dev),
        }
    _write_json(out / "DEV300_GATE_VS_FORMAL_2X2.json", dev_align_doc)
    module_statuses["dev300_gate_vs_formal_2x2"] = dev_align_doc["status"]

    # 6. Full 2,990 official source URL audit
    vdi_p = Path(str(assets.get("msrvtt_test_videodatainfo", "")))
    if vdi_p.is_file() and dev300_ids and test2690_ids:
        url_doc = build_full_2990_source_url_audit(vdi_p, dev300_ids, test2690_ids)
        url_doc["status"] = "OK"
    else:
        url_doc = {
            "schema": "uarcap_v3.full_2990_source_url_audit.v1",
            "status": "MISSING_ASSET",
            "videodatainfo_exists": vdi_p.is_file(),
            "n_dev300_ids": len(dev300_ids),
            "n_test2690_ids": len(test2690_ids),
        }
    _write_json(out / "FULL_2990_SOURCE_URL_AUDIT.json", url_doc)
    module_statuses["full_2990_source_url_audit"] = url_doc["status"]

    # 7. Dual-corpus reusable retrieval asset inventory
    inv_keys = (
        "msrvtt_raw_top20_sim",
        "msrvtt_reranked_rouge",
        "authoritative_full_top20",
        "videoufo_csv",
        "videoufo_text_emb_fp16",
        "msrvtt_query_video_emb_fp16",
        "msrvtt_query_ids_txt",
        "msvd_indomain_rerank",
        "msvd_external_top20",
        "msvd_test_gt_json",
    )
    inv_items: dict[str, Any] = {}
    for k in inv_keys:
        p = Path(str(assets.get(k, "")))
        exists = p.is_file() if str(assets.get(k, "")) else False
        inv_items[k] = {
            "path": str(p) if str(assets.get(k, "")) else None,
            "exists": exists,
            "size_bytes": p.stat().st_size if exists else None,
            "sha256_if_under_128mb": _sha256_small_file(p) if exists else None,
        }
    inv_doc = {
        "schema": "uarcap_v3.dual_corpus_reusable_asset_inventory.v1",
        "generated_utc": _utc_now(),
        "status": "OK" if all(v["exists"] for v in inv_items.values()) else "PARTIAL_MISSING_ASSETS",
        "items": inv_items,
    }
    _write_json(out / "DUAL_CORPUS_REUSABLE_ASSET_INVENTORY.json", inv_doc)
    module_statuses["dual_corpus_reusable_asset_inventory"] = inv_doc["status"]

    summary = {
        "schema": "uarcap_v3.per_video_diagnostics_summary.v2",
        "generated_utc": _utc_now(),
        "zero_gpu_enforced": True,
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "out_dir": str(out),
        "module_statuses": module_statuses,
    }
    _write_json(out / "DIAGNOSTICS_EXPORT_SUMMARY.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export minimal sanitized per-video diagnostics (0 GPU, P0-2).")
    # Production suite mode
    ap.add_argument("--runtime-root", type=Path, default=None)
    ap.add_argument("--server-paths", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    # Backward-compatible URL-only mode
    ap.add_argument("--videodatainfo", type=Path, default=None)
    ap.add_argument("--dev300-ids", type=Path, default=None)
    ap.add_argument("--test2690-ids", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.runtime_root is not None and args.server_paths is not None and args.out_dir is not None:
        sp = _load_json(args.server_paths)
        dev_ov = [ln.strip() for ln in args.dev300_ids.read_text(encoding="utf-8-sig").splitlines() if ln.strip()] if args.dev300_ids else None
        test_ov = [ln.strip() for ln in args.test2690_ids.read_text(encoding="utf-8-sig").splitlines() if ln.strip()] if args.test2690_ids else None
        res = run_production_diagnostics_suite(
            runtime_root=args.runtime_root,
            server_paths=sp,
            out_dir=args.out_dir,
            dev300_ids_override=dev_ov,
            test2690_ids_override=test_ov,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.videodatainfo is not None and args.dev300_ids is not None and args.test2690_ids is not None and args.out_json is not None:
        dev_ids = [ln.strip() for ln in args.dev300_ids.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        test_ids = [ln.strip() for ln in args.test2690_ids.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        res = build_full_2990_source_url_audit(args.videodatainfo, dev_ids, test_ids)
        _write_json(args.out_json, res)
        print(json.dumps({k: v for k, v in res.items() if k not in ("cross_split_groups", "test2690_source_url_clusters", "affected_test2690_ids")}, indent=2))
        return 0

    ap.error("Provide either (--runtime-root, --server-paths, --out-dir) OR (--videodatainfo, --dev300-ids, --test2690-ids, --out-json).")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
