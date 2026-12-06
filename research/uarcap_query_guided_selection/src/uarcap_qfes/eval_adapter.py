"""Execution, Sharding, Split Re-Scoring, and Server Model Inference Adapters (V3.0).

Covers:
- Text-only EVCap faithful adapter (`textonly_orig_v2_faithful`, preserving exact baseline parity
  while logging all `load_state_dict(strict=False)` missing/unexpected keys and supporting isolated
  30-video `textonly_evalmode_audit` verification).
- Safe `k=0` zero-text control using `prompt_evcap_msrvtt_k0_notext.txt`.
- P6 Full Visual+Text Fusion adapter wrapped with `DecoupledFusionAdapter` + 10-video visual tensor
  invariance check (`max_abs_diff == 0.0`).
- P7 Authentic MSVD `top3` adapter enforcing `validate_msvd_authentic_config` (forbidding MSR-VTT
  checkpoint substitution).
- P9 VidHalluc ACH-MCQ representative VLM adapter (Mistral-24B & Qwen3.5-9B).
- Real server prompt-conditioned X-CLIP local span scorer (`ServerXClipSpanScorer`).
- 30-video shard-invariance gate (`run_shard_invariance_check`) and atomic verified shard promotion
  (`merge_and_verify_shards`), ensuring corrupt/incomplete shards are NEVER promoted to formal results.
- Split-aware re-scoring (`test2990`, `dev300`, `test2690`) tagging official `pycocoevalcap` vs
  local CPU deterministic fallback scorer transparently.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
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
    utc_now_iso,
)
from .constants import (
    INFERENCE_CONFIG_ID_EVALMODE_AUDIT,
    INFERENCE_CONFIG_ID_FAITHFUL,
    INFERENCE_CONFIG_ID_FUSION_DECOUPLED,
    INFERENCE_CONFIG_ID_MSVD_DECOUPLED,
)
from .fusion_and_cross_dataset import DecoupledFusionAdapter, validate_msvd_authentic_config
from .reranking import rouge_l_sentence_f1_historical_d


# ---------------------------------------------------------------------------
# Shard Verification, Promotion, and Invariance Gate
# ---------------------------------------------------------------------------

def run_shard_invariance_check(
    uninterrupted_rows: Sequence[Mapping[str, Any]],
    resumed_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assert 30/30 exact string match between uninterrupted decoding and mid-run resumed shard decoding."""
    map_u = {str(r["image_name"]): str(r["prediction"]) for r in uninterrupted_rows}
    map_r = {str(r["image_name"]): str(r["prediction"]) for r in resumed_rows}
    all_ids = sorted(set(map_u) | set(map_r))
    mismatches: list[dict[str, Any]] = []
    matched = 0
    for img in all_ids:
        pu = map_u.get(img)
        pr = map_r.get(img)
        if pu is not None and pr is not None and pu == pr:
            matched += 1
        else:
            mismatches.append({"image_name": img, "uninterrupted": pu, "resumed": pr})
    passed = len(all_ids) > 0 and len(mismatches) == 0 and len(map_u) == len(map_r)
    return {
        "passed": passed,
        "n_total": len(all_ids),
        "n_matched": matched,
        "n_mismatched": len(mismatches),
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

    records: dict[str, str] = {}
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
                if records[img] != pred:
                    reasons.append(f"CONFLICTING_DUPLICATE_PRED:{img}")
                continue
            records[img] = pred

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
    final_rows = [{"image_name": img, "prediction": records[img]} for img in id_order if img in records]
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
# Split-Aware Re-Scoring (Official pycocoevalcap on Server + Local CPU Proxy)
# ---------------------------------------------------------------------------

def _local_cpu_proxy_scores(
    preds_by_id: Mapping[str, str],
    refs_by_id: Mapping[str, Sequence[str]],
    query_ids: Sequence[str],
) -> dict[str, Any]:
    """Deterministic lightweight CPU scorer ONLY for Windows unit/dry-run testing.

    Strictly tagged `evaluator='local_cpu_proxy_not_official_cider'` so it can NEVER be
    confused with official server `pycocoevalcap` CIDEr / BLEU / METEOR / ROUGE_L / SPICE.
    """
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
        per_sample_cider[q] = float(np.mean(ov_scores)) * 1.25  # scaled roughly to [0, 1.25] proxy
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


def rescore_predictions_by_splits(
    pred_path: str | Path,
    refs_by_id: Mapping[str, Sequence[str]],
    split_id_lists: Mapping[str, Sequence[str]],
    official_scorer_fn: Callable[[Mapping[str, str], Mapping[str, Sequence[str]], Sequence[str]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute split-separated metrics (test2990, dev300, test2690) from a single verified prediction file."""
    rows = load_json(pred_path)
    preds_by_id = {str(r["image_name"]): str(r["prediction"]) for r in rows}
    scorer = official_scorer_fn if official_scorer_fn is not None else _local_cpu_proxy_scores

    splits_out: dict[str, Any] = {}
    for split_name, qids in split_id_lists.items():
        splits_out[split_name] = scorer(preds_by_id, refs_by_id, qids)

    return {
        "schema": "uarcap_v3.split_metrics.v1",
        "generated_utc": utc_now_iso(),
        "prediction_path": str(pred_path),
        "prediction_sha256": sha256_file(pred_path),
        "splits": splits_out,
    }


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
        tok = PTBTokenizer()
        gts_tok = tok.tokenize(gts)
        res_tok = tok.tokenize(res)

        out: dict[str, Any] = {"evaluator": "official_pycocoevalcap", "n_queries": len(res_tok)}
        ordered_q = sorted(res_tok.keys())

        bleu_score, _ = Bleu(4).compute_score(gts_tok, res_tok)
        for idx, bname in enumerate(("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4")):
            out[bname] = round(float(bleu_score[idx]), 6)

        cider_score, cider_per = Cider().compute_score(gts_tok, res_tok)
        out["CIDEr"] = round(float(cider_score), 6)
        out["CIDEr_x100"] = round(float(cider_score) * 100.0, 4)
        out["per_sample_cider"] = {q: float(v) for q, v in zip(ordered_q, cider_per)}

        rouge_score, rouge_per = Rouge().compute_score(gts_tok, res_tok)
        out["ROUGE_L"] = round(float(rouge_score), 6)
        out["per_sample_rouge_l"] = {q: float(v) for q, v in zip(ordered_q, rouge_per)}

        try:
            meteor_score, meteor_per = Meteor().compute_score(gts_tok, res_tok)
            out["METEOR"] = round(float(meteor_score), 6)
            out["per_sample_meteor"] = {q: float(v) for q, v in zip(ordered_q, meteor_per)}
        except Exception as exc:
            out["METEOR_error"] = str(exc)

        return out

    return _score


# ---------------------------------------------------------------------------
# Server Prompt-Conditioned X-CLIP Local Span Scorer (P2 / P3 / P7 / P9)
# ---------------------------------------------------------------------------

class ServerXClipSpanScorer:
    """Prompt-conditioned X-CLIP local span relevance scorer running on Ubuntu GPU.

    Uses the exact same X-CLIP checkpoint (`k600_16_16.pth`) and query-video prompt generator
    (`model.prompts_generator`) used for retrieval, ensuring visual span scoring shares the
    same embedding geometry without introducing an undocumented external VLM.
    """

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
        self.key_to_idx: dict[str, int] = {}
        for i, qid in enumerate(qids):
            self.key_to_idx[qid] = i
            if key_prefix or key_suffix:
                self.key_to_idx[f"{key_prefix}{qid}{key_suffix}"] = i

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

            self._clip_tokenize = clip.tokenize
            sd = torch.load(str(xclip_ckpt), map_location="cpu")["model"]
            self.model = xclip.build_model(
                sd, T=16, droppath=0.0, use_checkpoint=False, logger=_NullLog(),
                prompts_alpha=0.1, prompts_layers=2, use_cache=True, mit_layers=1, text_batch_size=0,
            ).to(device).eval()
        finally:
            os.chdir(prev)

    def _encode_texts_cached(self, texts: Sequence[str], batch_size: int = 256) -> Any:
        import torch

        missing = [t for t in texts if t not in self._text_cache]
        if missing:
            for st in range(0, len(missing), batch_size):
                chunk = missing[st : st + batch_size]
                toks = self._clip_tokenize(chunk, truncate=True).to(self.device)
                with torch.no_grad(), torch.cuda.amp.autocast():
                    emb = self.model.encode_text(toks)
                for txt, vec in zip(chunk, emb):
                    self._text_cache[txt] = vec.detach().half()
        return torch.stack([self._text_cache[t] for t in texts], dim=0)

    def make_query_scorer(self, query_key: str) -> Callable[[Sequence[str]], list[float]]:
        import torch
        import torch.nn.functional as F

        if query_key not in self.key_to_idx:
            raise KeyError(f"Query key not found in X-CLIP query bank: {query_key}")
        qi = self.key_to_idx[query_key]
        qv = self.Q[qi : qi + 1]  # [1, D]
        img = self.QI[qi : qi + 1]  # [1, P, D]

        def _score_texts(texts: Sequence[str]) -> list[float]:
            if not texts:
                return []
            xc = self._encode_texts_cached(texts).unsqueeze(0)  # [1, M, D]
            with torch.no_grad(), torch.cuda.amp.autocast():
                tf = xc + self.model.prompts_generator(xc, img)
                sc = torch.bmm(qv.unsqueeze(1), F.normalize(tf.float(), dim=2).transpose(1, 2)).squeeze(0).squeeze(0)
            return [float(x) for x in sc.float().cpu().tolist()]

        return _score_texts


# ---------------------------------------------------------------------------
# Server EVCap Text-Only / Decoupled Fusion / MSVD / VidHalluc Execution Adapters
# ---------------------------------------------------------------------------

def _build_faithful_model_and_loader(
    deploy_dir: str | Path,
    model_module_name: str,
    ckpt_path: str | Path,
    ext_path: str | Path,
    prompt_path: str | Path,
    k: int,
    eval_mode: bool,
    extra_model_kwargs: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load read-only server EVCap model, explicitly logging missing/unexpected state dict keys."""
    import importlib
    import torch

    dpath = str(Path(deploy_dir))
    if dpath not in sys.path:
        sys.path.insert(0, dpath)

    mod = importlib.import_module(model_module_name)
    EVCapCls = getattr(mod, "EVCap")

    kwargs: dict[str, Any] = {
        "ext_path": str(ext_path),
        "prompt_path": str(prompt_path),
        "topn": int(k),
    }
    if extra_model_kwargs:
        kwargs.update(extra_model_kwargs)

    model = EVCapCls(**kwargs)
    state = torch.load(str(ckpt_path), map_location="cpu")
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    load_res = model.load_state_dict(sd, strict=False)
    missing_keys = list(getattr(load_res, "missing_keys", []))
    unexpected_keys = list(getattr(load_res, "unexpected_keys", []))
    model = model.cuda()
    if eval_mode:
        model.eval()

    load_audit = {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "prompt_path": str(prompt_path),
        "prompt_sha256": sha256_file_lf(prompt_path),
        "model_eval_called": bool(eval_mode),
        "n_missing_keys": len(missing_keys),
        "n_unexpected_keys": len(unexpected_keys),
        "missing_keys_sample": missing_keys[:20],
        "unexpected_keys_sample": unexpected_keys[:20],
    }
    return model, load_audit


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
) -> dict[str, Any]:
    """Run formal Text-only EVCap inference on Ubuntu GPU with fingerprint dedup, audit receipts, and split scoring."""
    t0 = time.monotonic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "generated_captions.json"
    receipt_path = out / "RUN_RECEIPT.json"

    assets = server_paths["original_assets"]
    ckpt_path = Path(assets["textonly_checkpoint"])
    prompt_path = Path(prompt_override_path) if prompt_override_path else Path(assets["prompt_original"])
    ext_data = load_json(ext_path) if k > 0 else {qid: [[], [], []] for qid in ordered_ids}
    prompt_sha = sha256_file_lf(prompt_path)
    fp = canonical_model_text_input_fingerprint(
        ext_payload=ext_data,
        k=k,
        prompt_sha256=prompt_sha,
        model_config_id=config_id,
        checkpoint_name=ckpt_path.name,
    )

    # 1. Check existing validated output on disk
    if pred_path.exists() and receipt_path.exists():
        rec = load_json(receipt_path)
        val = validate_prediction_file(
            pred_path,
            expected_ids=expected_ids,
            expected_receipt=rec,
            required_config_id=config_id,
            required_input_fingerprint=fp,
        )
        if val["valid"]:
            return {"status": "SKIPPED_VALIDATED", "reused_local_disk": True, "receipt": rec, "validation": val, "elapsed_h": 0.0}

    # 2. Check cross-config identical-input prediction registry (§7.5 / §10 / §21)
    if registry is not None:
        hit = registry.try_reuse(fp, pred_path, expected_ids=expected_ids)
        if hit is not None:
            rec = {
                "schema": "uarcap_v3.run_receipt.v1",
                "task_id": task_id,
                "generated_utc": utc_now_iso(),
                "inference_config_id": config_id,
                "k": k,
                "input_text_fingerprint": fp,
                "prediction_sha256": hit["prediction_sha256"],
                "identical_input_reuse": hit,
            }
            atomic_write_json(receipt_path, rec)
            if refs_by_id and split_id_lists:
                scorer = build_official_pycocoevalcap_scorer(Path(assets["cocoeval_script"]).parent)
                atomic_write_json(out / "METRICS_SPLITS.json", rescore_predictions_by_splits(pred_path, refs_by_id, split_id_lists, scorer))
            return {"status": "SKIPPED_VALIDATED", "reused_via_registry": True, "receipt": rec, "elapsed_h": 0.0}

    # 3. Execute real GPU inference via baseline-faithful EVCap text-only script interface
    import random
    import torch

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    deploy_dir = Path(server_paths["legacy_baseline_deploy"])
    eval_mode = config_id == INFERENCE_CONFIG_ID_EVALMODE_AUDIT
    # Write materialized ext_path if k==0 empty dummy needed
    actual_ext = Path(ext_path)
    if k == 0 and not actual_ext.exists():
        actual_ext = out / "k0_empty_ext.json"
        atomic_write_json(actual_ext, ext_data)

    model, load_audit = _build_faithful_model_and_loader(
        deploy_dir=deploy_dir,
        model_module_name="models.evcap_fix_video_llama_xclip_msrvtt_no_txtQFormer_smallcap_quality",
        ckpt_path=ckpt_path,
        ext_path=actual_ext,
        prompt_path=prompt_path,
        k=max(0, k),
        eval_mode=eval_mode,
    )

    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))
    from dataset.msrvtt_dataset import MSRVTTDataset  # type: ignore
    from torch.utils.data import DataLoader  # type: ignore

    ds = MSRVTTDataset(str(assets["test_yaml_16frames"]), max_num_frames=16)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)

    shards_dir = out / "shards"
    shard_file = shards_dir / "shard_0000.jsonl"
    done_ids: set[str] = set()
    rows: list[dict[str, Any]] = []

    if shard_resume_enabled and shard_file.exists():
        for ln in shard_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec_row = json.loads(ln)
                done_ids.add(str(rec_row["image_name"]))

    for batch in dl:
        img_name = str(batch["image_name"][0]) if isinstance(batch, dict) else str(batch[1][0])
        if img_name not in expected_ids or img_name in done_ids:
            continue
        with torch.no_grad(), torch.cuda.amp.autocast():
            pred_out = model.generate(batch, beam_width=5)
        pred_text = str(pred_out[0] if isinstance(pred_out, (list, tuple)) else pred_out).strip()
        row = {"image_name": img_name, "prediction": pred_text}
        if shard_resume_enabled:
            append_jsonl_fsync(shard_file, row)
        else:
            rows.append(row)

    if shard_resume_enabled:
        promo = merge_and_verify_shards(shards_dir, expected_ids=expected_ids, out_pred_path=pred_path, ordered_ids=ordered_ids)
        if not promo["promoted"]:
            raise RuntimeError(f"Shard merge/promotion failed for {task_id}: {promo['reasons']}")
        pred_sha = promo["prediction_sha256"]
    else:
        by_id = {r["image_name"]: r["prediction"] for r in rows}
        ordered_rows = [{"image_name": q, "prediction": by_id[q]} for q in ordered_ids if q in by_id]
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

    metrics_splits = None
    if refs_by_id and split_id_lists:
        scorer = build_official_pycocoevalcap_scorer(Path(assets["cocoeval_script"]).parent)
        metrics_splits = rescore_predictions_by_splits(pred_path, refs_by_id, split_id_lists, scorer)
        atomic_write_json(out / "METRICS_SPLITS.json", metrics_splits)

    return {"status": "COMPLETE_VERIFIED", "receipt": receipt, "validation": val, "metrics_splits": metrics_splits, "elapsed_h": elapsed_h}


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
) -> dict[str, Any]:
    """Run P6 (MSR-VTT Fusion) or P7 (MSVD Authentic top3 Fusion) using DecoupledFusionAdapter.

    Guarantees that QFES/Random text filtering NEVER zeroes out or alters the external visual fusion branch.
    """
    import random
    import torch

    t0 = time.monotonic()
    assets = server_paths["original_assets"]
    if dataset_name == "msvd":
        ckpt_path = Path(assets["msvd_checkpoint"])
        auth = validate_msvd_authentic_config(ckpt_path, trained_budget_k=3, eval_budgets=(1, 3, 5))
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

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    deploy_dir = Path(assets["fusion_deploy_dir"])
    model, load_audit = _build_faithful_model_and_loader(
        deploy_dir=deploy_dir,
        model_module_name="models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5",
        ckpt_path=ckpt_path,
        ext_path=visual_ext_path,
        prompt_path=prompt_path,
        k=k,
        eval_mode=True,
        extra_model_kwargs={
            "sims_path": str(visual_sims_path),
            "ext_feature_dir": str(feature_dir),
        },
    )

    vis_ext = load_json(visual_ext_path)
    vis_sims = load_json(visual_sims_path)
    txt_ext = load_json(text_ext_path)
    DecoupledFusionAdapter(model, visual_ext_map=vis_ext, visual_sims_map=vis_sims, text_ext_map=txt_ext).install()

    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))
    from dataset.msrvtt_dataset import MSRVTTDataset  # type: ignore
    from torch.utils.data import DataLoader  # type: ignore

    ds = MSRVTTDataset(str(yaml_path), max_num_frames=16)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
    rows: list[dict[str, Any]] = []
    for batch in dl:
        img_name = str(batch["image_name"][0]) if isinstance(batch, dict) else str(batch[1][0])
        if img_name not in expected_ids:
            continue
        with torch.no_grad(), torch.cuda.amp.autocast():
            pred_out = model.generate(batch, beam_width=5)
        pred_text = str(pred_out[0] if isinstance(pred_out, (list, tuple)) else pred_out).strip()
        rows.append({"image_name": img_name, "prediction": pred_text})

    by_id = {r["image_name"]: r["prediction"] for r in rows}
    ordered_rows = [{"image_name": q, "prediction": by_id[q]} for q in ordered_ids if q in by_id]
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
        "decoupled_visual_branch_enforced": True,
        "k": k,
        "visual_ext_sha256": sha256_file(visual_ext_path),
        "text_ext_sha256": sha256_file(text_ext_path),
        "prediction_sha256": sha256_file(pred_path),
        "elapsed_gpu_hours": round(elapsed_h, 5),
        "load_audit": load_audit,
        "validation": val,
    }
    atomic_write_json(receipt_path, receipt)
    if refs_by_id and split_id_lists:
        scorer = build_official_pycocoevalcap_scorer(Path(assets["cocoeval_script"]).parent)
        atomic_write_json(out / "METRICS_SPLITS.json", rescore_predictions_by_splits(pred_path, refs_by_id, split_id_lists, scorer))
    return {"status": "COMPLETE_VERIFIED", "receipt": receipt, "validation": val, "elapsed_h": elapsed_h}


def run_vidhalluc_eval_server(
    task_id: str,
    model_key: str,
    evidence_arm: str,
    manifest_path: str | Path,
    out_dir: str | Path,
    server_paths: Mapping[str, Any],
) -> dict[str, Any]:
    """Run P9 VidHalluc ACH-MCQ factuality arm on Ubuntu GPU via frozen representative VLM runner."""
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

    if not (script.exists() and model_path.exists() and Path(manifest_path).exists()):
        return {
            "status": "BLOCKED_BY_ASSET",
            "reason": f"Missing P9 VidHalluc asset: script={script.exists()}, model={model_path.exists()}, manifest={Path(manifest_path).exists()}",
            "elapsed_h": 0.0,
        }

    pred_out = out / f"{model_key}_{evidence_arm}_predictions.jsonl"
    cmd = [
        str(py_vlm),
        str(script),
        "--model-path", str(model_path),
        "--manifest", str(manifest_path),
        "--evidence-arm", str(evidence_arm),
        "--output", str(pred_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_h = (time.monotonic() - t0) / 3600.0
    if proc.returncode != 0 or not pred_out.exists():
        raise RuntimeError(f"P9 runner failed (rc={proc.returncode}): {proc.stderr[-500:]}")

    n_lines = sum(1 for ln in pred_out.read_text(encoding="utf-8").splitlines() if ln.strip())
    receipt = {
        "schema": "uarcap_v3.vidhalluc_run_receipt.v1",
        "task_id": task_id,
        "model_key": model_key,
        "evidence_arm": evidence_arm,
        "n_predictions": n_lines,
        "prediction_sha256": sha256_file(pred_out),
        "elapsed_gpu_hours": round(elapsed_h, 5),
        "cross_task_disclaimer": "VidHalluc ACH-MCQ ground-truth accuracy; cross-task generalization, NOT direct EVCap caption factuality.",
    }
    atomic_write_json(out / "RUN_RECEIPT.json", receipt)
    return {"status": "COMPLETE_VERIFIED", "receipt": receipt, "elapsed_h": elapsed_h}
