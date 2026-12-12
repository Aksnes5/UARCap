"""Work Package H: Optional, Toggleable & Versioned Semantic, Factuality & Efficiency Evaluators.

Design Discipline:
  - Every evaluator is independently toggleable, versioned, and explicitly labeled with its
    scientific epistemic boundary (`CERTIFIED_PUBLIC_GT` vs `AUTOMATIC_SEMANTIC_PROXY`).
  - Automatic semantic similarity proxies (BERTScore, CLIPScore, lexical OOV overlap) are
    EXPLICITLY NEVER reported as certified factual accuracy.
  - Zero paid LLM API calls; zero new human annotation; zero unverified LLM-as-a-judge replacing GT.
  - GPU/model-dependent evaluators expose clean dependency checks, cache keys, and server scripts.
"""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "in", "on", "at",
        "to", "for", "of", "with", "by", "from", "and", "or", "but", "as", "into", "through",
        "over", "under", "about", "that", "this", "these", "those", "it", "its", "their", "his",
        "her", "they", "he", "she", "we", "you", "there", "here", "while", "during", "some",
        "very", "then", "than", "out", "up", "down", "off", "all", "one", "two", "three", "video",
        "clip", "scene", "camera", "shows", "showing", "seen",
    }
)
_WORD_RE = re.compile(r"[a-zA-Z]+")


def tokenize_content_words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(str(text).lower()) if len(w) > 2 and w not in STOPWORDS]


class BaseOptionalEvaluator(ABC):
    name: str = "base"
    version: str = "1.0.0"
    epistemic_category: str = "AUTOMATIC_SEMANTIC_PROXY"
    requires_gpu_or_weights: bool = False

    def metadata(self) -> dict[str, Any]:
        return {
            "evaluator": self.name,
            "version": self.version,
            "epistemic_category": self.epistemic_category,
            "requires_gpu_or_weights": self.requires_gpu_or_weights,
            "is_certified_factuality": self.epistemic_category == "CERTIFIED_PUBLIC_GT_FACTUALITY",
            "disclaimer": (
                "Evaluates official public ground-truth labels."
                if self.epistemic_category == "CERTIFIED_PUBLIC_GT_FACTUALITY"
                else "Automatic proxy metric ONLY; MUST NOT be reported as certified factual correctness."
            ),
        }

    @abstractmethod
    def check_dependencies(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, samples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError


class PublicGTEntityActionEvaluator(BaseOptionalEvaluator):
    """Deterministic zero-human content-word (entity/action proxy) overlap vs public GT references."""

    name = "public_gt_content_overlap"
    version = "1.0.0"
    epistemic_category = "PUBLIC_GT_LEXICAL_CONTENT_PROXY"
    requires_gpu_or_weights = False

    def check_dependencies(self) -> dict[str, Any]:
        return {"available": True, "cpu_only": True, "missing": []}

    def evaluate(self, samples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
        precs, recs, f1s, unsupported_rates = [], [], [], []
        per_sample: dict[str, dict[str, float]] = {}
        for s in samples:
            qid = str(s["query_id"])
            pred_w = set(tokenize_content_words(str(s.get("prediction", ""))))
            ref_list = list(s.get("references", []))
            ref_union: set[str] = set()
            ref_core: set[str] = set()
            freq: dict[str, int] = {}
            for r in ref_list:
                rw = set(tokenize_content_words(str(r)))
                ref_union |= rw
                for w in rw:
                    freq[w] = freq.get(w, 0) + 1
            # Core GT content words: appear in >=25% of available references (or >=2 refs when many refs exist)
            min_cnt = max(2, int(round(0.25 * len(ref_list)))) if len(ref_list) >= 4 else 1
            ref_core = {w for w, c in freq.items() if c >= min_cnt}

            prec = len(pred_w & ref_union) / float(len(pred_w)) if pred_w else 0.0
            rec = len(pred_w & ref_core) / float(len(ref_core)) if ref_core else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            unsup = len(pred_w - ref_union) / float(len(pred_w)) if pred_w else 0.0
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)
            unsupported_rates.append(unsup)
            per_sample[qid] = {
                "content_precision_vs_ref_union": round(prec, 4),
                "core_content_recall": round(rec, 4),
                "content_f1": round(f1, 4),
                "non_ref_content_rate": round(unsup, 4),
            }
        return {
            **self.metadata(),
            "n_samples": len(samples),
            "mean_content_precision": round(float(np.mean(precs)), 4) if precs else 0.0,
            "mean_core_content_recall": round(float(np.mean(recs)), 4) if recs else 0.0,
            "mean_content_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
            "mean_non_ref_content_rate": round(float(np.mean(unsupported_rates)), 4) if unsupported_rates else 0.0,
            "per_sample": per_sample,
        }


class OOVAndEvidenceConflictEvaluator(BaseOptionalEvaluator):
    """Measures reference-OOV adoption from retrieved evidence and candidate factual-conflict risk.

    Specifically flags content words present in BOTH `prediction` AND `retrieved_captions` yet
    absent from ALL public GT references (candidate retrieval-induced intrusion — e.g. `robotic arm`
    copied from VideoUFO evidence on a wall-climbing robot video). Strictly tagged as a diagnostic
    signal, NOT a certified hallucination rate.
    """

    name = "oov_evidence_conflict_diagnostic"
    version = "1.0.0"
    epistemic_category = "DIAGNOSTIC_INTRUSION_SIGNAL_NOT_CERTIFIED_FACTUALITY"
    requires_gpu_or_weights = False

    def check_dependencies(self) -> dict[str, Any]:
        return {"available": True, "cpu_only": True, "missing": []}

    def evaluate(self, samples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
        adopt_rates, intrusion_rates, supported_adopt_rates = [], [], []
        flagged_cases: list[dict[str, Any]] = []
        for s in samples:
            qid = str(s["query_id"])
            pred_w = set(tokenize_content_words(str(s.get("prediction", ""))))
            ref_union: set[str] = set()
            for r in s.get("references", []):
                ref_union |= set(tokenize_content_words(str(r)))
            ev_union: set[str] = set()
            for c in s.get("retrieved_captions", []):
                ev_union |= set(tokenize_content_words(str(c)))

            adopted = pred_w & ev_union
            supported_adopted = adopted & ref_union
            intrusion = adopted - ref_union
            denom = float(len(pred_w)) if pred_w else 1.0
            adopt_rates.append(len(adopted) / denom if pred_w else 0.0)
            supported_adopt_rates.append(len(supported_adopted) / denom if pred_w else 0.0)
            intrusion_rates.append(len(intrusion) / denom if pred_w else 0.0)
            if intrusion:
                flagged_cases.append(
                    {
                        "query_id": qid,
                        "candidate_intrusion_words": sorted(intrusion),
                        "supported_adopted_words": sorted(supported_adopted),
                    }
                )
        return {
            **self.metadata(),
            "n_samples": len(samples),
            "mean_evidence_adoption_rate": round(float(np.mean(adopt_rates)), 4) if adopt_rates else 0.0,
            "mean_ref_supported_adoption_rate": round(float(np.mean(supported_adopt_rates)), 4) if supported_adopt_rates else 0.0,
            "mean_candidate_intrusion_rate": round(float(np.mean(intrusion_rates)), 4) if intrusion_rates else 0.0,
            "n_samples_with_candidate_intrusion": len(flagged_cases),
            "flagged_examples": flagged_cases[:25],
        }


class BERTScoreEvaluator(BaseOptionalEvaluator):
    """Optional BERTScore semantic similarity plugin (requires `bert_score` + cached HF model on server)."""

    name = "bertscore_semantic_proxy"
    version = "1.0.0"
    epistemic_category = "AUTOMATIC_SEMANTIC_PROXY"
    requires_gpu_or_weights = True

    def check_dependencies(self) -> dict[str, Any]:
        missing = []
        for pkg in ("torch", "bert_score"):
            try:
                __import__(pkg)
            except ImportError:
                missing.append(pkg)
        return {
            "available": len(missing) == 0,
            "cpu_only": False,
            "missing": missing,
            "server_cache_note": "Use local HF cache (`HF_HUB_OFFLINE=1`) with roberta-large or deberta-xlarge-mnli on server.",
        }

    def evaluate(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        model_type: str = "roberta-large",
        cache_path: str | Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        dep = self.check_dependencies()
        if not dep["available"]:
            return {
                **self.metadata(),
                "status": "SKIPPED_MISSING_DEPENDENCIES",
                "dependencies": dep,
                "server_command_template": (
                    f"HF_HUB_OFFLINE=1 python -m uarcap_v3_analysis_toolkit.optional_evaluators "
                    f"--evaluator {self.name} --model-type {model_type}"
                ),
            }
        from bert_score import score as bert_score_fn  # type: ignore

        cands = [str(s["prediction"]) for s in samples]
        refs = [list(s["references"]) for s in samples]
        p, r, f1 = bert_score_fn(cands, refs, lang="en", model_type=model_type, rescale_with_baseline=False)
        res = {
            **self.metadata(),
            "status": "COMPLETED",
            "model_type": model_type,
            "n_samples": len(samples),
            "mean_P": round(float(p.mean().item()), 5),
            "mean_R": round(float(r.mean().item()), 5),
            "mean_F1": round(float(f1.mean().item()), 5),
        }
        if cache_path:
            Path(cache_path).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res


class CLIPScoreEvaluator(BaseOptionalEvaluator):
    """Video-text cosine alignment evaluator operating on pre-extracted L2-normalized X-CLIP embeddings."""

    name = "clipscore_video_text_proxy"
    version = "1.0.0"
    epistemic_category = "AUTOMATIC_SEMANTIC_PROXY"
    requires_gpu_or_weights = False

    def check_dependencies(self) -> dict[str, Any]:
        return {"available": True, "cpu_only": True, "missing": [], "note": "Accepts pre-computed embeddings on CPU; GPU needed only to encode new captions."}

    def evaluate(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        video_embeddings: Mapping[str, np.ndarray] | None = None,
        text_embeddings: Mapping[str, np.ndarray] | None = None,
        weight: float = 2.5,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not video_embeddings or not text_embeddings:
            return {
                **self.metadata(),
                "status": "PENDING_EMBEDDINGS",
                "note": "Provide pre-computed X-CLIP video & caption embeddings (extracted on server GPU).",
            }
        scores: dict[str, float] = {}
        for s in samples:
            qid = str(s["query_id"])
            if qid not in video_embeddings or qid not in text_embeddings:
                continue
            v = np.asarray(video_embeddings[qid], dtype=np.float32)
            t = np.asarray(text_embeddings[qid], dtype=np.float32)
            vn = v / max(float(np.linalg.norm(v)), 1e-12)
            tn = t / max(float(np.linalg.norm(t)), 1e-12)
            cos = max(0.0, float(np.dot(vn, tn)))
            scores[qid] = round(weight * cos, 5)
        vals = list(scores.values())
        return {
            **self.metadata(),
            "status": "COMPLETED",
            "n_scored": len(vals),
            "weight": weight,
            "mean_clipscore": round(float(np.mean(vals)), 5) if vals else 0.0,
            "per_sample": scores,
        }


class VidHallucOfficialGTEvaluator(BaseOptionalEvaluator):
    """Official VidHalluc ACH-MCQ ground-truth evaluator (cross-task factuality benchmark)."""

    name = "vidhalluc_official_ach_mcq"
    version = "1.0.0"
    epistemic_category = "CERTIFIED_PUBLIC_GT_FACTUALITY"
    requires_gpu_or_weights = False

    def check_dependencies(self) -> dict[str, Any]:
        return {"available": True, "cpu_only": True, "missing": []}

    def evaluate(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        official_gt_by_qid: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        by_cond: dict[str, list[int]] = {}
        seen_pairs: set[tuple[str, str]] = set()
        independent_verified = official_gt_by_qid is not None
        for idx, s in enumerate(samples):
            c = str(s.get("condition", "ALL"))
            qid = str(s.get("question_id", s.get("item_id", f"row_{idx}"))).strip()
            pred = str(s.get("parsed_letter", s.get("predicted_answer", ""))).strip().upper()
            if official_gt_by_qid is not None:
                if qid not in official_gt_by_qid:
                    raise ValueError(f"UNMATCHED_VIDHALLUC_QID:{qid}")
                pair = (qid, c)
                if pair in seen_pairs:
                    raise ValueError(f"DUPLICATE_VIDHALLUC_ITEM_CONDITION:{qid}:{c}")
                seen_pairs.add(pair)
                gt = str(official_gt_by_qid[qid]).strip().upper()
                for emb_k in ("correct_presented_letter", "ground_truth"):
                    if s.get(emb_k) is not None and str(s.get(emb_k)).strip().upper() != gt:
                        raise ValueError(f"CONTRADICTORY_ROW_GT:{qid}:{emb_k}")
            else:
                gt = str(s.get("correct_presented_letter", s.get("ground_truth", ""))).strip().upper()
            by_cond.setdefault(c, []).append(int(pred == gt and gt in {"A", "B", "C", "D"}))
        summary = {
            c: {"n": len(v), "accuracy": round(sum(v) / float(len(v)), 6)}
            for c, v in sorted(by_cond.items())
        }
        all_v = [x for v in by_cond.values() for x in v]
        return {
            **self.metadata(),
            "independent_gt_verified": independent_verified,
            "epistemic_warning": (
                None
                if independent_verified
                else "Row-embedded labels scored without independent official GT mapping; pass official_gt_by_qid for certified scoring."
            ),
            "n_scored": len(all_v),
            "overall_accuracy": round(sum(all_v) / float(len(all_v)), 6) if all_v else 0.0,
            "by_condition": summary,
            "cross_task_caveat": "VLM ACH-MCQ accuracy is cross-task generalization and NOT direct EVCap captioning accuracy.",
        }


class EfficiencyParetoEvaluator(BaseOptionalEvaluator):
    """Computes token cost, inference latency, GPU-hours, filter overhead, and quality-cost Pareto frontier."""

    name = "efficiency_pareto_analyzer"
    version = "1.0.0"
    epistemic_category = "SYSTEM_EFFICIENCY_MEASUREMENT"
    requires_gpu_or_weights = False

    def check_dependencies(self) -> dict[str, Any]:
        return {"available": True, "cpu_only": True, "missing": []}

    def evaluate(self, samples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
        """Expects method summary rows: `method`, `quality_cider_x100`, `mean_prompt_tokens`, `gpu_hours`, `filter_overhead_gpu_h`."""
        rows = []
        for s in samples:
            q = float(s["quality_cider_x100"])
            tok = float(s.get("mean_prompt_tokens", 0.0))
            gpu_h = float(s.get("gpu_hours", 0.0))
            ov_h = float(s.get("filter_overhead_gpu_h", 0.0))
            total_h = gpu_h + ov_h
            rows.append(
                {
                    "method": str(s["method"]),
                    "quality_cider_x100": round(q, 4),
                    "mean_prompt_tokens": round(tok, 2),
                    "inference_gpu_hours": round(gpu_h, 4),
                    "filter_overhead_gpu_hours": round(ov_h, 4),
                    "total_gpu_hours": round(total_h, 4),
                    "cider_per_100_tokens": round(q / max(tok / 100.0, 1e-6), 3) if tok > 0 else None,
                }
            )
        # Pareto frontier: maximize quality_cider_x100 while minimizing total_gpu_hours (and mean_prompt_tokens)
        pareto_gpu: list[str] = []
        pareto_tok: list[str] = []
        for r in rows:
            dom_gpu = any(
                o["method"] != r["method"]
                and o["quality_cider_x100"] >= r["quality_cider_x100"]
                and o["total_gpu_hours"] <= r["total_gpu_hours"]
                and (o["quality_cider_x100"] > r["quality_cider_x100"] or o["total_gpu_hours"] < r["total_gpu_hours"])
                for o in rows
            )
            if not dom_gpu:
                pareto_gpu.append(r["method"])
            dom_tok = any(
                o["method"] != r["method"]
                and o["quality_cider_x100"] >= r["quality_cider_x100"]
                and o["mean_prompt_tokens"] <= r["mean_prompt_tokens"]
                and (o["quality_cider_x100"] > r["quality_cider_x100"] or o["mean_prompt_tokens"] < r["mean_prompt_tokens"])
                for o in rows
            )
            if not dom_tok:
                pareto_tok.append(r["method"])

        return {
            **self.metadata(),
            "methods": rows,
            "pareto_frontier_quality_vs_gpu_hours": sorted(pareto_gpu),
            "pareto_frontier_quality_vs_tokens": sorted(pareto_tok),
        }


class EvaluatorRegistry:
    """Versioned toggleable registry allowing each Work Package H evaluator to be enabled/disabled cleanly."""

    def __init__(self) -> None:
        self._evaluators: dict[str, BaseOptionalEvaluator] = {
            "public_gt_content_overlap": PublicGTEntityActionEvaluator(),
            "oov_evidence_conflict_diagnostic": OOVAndEvidenceConflictEvaluator(),
            "bertscore_semantic_proxy": BERTScoreEvaluator(),
            "clipscore_video_text_proxy": CLIPScoreEvaluator(),
            "vidhalluc_official_ach_mcq": VidHallucOfficialGTEvaluator(),
            "efficiency_pareto_analyzer": EfficiencyParetoEvaluator(),
        }
        self._enabled: dict[str, bool] = {k: False for k in self._evaluators}

    def enable(self, name: str) -> None:
        if name not in self._evaluators:
            raise KeyError(f"Unknown evaluator: {name}")
        self._enabled[name] = True

    def disable(self, name: str) -> None:
        if name not in self._evaluators:
            raise KeyError(f"Unknown evaluator: {name}")
        self._enabled[name] = False

    def list_status(self) -> list[dict[str, Any]]:
        out = []
        for name, ev in sorted(self._evaluators.items()):
            out.append(
                {
                    "name": name,
                    "enabled": self._enabled[name],
                    **ev.metadata(),
                    "dependencies": ev.check_dependencies(),
                }
            )
        return out

    def run_enabled(self, inputs_by_evaluator: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for name, ev in sorted(self._evaluators.items()):
            if not self._enabled[name]:
                continue
            payload = inputs_by_evaluator.get(name, {})
            samples = payload.get("samples", [])
            extra = {k: v for k, v in payload.items() if k != "samples"}
            results[name] = ev.evaluate(samples, **extra)
        return results
