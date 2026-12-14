"""Fixed Official pycocoevalcap Evaluator & Paired Statistical Suite (Fixes ea436a7 Bug).

Root-cause fix from server run `ea436a7`:
- `uarcap_qfes.eval_adapter.build_official_pycocoevalcap_scorer(cocoeval_dir)` returns a
  CALLABLE `_score(preds_by_id, refs_by_id, query_ids) -> dict` with key `"per_sample_cider"`,
  NOT an object with `.score_cider_per_sample(...)`!
- Also guarantees `research/uarcap_query_guided_selection/src` and `cocoeval_dir` are on
  `sys.path` automatically in systemd service environments.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[5]
_QFES_SRC = _REPO_ROOT / "research" / "uarcap_query_guided_selection" / "src"
_V1_SRC = _REPO_ROOT / "research" / "uarcap_next_method" / "src"
for _p in (str(_QFES_SRC), str(_V1_SRC)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.stats_eval import (  # noqa: E402
    FrozenCIDErCorpusIDF,
    build_frozen_cider_corpus_idf,
    compute_cider_d_per_sample,
    compute_factual_nonsupport_proxy,
    compute_rouge_l_f1,
    source_clustered_bootstrap_paired,
)


def invoke_official_scorer_safe(
    scorer_obj_or_fn: Any,
    preds_by_id: Mapping[str, str],
    refs_by_id: Mapping[str, Sequence[str]],
    video_ids: Sequence[str],
) -> dict[str, Any]:
    """Invoke official `build_official_pycocoevalcap_scorer` callable (or adapter object) cleanly.

    Returns standardized dict containing:
      - `per_sample_cider`: `{vid: float}` (scale 0..10; multiply by 100 for CIDEr x100)
      - `corpus_metrics`: `Bleu_4`, `ROUGE_L`, `METEOR`, `CIDEr`, `CIDEr_x100` when available
    """
    if callable(scorer_obj_or_fn):
        raw = scorer_obj_or_fn(preds_by_id, refs_by_id, list(video_ids))
        if not isinstance(raw, Mapping) or "per_sample_cider" not in raw:
            raise RuntimeError(
                f"Official scorer callable returned unexpected schema keys: {list(raw.keys()) if isinstance(raw, Mapping) else type(raw)}"
            )
        return {
            "per_sample_cider": {str(k): float(v) for k, v in raw["per_sample_cider"].items()},
            "corpus_metrics": {
                k: raw[k] for k in ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "ROUGE_L", "METEOR", "CIDEr", "CIDEr_x100") if k in raw
            },
            "evaluator": str(raw.get("evaluator", "official_pycocoevalcap")),
        }

    if hasattr(scorer_obj_or_fn, "score_cider_per_sample"):
        per_s = scorer_obj_or_fn.score_cider_per_sample(preds_by_id, refs_by_id, list(video_ids))
        return {
            "per_sample_cider": {str(k): float(v) for k, v in per_s.items()},
            "corpus_metrics": {},
            "evaluator": "official_pycocoevalcap_adapter_obj",
        }

    raise TypeError(f"Unsupported official scorer type: {type(scorer_obj_or_fn)}")


def load_certified_official_scorer(
    cocoeval_dir: str | Path | None = None,
    *,
    qfes_src_dir: str | Path | None = None,
) -> Callable[[Mapping[str, str], Mapping[str, Sequence[str]], Sequence[str]], dict[str, Any]]:
    """Load real `uarcap_qfes.eval_adapter.build_official_pycocoevalcap_scorer` cleanly."""
    qdir = Path(qfes_src_dir) if qfes_src_dir else _QFES_SRC
    if qdir.exists() and str(qdir) not in sys.path:
        sys.path.insert(0, str(qdir))
    if cocoeval_dir is not None and str(cocoeval_dir) not in sys.path:
        sys.path.insert(0, str(cocoeval_dir))

    from uarcap_qfes.eval_adapter import build_official_pycocoevalcap_scorer  # type: ignore

    return build_official_pycocoevalcap_scorer(cocoeval_dir)


def evaluate_paired_v2(
    base_predictions: Mapping[str, str],
    cand_predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    video_ids: Sequence[str],
    video_to_cluster: Mapping[str, str],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    cocoeval_dir: str | Path | None = None,
    require_official_scorer: bool = False,
    frozen_idf: FrozenCIDErCorpusIDF | None = None,
    official_scorer_override: Any = None,
) -> dict[str, Any]:
    """Paired full-denominator evaluation using FIXED official callable scorer or frozen-IDF CIDEr-D."""
    scorer_provenance = "builtin_cider_d_python"
    base_cider: dict[str, float] | None = None
    cand_cider: dict[str, float] | None = None
    corpus_base: dict[str, Any] = {}
    corpus_cand: dict[str, Any] = {}
    official_error: str | None = None

    if official_scorer_override is not None or cocoeval_dir is not None:
        try:
            scorer = (
                official_scorer_override
                if official_scorer_override is not None
                else load_certified_official_scorer(cocoeval_dir)
            )
            res_b = invoke_official_scorer_safe(scorer, base_predictions, references, video_ids)
            res_c = invoke_official_scorer_safe(scorer, cand_predictions, references, video_ids)
            base_cider = res_b["per_sample_cider"]
            cand_cider = res_c["per_sample_cider"]
            corpus_base = res_b["corpus_metrics"]
            corpus_cand = res_c["corpus_metrics"]
            scorer_provenance = res_c["evaluator"]
        except Exception as exc:
            official_error = f"{type(exc).__name__}:{exc}"
            if require_official_scorer:
                raise RuntimeError(
                    f"Certified official pycocoevalcap scorer failed ({official_error}); "
                    "silent fallback is prohibited when require_official_scorer=True."
                ) from exc
    elif require_official_scorer:
        raise ValueError("require_official_scorer=True requires cocoeval_dir or official_scorer_override.")

    if base_cider is None or cand_cider is None:
        base_cider = compute_cider_d_per_sample(
            base_predictions, references, video_ids=video_ids, frozen_idf=frozen_idf
        )
        cand_cider = compute_cider_d_per_sample(
            cand_predictions, references, video_ids=video_ids, frozen_idf=frozen_idf
        )
        if frozen_idf is not None:
            scorer_provenance = f"builtin_cider_d_frozen_idf::{frozen_idf.corpus_name}"

    cider_boot = source_clustered_bootstrap_paired(
        base_cider,
        cand_cider,
        video_to_cluster,
        video_ids=video_ids,
        n_boot=n_boot,
        seed=seed,
        scale_factor=100.0,
    )

    base_rouge = {v: compute_rouge_l_f1(base_predictions.get(v, ""), references.get(v, [])) for v in video_ids}
    cand_rouge = {v: compute_rouge_l_f1(cand_predictions.get(v, ""), references.get(v, [])) for v in video_ids}
    rouge_boot = source_clustered_bootstrap_paired(
        base_rouge,
        cand_rouge,
        video_to_cluster,
        video_ids=video_ids,
        n_boot=min(n_boot, 2000),
        seed=seed,
        scale_factor=100.0,
    )

    ns_base = compute_factual_nonsupport_proxy(base_predictions, references, video_ids)
    ns_cand = compute_factual_nonsupport_proxy(cand_predictions, references, video_ids)

    return {
        "scorer_provenance": scorer_provenance,
        "official_scorer_error": official_error,
        "frozen_idf_corpus_sha256": frozen_idf.corpus_ids_sha256 if frozen_idf else None,
        "corpus_metrics_base": corpus_base,
        "corpus_metrics_cand": corpus_cand,
        "cider_x100": cider_boot,
        "rouge_l_x100": rouge_boot,
        "factual_nonsupport_proxy": {
            "base_rate_pct": round(ns_base["mean_nonsupport_rate"] * 100.0, 4),
            "cand_rate_pct": round(ns_cand["mean_nonsupport_rate"] * 100.0, 4),
            "delta_pp": round((ns_cand["mean_nonsupport_rate"] - ns_base["mean_nonsupport_rate"]) * 100.0, 4),
            "provenance": ns_base["provenance"],
        },
        "per_video_cider_base": {v: round(base_cider[v] * 100.0, 6) for v in video_ids},
        "per_video_cider_cand": {v: round(cand_cider[v] * 100.0, 6) for v in video_ids},
    }
