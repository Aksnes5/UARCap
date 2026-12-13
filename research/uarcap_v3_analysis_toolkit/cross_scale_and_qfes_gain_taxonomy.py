"""Section 7 Offline Research Analysis: Cross-Scale (10K..FULL) & QFES True-Gain Sample Taxonomy.

Consumes latest live-status snapshot (`c45eb78` — 109 completed tasks, P2 24/24 complete, P3 active)
and computes:
  7.1 Cross-scale screening effects across 10K, 100K, 250K, 500K, and FULL (same-k vs Original,
      vs F2A/F2B random deletion, cross-k absolute delta, paired bootstrap where arms exist;
      missing arms explicitly marked `MISSING_ARM`).
  7.2 Mutually-exclusive QFES true-gain taxonomy distinguishing:
      - verbatim return to k=5 Original output
      - genuinely new improved caption
      - stylistic/surface phrasing shift only (high lexical overlap with Original)
      - reference-supported word additions vs deletions
      - potential core-entity accuracy loss proxy (reference-supported content words dropped + CIDEr loss)
      Explicitly labeled as automatic lexical proxies — NEVER human-verified semantic correctness.
"""

from __future__ import annotations

import json
import lzma
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

WORD_RE = re.compile(r"[a-z0-9']+")
STOP_WORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "being", "been",
        "in", "on", "at", "to", "of", "for", "with", "by", "from", "and", "or",
        "it", "this", "that", "there", "as", "into", "about", "while", "up", "down",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {w for w in WORD_RE.findall(str(text).lower()) if len(w) > 2 and w not in STOP_WORDS}


def _load_metrics(live_dir: Path, tid: str) -> dict[str, Any] | None:
    p = live_dir / "public_artifacts" / "metrics" / f"{tid}.METRICS_SPLITS.json.xz"
    if not p.is_file():
        return None
    return json.loads(lzma.decompress(p.read_bytes()).decode("utf-8"))


def _load_preds(live_dir: Path, tid: str) -> dict[str, dict[str, Any]] | None:
    p = live_dir / "public_artifacts" / "predictions" / f"{tid}.json.xz"
    if not p.is_file():
        return None
    rows = json.loads(lzma.decompress(p.read_bytes()).decode("utf-8"))
    return {str(r["image_name"]): r for r in rows}


def _paired_boot(a: Mapping[str, float], b: Mapping[str, float], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    ids = sorted(set(a) & set(b))
    diff = np.array([float(a[i]) - float(b[i]) for i in ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    tail = int(min(np.sum(means <= 0.0), np.sum(means >= 0.0)))
    return {
        "n": len(ids),
        "mean_diff_x100": round(obs * 100.0, 4),
        "ci95_low_x100": round(float(lo) * 100.0, 4),
        "ci95_high_x100": round(float(hi) * 100.0, 4),
        "p_two_sided": round(min(1.0, 2.0 * tail / n_boot), 6),
    }


def analyze_cross_scale_p3(live_dir: Path, n_boot: int = 2000) -> dict[str, Any]:
    scales = [
        ("videoufo_10k", "p3"),
        ("videoufo_100k", "p3"),
        ("videoufo_250k", "p3"),
        ("videoufo_500k", "p3"),
        ("videoufo_full", "p2"),
    ]
    out: dict[str, Any] = {}
    for db, phase_prefix in scales:
        db_block: dict[str, Any] = {"by_k": {}, "cross_k_delta_k7_minus_k5": {}}
        ps_cache: dict[tuple[str, int], dict[str, float]] = {}
        for k in (5, 7):
            arms = {
                "Original": f"p0__{db}__original__k{k}",
                "F2A": f"{phase_prefix}__{db}__f2a_random_span_seedA__k{k}",
                "F2B": f"{phase_prefix}__{db}__f2b_random_span_seedB__k{k}",
                "F5": f"{phase_prefix}__{db}__f5_qfes_joint__k{k}",
            }
            k_res: dict[str, Any] = {"arms": {}, "paired_vs_original": {}, "paired_f5_vs_f2a": None}
            for label, tid in arms.items():
                m = _load_metrics(live_dir, tid)
                if m is None:
                    k_res["arms"][label] = {"task_id": tid, "status": "MISSING_ARM", "test2690_CIDEr_x100": None}
                    continue
                sp = (m.get("splits") or {}).get("test2690") or {}
                ps = {str(x): float(y) for x, y in (sp.get("per_sample_cider") or {}).items()}
                ps_cache[(label, k)] = ps
                k_res["arms"][label] = {
                    "task_id": tid,
                    "status": "COMPLETE_VERIFIED",
                    "test2690_CIDEr_x100": round(float(sp.get("CIDEr_x100", 0.0)), 4),
                    "dev300_CIDEr_x100": round(float(((m.get("splits") or {}).get("dev300") or {}).get("CIDEr_x100", 0.0)), 4),
                }
            if ("Original", k) in ps_cache:
                for label in ("F2A", "F2B", "F5"):
                    if (label, k) in ps_cache:
                        k_res["paired_vs_original"][label] = _paired_boot(ps_cache[(label, k)], ps_cache[("Original", k)], n_boot=n_boot)
            if ("F5", k) in ps_cache and ("F2A", k) in ps_cache:
                k_res["paired_f5_vs_f2a"] = _paired_boot(ps_cache[("F5", k)], ps_cache[("F2A", k)], n_boot=n_boot)
            db_block["by_k"][f"k{k}"] = k_res

        for label in ("Original", "F2A", "F2B", "F5"):
            if (label, 7) in ps_cache and (label, 5) in ps_cache:
                db_block["cross_k_delta_k7_minus_k5"][label] = _paired_boot(ps_cache[(label, 7)], ps_cache[(label, 5)], n_boot=n_boot)
            else:
                db_block["cross_k_delta_k7_minus_k5"][label] = "MISSING_ARM"
        out[db] = db_block
    return out


def analyze_qfes_gain_taxonomy(live_dir: Path) -> dict[str, Any]:
    """Mutually exclusive taxonomy of F5 vs Original on test2690 (automatic lexical proxies ONLY)."""
    results: dict[str, Any] = {}
    for db in ("videoufo_full", "msrvtt_orig"):
        for k in (5, 7):
            orig_tid = f"p0__{db}__original__k{k}"
            orig5_tid = f"p0__{db}__original__k5"
            f5_tid = f"p2__{db}__f5_qfes_joint__k{k}"
            m_orig = _load_metrics(live_dir, orig_tid)
            m_f5 = _load_metrics(live_dir, f5_tid)
            p_orig = _load_preds(live_dir, orig_tid)
            p_orig5 = _load_preds(live_dir, orig5_tid)
            p_f5 = _load_preds(live_dir, f5_tid)
            if not all([m_orig, m_f5, p_orig, p_orig5, p_f5]):
                continue
            ps_o = (m_orig["splits"]["test2690"]["per_sample_cider"])
            ps_f = (m_f5["splits"]["test2690"]["per_sample_cider"])
            ids = sorted(ps_o.keys())
            n = len(ids)

            buckets = {
                "unchanged_caption": {"n": 0, "cider_contrib_x100": 0.0},
                "returned_to_k5_original": {"n": 0, "cider_contrib_x100": 0.0, "wins": 0, "losses": 0},
                "stylistic_high_overlap_shift": {"n": 0, "cider_contrib_x100": 0.0, "wins": 0, "losses": 0},
                "genuinely_new_improved": {"n": 0, "cider_contrib_x100": 0.0},
                "genuinely_new_degraded_or_tie": {"n": 0, "cider_contrib_x100": 0.0},
            }
            ref_support_added_total = 0
            ref_support_removed_total = 0
            potential_core_entity_drop_cases: list[dict[str, Any]] = []

            for vid in ids:
                co = str(p_orig[vid]["prediction"]).strip()
                c5 = str(p_orig5[vid]["prediction"]).strip()
                cf = str(p_f5[vid]["prediction"]).strip()
                delta = (float(ps_f[vid]) - float(ps_o[vid])) * 100.0
                contrib = delta / n

                # Reference-supported content words
                refs = p_orig[vid].get("captions") or []
                ref_vocab = set()
                for rc in refs:
                    ref_vocab |= _content_tokens(rc)
                to = _content_tokens(co)
                tf = _content_tokens(cf)
                added_sup = (tf - to) & ref_vocab
                removed_sup = (to - tf) & ref_vocab
                ref_support_added_total += len(added_sup)
                ref_support_removed_total += len(removed_sup)

                if cf == co:
                    buckets["unchanged_caption"]["n"] += 1
                    buckets["unchanged_caption"]["cider_contrib_x100"] += contrib
                    continue

                if k == 7 and cf == c5 and co != c5:
                    b = buckets["returned_to_k5_original"]
                    b["n"] += 1
                    b["cider_contrib_x100"] += contrib
                    if delta > 1e-9:
                        b["wins"] += 1
                    elif delta < -1e-9:
                        b["losses"] += 1
                    continue

                jacc = len(to & tf) / float(max(1, len(to | tf)))
                if jacc >= 0.65:
                    b = buckets["stylistic_high_overlap_shift"]
                    b["n"] += 1
                    b["cider_contrib_x100"] += contrib
                    if delta > 1e-9:
                        b["wins"] += 1
                    elif delta < -1e-9:
                        b["losses"] += 1
                elif delta > 1e-9:
                    buckets["genuinely_new_improved"]["n"] += 1
                    buckets["genuinely_new_improved"]["cider_contrib_x100"] += contrib
                else:
                    buckets["genuinely_new_degraded_or_tie"]["n"] += 1
                    buckets["genuinely_new_degraded_or_tie"]["cider_contrib_x100"] += contrib

                # Potential core-entity accuracy loss proxy (lost >=2 ref-supported content words & large CIDEr drop)
                if len(removed_sup) >= 2 and delta <= -30.0:
                    potential_core_entity_drop_cases.append(
                        {
                            "video_id": Path(vid).stem,
                            "delta_cider_x100": round(delta, 2),
                            "orig_pred": co,
                            "f5_pred": cf,
                            "dropped_ref_supported_words": sorted(removed_sup),
                        }
                    )

            for b in buckets.values():
                b["cider_contrib_x100"] = round(b["cider_contrib_x100"], 4)
            potential_core_entity_drop_cases.sort(key=lambda x: x["delta_cider_x100"])

            results[f"{db}__k{k}"] = {
                "n_queries": n,
                "net_delta_cider_x100": round(sum(b["cider_contrib_x100"] for b in buckets.values()), 4),
                "mutually_exclusive_buckets": buckets,
                "ref_supported_words_added_total": ref_support_added_total,
                "ref_supported_words_removed_total": ref_support_removed_total,
                "ref_supported_words_net": ref_support_added_total - ref_support_removed_total,
                "n_potential_core_entity_drop_proxy": len(potential_core_entity_drop_cases),
                "top5_potential_core_entity_drop_examples": potential_core_entity_drop_cases[:5],
                "proxy_disclaimer": "Automatic lexical proxies ONLY — NOT human-verified semantic correctness or factuality.",
            }
    return results
