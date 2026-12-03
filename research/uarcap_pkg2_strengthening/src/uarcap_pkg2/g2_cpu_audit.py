"""G2-CPU: Retrospective paired video-level and item-level reanalysis of frozen UARCap assets.

Strictly separates caption_str_changed, cider_changed, and cider_improved/degraded,
and enforces corrected causal attribution guardrails (retrospective, conditional simple effects).
"""
from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from .io_utils import atomic_write_json, atomic_write_text, read_jsonl, utcnow


def _norm_caption(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _load_val497_caption_map(pred_dir: Path, arm_name: str) -> dict[str, str] | None:
    p = pred_dir / f"{arm_name}.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {Path(str(r["image_name"])).stem: _norm_caption(r.get("prediction", "")) for r in data}
    return None


def _load_zip_caption_map(zip_path: Path, excluded_ids: set[str]) -> dict[str, str]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        cname = [n for n in zf.namelist() if n.endswith("generated_captions.json")][0]
        rows = json.loads(zf.read(cname).decode("utf-8"))
    out: dict[str, str] = {}
    for r in rows:
        img = str(r["image_name"])
        if Path(img).stem in excluded_ids:
            continue
        out[img] = _norm_caption(r.get("prediction", ""))
    return out


def _paired_caption_and_cider_breakdown(
    queries: list[str],
    cider_a: np.ndarray,
    cider_b: np.ndarray,
    caps_a: dict[str, str] | None,
    caps_b: dict[str, str] | None,
    label: str,
) -> dict[str, Any]:
    n = len(queries)
    diffs = cider_a - cider_b
    cider_improved = int(np.sum(diffs > 1e-9))
    cider_degraded = int(np.sum(diffs < -1e-9))
    cider_tied = int(n - cider_improved - cider_degraded)
    cider_changed = cider_improved + cider_degraded
    swing_gt10 = int(np.sum(np.abs(diffs) > 10.0))

    res: dict[str, Any] = {
        "contrast": label,
        "n_videos": n,
        "mean_cider_a": round(float(np.mean(cider_a)), 4),
        "mean_cider_b": round(float(np.mean(cider_b)), 4),
        "mean_cider_diff_a_minus_b": round(float(np.mean(diffs)), 4),
        "cider_changed_n": cider_changed,
        "cider_changed_pct": round(100.0 * cider_changed / max(1, n), 2),
        "cider_improved_n": cider_improved,
        "cider_improved_pct": round(100.0 * cider_improved / max(1, n), 2),
        "cider_degraded_n": cider_degraded,
        "cider_degraded_pct": round(100.0 * cider_degraded / max(1, n), 2),
        "cider_tied_n": cider_tied,
        "cider_tied_pct": round(100.0 * cider_tied / max(1, n), 2),
        "abs_cider_diff_gt10_n": swing_gt10,
        "abs_cider_diff_gt10_pct": round(100.0 * swing_gt10 / max(1, n), 2),
    }

    if caps_a is not None and caps_b is not None:
        str_changed = 0
        str_changed_but_cider_tied = 0
        str_same_but_cider_changed = 0
        matched = 0
        for idx, q in enumerate(queries):
            qk = Path(q).stem
            if qk in caps_a and qk in caps_b:
                matched += 1
                s_diff = caps_a[qk] != caps_b[qk]
                c_diff = abs(float(diffs[idx])) > 1e-9
                if s_diff:
                    str_changed += 1
                    if not c_diff:
                        str_changed_but_cider_tied += 1
                elif c_diff:
                    str_same_but_cider_changed += 1
        if matched != n:
            raise ValueError(f"Caption string join mismatch for {label}: matched={matched}/{n}")
        res.update(
            {
                "raw_caption_strings_available": True,
                "raw_caption_matched_n": matched,
                "caption_str_changed_n": str_changed,
                "caption_str_changed_pct": round(100.0 * str_changed / max(1, matched), 2),
                "caption_str_identical_n": matched - str_changed,
                "caption_str_identical_pct": round(100.0 * (matched - str_changed) / max(1, matched), 2),
                "caption_str_changed_with_cider_tie_n": str_changed_but_cider_tied,
                "caption_str_identical_with_cider_diff_n": str_same_but_cider_changed,
            }
        )
    else:
        res["raw_caption_strings_available"] = False
    return res


def run_g2_cpu_retrospective_audit(
    *,
    val497_per_query_csv: Path,
    val497_pred_dir: Path,
    val497_churn_csv: Path,
    msvd670_per_query_csv: Path,
    test2690_zip_dir: Path,
    dev300_queries_txt: Path,
    e1_manifest_jsonl: Path,
    e1_pred_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    with val497_per_query_csv.open("r", encoding="utf-8") as f:
        vrows = list(csv.DictReader(f))
    v_queries = [str(r["query"]) for r in vrows]

    def _vcol(arm: str) -> np.ndarray:
        return np.array([float(r[f"official_ptb/{arm}"]) for r in vrows], dtype=np.float64)

    val497_pairs = [
        ("Scale 10K->1.09M (D, k=3)", "postfix_full_D3", "postfix_10k_D3"),
        ("Scale 10K->1.09M (CF, k=3)", "postfix_full_CF3", "postfix_10k_CF3"),
        ("Scale 10K->1.09M (D, k=1)", "postfix_full_D1", "postfix_10k_D1"),
        ("Scale 10K->1.09M (D, k=7)", "postfix_full_D7", "postfix_10k_D7"),
        ("Ordering D vs CF (1.09M, k=1)", "postfix_full_D1", "postfix_full_CF1"),
        ("Ordering D vs CF (1.09M, k=3)", "postfix_full_D3", "postfix_full_CF3"),
        ("Ordering D vs CF (1.09M, k=7)", "postfix_full_D7", "postfix_full_CF7"),
        ("Budget D1 vs D7 (1.09M)", "postfix_full_D1", "postfix_full_D7"),
        ("Budget CF1 vs CF7 (1.09M)", "postfix_full_CF1", "postfix_full_CF7"),
        ("Conditional simple effect: text 3->7 at visual=3 (T7V3 - D3)", "postfix_T7V3", "postfix_full_D3"),
        ("Conditional simple effect: visual 3->7 at text=3 (T3V7 - D3)", "postfix_T3V7", "postfix_full_D3"),
        ("Conditional simple effect: text 3->7 at visual=7 (D7 - T3V7)", "postfix_full_D7", "postfix_T3V7"),
        ("Conditional simple effect: visual 3->7 at text=7 (D7 - T7V3)", "postfix_full_D7", "postfix_T7V3"),
        ("Joint 3->7 (D7 - D3)", "postfix_full_D7", "postfix_full_D3"),
        ("In-domain MSR-VTT budget D7 - D1", "postfix_indomain_D7", "postfix_indomain_D1"),
        ("Cross-domain VideoUFO budget D7 - D1", "postfix_full_D7", "postfix_full_D1"),
    ]
    val497_results = []
    for lbl, arm_a, arm_b in val497_pairs:
        ca = _load_val497_caption_map(val497_pred_dir, arm_a)
        cb = _load_val497_caption_map(val497_pred_dir, arm_b)
        val497_results.append(
            _paired_caption_and_cider_breakdown(v_queries, _vcol(arm_a), _vcol(arm_b), ca, cb, lbl)
        )

    with val497_churn_csv.open("r", encoding="utf-8") as f:
        churn_rows = list(csv.DictReader(f))

    dev300 = {ln.strip() for ln in dev300_queries_txt.read_text(encoding="utf-8").splitlines() if ln.strip()}
    t2690_caps: dict[str, dict[str, str]] = {}
    for arm in ("A0", "A1", "A7", "B3", "B7HQ", "B7LQ"):
        zp = test2690_zip_dir / f"{arm}.zip"
        if zp.exists():
            t2690_caps[arm] = _load_zip_caption_map(zp, dev300)

    test2690_string_shifts = []
    for lbl, a_k, b_k in [
        ("A1 (T1V1) vs A0 (no-retrieval)", "A1", "A0"),
        ("A7 (T7V7) vs A0 (no-retrieval)", "A7", "A0"),
        ("A1 (T1V1) vs A7 (T7V7)", "A1", "A7"),
        ("B7HQ (text=7, vis=3) vs B3 (text=3, vis=3)", "B7HQ", "B3"),
        ("B7LQ (text=7, vis=3) vs B3 (text=3, vis=3)", "B7LQ", "B3"),
        ("B7HQ vs B7LQ (both text=7, vis=3)", "B7HQ", "B7LQ"),
    ]:
        if a_k in t2690_caps and b_k in t2690_caps:
            common_q = sorted(set(t2690_caps[a_k]) & set(t2690_caps[b_k]))
            changed = sum(1 for q in common_q if t2690_caps[a_k][q] != t2690_caps[b_k][q])
            test2690_string_shifts.append(
                {
                    "contrast": lbl,
                    "n_videos_test2690": len(common_q),
                    "caption_str_changed_n": changed,
                    "caption_str_changed_pct": round(100.0 * changed / max(1, len(common_q)), 2),
                    "caption_str_identical_n": len(common_q) - changed,
                    "caption_str_identical_pct": round(100.0 * (len(common_q) - changed) / max(1, len(common_q)), 2),
                    "note": "Exact normalized generated-caption string comparison on held-out test2690.",
                }
            )

    with msvd670_per_query_csv.open("r", encoding="utf-8") as f:
        mrows = list(csv.DictReader(f))
    m_queries = [str(r["query"]) for r in mrows]
    msvd_results = []
    for lbl, ak, bk in [
        ("MSVD D1 vs D7", "official_ptb/D1", "official_ptb/D7"),
        ("MSVD D1 vs D3 (in training range)", "official_ptb/D1", "official_ptb/D3"),
        ("MSVD D3 vs D7 (extrapolation)", "official_ptb/D3", "official_ptb/D7"),
    ]:
        ca = np.array([float(r[ak]) for r in mrows], dtype=np.float64)
        cb = np.array([float(r[bk]) for r in mrows], dtype=np.float64)
        msvd_results.append(_paired_caption_and_cider_breakdown(m_queries, ca, cb, None, None, lbl))

    e1_items = read_jsonl(e1_manifest_jsonl)
    e1_ids = [str(it["item_id"]) for it in e1_items]
    top1_sim_by_id = {
        str(it["item_id"]): float((it.get("retrieval_top20_audit") or [{}])[0].get("score", 0.0))
        for it in e1_items
    }
    e1_model_folders = [
        ("Video-LLaMA/EVCap-7B", "e1_videollama"),
        ("Mistral-Small-3.2-24B-FP8", "e1_mistral"),
        ("Qwen3.5-9B", "e1_qwen35_9b"),
        ("Qwen3.5-27B-FP8", "e1_qwen35_27b"),
        ("Qwen3.8-27B-FP8", "e1_qwen38"),
    ]
    track_b_trajectories: list[dict[str, Any]] = []
    for mlabel, folder in e1_model_folders:
        pred_p = e1_pred_dir / folder / "predictions.jsonl"
        if not pred_p.exists():
            continue
        by_ic: dict[tuple[str, str], bool] = {}
        for r in read_jsonl(pred_p):
            by_ic[(str(r["item_id"]), str(r["condition"]))] = bool(r["is_correct"])
        a0_wrong = [i for i in e1_ids if not by_ic[(i, "A0")]]
        a0_right = [i for i in e1_ids if by_ic[(i, "A0")]]
        per_k = {}
        for cond in ("R1", "R3", "R7"):
            rep = sum(1 for i in a0_wrong if by_ic[(i, cond)])
            hrm = sum(1 for i in a0_right if not by_ic[(i, cond)])
            net_pp = round(100.0 * (rep - hrm) / len(e1_ids), 2)
            rho_r = spearmanr([top1_sim_by_id[i] for i in a0_wrong], [1 if by_ic[(i, cond)] else 0 for i in a0_wrong])
            rho_h = spearmanr([top1_sim_by_id[i] for i in a0_right], [1 if not by_ic[(i, cond)] else 0 for i in a0_right])
            per_k[cond] = {
                "repairs_n": rep,
                "repair_rate_pct": round(100.0 * rep / max(1, len(a0_wrong)), 2),
                "harms_n": hrm,
                "harm_rate_pct": round(100.0 * hrm / max(1, len(a0_right)), 2),
                "total_flips_n": rep + hrm,
                "total_flip_pct": round(100.0 * (rep + hrm) / len(e1_ids), 2),
                "net_pp": net_pp,
                "xclip_top1_sim_vs_repair_rho": round(float(rho_r[0]), 4) if np.isfinite(rho_r[0]) else None,
                "xclip_top1_sim_vs_repair_p": round(float(rho_r[1]), 4) if np.isfinite(rho_r[1]) else None,
                "xclip_top1_sim_vs_harm_rho": round(float(rho_h[0]), 4) if np.isfinite(rho_h[0]) else None,
                "xclip_top1_sim_vs_harm_p": round(float(rho_h[1]), 4) if np.isfinite(rho_h[1]) else None,
            }
        always_same_as_a0 = sum(
            1 for i in e1_ids if by_ic[(i, "R1")] == by_ic[(i, "A0")] and by_ic[(i, "R3")] == by_ic[(i, "A0")] and by_ic[(i, "R7")] == by_ic[(i, "A0")]
        )
        ever_repaired = sum(1 for i in a0_wrong if any(by_ic[(i, c)] for c in ("R1", "R3", "R7")))
        ever_harmed = sum(1 for i in a0_right if any(not by_ic[(i, c)] for c in ("R1", "R3", "R7")))
        track_b_trajectories.append(
            {
                "model": mlabel,
                "n_items": len(e1_ids),
                "a0_correct_n": len(a0_right),
                "a0_wrong_n": len(a0_wrong),
                "always_unchanged_across_R1_R3_R7_n": always_same_as_a0,
                "ever_repaired_in_R1_R3_R7_n": ever_repaired,
                "ever_harmed_in_R1_R3_R7_n": ever_harmed,
                "budgets": per_k,
            }
        )

    report = {
        "schema": "uarcap_pkg2.g2_cpu_retrospective_audit.v1",
        "generated_utc": utcnow(),
        "analysis_type": "RETROSPECTIVE_HISTORICAL_REANALYSIS",
        "is_preregistered": False,
        "scientific_guardrails": [
            "All analyses in this file are retrospective reanalyses of previously frozen outputs; NOT pre-registered.",
            "Caption string change, CIDEr score change, and CIDEr improvement/degradation are tracked separately.",
            "CIDEr score changes reflect n-gram consensus overlap, NOT verified semantic factuality.",
            "T3V7 vs D3 and T7V3 vs D3 are conditional simple effects at fixed companion budgets; NOT universal % causal attributions.",
            "In-domain MSR-VTT vs cross-domain VideoUFO budget differences are observational corpus contrasts, NOT solely domain effects.",
            "X-CLIP similarity is strictly a retrieval-side candidate access proxy, NOT semantic relevance ground truth.",
        ],
        "val497_paired_breakdowns": val497_results,
        "val497_top1_churn_rows": churn_rows,
        "test2690_caption_string_shifts": test2690_string_shifts,
        "msvd670_paired_breakdowns": msvd_results,
        "track_b_e1_r1_r3_r7_trajectories": track_b_trajectories,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "G2_CPU_RETROSPECTIVE_AUDIT.json", report)

    md_lines = [
        "# G2-CPU — Retrospective Paired Reanalysis of Frozen Track A & Track B Assets",
        "",
        "> **Retrospective Governance Notice:** All results below are **retrospective descriptive reanalyses** of frozen UARCap outputs (0 new GPU inference; NOT pre-registered). Caption string changes, CIDEr score changes, and CIDEr gains/losses are reported separately. Neither CIDEr improvement nor X-CLIP similarity is interpreted as semantic factuality or relevance ground truth.",
        "",
        "## 1. Track A `val497` Paired Breakdown (Caption String Change vs. CIDEr Change vs. Win/Loss)",
        "",
        "| Contrast (A − B, $n=497$) | Mean $\\Delta$ CIDEr | Caption String Changed | CIDEr Changed | CIDEr Improved | CIDEr Degraded | Str Changed & CIDEr Tied | $|\\Delta|>10$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in val497_results:
        sc = f"{r['caption_str_changed_n']} ({r['caption_str_changed_pct']}%)" if r.get("raw_caption_strings_available") else "N/A"
        sct = str(r.get("caption_str_changed_with_cider_tie_n", "N/A"))
        md_lines.append(
            f"| {r['contrast']} | {r['mean_cider_diff_a_minus_b']:+.2f} | {sc} | "
            f"{r['cider_changed_n']} ({r['cider_changed_pct']}%) | "
            f"{r['cider_improved_n']} ({r['cider_improved_pct']}%) | "
            f"{r['cider_degraded_n']} ({r['cider_degraded_pct']}%) | {sct} | "
            f"{r['abs_cider_diff_gt10_n']} ({r['abs_cider_diff_gt10_pct']}%) |"
        )

    md_lines += [
        "",
        "### Corrected Attribution Boundaries for Track A `val497`",
        "- **`T3V7 − D3` and `T7V3 − D3` are conditional simple effects** under fixed companion budgets (`text=3` and `visual=3`); unchanged caption fraction is **not** equated to a universal percentage causal contribution.",
        "- **In-domain MSR-VTT (`D7 − D1`) vs. cross-domain VideoUFO (`D7 − D1`)** is an observational corpus contrast; opposite signs are not attributed exclusively to domain without controlling caption style, lexical distribution, and length.",
        "",
        "## 2. Track A `test2690` Exact Generated-Caption String Change Rates ($n=2,690$)",
        "",
        "| Contrast | $n$ | Caption String Changed | Caption String Identical |",
        "|---|---:|---:|---:|",
    ]
    for r in test2690_string_shifts:
        md_lines.append(
            f"| {r['contrast']} | {r['n_videos_test2690']} | "
            f"{r['caption_str_changed_n']} ({r['caption_str_changed_pct']}%) | "
            f"{r['caption_str_identical_n']} ({r['caption_str_identical_pct']}%) |"
        )

    md_lines += [
        "",
        "## 3. Track A MSVD `test670` Per-Video CIDEr Win/Loss Breakdown (Raw Strings Not Bundled in CSV)",
        "",
        "| Contrast ($n=670$) | Mean $\\Delta$ CIDEr | CIDEr Improved | CIDEr Degraded | CIDEr Tied |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in msvd_results:
        md_lines.append(
            f"| {r['contrast']} | {r['mean_cider_diff_a_minus_b']:+.2f} | "
            f"{r['cider_improved_n']} ({r['cider_improved_pct']}%) | "
            f"{r['cider_degraded_n']} ({r['cider_degraded_pct']}%) | "
            f"{r['cider_tied_n']} ({r['cider_tied_pct']}%) |"
        )

    md_lines += [
        "",
        "## 4. Track B Natural Retrieval `R1 -> R3 -> R7` Item-Level Trajectories & X-CLIP Access Proxy ($n=600$)",
        "",
        "| Frozen System | $A_0$ Right / Wrong | `R1` Net (R/H/T) | `R3` Net (R/H/T) | `R7` Net (R/H/T) | `R7` Top-1 Sim vs Repair $\\rho$ ($p$) | `R7` Top-1 Sim vs Harm $\\rho$ ($p$) |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in track_b_trajectories:
        b1, b3, b7 = t["budgets"]["R1"], t["budgets"]["R3"], t["budgets"]["R7"]
        md_lines.append(
            f"| {t['model']} | {t['a0_correct_n']}/{t['a0_wrong_n']} | "
            f"{b1['net_pp']:+.2f} ({b1['repairs_n']}/{b1['harms_n']}/{b1['total_flips_n']}) | "
            f"{b3['net_pp']:+.2f} ({b3['repairs_n']}/{b3['harms_n']}/{b3['total_flips_n']}) | "
            f"{b7['net_pp']:+.2f} ({b7['repairs_n']}/{b7['harms_n']}/{b7['total_flips_n']}) | "
            f"{b7['xclip_top1_sim_vs_repair_rho']} ({b7['xclip_top1_sim_vs_repair_p']}) | "
            f"{b7['xclip_top1_sim_vs_harm_rho']} ({b7['xclip_top1_sim_vs_harm_p']}) |"
        )

    atomic_write_text(out_dir / "G2_CPU_RETROSPECTIVE_REPORT.md", "\n".join(md_lines) + "\n")
    return report
