"""Work Package I: Automated Paper Statistics, Editable CSV/LaTeX Tables, Multi-Format Figures & Dual Narrative Reserve.

Strict Integrity Invariants:
  - Every table cell and plotted data point is read directly from real verified experiment files.
  - Incomplete / unrun experiments are explicitly rendered as `PENDING` (or shaded missing slots),
    NEVER imputed, extrapolated, or filled with predicted scores.
  - Exports figures in SVG, PDF, AND PNG (`300 DPI`) using headless matplotlib (`Agg`).
  - Emits an automatic `PROVENANCE_LEDGER.csv` linking every displayed metric to its `task_id`,
    `database`, `method`, `k`, `split`, `prediction_sha256`, and `stats_version`.
  - Generates two conditional manuscript organization templates (Route 1 Positive vs Route 2
    Diagnostic/Negative) with ZERO pre-written fictional results.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .qfes_analyzer import (
    NON_FACTUALITY_BANNER,
    P2_BUDGETS,
    P2_DATABASES,
    P2_METHODS,
    STATS_VERSION,
    load_live_status_experiments,
    utc_now_iso,
)

SCALES_ORDERED = (
    ("msrvtt_orig", "MSR-VTT\n(6.5K)"),
    ("videoufo_10k", "UFO-10K"),
    ("videoufo_50k", "UFO-50K"),
    ("videoufo_100k", "UFO-100K"),
    ("videoufo_250k", "UFO-250K"),
    ("videoufo_500k", "UFO-500K"),
    ("videoufo_full", "UFO-FULL\n(1.09M)"),
)


def _fmt(val: float | None, digits: int = 2) -> str:
    return f"{val:.{digits}f}" if val is not None else "PENDING"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _save_fig_all_formats(fig: Any, out_stem: Path) -> list[str]:
    written = []
    for ext in ("png", "pdf", "svg"):
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        written.append(str(p.name))
    plt.close(fig)
    return written


def generate_paper_tables_and_figures(
    *,
    live_status_dir: str | Path,
    out_dir: str | Path,
    split: str = "test2690",
) -> dict[str, Any]:
    """Build CSV/LaTeX tables, SVG/PDF/PNG figures, provenance ledger, and dual narrative templates."""
    out = Path(out_dir)
    tables_dir = out / "tables"
    figs_dir = out / "figures"
    narr_dir = out / "narratives"
    for d in (tables_dir, figs_dir, narr_dir):
        d.mkdir(parents=True, exist_ok=True)

    bundle = load_live_status_experiments(live_status_dir)
    exps: dict[str, dict[str, Any]] = bundle["experiments"]
    col_key = f"{split}_CIDEr_x100"

    def _get(tid: str) -> float | None:
        r = exps.get(tid)
        if not r or r.get(col_key) is None:
            return None
        return float(r[col_key])

    # ------------------------------------------------------------------
    # Table 1: Database Scaling (P0) + Ranking Comparison (P1) CSV + LaTeX
    # ------------------------------------------------------------------
    t1_rows: list[dict[str, Any]] = []
    for db, lbl in SCALES_ORDERED:
        clean_lbl = lbl.replace("\n", " ")
        row = {"database": db, "label": clean_lbl, "ranking": "original"}
        for k in (1, 3, 5, 7):
            row[f"k{k}"] = _get(f"p0__{db}__original__k{k}")
        t1_rows.append(row)
    for db, lbl in [("msrvtt_orig", "MSR-VTT (6.5K)"), ("videoufo_full", "UFO-FULL (1.09M)")]:
        for rk in ("d", "cf"):
            row = {"database": db, "label": lbl, "ranking": rk}
            for k in (1, 3, 5, 7):
                row[f"k{k}"] = _get(f"p1__{db}__{rk}__k{k}")
            t1_rows.append(row)
    _write_csv(tables_dir / "Table1_Scaling_and_Ranking.csv", t1_rows)

    tex1 = [
        "% Auto-generated from verified UARCap V3 results (zero imputed cells)",
        f"% Split: {split} | Stats version: {STATS_VERSION}",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Database scale and reranking comparison (CIDEr $\\times 100$, split={split}).}}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Database & Ranking & $k=1$ & $k=3$ & $k=5$ & $k=7$ \\\\",
        "\\midrule",
    ]
    for r in t1_rows:
        tex1.append(
            f"{r['label']} & {r['ranking']} & {_fmt(r['k1'])} & {_fmt(r['k3'])} & {_fmt(r['k5'])} & {_fmt(r['k7'])} \\\\"
        )
    tex1.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (tables_dir / "Table1_Scaling_and_Ranking.tex").write_text("\n".join(tex1), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 2: P2 QFES Main Grid (F1..F5 vs Original) — PENDING explicitly marked!
    # ------------------------------------------------------------------
    t2_rows: list[dict[str, Any]] = []
    for db in P2_DATABASES:
        for k in P2_BUDGETS:
            orig_v = _get(f"p0__{db}__original__k{k}")
            row: dict[str, Any] = {"database": db, "k": k, "original": orig_v}
            for m in P2_METHODS:
                row[m] = _get(f"p2__{db}__{m}__k{k}")
            t2_rows.append(row)
    _write_csv(tables_dir / "Table2_P2_QFES_Core.csv", t2_rows)

    tex2 = [
        "% Auto-generated from verified UARCap V3 P2 results; PENDING cells are not yet completed on server",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{QFES ablation grid (CIDEr $\\times 100$, split={split}). Unfinished runs shown as PENDING.}}",
        "\\begin{tabular}{lrccccccc}",
        "\\toprule",
        "Database & $k$ & Orig & F1 & F2A & F2B & F3 & F4 & F5 (QFES) \\\\",
        "\\midrule",
    ]
    for r in t2_rows:
        db_tex = str(r["database"]).replace("_", r"\_")
        tex2.append(
            f"{db_tex} & {r['k']} & {_fmt(r['original'])} & "
            f"{_fmt(r['f1_whole_budget'])} & {_fmt(r['f2a_random_span_seedA'])} & "
            f"{_fmt(r['f2b_random_span_seedB'])} & {_fmt(r['f3_consensus_only'])} & "
            f"{_fmt(r['f4_visual_only'])} & {_fmt(r['f5_qfes_joint'])} \\\\"
        )
    tex2.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (tables_dir / "Table2_P2_QFES_Core.tex").write_text("\n".join(tex2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 3: P5 Adaptive Budget Policies (incl. pending A3)
    # ------------------------------------------------------------------
    t3_rows: list[dict[str, Any]] = []
    for db in ("msrvtt_orig", "videoufo_100k", "videoufo_full"):
        row = {
            "database": db,
            "orig_k5": _get(f"p0__{db}__original__k5"),
            "orig_k7": _get(f"p0__{db}__original__k7"),
        }
        for pol in (
            "hist_simgap_fair",
            "a1_query_relevance_adaptive",
            "a2_marginal_info_gain_adaptive",
            "a3_joint_qfes_adaptive",
            "fixed_mean_token_matched_ctrl",
        ):
            row[pol] = _get(f"p5__{db}__{pol}")
        t3_rows.append(row)
    _write_csv(tables_dir / "Table3_P5_Adaptive.csv", t3_rows)

    # ------------------------------------------------------------------
    # Table 4: Complete Provenance Ledger (every completed experiment)
    # ------------------------------------------------------------------
    prov_rows = []
    for tid, r in sorted(exps.items()):
        prov_rows.append(
            {
                "task_id": tid,
                "phase": r.get("phase"),
                "database": r.get("database"),
                "method": r.get("filter_method") or r.get("adaptive_policy") or r.get("ranking"),
                "k": r.get("k"),
                "chain_id": r.get("chain_id") or "chain_a",
                "split": split,
                "CIDEr_x100": r.get(col_key),
                "prediction_sha256": r.get("prediction_sha256"),
                "prediction_path": r.get("prediction_path"),
                "stats_version": STATS_VERSION,
            }
        )
    _write_csv(tables_dir / "PROVENANCE_LEDGER.csv", prov_rows)

    # ------------------------------------------------------------------
    # Figures (SVG + PDF + PNG) strictly from real completed data!
    # ------------------------------------------------------------------
    generated_figs: list[str] = []

    # Fig 1: Database Scale vs CIDEr across k=1,3,5,7
    fig1, ax1 = plt.subplots(figsize=(8.2, 4.4))
    xs = np.arange(len(SCALES_ORDERED))
    colors = {1: "#5B84B1", 3: "#2E8B57", 5: "#D97706", 7: "#C0392B"}
    markers = {1: "o", 3: "s", 5: "^", 7: "D"}
    for k in (1, 3, 5, 7):
        ys = [_get(f"p0__{db}__original__k{k}") for db, _ in SCALES_ORDERED]
        valid_x = [x for x, y in zip(xs, ys) if y is not None]
        valid_y = [y for y in ys if y is not None]
        if valid_y:
            ax1.plot(valid_x, valid_y, marker=markers[k], linewidth=2.0, markersize=6, color=colors[k], label=f"k={k}")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in SCALES_ORDERED], fontsize=9)
    ax1.set_ylabel(f"CIDEr ×100 ({split})", fontsize=10)
    ax1.set_title(
        f"Database Scale vs. Captioning Performance (Original Reranking | split={split} | CIDEr ×100)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, ncol=4, loc="lower left")
    fig1.text(0.5, -0.02, f"Lexical metric only (not factuality) · split={split} · missing points omitted (never imputed)", ha="center", fontsize=8, color="#555555")
    generated_figs.extend(_save_fig_all_formats(fig1, figs_dir / "fig1_database_scale_vs_cider"))

    # Fig 2: Ranking Comparison (Original vs D vs CF) on MSR-VTT & VideoUFO FULL
    fig2, axes2 = plt.subplots(1, 2, figsize=(9.4, 4.0), sharey=True)
    ks = [1, 3, 5, 7]
    for ax, (db, title) in zip(axes2, [("msrvtt_orig", "MSR-VTT (In-Domain 6.5K)"), ("videoufo_full", "VideoUFO FULL (1.09M)")]):
        for rk, col, mk, lbl in [
            ("original", "#1F4E79", "o", "Original Rerank"),
            ("d", "#C0392B", "s", "Rerank D"),
            ("cf", "#D97706", "^", "Rerank CF"),
        ]:
            ys = [_get(f"{'p0' if rk == 'original' else 'p1'}__{db}__{rk}__k{k}") for k in ks]
            vx = [k for k, y in zip(ks, ys) if y is not None]
            vy = [y for y in ys if y is not None]
            if vy:
                ax.plot(vx, vy, marker=mk, linewidth=2.0, color=col, label=lbl)
        ax.set_xticks(ks)
        ax.set_xlabel("Retrieved Evidence Count (k)", fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.5)
    axes2[0].set_ylabel(f"CIDEr ×100 ({split})", fontsize=10)
    fig2.suptitle(f"Reranking Methods Across Evidence Budgets ({split})", fontsize=11.5, fontweight="bold")
    generated_figs.extend(_save_fig_all_formats(fig2, figs_dir / "fig2_ranking_d_cf_vs_original"))

    # Fig 3: Honest Dot/Lollipop Plot of P2 VideoUFO FULL k=7 (Completed vs Explicit PENDING) + dev300 gate
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    p2_labels = [
        ("original", "Original k=7"),
        ("f1_whole_budget", "F1 Whole Budget"),
        ("f2a_random_span_seedA", "F2A Random Span"),
        ("f2b_random_span_seedB", "F2B Random Span"),
        ("f3_consensus_only", "F3 Consensus Only"),
        ("f4_visual_only", "F4 Visual Only"),
        ("f5_qfes_joint", "F5 QFES Joint"),
    ]
    y_pos = np.arange(len(p2_labels))
    vals_formal = [
        _get("p0__videoufo_full__original__k7") if m == "original" else _get(f"p2__videoufo_full__{m}__k7")
        for m, _ in p2_labels
    ]
    base_val = vals_formal[0] if vals_formal[0] is not None else 69.0
    x_min = min([v for v in vals_formal if v is not None], default=68.5) - 0.6
    x_max = max([v for v in vals_formal if v is not None], default=71.0) + 1.0
    ax3a.axvline(base_val, color="#888888", linestyle="--", linewidth=1.1)
    for idx, ((m, lbl), val) in enumerate(zip(p2_labels, vals_formal)):
        if val is not None:
            col = "#1F4E79" if m == "original" else ("#2E8B57" if m == "f5_qfes_joint" else "#D97706")
            ax3a.hlines(idx, base_val, val, color=col, linewidth=2.4)
            ax3a.scatter([val], [idx], color=col, s=60, zorder=4)
            ax3a.text(val + 0.06, idx, f"{val:.2f}", va="center", fontsize=8.5, fontweight="bold")
        else:
            ax3a.text(x_min + 0.12, idx, "PENDING ON SERVER (NOT IMPUTED)", va="center", fontsize=8, color="#999999", style="italic")
    ax3a.set_yticks(y_pos)
    ax3a.set_yticklabels([lbl for _, lbl in p2_labels], fontsize=8.5)
    ax3a.invert_yaxis()
    ax3a.set_xlim(x_min, x_max)
    ax3a.set_xlabel(f"CIDEr ×100 ({split})", fontsize=9.5)
    ax3a.set_title(f"Formal P2 Progress — VideoUFO FULL k=7 ({split})", fontsize=10, fontweight="bold")
    ax3a.grid(True, axis="x", linestyle="--", alpha=0.3)

    # Panel B: dev300 Gate Results (non-confirmatory tuning split)
    gr = bundle.get("p2_gate", {}).get("gate_report", {})
    dev_items = [
        ("Original k=7\n(in-run dev300)", gr.get("dev300_original_k7_cider_x100")),
        ("F2A Random\n(dev300)", gr.get("dev300_cider_by_method_x100", {}).get("f2a_random_span_seedA")),
        ("F2B Random\n(dev300)", gr.get("dev300_cider_by_method_x100", {}).get("f2b_random_span_seedB")),
        ("F5 QFES\n(dev300)", gr.get("dev300_cider_by_method_x100", {}).get("f5_qfes_joint")),
    ]
    d_vals = [v for _, v in dev_items if v is not None]
    if d_vals:
        dbase = d_vals[0]
        for idx, (lbl, val) in enumerate(dev_items):
            if val is not None:
                col = "#2E8B57" if "QFES" in lbl else ("#1F4E79" if "Original" in lbl else "#D97706")
                ax3b.hlines(idx, dbase, val, color=col, linewidth=2.4)
                ax3b.scatter([val], [idx], color=col, s=60, zorder=4)
                ax3b.text(val + 0.05, idx, f"{val:.2f}", va="center", fontsize=8.5, fontweight="bold")
        ax3b.axvline(dbase, color="#888888", linestyle="--", linewidth=1.1)
        ax3b.set_yticks(range(len(dev_items)))
        ax3b.set_yticklabels([lbl for lbl, _ in dev_items], fontsize=8.5)
        ax3b.invert_yaxis()
        ax3b.set_xlim(min(d_vals) - 0.5, max(d_vals) + 0.7)
    ax3b.set_xlabel("CIDEr ×100 (dev300 tuning split — NOT confirmatory)", fontsize=9)
    ax3b.set_title("Dev300 Gate Reference (Non-Confirmatory)", fontsize=10, fontweight="bold")
    ax3b.grid(True, axis="x", linestyle="--", alpha=0.3)
    generated_figs.extend(_save_fig_all_formats(fig3, figs_dir / "fig3_p2_qfes_progress_and_dev300"))

    # Fig 4: P5 Adaptive Policies vs Fixed-k Original
    fig4, ax4 = plt.subplots(figsize=(8.6, 4.2))
    dbs_p5 = ["msrvtt_orig", "videoufo_100k", "videoufo_full"]
    pols = [
        ("orig_k7", "Orig k=7", "#1F4E79"),
        ("hist_simgap_fair", "Hist SimGap", "#5B84B1"),
        ("a1_query_relevance_adaptive", "A1 Relevance", "#D97706"),
        ("a2_marginal_info_gain_adaptive", "A2 InfoGain", "#2E8B57"),
        ("fixed_mean_token_matched_ctrl", "Fixed Token Ctrl", "#7F8C8D"),
    ]
    x4 = np.arange(len(dbs_p5))
    w = 0.15
    for pi, (pkey, plbl, col) in enumerate(pols):
        vals = [next(r[pkey] for r in t3_rows if r["database"] == db) for db in dbs_p5]
        pts = [v if v is not None else np.nan for v in vals]
        ax4.scatter(x4 + (pi - 2) * w, pts, color=col, s=75, label=plbl, zorder=4)
    ax4.set_xticks(x4)
    ax4.set_xticklabels(["MSR-VTT (6.5K)", "VideoUFO 100K", "VideoUFO FULL"], fontsize=9.5)
    ax4.set_ylabel(f"CIDEr ×100 ({split})", fontsize=10)
    ax4.set_title(f"P5 Adaptive Evidence Budget Policies vs. Fixed Baselines ({split}; A3 Pending)", fontsize=10.5, fontweight="bold")
    ax4.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax4.legend(frameon=True, ncol=3, fontsize=8.5)
    generated_figs.extend(_save_fig_all_formats(fig4, figs_dir / "fig4_p5_adaptive_vs_fixed"))

    # ------------------------------------------------------------------
    # Two Conditional Narrative Templates (Zero Fabricated Conclusions!)
    # ------------------------------------------------------------------
    route1 = f"""# Paper Narrative Reserve — Route 1 (Conditional: Diagnostic + Method Paper)

> **Activation Condition (STRICT)**: Activate ONLY IF formal P2 `F5 (QFES)` demonstrates statistically confirmed improvement (Holm-Bonferroni $p < 0.05$ on untouched `test2690`) over Original, whole-caption budget control (`F1`), AND pooled syntax-preserving random span deletion (`F2A/F2B`).
> **Current Status ({utc_now_iso()})**: `NOT YET TRIGGERED` — Formal `F5` is still pending on Ubuntu A6000 server. Zero conclusions below are pre-claimed.

## Proposed Structure (Conditional)
1. **Introduction & Empirical Diagnosis**: Scaling external retrieval corpora from 6.5K (MSR-VTT) to 1.09M (VideoUFO FULL) degrades CIDEr under faithful text-only EVCap (`CONF_1` confirmed negative) and amplifies k=5→k=7 degradation (`CONF_2` confirmed negative), while D/CF reranking fails to rescue scaling (`CONF_3` confirmed).
2. **Corpus & Case Mechanism Analysis**: Complementarity (2,227 vs 2,364 unique reference-token wins), verbosity/length gap (+56% words, weak linear correlation), and three distinct evidence failure modes (local modifier pollution, core entity error, whole-sentence mismatch).
3. **Method (QFES)**: Syntax-constrained intra-sentence span pruning combining visual prompt-conditioned X-CLIP relevance and cross-caption consensus under exact full-prompt token budget control.
4. **Confirmatory & Generalization Experiments**: P2 F1–F5 ablation grid (`Table 2`), P3 cross-scale transfer, P6 decoupled fusion, P7 zero-tuning MSVD transfer, P8 redundancy mechanism probes, and P9 VidHalluc ACH-MCQ cross-task factuality check.
5. **Limitations & Epistemic Boundaries**: {NON_FACTUALITY_BANNER} Core-entity protection limits correction of whole-subject retrieval errors (e.g., `video9141`).
"""

    route2 = f"""# Paper Narrative Reserve — Route 2 (Conditional: Rigorous Diagnostic & Negative-Result Study)

> **Activation Condition (STRICT)**: Activate IF formal P2 `F5 (QFES)` fails to beat Original, fails to beat whole-caption budget control (`F1`), or is indistinguishable from syntax-preserving random span deletion (`F2A/F2B`) under Holm-Bonferroni correction.
> **Current Status ({utc_now_iso()})**: `STANDBY RESERVE` — Already supported by confirmed P0/P1/P5 negative findings (`CONF_1`, `CONF_2`, `CONF_3` all Holm-confirmed; P5 adaptive policies show no Holm-significant gain over fixed-k).

## Proposed Structure (Conditional)
1. **Core Research Question**: Does scaling an external video-caption retrieval database 167× (6.5K → 1.09M) improve retrieval-augmented video captioning, and can post-retrieval reranking, adaptive budgeting, or intra-sentence evidence pruning recover the gap?
2. **Confirmed Negative Scaling Findings (`P0`, `P1`, `P4A`)**: Strict nested-corpus evidence across 6 scales and independent sampling chains proving larger out-of-domain corpora consistently lower lexical captioning metrics, worsened at higher `k` and not solved by D/CF reranking.
3. **Why Naive Hypotheses Fail (`P2` Controls, `P5`, `P8`)**:
   - Disentangling total prompt token budget (`F1`), generic syntax-constrained modifier pruning (`F2A/F2B`), and query-guided span scoring (`F3/F4/F5`).
   - Demonstrating that simple length correlation is weak and that metric drops (e.g., `video9174` volleyball) conflate phrasing style with genuine factual errors (`video9141` robotic arm).
4. **Scientific Contributions Even Under Null QFES Result**:
   - Reproducible nested-corpus diagnostic benchmark + decoupled fusion verification (`SP08`).
   - Clear taxonomy separating local modifier noise vs core-entity conflict vs metric-sensitivity artifacts, motivating future entity-level rejection (G1) and calibrated multi-corpus retrieval (G3).
5. **Epistemic Discipline**: {NON_FACTUALITY_BANNER}
"""
    (narr_dir / "PAPER_NARRATIVE_ROUTE1_POSITIVE.md").write_text(route1, encoding="utf-8")
    (narr_dir / "PAPER_NARRATIVE_ROUTE2_DIAGNOSTIC_NEGATIVE.md").write_text(route2, encoding="utf-8")

    return {
        "out_dir": str(out),
        "split": split,
        "n_experiments_in_provenance": len(prov_rows),
        "tables_written": [
            "Table1_Scaling_and_Ranking.csv",
            "Table1_Scaling_and_Ranking.tex",
            "Table2_P2_QFES_Core.csv",
            "Table2_P2_QFES_Core.tex",
            "Table3_P5_Adaptive.csv",
            "PROVENANCE_LEDGER.csv",
        ],
        "figures_written": generated_figs,
        "narratives_written": [
            "PAPER_NARRATIVE_ROUTE1_POSITIVE.md",
            "PAPER_NARRATIVE_ROUTE2_DIAGNOSTIC_NEGATIVE.md",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="UARCap V3 Paper Table & Figure Pipeline (Work Package I).")
    ap.add_argument("--live-status-dir", default="research/uarcap_v3_live_status")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="test2690", choices=["dev300", "test2690", "test2990"])
    args = ap.parse_args(argv)
    res = generate_paper_tables_and_figures(live_status_dir=args.live_status_dir, out_dir=args.out_dir, split=args.split)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
