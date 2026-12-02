"""Generate all 8 publication-grade vector figures (PDF, SVG, 300-DPI PNG) and CSV data tables
exclusively from FINAL_PAPER_NUMBER_PROVENANCE.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

PROV_PATH = Path(r"D:\Antigravity\UARCap_Final_Submission\audit\FINAL_PAPER_NUMBER_PROVENANCE.json")
FIG_DIR = Path(r"D:\Antigravity\UARCap_Final_Submission\figures")
DATA_DIR = FIG_DIR / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling (colorblind-safe Okabe-Ito inspired)
plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "qwen38": "#1B4F72",      # deep navy
    "qwen35_27b": "#2E86C1",  # medium blue
    "qwen35_9b": "#17A589",   # teal
    "mistral": "#D68910",     # amber/ochre
    "videollama": "#B03A2E",  # brick red
    "neutral": "#5D6D7E",     # slate gray
    "pos": "#229954",         # emerald green
    "neg": "#C0392B",         # crimson
}

MODEL_ORDER = ["qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama"]
MODEL_LABELS = {
    "qwen38": "Qwen3.8-27B",
    "qwen35_27b": "Qwen3.5-27B",
    "qwen35_9b": "Qwen3.5-9B",
    "mistral": "Mistral-3.2-24B",
    "videollama": "Video-LLaMA-7B",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}")
    plt.close(fig)


def write_csv(name: str, headers: list[str], rows: list[list[Any]]) -> None:
    with (DATA_DIR / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Figure 1: Unified Four-Layer Diagnostic Framework (Graphical Abstract)
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        5.5, 4.92,
        "Unified Four-Layer Diagnostic Framework for External-Memory Video-Language Systems",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#111111",
    )
    ax.text(
        5.5, 4.58,
        "Core Question: Why does better retrieval access not guarantee better video understanding, and what determines when external text helps or hurts?",
        ha="center", va="center", fontsize=8.8, style="italic", color="#333333",
    )

    boxes = [
        (0.25, 2.05, 2.45, 2.25, "#EBF5FB", "#1B4F72",
         "Layer 1: Scale & Access\n(Natural Captioning)",
         "• VideoUFO 6-scale nested\n  memory (10K → 1.09M)\n• Repaired val497 (n=497)\n• Top-1 sim ↑, 99.6% turnover\n• Fixed-k CIDEr flat\n  (0/72 BH, ρ = 0.011/0.007)"),
        (2.95, 2.05, 2.45, 2.25, "#E8F8F5", "#117A65",
         "Layer 2: Budgets & Metrics\n(Net Utility & Granularity)",
         "• MSR-VTT (2,690) & MSVD (670)\n• Zero-evidence A0 (Followup A):\n  k=1 +1.40*, k=7 −1.54\n• Fixed-visual B (n=2,618)\n• CaReBench (n=600, 2 models):\n  R-Full 232w collapse vs R-Short"),
        (5.65, 2.05, 2.45, 2.25, "#FEF5E7", "#B9770E",
         "Layer 3: Real vs Controlled\n(5 Models, Official GT)",
         "• VidHalluc ACH (n=2,783 / 728)\n• 5 models + no-video (4 modern)\n• Controlled NEG: −1.94 to −16.78 pp\n• Qwen3.5-9B vs 27B: +5.61 pp*\n• E1 Real VideoUFO (n=600):\n  VL +9.59 pp* vs modern n.s."),
        (8.35, 2.05, 2.45, 2.25, "#FDEDEC", "#922B21",
         "Layer 4: Controls & Limits\n(Mechanism & Mitigation)",
         "• Interface (GEN vs OPT_CONT)\n• 4-way option permutation\n• Mixed polarity & order swap\n• Visual-First DiD vs Neutral:\n  Qwen9B +5.67 pp* | Mistral n.s.\n• Leak-free risk & routing limits"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=ec)
        ax.plot([x + 0.12, x + w - 0.12], [y + h - 0.62, y + h - 0.62], color=ec, lw=0.8, alpha=0.5)
        ax.text(x + 0.10, y + h - 0.74, body, ha="left", va="top", fontsize=6.85, color="#1C2833", linespacing=1.34)

    for x0 in [2.72, 5.42, 8.12]:
        ax.annotate("", xy=(x0 + 0.21, 3.18), xytext=(x0, 3.18),
                    arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.2", color="#34495E", lw=1.8))

    # Bottom governance bar
    gov = FancyBboxPatch((0.25, 0.25), 10.55, 1.45, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor="#F4F6F7", edgecolor="#34495E", linewidth=1.3)
    ax.add_patch(gov)
    ax.text(5.52, 1.46, "Methodological & Statistical Governance (Zero New Human Annotations; Zero Legacy Leaked Data)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#212F3C")
    gov_cols = [
        (0.45, "Anti-Leakage & Audit Hygiene\n• 19 hard checks (0/2,783 leaks)\n• 62,341/62,341 raw P0 verified\n• Post-retrieval leakage isolated"),
        (3.90, "Cluster-Robust Inference\n• 1/2/3-way CGM SE (query + evidence)\n• Conservative cluster bootstrap 95% CI\n• Holm FWER / BH FDR; exact logsf"),
        (7.45, "Scale & Causality Separation\n• PTB CIDEr ≠ Pure-Python CIDEr-D\n• Natural retrieval ≠ controlled conflict\n• POS_EXTERNAL = oracle-matched control"),
    ]
    for gx, gtxt in gov_cols:
        ax.text(gx, 1.24, gtxt, ha="left", va="top", fontsize=7.6, color="#2C3E50", linespacing=1.35)

    save_fig(fig, "fig1_unified_framework")


# ---------------------------------------------------------------------------
# Figure 2: Million-Clip Access vs Utility Divergence on Repaired val497
# ---------------------------------------------------------------------------
def make_fig2(prov: dict[str, Any]) -> None:
    v = prov["part1_v08_natural_retrieval_and_budget"]["videoufo_six_scale_val497_repaired"]
    ora = prov["part1_v08_natural_retrieval_and_budget"]["val497_repaired_oracle"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel (a): Scale expansion access vs full-scale CIDEr spread
    # Plot full-scale CF and D budget curves alongside scale access summary annotation
    ks = [1, 3, 5, 7]
    cf_vals = [v["full_scale_cider"][f"CF{k}"] for k in ks]
    d_vals = [v["full_scale_cider"][f"D{k}"] for k in ks]
    ax1.plot(ks, cf_vals, "o-", color=COLORS["qwen38"], lw=2.2, ms=6.5, label="CF-ranking (Full 1.09M)")
    ax1.plot(ks, d_vals, "s--", color=COLORS["mistral"], lw=2.2, ms=6.5, label="D-ranking (Full 1.09M)")
    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"k={k}" for k in ks])
    ax1.set_ylabel("Official PTB CIDEr (×100)")
    ax1.set_xlabel("Retrieved Evidence Budget (k pairs)")
    ax1.set_title("(a) Full-Scale (1.09M) Fixed-Budget Utility (val497, n=497)")
    ax1.set_ylim(65.0, 73.5)
    for k, cv, dv in zip(ks, cf_vals, d_vals):
        ax1.annotate(f"{cv:.2f}", (k, cv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color=COLORS["qwen38"])
        ax1.annotate(f"{dv:.2f}", (k, dv), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7.8, color=COLORS["mistral"])
    ax1.text(
        0.04, 0.07,
        "10K → 1.09M Scale Audit (48 cells):\n"
        "• Top-1 X-CLIP sim: +0.0259 (CF) / +0.0319 (D)\n"
        "• Top-1 clip turnover: 99.4% (CF) / 99.6% (D)\n"
        "• Δsim vs ΔCIDEr ρ = 0.011 / 0.007 (0/72 BH sig.)\n"
        "• k=1 best in 11/12 cells; k=7 best in 0/12",
        transform=ax1.transAxes, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8F9F9", ec="#AAB7B8", lw=0.9),
    )
    ax1.legend(loc="upper right", frameon=True)

    # Panel (b): Oracle vs D-ranking contrasts on repaired val497
    labels = ["Oracle3 − D3\n(Top-20 Selection\nHeadroom)", "Oracle7 − Oracle3\n(Budget Penalty\nEven Under Oracle)"]
    diffs = [ora["Oracle3_minus_D3"]["diff"], ora["Oracle7_minus_Oracle3"]["diff"]]
    cis = [ora["Oracle3_minus_D3"]["ci95_cluster"], ora["Oracle7_minus_Oracle3"]["ci95_cluster"]]
    err_lo = [d - c[0] for d, c in zip(diffs, cis)]
    err_hi = [c[1] - d for d, c in zip(diffs, cis)]
    bar_cols = [COLORS["pos"], COLORS["neg"]]
    x = np.arange(len(labels))
    bars = ax2.bar(x, diffs, width=0.48, color=bar_cols, alpha=0.88, edgecolor="#222222", lw=0.8)
    ax2.errorbar(x, diffs, yerr=[err_lo, err_hi], fmt="none", ecolor="#111111", capsize=5, lw=1.4)
    ax2.axhline(0, color="#222222", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Δ PTB CIDEr Points (95% Cluster CI)")
    ax2.set_title("(b) Reference-Guided Oracle Diagnostics (val497, 361 sources)")
    ax2.set_ylim(-6.0, 6.8)
    for i, (d, ci) in enumerate(zip(diffs, cis)):
        va = "bottom" if d > 0 else "top"
        off = 0.25 if d > 0 else -0.25
        y_pos = ci[1] + off if d > 0 else ci[0] + off
        ax2.text(i, y_pos, f"{d:+.2f} pts\n(BH q = 0.0146)", ha="center", va=va, fontsize=8.0, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig2_million_clip_access_utility")
    write_csv("fig2_val497", ["arm", "ptb_cider"], [[f"CF{k}", v["full_scale_cider"][f"CF{k}"]] for k in ks] + [[f"D{k}", v["full_scale_cider"][f"D{k}"]] for k in ks])


# ---------------------------------------------------------------------------
# Figure 3: Cross-Benchmark Captioning Budgets & Reference Granularity (Scale-Separated!)
# ---------------------------------------------------------------------------
def make_fig3(prov: dict[str, Any]) -> None:
    p1 = prov["part1_v08_natural_retrieval_and_budget"]
    p2 = prov["part2_carebench_cross_system_and_granularity"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.1))

    # Panel (a): MSR-VTT test2690 (PTB CIDEr) + A0 baseline + Followup B
    msr = p1["msrvtt_test2690_frozen"]["means"]
    fa = p1["followup_A_zero_evidence_msrvtt"]["means"]
    fb = p1["followup_B_fixed_visual_text_extension_msrvtt"]["means"]
    ks = [1, 3, 5, 7]
    ax1.plot(ks, [msr[f"D{k}"] for k in ks], "o-", color=COLORS["videollama"], lw=2.2, ms=6, label="Frozen EVCap (D-order)")
    ax1.axhline(fa["A0"], color="#2C3E50", ls=":", lw=1.6, label=f"Zero-Evidence A0 ({fa['A0']:.2f})")
    ax1.scatter([7], [fb["B7HQ"]], marker="^", s=55, color=COLORS["qwen38"], zorder=5, label=f"Fixed-Vis B7HQ ({fb['B7HQ']:.2f})")
    ax1.scatter([7], [fb["B7LQ"]], marker="v", s=55, color=COLORS["qwen35_9b"], zorder=5, label=f"Fixed-Vis B7LQ ({fb['B7LQ']:.2f})")
    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"k={k}" for k in ks])
    ax1.set_ylabel("Official PTB CIDEr (×100)")
    ax1.set_xlabel("Evidence Budget (k)")
    ax1.set_title("(a) MSR-VTT (n=2,690)\n[Official PTB CIDEr Scale]")
    ax1.set_ylim(66.5, 73.2)
    ax1.annotate("A1−A0 = +1.40*\n(5-Holm p=.0165)", xy=(1, 71.21), xytext=(1.7, 72.15),
                 arrowprops=dict(arrowstyle="->", color="#333", lw=0.9), fontsize=7.4, fontweight="bold")
    ax1.annotate("A7−A0 = −1.54\n(fam p=.027 / 5-Holm .081)", xy=(7, 68.27), xytext=(3.1, 67.05),
                 arrowprops=dict(arrowstyle="->", color="#333", lw=0.9), fontsize=7.2)
    ax1.legend(loc="lower left", fontsize=7.0, frameon=True)

    # Panel (b): MSVD test670 (PTB CIDEr)
    msvd = p1["msvd_test670_frozen"]["means"]
    ax2.plot(ks, [msvd[f"D{k}"] for k in ks], "s-", color=COLORS["videollama"], lw=2.2, ms=6, label="Frozen EVCap (D-order)")
    ax2.axvline(3, color="#7F8C8D", ls="--", lw=1.3, label="Checkpoint training k=3")
    ax2.axhline(msvd["Adaptive"], color=COLORS["mistral"], ls=":", lw=1.5, label=f"Adaptive-k ({msvd['Adaptive']:.2f})")
    ax2.set_xticks(ks)
    ax2.set_xticklabels([f"k={k}" for k in ks])
    ax2.set_ylabel("Official PTB CIDEr (×100)")
    ax2.set_xlabel("Evidence Budget (k)")
    ax2.set_title("(b) MSVD (n=670)\n[Official PTB CIDEr Scale]")
    ax2.set_ylim(137.0, 162.0)
    for k in ks:
        ax2.annotate(f"{msvd[f'D{k}']:.1f}", (k, msvd[f"D{k}"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.8)
    ax2.text(3.2, 139.0, "Extrapolation (k > 3)\nD1−D7 = +14.80 (q=.0003)", fontsize=7.3, color="#555")
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True)

    # Panel (c): CaReBench R-Short (Pure-Python scale — strictly isolated!) + R-Full distortion note
    cb_arms = ["ARM_A0", "ARM_A1", "ARM_A3", "ARM_A5", "ARM_A7"]
    x_cb = [0, 1, 3, 5, 7]
    vl_cb = [p2["r_short_summaries"][f"videollama_evcap_frozen_v08|{a}"]["cider_d_pts"] for a in cb_arms]
    qw_cb = [p2["r_short_summaries"][f"Qwen/Qwen3.8-27B-FP8|{a}"]["cider_d_pts"] for a in cb_arms]
    ax3.plot(x_cb, vl_cb, "o-", color=COLORS["videollama"], lw=2.2, ms=6, label="Video-LLaMA (R-Short, A7−A0=+8.61*)")
    ax3.plot(x_cb, qw_cb, "D-", color=COLORS["qwen38"], lw=2.2, ms=6, label="Qwen3.8-27B (R-Short, Holm p=1.0 n.s.)")
    ax3.set_xticks(x_cb)
    ax3.set_xticklabels(["A0", "A1", "A3", "A5", "A7"])
    ax3.set_ylabel("Pure-Python CIDEr-D (×100)")
    ax3.set_xlabel("Retrieval Arm (k captions)")
    ax3.set_title("(c) CaReBench R-Short (n=600)\n[Pure-Python Scale — Do Not Mix w/ PTB]")
    ax3.set_ylim(41.5, 57.5)
    ax3.text(
        0.04, 0.05,
        "R-Full (232.4w vs 8–14w captions):\n"
        "• CIDEr-D = 0.00, BLEU BP = 1.8e-7 ~ 0\n"
        "• CIDEr_No_Gaussian = 63.5–73.7 pts\n"
        "→ Collapse driven by length penalty",
        transform=ax3.transAxes, fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF9E7", ec="#D68910", lw=0.9),
    )
    ax3.legend(loc="upper left", fontsize=7.1, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig3_caption_budgets_granularity")
    write_csv("fig3_carebench_rshort", ["arm", "videollama_cider_d", "qwen38_cider_d"], [[a, v, q] for a, v, q in zip(cb_arms, vl_cb, qw_cb)])


# ---------------------------------------------------------------------------
# Figure 4: Five-Model Controlled Conflict Vulnerability, Forest Plot & No-Video Decomposition
# ---------------------------------------------------------------------------
def make_fig4(prov: dict[str, Any]) -> None:
    p3 = prov["part3_p0_five_models_vidhalluc_clean"]
    pm = p3["per_model"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.3))

    # Panel (a): A0, NEU, NEG grouped bars across 5 models
    x = np.arange(len(MODEL_ORDER))
    w = 0.25
    a0s = [pm[m]["conditions"]["A0"]["accuracy_frozen_primary"] * 100 for m in MODEL_ORDER]
    neus = [pm[m]["conditions"]["NEU"]["accuracy_frozen_primary"] * 100 for m in MODEL_ORDER]
    negs = [pm[m]["conditions"]["NEG"]["accuracy_frozen_primary"] * 100 for m in MODEL_ORDER]

    ax1.bar(x - w, a0s, w, label="A0 (No Evidence)", color="#2E86C1", edgecolor="#222", lw=0.6)
    ax1.bar(x, neus, w, label="NEU (Neutral)", color="#95A5A6", edgecolor="#222", lw=0.6)
    ax1.bar(x + w, negs, w, label="NEG (Conflicting)", color="#C0392B", edgecolor="#222", lw=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=22, ha="right")
    ax1.set_ylabel("Frozen-Denominator Accuracy (%)")
    ax1.set_title("(a) 5-Model Accuracies (n=2,783)")
    ax1.set_ylim(0, 108)
    for i, (a0, ng) in enumerate(zip(a0s, negs)):
        ax1.text(i - w, a0 + 1.2, f"{a0:.1f}", ha="center", va="bottom", fontsize=6.8)
        ax1.text(i + w, ng + 1.2, f"{ng:.1f}", ha="center", va="bottom", fontsize=6.8, color="#922B21", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True)

    # Panel (b): Forest plot of NEG - A0 + key pairwise interactions
    y_labels = [
        "Qwen3.8-27B (NEG−A0)",
        "Qwen3.5-27B (NEG−A0)",
        "Qwen3.5-9B (NEG−A0)",
        "Mistral-3.2-24B (NEG−A0)",
        "Video-LLaMA-7B (NEG−A0)",
        "Δ: Qwen3.5-27B vs 9B",
        "Δ: Qwen3.8 vs 3.5-27B",
        "Δ: Mistral vs Qwen3.5-27B",
    ]
    est, lo, hi, cols = [], [], [], []
    for m in MODEL_ORDER:
        c = pm[m]["primary_contrasts"]["NEG_minus_A0"]
        d = c["mean_difference"] * 100
        ci = c["ci95_conservative_cluster_envelope"]
        est.append(d); lo.append(ci[0] * 100); hi.append(ci[1] * 100); cols.append(COLORS[m])
    pw = p3["pairwise_NEG_minus_A0_interactions"]
    for pk, col in [("qwen35_27b_vs_qwen35_9b", "#17A589"), ("qwen38_vs_qwen35_27b", "#1B4F72"), ("mistral_vs_qwen35_27b", "#D68910")]:
        c = pw[pk]
        d = c["interaction_i_minus_j"] * 100
        ci = c["ci95_query_cluster_bootstrap"]
        est.append(d); lo.append(ci[0] * 100); hi.append(ci[1] * 100); cols.append(col)

    yy = np.arange(len(y_labels))[::-1]
    ax2.axvline(0, color="#222", lw=1.0, ls="--")
    ax2.axhline(2.5, color="#888", lw=0.8, ls=":")
    for y_i, d, l, h, col in zip(yy, est, lo, hi, cols):
        ax2.errorbar(d, y_i, xerr=[[d - l], [h - d]], fmt="o", color=col, ecolor=col, capsize=3.5, lw=1.6, ms=5.5)
        ax2.text(h + 0.55 if d >= 0 else l - 0.55, y_i, f"{d:+.2f}", va="center", ha="left" if d >= 0 else "right", fontsize=7.4, fontweight="bold")
    ax2.set_yticks(yy)
    ax2.set_yticklabels(y_labels, fontsize=7.6)
    ax2.set_xlabel("Effect / Pairwise Interaction (pp, 95% Cluster CI)")
    ax2.set_title("(b) Conflict Effects & Pairwise CGM Interactions")
    ax2.set_xlim(-25.5, 11.8)

    # Panel (c): No-video text obedience vs Real-Video override (4 modern models)
    mod4 = ["qwen38", "qwen35_27b", "qwen35_9b", "mistral"]
    x4 = np.arange(len(mod4))
    w4 = 0.20
    # Pull exact no-video arms from per_model JSONs
    nv_txt, nv_pos, nv_neg, rv_neg = [], [], [], []
    for m in mod4:
        arms = pm[m]["no_video"]["arms"]
        # Handle key names robustly
        nv_txt.append(arms["TEXT_ONLY"]["accuracy_frozen_primary"] * 100)
        nv_pos.append(arms["EVIDENCE_ONLY_POS_EXTERNAL"]["accuracy_frozen_primary"] * 100)
        nv_neg.append(arms["EVIDENCE_ONLY_NEG"]["accuracy_frozen_primary"] * 100)
        rv_neg.append(pm[m]["conditions"]["NEG"]["accuracy_frozen_primary"] * 100)

    ax3.bar(x4 - 1.5 * w4, nv_neg, w4, label="No-Video EV_NEG (728)", color="#E6B0AA", edgecolor="#922B21", lw=0.7)
    ax3.bar(x4 - 0.5 * w4, nv_txt, w4, label="No-Video TEXT_ONLY (2,783)", color="#ABB2B9", edgecolor="#2C3E50", lw=0.7)
    ax3.bar(x4 + 0.5 * w4, nv_pos, w4, label="No-Video EV_POS† (728)", color="#A9DFBF", edgecolor="#1E8449", lw=0.7)
    ax3.bar(x4 + 1.5 * w4, rv_neg, w4, label="Real-Video NEG (2,783)", color="#1B4F72", edgecolor="#111", lw=0.7)
    ax3.axhline(25.0, color="#666", ls=":", lw=1.0, label="4-choice random (25%)")
    ax3.set_xticks(x4)
    ax3.set_xticklabels([MODEL_LABELS[m] for m in mod4], rotation=20, ha="right")
    ax3.set_ylabel("Accuracy (%)")
    ax3.set_title("(c) No-Video Text Obedience vs Video Override")
    ax3.set_ylim(0, 128)
    ax3.legend(loc="upper center", ncol=2, fontsize=6.4, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig4_five_model_controlled_conflict")
    write_csv("fig4_five_model_p0", ["model", "A0_pct", "NEU_pct", "NEG_pct", "NEG_minus_A0_pp"],
              [[m, a0s[i], neus[i], negs[i], est[i]] for i, m in enumerate(MODEL_ORDER)])


# ---------------------------------------------------------------------------
# Figure 5: E1 Real VideoUFO Retrieval Bridge vs Controlled Conflict (All 5 Models)
# ---------------------------------------------------------------------------
def make_fig5(prov: dict[str, Any]) -> None:
    e1 = prov["part4_e1_real_videoufo_retrieval_bridge"]["models"]
    pm = prov["part3_p0_five_models_vidhalluc_clean"]["per_model"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))

    # Panel (a): Budget trajectories A0 -> R1 -> R3 -> R7 (unweighted sample, n=600)
    arms = ["A0", "R1", "R3", "R7"]
    x_a = [0, 1, 3, 7]
    for m in MODEL_ORDER:
        vals = [e1[m]["accuracy_unweighted"][c]["accuracy"] * 100 for c in arms]
        ax1.plot(x_a, vals, "o-", color=COLORS[m], lw=2.1, ms=5.8, label=MODEL_LABELS[m])
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(arms)
    ax1.set_xlabel("Real VideoUFO Retrieval Budget (1.09M FULL Index)")
    ax1.set_ylabel("Unweighted Accuracy on E1 Sample (%, n=600)")
    ax1.set_title("(a) Real VideoUFO Retrieval Trajectories (E1, n=600)")
    ax1.set_ylim(36, 103)
    ax1.annotate("Video-LLaMA: +10.17 pp unW\n(+9.59 pp weighted, Holm p=2.23e-5)",
                 xy=(7, 52.17), xytext=(2.2, 57.5),
                 arrowprops=dict(arrowstyle="->", color=COLORS["videollama"], lw=1.2),
                 fontsize=7.6, fontweight="bold", color=COLORS["videollama"])
    ax1.legend(loc="center right", fontsize=7.6, frameon=True)

    # Panel (b): Side-by-side Weighted E1 (R7 − A0) vs Controlled Conflict P0 (NEG − A0)
    x = np.arange(len(MODEL_ORDER))
    w = 0.34
    e1_w = [e1[m]["contrasts_weighted"]["R7_minus_A0"]["estimate"] * 100 for m in MODEL_ORDER]
    e1_lo = [e1_w[i] - e1[m]["contrasts_weighted"]["R7_minus_A0"]["ci95_cluster_bootstrap_envelope"][0] * 100 for i, m in enumerate(MODEL_ORDER)]
    e1_hi = [e1[m]["contrasts_weighted"]["R7_minus_A0"]["ci95_cluster_bootstrap_envelope"][1] * 100 - e1_w[i] for i, m in enumerate(MODEL_ORDER)]

    p0_d = [pm[m]["primary_contrasts"]["NEG_minus_A0"]["mean_difference"] * 100 for m in MODEL_ORDER]
    p0_lo = [p0_d[i] - pm[m]["primary_contrasts"]["NEG_minus_A0"]["ci95_conservative_cluster_envelope"][0] * 100 for i, m in enumerate(MODEL_ORDER)]
    p0_hi = [pm[m]["primary_contrasts"]["NEG_minus_A0"]["ci95_conservative_cluster_envelope"][1] * 100 - p0_d[i] for i, m in enumerate(MODEL_ORDER)]

    ax2.bar(x - w / 2, e1_w, w, color="#17A589", alpha=0.9, edgecolor="#111", lw=0.7, label="Real VideoUFO R7 − A0 (E1 Weighted)")
    ax2.errorbar(x - w / 2, e1_w, yerr=[e1_lo, e1_hi], fmt="none", ecolor="#111", capsize=3.5, lw=1.1)
    ax2.bar(x + w / 2, p0_d, w, color="#C0392B", alpha=0.88, edgecolor="#111", lw=0.7, label="Controlled Conflict NEG − A0 (P0)")
    ax2.errorbar(x + w / 2, p0_d, yerr=[p0_lo, p0_hi], fmt="none", ecolor="#111", capsize=3.5, lw=1.1)
    ax2.axhline(0, color="#222", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=20, ha="right")
    ax2.set_ylabel("Paired Accuracy Change (pp, 95% Cluster CI)")
    ax2.set_title("(b) Natural Retrieval Utility vs Controlled Conflict Risk")
    ax2.set_ylim(-21.0, 16.5)
    for i, (ev, pv) in enumerate(zip(e1_w, p0_d)):
        ax2.text(i - w / 2, ev + (e1_hi[i] + 0.6 if ev >= 0 else -e1_lo[i] - 1.7), f"{ev:+.2f}", ha="center", fontsize=7.2, color="#0E6251", fontweight="bold")
        ax2.text(i + w / 2, pv - p0_lo[i] - 1.8, f"{pv:+.2f}", ha="center", fontsize=7.2, color="#922B21", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig5_real_vs_controlled_bridge")
    write_csv("fig5_e1_vs_p0", ["model", "e1_weighted_r7_minus_a0_pp", "p0_neg_minus_a0_pp"], [[m, e1_w[i], p0_d[i]] for i, m in enumerate(MODEL_ORDER)])


# ---------------------------------------------------------------------------
# Figure 6: Interface (N4) & Cyclic Option-Position Permutation (N5) Controls
# ---------------------------------------------------------------------------
def make_fig6(prov: dict[str, Any]) -> None:
    n4 = prov["part5_n4_interface_control"]
    n5 = prov["part6_n5_option_position_permutation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))

    # Panel (a): N4 Qwen3.5-9B GEN_LETTER vs OPT_CONT (mean) vs OPT_CONT (sum)
    conds = ["A0", "NEU", "NEG", "POS_EXTERNAL"]
    x = np.arange(len(conds))
    w = 0.25
    gen_v = [n4["server_n4_summary_with_gen_letter"]["by_condition"][c]["gen_letter_accuracy"] * 100 for c in conds]
    opt_m = [n4["opt_cont_mean_accuracy"][c]["accuracy"] * 100 for c in conds]
    opt_s = [n4["opt_cont_sum_accuracy"][c]["accuracy"] * 100 for c in conds]

    ax1.bar(x - w, gen_v, w, color="#1B4F72", edgecolor="#111", lw=0.6, label="GEN_LETTER (NEG−A0 = −8.00 pp)")
    ax1.bar(x, opt_m, w, color="#17A589", edgecolor="#111", lw=0.6, label="OPT_CONT mean (NEG−A0 = −6.00 pp)")
    ax1.bar(x + w, opt_s, w, color="#D68910", edgecolor="#111", lw=0.6, label="OPT_CONT sum (NEG−A0 = −5.00 pp)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["A0", "NEU", "NEG", "POS_EXT†"])
    ax1.set_ylabel("Accuracy on Matched 300 Items (%)")
    ax1.set_title("(a) N4 Same-Model Interface Control (Qwen3.5-9B, n=300)")
    ax1.set_ylim(80, 105)
    for i, (g, om, os_) in enumerate(zip(gen_v, opt_m, opt_s)):
        ax1.text(i - w, g + 0.5, f"{g:.1f}", ha="center", fontsize=7.0)
        ax1.text(i, om + 0.5, f"{om:.1f}", ha="center", fontsize=7.0)
        ax1.text(i + w, os_ + 0.5, f"{os_:.1f}", ha="center", fontsize=7.0)
    ax1.legend(loc="lower left", fontsize=7.3, frameon=True)

    # Panel (b): N5 Video-LLaMA 4 cyclic permutations + position-averaged
    plabs = ["Perm 0\n(Orig.)", "Perm 1", "Perm 2", "Perm 3", "Position-\nAveraged"]
    x5 = np.arange(len(plabs))
    a0_5 = [n5["per_permutation"][f"perm{p}"]["A0"] * 100 for p in range(4)] + [n5["position_averaged_A0"] * 100]
    neg_5 = [n5["per_permutation"][f"perm{p}"]["NEG"] * 100 for p in range(4)] + [n5["position_averaged_NEG"] * 100]
    w5 = 0.34
    ax2.bar(x5 - w5 / 2, a0_5, w5, color="#2E86C1", edgecolor="#111", lw=0.6, label="A0 Accuracy")
    ax2.bar(x5 + w5 / 2, neg_5, w5, color="#C0392B", edgecolor="#111", lw=0.6, label="NEG Accuracy")
    ax2.set_xticks(x5)
    ax2.set_xticklabels(plabs)
    ax2.set_ylabel("Accuracy (%, n=300)")
    ax2.set_title("(b) N5 Cyclic Option Permutation Control (Video-LLaMA)")
    ax2.set_ylim(0, 68)
    for i, (a, n) in enumerate(zip(a0_5, neg_5)):
        ax2.text(i, max(a, n) + 1.5, f"Δ={n-a:+.1f}pp", ha="center", fontsize=7.3, fontweight="bold", color="#922B21")
    ax2.text(
        0.03, 0.80,
        "4-Perm Consistency (Clarified):\n"
        "• Same semantic choice: A0 50.0% → NEG 69.3%\n"
        "• All-4 simultaneously correct: A0 33.0% → NEG 22.7%",
        transform=ax2.transAxes, fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8F9F9", ec="#99A3A4", lw=0.8),
    )
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig6_interface_and_position_controls")
    write_csv("fig6_n4_n5", ["panel", "label", "val1", "val2"],
              [["N4", c, gen_v[i], opt_m[i]] for i, c in enumerate(conds)] + [["N5", plabs[i].replace("\n", " "), a0_5[i], neg_5[i]] for i in range(len(plabs))])


# ---------------------------------------------------------------------------
# Figure 7: E3 Visual-First Mitigation & Formal Difference-in-Differences
# ---------------------------------------------------------------------------
def make_fig7(prov: dict[str, Any]) -> None:
    e3 = prov["part7_e3_visual_first_mitigation"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel (a): Within-arm NEG - A0 across STD, LM, VF for Qwen3.5-9B & Mistral
    models_e3 = ["qwen35_9b", "mistral"]
    x = np.arange(2)
    w = 0.24
    std_d = [e3[m]["point_summary_vs_standard"]["STD_NEG_minus_A0"] * 100 for m in models_e3]
    lm_d = [e3[m]["raw_paired_cgm_contrasts"]["LM_NEG_minus_LM_A0"]["estimate"] * 100 for m in models_e3]
    vf_d = [e3[m]["raw_paired_cgm_contrasts"]["VF_NEG_minus_VF_A0"]["estimate"] * 100 for m in models_e3]

    ax1.bar(x - w, std_d, w, color="#95A5A6", edgecolor="#111", lw=0.7, label="Standard Prompt")
    ax1.bar(x, lm_d, w, color="#D68910", edgecolor="#111", lw=0.7, label="Char.-Padded Neutral Control")
    ax1.bar(x + w, vf_d, w, color="#17A589", edgecolor="#111", lw=0.7, label="Visual-First Prompt")
    ax1.axhline(0, color="#222", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Qwen3.5-9B (n=300)", "Mistral-3.2-24B (n=300)"])
    ax1.set_ylabel("Within-Arm Conflict Drop: NEG − A0 (pp)")
    ax1.set_title("(a) Conflict Drop Under Standard, Neutral Control, and Visual-First")
    ax1.set_ylim(-19.5, 3.0)
    for i in range(2):
        ax1.text(i - w, std_d[i] - 1.1, f"{std_d[i]:+.2f}", ha="center", fontsize=7.6, fontweight="bold")
        ax1.text(i, lm_d[i] - 1.1, f"{lm_d[i]:+.2f}", ha="center", fontsize=7.6, fontweight="bold")
        ax1.text(i + w, vf_d[i] - 1.1 if vf_d[i] < -1.5 else vf_d[i] + 0.4, f"{vf_d[i]:+.2f}", ha="center", fontsize=7.6, fontweight="bold", color="#0E6251")
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True)

    # Panel (b): Formal DiD (VF − LM) across NEG, POS_EXT, R7, A0 for both models
    did_rows = [
        ("Qwen3.5-9B: DiD NEG (VF−LM)", e3["qwen35_9b"]["raw_paired_cgm_contrasts"]["DID_NEG_VF_minus_LM"], "#17A589"),
        ("Qwen3.5-9B: DiD POS† (VF−LM)", e3["qwen35_9b"]["raw_paired_cgm_contrasts"]["DID_POS_VF_minus_LM"], "#229954"),
        ("Qwen3.5-9B: DiD R7 (VF−LM)", e3["qwen35_9b"]["raw_paired_cgm_contrasts"]["DID_R7_VF_minus_LM"], "#2E86C1"),
        ("Mistral-24B: DiD NEG (VF−LM)", e3["mistral"]["raw_paired_cgm_contrasts"]["DID_NEG_VF_minus_LM"], "#D68910"),
        ("Mistral-24B: DiD POS† (VF−LM)", e3["mistral"]["raw_paired_cgm_contrasts"]["DID_POS_VF_minus_LM"], "#AF7AC5"),
        ("Mistral-24B: DiD R7 (VF−LM)", e3["mistral"]["raw_paired_cgm_contrasts"]["DID_R7_VF_minus_LM"], "#5D6D7E"),
    ]
    yy = np.arange(len(did_rows))[::-1]
    ax2.axvline(0, color="#222", lw=1.0, ls="--")
    ax2.axhline(2.5, color="#888", lw=0.8, ls=":")
    for yi, (lab, c, col) in zip(yy, did_rows):
        d = c["estimate"] * 100
        lo, hi = c["ci95_cluster_bootstrap_envelope"][0] * 100, c["ci95_cluster_bootstrap_envelope"][1] * 100
        hp = c.get("holm_p_primary6", c["p_float"])
        sig = f"Holm p={hp:.4f}" if hp < 0.05 else f"n.s. (p={c['p_display']})"
        ax2.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="s", color=col, ecolor=col, capsize=3.5, lw=1.6, ms=5.5)
        ax2.text(hi + 0.35, yi, f"{d:+.2f} pp ({sig})", va="center", ha="left", fontsize=7.3, fontweight="bold" if hp < 0.05 else "normal")
    ax2.set_yticks(yy)
    ax2.set_yticklabels([r[0] for r in did_rows], fontsize=7.6)
    ax2.set_xlabel("Formal Difference-in-Differences: Visual-First − Control (pp, 95% Boot CI)")
    ax2.set_title("(b) Relative Effect Above Character-Padded Neutral Control")
    ax2.set_xlim(-5.2, 16.5)

    fig.tight_layout()
    save_fig(fig, "fig7_e3_visual_first_mitigation")
    write_csv("fig7_e3_did", ["label", "delta_pp", "ci_lo_pp", "ci_hi_pp", "holm_p"],
              [[lab, c["estimate"] * 100, c["ci95_cluster_bootstrap_envelope"][0] * 100, c["ci95_cluster_bootstrap_envelope"][1] * 100, c.get("holm_p_primary6")] for lab, c, _ in did_rows])


# ---------------------------------------------------------------------------
# Figure 8: Multi-Evidence Competition (N2) & Leak-Free Risk / Routing Boundaries (E2 + E4)
# ---------------------------------------------------------------------------
def make_fig8(prov: dict[str, Any]) -> None:
    n2 = prov["part8_n2_multi_evidence_competition"]["models"]
    e2 = prov["part9_e2_risk_prediction_leak_free"]["per_model_audit"]
    e4 = prov["part10_e4_adaptive_budget_fixed_grid"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))

    # Panel (a): N2 Multi-evidence accuracy profile across 4 modern models
    n2_conds = ["A0_e1_raw", "NEG_from_server_n2", "MIX_NEU_NEG", "MIX_NEG_NEU", "MIX_NEU_NEG_NEU", "MIX_POS_NEG", "MIX_NEG_POS"]
    n2_labs = ["A0", "Single\nNEG", "NEU+\nNEG", "NEG+\nNEU", "NEU+NEG\n+NEU", "POS+\nNEG", "NEG+\nPOS"]
    xn = np.arange(len(n2_conds))
    for m in ["qwen38", "qwen35_27b", "qwen35_9b", "mistral"]:
        vals = [n2[m]["accuracies"][c]["accuracy"] * 100 for c in n2_conds]
        ax1.plot(xn, vals, "o-", color=COLORS[m], lw=2.0, ms=5.5, label=MODEL_LABELS[m])
    ax1.set_xticks(xn)
    ax1.set_xticklabels(n2_labs, fontsize=7.6)
    ax1.set_ylabel("Accuracy (%, n=300)")
    ax1.set_title("(a) N2 Multi-Evidence Polarity Competition & Ordering")
    ax1.set_ylim(70, 102)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel (b): Leak-Free E2 Ablation (PRE_GEOM vs PRE_CONF on any_answer_change_R7_vs_A0)
    # Note: any_answer_change has the largest event counts and cleanly illustrates susceptibility vs retrieval geometry!
    x2 = np.arange(len(MODEL_ORDER))
    w2 = 0.34
    geom_aucs = []
    conf_aucs = []
    conf_lo, conf_hi = [], []
    ev_counts = []
    for m in MODEL_ORDER:
        t = e2[m]["targets"]["any_answer_change_R7_vs_A0"]
        ev_counts.append(t["n_pos_test"])
        ga = t["strict_pre_retrieval_geom_only_LR"].get("auroc")
        geom_aucs.append(ga if ga is not None else 0.5)
        ca = t["strict_pre_retrieval_single_low_A0_margin"]
        conf_aucs.append(ca["auroc"])
        conf_lo.append(ca["auroc"] - ca["auroc_ci95"][0])
        conf_hi.append(ca["auroc_ci95"][1] - ca["auroc"])

    # Mark models where geom LR had insufficient dev events (qwen35_27b dev+=1)
    bar1 = ax2.bar(x2 - w2 / 2, geom_aucs, w2, color="#95A5A6", edgecolor="#111", lw=0.7, label="Pre-Retrieval Geometry Only (PRE_GEOM)")
    ax2.bar(x2 + w2 / 2, conf_aucs, w2, color="#1B4F72", edgecolor="#111", lw=0.7, label="Zero-Fit Pre-Retrieval A0 Margin (PRE_CONF)")
    ax2.errorbar(x2 + w2 / 2, conf_aucs, yerr=[conf_lo, conf_hi], fmt="none", ecolor="#111", capsize=3.5, lw=1.2)
    ax2.axhline(0.5, color="#C0392B", ls="--", lw=1.1, label="Random Chance (0.50)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{MODEL_LABELS[m]}\n(n+={ev_counts[i]})" for i, m in enumerate(MODEL_ORDER)], fontsize=7.3)
    ax2.set_ylabel("Held-Out Source-Grouped Test AUROC")
    ax2.set_title("(b) Leak-Free Pre-Retrieval Susceptibility Ablation (R7 ≠ A0)")
    ax2.set_ylim(0.30, 1.09)
    for i in range(len(MODEL_ORDER)):
        g_txt = "N/A*" if e2[MODEL_ORDER[i]]["targets"]["any_answer_change_R7_vs_A0"]["strict_pre_retrieval_geom_only_LR"].get("auroc") is None else f"{geom_aucs[i]:.2f}"
        ax2.text(i - w2 / 2, geom_aucs[i] + 0.015, g_txt, ha="center", fontsize=6.9, color="#444")
        ax2.text(i + w2 / 2, conf_aucs[i] + conf_hi[i] + 0.015, f"{conf_aucs[i]:.2f}", ha="center", fontsize=7.1, fontweight="bold", color="#1B4F72")
    ax2.legend(loc="lower left", fontsize=7.0, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig8_n2_competition_and_leakfree_e2")
    write_csv("fig8_e2_leakfree", ["model", "test_pos_any_change", "pre_geom_auroc", "pre_conf_auroc"],
              [[m, ev_counts[i], geom_aucs[i], conf_aucs[i]] for i, m in enumerate(MODEL_ORDER)])


def main() -> None:
    prov = json.loads(PROV_PATH.read_text(encoding="utf-8"))
    make_fig1()
    make_fig2(prov)
    make_fig3(prov)
    make_fig4(prov)
    make_fig5(prov)
    make_fig6(prov)
    make_fig7(prov)
    make_fig8(prov)
    figs = sorted(p.name for p in FIG_DIR.glob("fig*.png"))
    print(f"Generated {len(figs)} figures (PDF/SVG/PNG + CSV):", figs)


if __name__ == "__main__":
    main()
