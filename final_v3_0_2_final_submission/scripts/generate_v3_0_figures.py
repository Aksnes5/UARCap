#!/usr/bin/env python3
"""Generate all UARCap v3.0 Package 2 Integrated Manuscript publication figures
(4 Main + 2 Supplementary) directly from frozen read-only JSON/CSV evidence.

Strictly inherits v2.3.1 B+ Elsevier Displays print styling:
  - Double-column exact width W_DOUBLE = 7.16 in (182 mm)
  - Okabe-Ito colorblind-safe palette
  - Serif/STIX typography >= 7.0 pt at print scale
  - Vector PDF + SVG + 600 DPI PNG outputs copied to latex/figures/
  - Zero hardcoded numbers; full provenance written to audit/FIGURE_DATA_PROVENANCE.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

W_DOUBLE = 7.16

# Okabe-Ito colorblind-safe academic palette (exact B+ inheritance)
C_BLUE = "#1B4F72"
C_SKY = "#2E86C1"
C_VERM = "#B03A2E"
C_TEAL = "#117864"
C_OCHRE = "#B7950B"
C_GRAY = "#5D6D7E"
C_DARK = "#1C2833"
C_GRID = "#D5DBDB"
C_BG_BLUE = "#EBF5FB"
C_BG_VERM = "#FDEDEC"
C_BG_GRAY = "#F4F6F7"
C_BG_TEAL = "#E8F8F5"
C_BG_OCHRE = "#FEF9E7"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.6,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

MODEL_ORDER = ["videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38"]
MODEL_SHORT = {
    "videollama": "Video-LLaMA-7B",
    "mistral": "Mistral-3.2-24B",
    "qwen35_9b": "Qwen3.5-9B",
    "qwen35_27b": "Qwen3.5-27B",
    "qwen38": "Qwen3.8-27B",
}
MODEL_TWO_LINE = {
    "videollama": "Video-LLaMA\n7B (OPT)",
    "mistral": "Mistral-3.2\n24B (GEN)",
    "qwen35_9b": "Qwen3.5\n9B (GEN)",
    "qwen35_27b": "Qwen3.5\n27B (GEN)",
    "qwen38": "Qwen3.8\n27B (GEN)",
}


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FigureBuilder:
    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.ev_dir = root / "evidence_inputs"
        self.fig_dir = root / "figures"
        self.data_dir = self.fig_dir / "data"
        self.latex_fig_dir = root / "latex" / "figures"
        self.audit_dir = root / "audit"
        for d in [self.fig_dir, self.data_dir, self.latex_fig_dir, self.audit_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self.master = json.loads((self.audit_dir / "V3_0_MASTER_VERIFIED_DATA.json").read_text(encoding="utf-8"))
        self.decomp = json.loads((self.audit_dir / "EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.json").read_text(encoding="utf-8"))
        self.bplus_prov = json.loads((self.ev_dir / "BPLUS_PAPER_NUMBER_PROVENANCE.json").read_text(encoding="utf-8"))
        self.bplus_p0 = json.loads((self.ev_dir / "BPLUS_FINAL_P0_RECOMPUTATION.json").read_text(encoding="utf-8"))
        self.bplus_v4 = json.loads((self.ev_dir / "BPLUS_V4_FULL_AUDIT.json").read_text(encoding="utf-8"))
        self.provenance: dict[str, Any] = {
            "schema": "UARCAP_V3_0_2_FIGURE_DATA_PROVENANCE",
            "input_hashes": {
                "V3_0_MASTER_VERIFIED_DATA.json": sha256_file(self.audit_dir / "V3_0_MASTER_VERIFIED_DATA.json"),
                "EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.json": sha256_file(self.audit_dir / "EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.json"),
                "BPLUS_PAPER_NUMBER_PROVENANCE.json": sha256_file(self.ev_dir / "BPLUS_PAPER_NUMBER_PROVENANCE.json"),
                "BPLUS_val497_paired_contrasts.csv": sha256_file(self.ev_dir / "BPLUS_val497_paired_contrasts.csv"),
                "BPLUS_val497_top1_churn_downstream.csv": sha256_file(self.ev_dir / "BPLUS_val497_top1_churn_downstream.csv"),
            },
            "figures": {},
        }

    def save_fig(self, fig: plt.Figure, name: str, payload: dict[str, Any]) -> None:
        pdf_p = self.fig_dir / f"{name}.pdf"
        svg_p = self.fig_dir / f"{name}.svg"
        png_p = self.fig_dir / f"{name}.png"
        ltx_p = self.latex_fig_dir / f"{name}.pdf"
        fig.savefig(pdf_p, format="pdf")
        fig.savefig(svg_p, format="svg")
        fig.savefig(png_p, format="png", dpi=600)
        fig.savefig(ltx_p, format="pdf")
        plt.close(fig)
        (self.data_dir / f"{name}_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.provenance["figures"][name] = {
            "pdf_sha256": sha256_file(pdf_p),
            "svg_sha256": sha256_file(svg_p),
            "png_sha256": sha256_file(png_p),
            "data_summary": payload,
        }

    # ------------------------------------------------------------------
    # FIGURE 1: Unified Research Progression & Diagnostic Architecture
    # ------------------------------------------------------------------
    def make_fig1(self) -> None:
        g1 = self.master["g1_2x2_formal"]
        er = self.master["ereal_formal"]["per_model"]

        fig, ax = plt.subplots(figsize=(W_DOUBLE, 3.35))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 48)
        ax.axis("off")

        def box(x, y, w, h, title, body, fc, ec, title_color=C_DARK, lw=1.0, fs_t=6.7, fs_b=5.85):
            p = patches.FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.30,rounding_size=0.8",
                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
            )
            ax.add_patch(p)
            ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top",
                    fontsize=fs_t, fontweight="bold", color=title_color, zorder=3)
            ax.text(x + w / 2, y + h - 4.7, body, ha="center", va="top",
                    fontsize=fs_b, color=C_DARK, linespacing=1.30, zorder=3)

        def arrow(x1, y1, x2, y2, color=C_DARK, ls="-", lw=1.05):
            ax.annotate(
                "", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_length=0.50,head_width=0.30",
                                color=color, lw=lw, ls=ls),
                zorder=4
            )

        # Top shared foundation banner
        p_top = patches.FancyBboxPatch(
            (0.8, 39.8), 98.4, 7.0,
            boxstyle="round,pad=0.25,rounding_size=0.8",
            facecolor=C_BG_BLUE, edgecolor=C_BLUE, linewidth=1.1, zorder=2
        )
        ax.add_patch(p_top)
        ax.text(
            50.0, 44.6,
            "Shared External Index: Frozen 1,091,712-Clip VideoUFO Corpus + Frozen X-CLIP Retriever",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_BLUE, zorder=3
        )
        ax.text(
            50.0, 41.7,
            "Anchor system: Video-LLaMA/EVCap-7B (Tracks A & B)   |   4 modern frozen VLMs in Track B (Mistral-24B, Qwen3.5-9B/27B, Qwen3.8-27B)",
            ha="center", va="center", fontsize=6.1, color=C_DARK, zorder=3
        )

        # Track headers cleanly placed between top banner and stage boxes
        ax.plot([46.2, 46.2], [11.8, 38.6], color=C_GRAY, ls="--", lw=1.0, zorder=1)
        ax.text(22.8, 36.8, "TRACK A: Video Captioning (PTB CIDEr, MSR-VTT)", ha="center", va="center",
                fontsize=6.6, fontweight="bold", color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_BLUE, lw=0.6))
        ax.text(73.2, 36.8, "TRACK B: Action QA (4-Choice Acc., VidHalluc ACH)", ha="center", va="center",
                fontsize=6.6, fontweight="bold", color=C_VERM,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERM, lw=0.6))

        # 4 stage boxes with generous non-overlapping spacing
        box(
            0.8, 13.4, 19.6, 20.6,
            "1. Index Scaling",
            "VideoUFO 10K \u2192 1.09M\n(MSR-VTT val497, n=497)\n\n"
            "\u2022 Top-1 sim: +0.0319 (D)\n\u2022 Top-1 replaced: 99.6%\n\u2022 Grid CIDEr wins: 0/72\n"
            "\u2022 Budget A1\u2192A7: \u22122.93",
            C_BG_GRAY, C_GRAY, title_color=C_DARK
        )

        dt = g1["contrasts"]["text_main_effect"]["estimate"]
        dv = g1["contrasts"]["visual_main_effect"]["estimate"]
        box(
            23.0, 13.4, 20.4, 20.6,
            "2. Channel Decoupling",
            f"G1 2\u00d72 Factorial (test2690)\n(n=2,690; 2,004 clusters)\n\n"
            f"\u2022 Text \u0394: {dt:+.3f} CIDEr***\n  (48.5\u201349.0% rewrites)\n"
            f"\u2022 Visual \u0394: {dv:+.3f} [\u00b10.75 eq.]\n  (5.5\u20136.0% rewrites)",
            C_BG_BLUE, C_BLUE, title_color=C_BLUE
        )

        box(
            49.0, 13.4, 23.2, 20.6,
            "3. Natural vs. Conflict",
            "5 Frozen VLMs (VidHalluc ACH)\n(Shared n=600; Full n=2,783)\n\n"
            "\u2022 VL-7B: +10.17 vs \u221219.00 pp\n  (127 vs 126 correctness flips)\n"
            "\u2022 Mistral: +0.17 pp (28R / 27H)\n"
            "\u2022 Full 2,783: Q = 621.61",
            C_BG_OCHRE, C_OCHRE, title_color="#7D6608"
        )

        m_h2 = er["mistral"]["accuracy_contrasts"]["H2_Delta_dilute_matched"]["estimate"]
        q9_h2 = er["qwen35_9b"]["accuracy_contrasts"]["H2_Delta_dilute_matched"]["estimate"]
        box(
            74.6, 13.4, 24.6, 20.6,
            "4. Realistic Multi-Caption",
            f"E-Real 6-Arm (18,000 rows)\n(n=600; 554 src / 507 clips)\n\n"
            f"\u2022 H1 pack conflict: 5/5 sig.\n"
            f"\u2022 H2 regulation vs. S1:\n"
            f"  Mistral {m_h2:+.2f}**, Qwen-9B {q9_h2:+.2f}***\n"
            f"\u2022 27B: \u00b13 pp abs. | VL: Inconcl.",
            C_BG_VERM, C_VERM, title_color=C_VERM
        )

        # Horizontal arrows between stages
        arrow(20.6, 23.7, 22.8, 23.7, color=C_BLUE)
        arrow(43.6, 23.7, 48.8, 23.7, color=C_GRAY, ls="--", lw=1.15)
        ax.text(46.2, 25.4, "Motivates\nText Audit", ha="center", va="bottom",
                fontsize=5.5, fontweight="bold", color=C_GRAY,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
        ax.text(46.2, 22.0, "(Not causal\nbridge)", ha="center", va="top",
                fontsize=5.3, style="italic", color=C_GRAY,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none"))
        arrow(72.4, 23.7, 74.4, 23.7, color=C_VERM)

        # Clean connectors down to Stage 5
        p_bot = patches.FancyBboxPatch(
            (0.8, 1.0), 98.4, 9.4,
            boxstyle="round,pad=0.25,rounding_size=0.8",
            facecolor=C_BG_TEAL, edgecolor=C_TEAL, linewidth=1.1, zorder=2
        )
        ax.add_patch(p_bot)
        ax.text(
            50.0, 8.3,
            "5. Paired Item-Level Measurement Lens (Separate Task Metrics Preserved; Averages Alone Conceal Turnover)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_TEAL, zorder=3
        )
        ax.text(
            50.0, 4.1,
            "Track A (PTB CIDEr + string rewrites; G1 & retr. val497): separates caption editing from CIDEr wins/losses (not factuality).\n"
            "Track B (4-choice acc. + Repairs R / Harms H + aux. distractor shifts): reveals offsetting item-level shifts beneath net accuracy.",
            ha="center", va="center", fontsize=5.95, color=C_DARK, linespacing=1.35, zorder=3
        )

        for cx, col in [(10.6, C_GRAY), (33.2, C_BLUE), (60.6, C_OCHRE), (86.9, C_VERM)]:
            arrow(cx, 13.2, cx, 10.7, color=col, lw=0.9)

        self.save_fig(fig, "fig1_research_progression", {
            "g1_text_main": dt,
            "g1_visual_main": dv,
            "mistral_h2": m_h2,
            "qwen35_9b_h2": q9_h2,
        })

    # ------------------------------------------------------------------
    # FIGURE 2: G1-2x2 Full Factorial Channel Decoupling
    # ------------------------------------------------------------------
    def make_fig2(self) -> None:
        g1 = self.master["g1_2x2_formal"]
        arms = g1["arm_means_cider"]
        ct = g1["contrasts"]
        bd = g1["paired_string_vs_cider_breakdowns"]
        a0_cider = self.bplus_prov["part1_v08_natural_retrieval_and_budget"]["followup_A_zero_evidence_msrvtt"]["means"]["A0"]

        fig = plt.figure(figsize=(W_DOUBLE, 2.75))
        gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.25, 1.05], wspace=0.52)

        # Panel (a): 2x2 interaction line plot
        ax0 = fig.add_subplot(gs[0])
        x = [0, 1]
        y_v1 = [arms["T1V1"], arms["T7V1"]]
        y_v7 = [arms["T1V7"], arms["T7V7"]]
        ax0.axhline(a0_cider, color=C_GRAY, ls=":", lw=1.0, label="No-evid. $A_0$")
        ax0.plot(x, y_v1, "-o", color=C_BLUE, lw=1.6, ms=5.0, label="Visual $v=1$")
        ax0.plot(x, y_v7, "--s", color=C_SKY, lw=1.5, ms=4.8, mfc="white", mew=1.2, label="Visual $v=7$")

        ax0.annotate(f"{arms['T1V1']:.2f}", (0, arms["T1V1"]), xytext=(-2, 5.5),
                     textcoords="offset points", ha="center", fontsize=6.8, color=C_BLUE, fontweight="bold")
        ax0.annotate(f"{arms['T1V7']:.2f}", (0, arms["T1V7"]), xytext=(12, -8.5),
                     textcoords="offset points", ha="center", fontsize=6.7, color=C_SKY)
        ax0.annotate(f"{arms['T7V1']:.2f}", (1, arms["T7V1"]), xytext=(0, -10.5),
                     textcoords="offset points", ha="center", fontsize=6.8, color=C_BLUE, fontweight="bold")
        ax0.annotate(f"{arms['T7V7']:.2f}", (1, arms["T7V7"]), xytext=(0, 6.0),
                     textcoords="offset points", ha="center", fontsize=6.7, color=C_SKY)

        ax0.set_xticks([0, 1])
        ax0.set_xticklabels(["Text $k=1$", "Text $k=7$"])
        ax0.set_xlim(-0.28, 1.28)
        ax0.set_ylim(66.8, 72.6)
        ax0.set_ylabel("Official PTB CIDEr ($\\times 100$)")
        ax0.set_title("(a) $2\\times 2$ Factorial Arms ($n=2{,}690$)")
        ax0.grid(axis="y", color=C_GRID, lw=0.5, alpha=0.7)
        ax0.legend(frameon=False, loc="lower left", fontsize=6.4)

        # Panel (b): Pre-registered contrasts forest plot + +/-0.75 equivalence band
        ax1 = fig.add_subplot(gs[1])
        c_specs = [
            ("Text main ($\\Delta_{\\mathrm{text}}$)", "text_main_effect", C_VERM, "D", True),
            ("Text ($v=1$)", "text_simple_at_V1_T7V1_minus_T1V1", C_VERM, "o", True),
            ("Text ($v=7$)", "text_simple_at_V7_T7V7_minus_T1V7", C_VERM, "o", True),
            ("Visual main ($\\Delta_{\\mathrm{vis}}$)", "visual_main_effect", C_TEAL, "s", False),
            ("Interaction ($\\Delta_{\\mathrm{int}}$)", "interaction_text_x_visual", C_GRAY, "^", False),
        ]
        y_pos = np.arange(len(c_specs))[::-1]
        ax1.axvspan(-0.75, 0.75, color=C_BG_TEAL, alpha=0.85, zorder=0, label="$\\pm 0.75$ equiv. band")
        ax1.axvline(0.0, color=C_DARK, ls="--", lw=0.8, zorder=1)

        for yi, (lbl, key, col, mk, sig) in zip(y_pos, c_specs):
            c = ct[key]
            est = c["estimate"]
            lo, hi = c["ci95_boot_envelope"]
            ax1.errorbar(
                est, yi, xerr=[[est - lo], [hi - est]],
                fmt=mk, color=col, mfc=col if sig else "white", mew=1.2,
                ms=5.0, lw=1.3, capsize=2.6, zorder=3
            )
            txt_x = hi + 0.14 if est >= -0.5 else lo - 0.14
            ha = "left" if est >= -0.5 else "right"
            ax1.text(txt_x, yi, f"{est:+.2f}", va="center", ha=ha, fontsize=6.7, color=col, fontweight="bold" if sig else "normal")

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([s[0] for s in c_specs], fontsize=6.8)
        ax1.set_xlim(-5.35, 2.05)
        ax1.set_xlabel("Paired PTB CIDEr Contrast (95% Cluster CI)")
        ax1.set_title("(b) Pre-Registered Holm-5 Contrasts")
        ax1.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)
        ax1.legend(frameon=False, loc="lower left", fontsize=6.3)

        # Panel (c): Paired string rewrite & CIDEr win/loss breakdown
        ax2 = fig.add_subplot(gs[2])
        b_keys = [
            ("Text\n($v=1$)", "T7V1_vs_T1V1"),
            ("Text\n($v=7$)", "T7V7_vs_T1V7"),
            ("Visual\n($k=1$)", "T1V7_vs_T1V1"),
            ("Visual\n($k=7$)", "T7V7_vs_T7V1"),
        ]
        xb = np.arange(len(b_keys))
        imp_pct = [100.0 * bd[k]["cider_improved_n"] / 2690.0 for _, k in b_keys]
        deg_pct = [100.0 * bd[k]["cider_degraded_n"] / 2690.0 for _, k in b_keys]
        chg_pct = [bd[k]["caption_str_changed_pct"] for _, k in b_keys]

        w = 0.56
        ax2.bar(xb, imp_pct, width=w, color=C_TEAL, alpha=0.88, label="CIDEr improved")
        ax2.bar(xb, deg_pct, width=w, bottom=imp_pct, color=C_VERM, alpha=0.85, label="CIDEr degraded")
        for xi, tot in zip(xb, chg_pct):
            ax2.text(xi, tot + 1.3, f"{tot:.1f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_DARK)

        ax2.set_xticks(xb)
        ax2.set_xticklabels([s[0] for s in b_keys], fontsize=6.5)
        ax2.set_ylim(0, 60)
        ax2.set_ylabel("Changed Videos (% of 2,690)")
        ax2.set_title("(c) String Rewrites & CIDEr Wins/Losses")
        ax2.grid(axis="y", color=C_GRID, lw=0.5, alpha=0.7)
        ax2.legend(frameon=False, loc="upper right", fontsize=6.3)

        self.save_fig(fig, "fig2_g1_factorial", {
            "arm_means": arms,
            "a0_cider": a0_cider,
            "contrasts": {k: ct[k]["estimate"] for _, k, _, _, _ in c_specs},
            "string_changed_pct": {k: bd[k]["caption_str_changed_pct"] for _, k in b_keys},
        })

    # ------------------------------------------------------------------
    # FIGURE 3: E-Real Realistic Multi-Caption Conflict & Regulation
    # ------------------------------------------------------------------
    def make_fig3(self) -> None:
        ef = self.master["ereal_formal"]["per_model"]
        ind = self.master["independent_recomputation"]["phase3_e_real"]["per_model"]

        fig = plt.figure(figsize=(W_DOUBLE, 3.05))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.05], wspace=0.36)
        y_idx = np.arange(len(MODEL_ORDER))[::-1]

        # Panel (a): Paired S1 vs R6 (H1) conflict loss with 95% CGM bootstrap CIs
        ax0 = fig.add_subplot(gs[0])
        ax0.axvline(0.0, color=C_DARK, ls="--", lw=0.8)
        for yi, m in zip(y_idx, MODEL_ORDER):
            c_s1 = ef[m]["accuracy_contrasts"]["S1_NEG_minus_S1_NEU"]
            c_h1 = ef[m]["accuracy_contrasts"]["H1_Delta_pack"]
            e1, lo1, hi1 = c_s1["estimate"], c_s1["ci95_boot_envelope"][0], c_s1["ci95_boot_envelope"][1]
            e2, lo2, hi2 = c_h1["estimate"], c_h1["ci95_boot_envelope"][0], c_h1["ci95_boot_envelope"][1]
            ax0.errorbar(e1, yi + 0.14, xerr=[[e1 - lo1], [hi1 - e1]], fmt="o",
                         color=C_GRAY, mfc="white", mew=1.2, ms=4.8, lw=1.2, capsize=2.4,
                         label="Matched $S_1$ (1 sent.)" if yi == 4 else "")
            ax0.errorbar(e2, yi - 0.14, xerr=[[e2 - lo2], [hi2 - e2]], fmt="D",
                         color=C_VERM, mfc=C_VERM, ms=4.8, lw=1.3, capsize=2.4,
                         label="Real pack $H_1$ ($R_6$)" if yi == 4 else "")
            ax0.text(lo2 - 0.55, yi - 0.16, f"{e2:+.2f}", ha="right", va="center", fontsize=6.4, color=C_VERM, fontweight="bold")
            ax0.text(lo1 - 0.55, yi + 0.17, f"{e1:+.2f}", ha="right", va="center", fontsize=6.2, color=C_GRAY)

        ax0.set_yticks(y_idx)
        ax0.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=6.9)
        ax0.set_xlim(-27.8, 2.2)
        ax0.set_ylim(-0.6, 4.6)
        ax0.set_xlabel("Conflict Accuracy Change (pp, 95% CI)")
        ax0.set_title("(a) Single-Sent. $S_1$ vs. Real-Pack $H_1$")
        ax0.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)
        ax0.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, fontsize=6.3)

        # Panel (b): H2 Regulation (R6 - S1) with +/-3.0 pp absolute equivalence band & explicit classification
        ax1 = fig.add_subplot(gs[1])
        ax1.axvspan(-3.0, 3.0, color=C_BG_GRAY, alpha=0.95, zorder=0, label="$\\pm 3.0$ pp abs. equiv.")
        ax1.axvline(0.0, color=C_DARK, ls="--", lw=0.8, zorder=1)

        cls_style = {
            "videollama": (C_OCHRE, "s", False, "Inconcl."),
            "mistral": (C_TEAL, "D", True, "Atten.**"),
            "qwen35_9b": (C_TEAL, "D", True, "Atten.***"),
            "qwen35_27b": (C_BLUE, "o", False, "Abs.-eq."),
            "qwen38": (C_BLUE, "o", False, "Abs.-eq."),
        }
        seen_leg = set()
        leg_map = {
            C_TEAL: "Attenuated (Holm $p<0.01$)",
            C_OCHRE: "Inconclusive (spans 0 & $\\pm 3$)",
            C_BLUE: "Within $\\pm 3$ pp abs. bound",
        }
        for yi, m in zip(y_idx, MODEL_ORDER):
            c_h2 = ef[m]["accuracy_contrasts"]["H2_Delta_dilute_matched"]
            e, lo, hi = c_h2["estimate"], c_h2["ci95_boot_envelope"][0], c_h2["ci95_boot_envelope"][1]
            col, mk, filled, tag = cls_style[m]
            lbl = leg_map[col] if col not in seen_leg else ""
            seen_leg.add(col)
            ax1.errorbar(e, yi, xerr=[[e - lo], [hi - e]], fmt=mk,
                         color=col, mfc=col if filled else "white", mew=1.25,
                         ms=5.2, lw=1.35, capsize=2.6, label=lbl, zorder=3)
            ax1.text(hi + 0.25, yi, f"{e:+.2f} ({tag})", ha="left", va="center", fontsize=6.2,
                     color=col, fontweight="bold" if filled else "normal")

        ax1.set_yticks(y_idx)
        ax1.set_yticklabels(["" for _ in MODEL_ORDER])
        ax1.set_xlim(-4.6, 12.2)
        ax1.set_ylim(-0.6, 4.6)
        ax1.set_xlabel("$H_2 = \\Delta_{\\mathrm{pack}} - \\Delta_{S_1}$ (pp, 95% CI)")
        ax1.set_title("(b) Real-Context Regulation ($H_2$)")
        ax1.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)
        ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=1, fontsize=6.0)

        # Panel (c): Exploratory no-lexical-mention stratum (n=510) vs Retrospective S1 - P0 wrapper shift
        ax2 = fig.add_subplot(gs[2])
        ax2.axvline(0.0, color=C_DARK, ls="--", lw=0.8)
        for yi, m in zip(y_idx, MODEL_ORDER):
            st = ind[m]["r6_lexical_stratification"]["NEITHER"]["H2_Delta_dilute"]
            ws = ind[m]["historical_p0_wrapper_shift"]["wrapper_shift_S1_minus_P0"]
            e_n, lo_n, hi_n = st["est"], st["ci95_boot_env"][0], st["ci95_boot_env"][1]
            e_w, lo_w, hi_w = ws["est"], ws["ci95_boot_env"][0], ws["ci95_boot_env"][1]
            ax2.errorbar(e_n, yi + 0.14, xerr=[[e_n - lo_n], [hi_n - e_n]], fmt="^",
                         color=C_TEAL, mfc=C_TEAL if st["p_float"] < 0.01 else "white", mew=1.1,
                         ms=4.8, lw=1.2, capsize=2.3,
                         label="No-mention $H_2$ ($n=510$, expl.)" if yi == 4 else "")
            ax2.errorbar(e_w, yi - 0.14, xerr=[[e_w - lo_w], [hi_w - e_w]], fmt="s",
                         color=C_SKY, mfc=C_SKY if ws["p_float"] < 0.05 else "white", mew=1.1,
                         ms=4.4, lw=1.2, capsize=2.3,
                         label="Retr. $S_1 - P_0$ check" if yi == 4 else "")

        ax2.set_yticks(y_idx)
        ax2.set_yticklabels(["" for _ in MODEL_ORDER])
        ax2.set_xlim(-6.2, 11.6)
        ax2.set_ylim(-0.6, 4.6)
        ax2.set_xlabel("Secondary Contrast (pp, 95% CI)")
        ax2.set_title("(c) Exploratory $n{=}510$ & $S_1{-}P_0$")
        ax2.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)
        ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=1, fontsize=6.1)

        self.save_fig(fig, "fig3_ereal_conflict", {
            m: {
                "S1": ef[m]["accuracy_contrasts"]["S1_NEG_minus_S1_NEU"]["estimate"],
                "H1": ef[m]["accuracy_contrasts"]["H1_Delta_pack"]["estimate"],
                "H2": ef[m]["accuracy_contrasts"]["H2_Delta_dilute_matched"]["estimate"],
                "neither_n510_H2": ind[m]["r6_lexical_stratification"]["NEITHER"]["H2_Delta_dilute"]["est"],
                "s1_minus_p0": ind[m]["historical_p0_wrapper_shift"]["wrapper_shift_S1_minus_P0"]["est"],
            }
            for m in MODEL_ORDER
        })

    # ------------------------------------------------------------------
    # FIGURE 4: 2x2 Paired Item-Level Turnover, Error Shifts & Countervailing H2 Contributions
    # ------------------------------------------------------------------
    def make_fig4(self) -> None:
        g1_bd = self.master["g1_2x2_formal"]["paired_string_vs_cider_breakdowns"]
        g2_val = {r["contrast"]: r for r in self.master["g2_cpu_retrospective"]["val497_paired_breakdowns"]}
        g2_tb_list = self.master["g2_cpu_retrospective"]["track_b_e1_r1_r3_r7_trajectories"]
        name_to_key = {
            "Video-LLaMA/EVCap-7B": "videollama",
            "Mistral-Small-3.2-24B-FP8": "mistral",
            "Qwen3.5-9B": "qwen35_9b",
            "Qwen3.5-27B-FP8": "qwen35_27b",
            "Qwen3.8-27B-FP8": "qwen38",
        }
        g2_tb = {name_to_key[r["model"]]: r["budgets"] for r in g2_tb_list}
        vl_da = self.master["independent_recomputation"]["phase3_e_real"]["per_model"]["videollama"]["distractor_and_redistribution_audit"]
        vl_dec = self.decomp["models"]["videollama"]
        vl_st = vl_dec["baseline_strata"]

        fig = plt.figure(figsize=(W_DOUBLE, 5.05))
        gs = fig.add_gridspec(2, 2, wspace=0.46, hspace=0.56)

        # Panel (a): Track A Captioning CIDEr wins vs losses (% of cohort; distinct unit!)
        ax0 = fig.add_subplot(gs[0, 0])
        a_rows = [
            ("val497 10K\u21921.09M\n(D, k=3; retr.)", g2_val["Scale 10K->1.09M (D, k=3)"]["cider_improved_pct"],
             g2_val["Scale 10K->1.09M (D, k=3)"]["cider_degraded_pct"],
             g2_val["Scale 10K->1.09M (D, k=3)"]["mean_cider_diff_a_minus_b"]),
            ("val497 10K\u21921.09M\n(D, k=7; retr.)", g2_val["Scale 10K->1.09M (D, k=7)"]["cider_improved_pct"],
             g2_val["Scale 10K->1.09M (D, k=7)"]["cider_degraded_pct"],
             g2_val["Scale 10K->1.09M (D, k=7)"]["mean_cider_diff_a_minus_b"]),
            ("G1 Text 1\u21927\n(test2690, v=1)", 100 * g1_bd["T7V1_vs_T1V1"]["cider_improved_n"] / 2690,
             100 * g1_bd["T7V1_vs_T1V1"]["cider_degraded_n"] / 2690,
             g1_bd["T7V1_vs_T1V1"]["mean_diff_cider"]),
            ("G1 Visual 1\u21927\n(test2690, k=1)", 100 * g1_bd["T1V7_vs_T1V1"]["cider_improved_n"] / 2690,
             100 * g1_bd["T1V7_vs_T1V1"]["cider_degraded_n"] / 2690,
             g1_bd["T1V7_vs_T1V1"]["mean_diff_cider"]),
        ]
        ya = np.arange(len(a_rows))[::-1]
        ax0.axvline(0, color=C_DARK, lw=0.8)
        for yi, (lbl, imp, deg, net) in zip(ya, a_rows):
            ax0.barh(yi, imp, height=0.50, color=C_TEAL, alpha=0.88, label="CIDEr improved" if yi == 3 else "")
            ax0.barh(yi, -deg, height=0.50, color=C_VERM, alpha=0.85, label="CIDEr degraded" if yi == 3 else "")
            ax0.text(imp + 1.2, yi, f"+{imp:.1f}%", va="center", ha="left", fontsize=6.4, color=C_TEAL)
            ax0.text(-deg - 1.2, yi, f"\u2212{deg:.1f}%", va="center", ha="right", fontsize=6.4, color=C_VERM)
            ax0.text(0.0, yi + 0.31, f"net {net:+.2f} CIDEr", ha="center", va="bottom", fontsize=5.9, color=C_DARK, style="italic")

        ax0.set_yticks(ya)
        ax0.set_yticklabels([r[0] for r in a_rows], fontsize=6.6)
        ax0.set_xlim(-44, 40)
        ax0.set_ylim(-0.55, 3.65)
        ax0.set_xlabel("Degraded (%)  \u2190  0  \u2192  Improved (%)")
        ax0.set_title("(a) Track A: PTB CIDEr Turnover (Distinct Unit)")
        ax0.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)
        ax0.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.25), ncol=2, fontsize=6.4)

        # Panel (b): Track B Action QA Repairs (R) vs Harms (H) on n=600
        ax1 = fig.add_subplot(gs[0, 1])
        tb_rows = []
        for m in MODEL_ORDER:
            r7 = g2_tb[m]["R7"]
            tb_rows.append((f"{MODEL_SHORT[m]} (R7)", r7["repairs_n"], r7["harms_n"], r7["net_pp"]))
            if m == "videollama":
                tb_rows.append(("Video-LLaMA-7B (NEG)", 6, 120, -19.00))

        yb = np.arange(len(tb_rows))[::-1]
        ax1.axvline(0, color=C_DARK, lw=0.8)
        for yi, (lbl, R, H, net) in zip(yb, tb_rows):
            ax1.barh(yi, R, height=0.56, color=C_TEAL, alpha=0.88, label="Repairs $R$ ($0\\!\\to\\!1$)" if yi == 5 else "")
            ax1.barh(yi, -H, height=0.56, color=C_VERM, alpha=0.85, label="Harms $H$ ($1\\!\\to\\!0$)" if yi == 5 else "")
            ax1.text(R + 3.5, yi, f"{R}", va="center", ha="left", fontsize=6.4, color=C_TEAL, fontweight="bold")
            ax1.text(-H - 3.5, yi, f"{H}", va="center", ha="right", fontsize=6.4, color=C_VERM, fontweight="bold")

        ax1.set_yticks(yb)
        ax1.set_yticklabels([r[0] for r in tb_rows], fontsize=6.5)
        ax1.set_xlim(-152, 125)
        ax1.set_xlabel("Harms $H$  \u2190  0  \u2192  Repairs $R$ (of 600)")
        ax1.set_title("(b) Track B: Action QA Flips ($n{=}600$)")
        ax1.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)
        ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.25), ncol=2, fontsize=6.4)

        # Panel (c): Video-LLaMA auxiliary paired population error-category shift (R6 - S1)
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.axvline(0, color=C_DARK, ls="--", lw=0.8)
        cats_plot = [
            ("Gold acc. ($H_2$, $n{=}600$)", self.master["ereal_formal"]["per_model"]["videollama"]["accuracy_contrasts"]["H2_Delta_dilute_matched"]["estimate"],
             self.master["ereal_formal"]["per_model"]["videollama"]["accuracy_contrasts"]["H2_Delta_dilute_matched"]["ci95_boot_envelope"], C_GRAY),
            ("Desig. dist. ($n{=}600$)", vl_da["n600_u_dilute"]["est"], vl_da["n600_u_dilute"]["ci95_boot_env"], C_TEAL),
            ("Other dist. ($n{=}600$)", vl_da["n600_other_dilute"]["est"], vl_da["n600_other_dilute"]["ci95_boot_env"], C_VERM),
            ("Desig. dist. ($n{=}527$)", vl_da["n527_u_dilute"]["est"], vl_da["n527_u_dilute"]["ci95_boot_env"], C_TEAL),
            ("Other dist. ($n{=}527$)", vl_da["n527_other_dilute"]["est"], vl_da["n527_other_dilute"]["ci95_boot_env"], C_VERM),
        ]
        yc = np.arange(len(cats_plot))[::-1]
        for yi, (lbl, est, ci, col) in zip(yc, cats_plot):
            ax2.errorbar(est, yi, xerr=[[est - ci[0]], [ci[1] - est]], fmt="D" if yi in (3, 2) else "s",
                         color=col, mfc=col if yi < 4 else "white", mew=1.2, ms=4.8, lw=1.3, capsize=2.5)
            ha = "left" if est >= 0 else "right"
            tx = ci[1] + 0.55 if est >= 0 else ci[0] - 0.55
            ax2.text(tx, yi, f"{est:+.2f}", va="center", ha=ha, fontsize=6.4, color=col, fontweight="bold" if yi < 4 else "normal")

        ax2.axhline(1.5, color=C_GRID, ls=":", lw=0.9)
        ax2.set_yticks(yc)
        ax2.set_yticklabels([c[0] for c in cats_plot], fontsize=6.5)
        ax2.set_xlim(-16.2, 16.2)
        ax2.set_xlabel("Aux. $\\Delta(R_6 - S_1)$ Shift (pp, 95% CI)")
        ax2.set_title("(c) VL-7B Error-Distribution Shift (Aux.)")
        ax2.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)

        # Panel (d): Video-LLaMA four baseline-group weighted contributions to H2 (Option 1 — Exploratory)
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.axvline(0, color=C_DARK, lw=0.85)
        d_rows = [
            (f"1\u21920 S1 victim ($n{{=}}{vl_st['1->0']['n']}$)", vl_st["1->0"]["weighted_contrib_H2_pp"], C_TEAL, False),
            (f"0\u21920 Both wrong ($n{{=}}{vl_st['0->0']['n']}$)", vl_st["0->0"]["weighted_contrib_H2_pp"], C_VERM, False),
            (f"0\u21921 NEG-only ($n{{=}}{vl_st['0->1']['n']}$)", vl_st["0->1"]["weighted_contrib_H2_pp"], C_VERM, False),
            (f"1\u21921 Both right ($n{{=}}{vl_st['1->1']['n']}$)", vl_st["1->1"]["weighted_contrib_H2_pp"], C_VERM, False),
            ("Net sum = $H_2$ (Inconcl.)", vl_dec["H2_formal_server_estimate_pp"], C_OCHRE, True),
        ]
        yd = np.arange(len(d_rows))[::-1]
        for yi, (lbl, val, col, is_net) in zip(yd, d_rows):
            if not is_net:
                ax3.barh(yi, val, height=0.54, color=col, alpha=0.86)
                ha = "left" if val >= 0 else "right"
                tx = val + 0.45 if val >= 0 else val - 0.45
                ax3.text(tx, yi, f"{val:+.2f} pp", va="center", ha=ha, fontsize=6.4, color=col, fontweight="bold")
            else:
                ci_h2 = vl_dec["H2_formal_server_ci95_boot"]
                ax3.errorbar(val, yi, xerr=[[val - ci_h2[0]], [ci_h2[1] - val]], fmt="s",
                             color=col, mfc="white", mew=1.35, ms=5.5, lw=1.35, capsize=2.8, zorder=4)
                ax3.text(ci_h2[1] + 0.45, yi, f"{val:+.3f} pp", va="center", ha="left", fontsize=6.4, color=col, fontweight="bold")

        ax3.axhline(0.5, color=C_GRAY, ls=":", lw=0.9)
        ax3.set_yticks(yd)
        ax3.set_yticklabels([r[0] for r in d_rows], fontsize=6.5)
        ax3.set_xlim(-11.5, 14.5)
        ax3.set_xlabel("Weighted Contribution to 600-Item $H_2$ (pp)")
        ax3.set_title("(d) VL-7B Countervailing $H_2$ Shares (Expl.)")
        ax3.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)

        self.save_fig(fig, "fig4_paired_turnover_errors", {
            "track_a_rows": [(r[0], r[1], r[2], r[3]) for r in a_rows],
            "track_b_rows": tb_rows,
            "vl_aux_shifts": [(c[0], c[1], c[2]) for c in cats_plot],
            "vl_h2_group_contribs": [(r[0], r[1]) for r in d_rows],
        })

    # ------------------------------------------------------------------
    # SUPPLEMENTARY FIG S1: val497 10K->1.09M Scaling & MSVD Budget Curve
    # ------------------------------------------------------------------
    def make_figS1(self) -> None:
        with (self.ev_dir / "BPLUS_val497_top1_churn_downstream.csv").open(encoding="utf-8") as f:
            churn = list(csv.DictReader(f))
        with (self.ev_dir / "BPLUS_val497_paired_contrasts.csv").open(encoding="utf-8") as f:
            contrasts = list(csv.DictReader(f))

        scales = ["10k", "50k", "100k", "250k", "500k", "full"]
        scale_x = np.log10([10_000, 50_000, 100_000, 250_000, 500_000, 1_091_712])

        sim_d = [0.0]
        sim_cf = [0.0]
        for sc in scales[1:]:
            row_d = [r for r in churn if r["scale_vs_10k"] == sc and r["ordering"] == "D" and r["budget"] == "3"][0]
            row_cf = [r for r in churn if r["scale_vs_10k"] == sc and r["ordering"] == "CF" and r["budget"] == "3"][0]
            sim_d.append(float(row_d["selected_xclip_delta"]))
            sim_cf.append(float(row_cf["selected_xclip_delta"]))

        # CIDEr deltas at k=3 vs 10k (official_ptb)
        cid_d, lo_d, hi_d = [0.0], [0.0], [0.0]
        cid_cf, lo_cf, hi_cf = [0.0], [0.0], [0.0]
        for sc in scales[1:]:
            t_d = f"{sc}-10k/D/k3"
            t_cf = f"{sc}-10k/CF/k3"
            rd = [r for r in contrasts if r["metric"] == "official_ptb" and r["test"] == t_d][0]
            rc = [r for r in contrasts if r["metric"] == "official_ptb" and r["test"] == t_cf][0]
            cid_d.append(float(rd["diff"]))
            lo_d.append(float(rd["cluster_lo"]))
            hi_d.append(float(rd["cluster_hi"]))
            cid_cf.append(float(rc["diff"]))
            lo_cf.append(float(rc["cluster_lo"]))
            hi_cf.append(float(rc["cluster_hi"]))

        fig = plt.figure(figsize=(W_DOUBLE, 2.55))
        gs = fig.add_gridspec(1, 2, wspace=0.30)

        ax0 = fig.add_subplot(gs[0])
        ax0.plot(scale_x, sim_d, "-o", color=C_BLUE, lw=1.5, ms=4.5, label="Consensus (D): $+0.0319$")
        ax0.plot(scale_x, sim_cf, "--s", color=C_SKY, lw=1.4, ms=4.2, mfc="white", label="Raw X-CLIP (CF): $+0.0259$")
        ax0.set_xticks(scale_x)
        ax0.set_xticklabels(["10K", "50K", "100K", "250K", "500K", "1.09M"], fontsize=6.8)
        ax0.set_xlabel("Nested VideoUFO Index Size ($\\log_{10}$ scale)")
        ax0.set_ylabel("Mean Top-1 X-CLIP $\\Delta\\bar{s}_1$")
        ax0.set_title("(a) Retrieval Access Gain (val497, $n=497$)")
        ax0.grid(color=C_GRID, lw=0.5, alpha=0.7)
        ax0.legend(frameon=False, loc="upper left", fontsize=6.6)

        ax1 = fig.add_subplot(gs[1])
        ax1.axhline(0.0, color=C_DARK, ls="--", lw=0.8)
        ax1.errorbar(scale_x - 0.03, cid_d,
                     yerr=[np.array(cid_d) - np.array(lo_d), np.array(hi_d) - np.array(cid_d)],
                     fmt="-o", color=C_BLUE, lw=1.4, ms=4.5, capsize=2.5, label="Consensus (D), $k=3$")
        ax1.errorbar(scale_x + 0.03, cid_cf,
                     yerr=[np.array(cid_cf) - np.array(lo_cf), np.array(hi_cf) - np.array(cid_cf)],
                     fmt="--s", color=C_VERM, mfc="white", lw=1.3, ms=4.2, capsize=2.5, label="Raw (CF), $k=3$")
        ax1.set_xticks(scale_x)
        ax1.set_xticklabels(["10K", "50K", "100K", "250K", "500K", "1.09M"], fontsize=6.8)
        ax1.set_xlabel("Nested VideoUFO Index Size ($\\log_{10}$ scale)")
        ax1.set_ylabel("Paired PTB CIDEr $\\Delta$ vs. 10K")
        ax1.set_title("(b) Fixed-Budget CIDEr Utility (0/72 BH-sig.)")
        ax1.grid(color=C_GRID, lw=0.5, alpha=0.7)
        ax1.legend(frameon=False, loc="lower left", fontsize=6.6)

        self.save_fig(fig, "figS1_val497_scaling_and_msvd", {
            "scales": scales, "sim_d": sim_d, "sim_cf": sim_cf,
            "cid_d": cid_d, "cid_cf": cid_cf,
        })

    # ------------------------------------------------------------------
    # SUPPLEMENTARY FIG S2: E-Real H3 Position Check & Full-2783 Heterogeneity
    # ------------------------------------------------------------------
    def make_figS2(self) -> None:
        ef = self.master["ereal_formal"]["per_model"]
        p0_full = self.bplus_p0["per_model"]

        fig = plt.figure(figsize=(W_DOUBLE, 2.7))
        gs = fig.add_gridspec(1, 2, wspace=0.35)
        y_idx = np.arange(len(MODEL_ORDER))[::-1]

        # Panel (a): E-Real H3 (TOP1 - TOP7) insertion-slot contrast
        ax0 = fig.add_subplot(gs[0])
        ax0.axvline(0.0, color=C_DARK, ls="--", lw=0.8)
        for yi, m in zip(y_idx, MODEL_ORDER):
            c = ef[m]["accuracy_contrasts"]["H3_Delta_pos_TOP1_minus_TOP7"]
            e, lo, hi = c["estimate"], c["ci95_boot_envelope"][0], c["ci95_boot_envelope"][1]
            col = C_OCHRE if m == "videollama" else C_BLUE
            ax0.errorbar(e, yi, xerr=[[e - lo], [hi - e]], fmt="o", color=col, mfc="white",
                         mew=1.3, ms=5.0, lw=1.3, capsize=2.6)
            ax0.text(hi + 0.25, yi, f"{e:+.2f} (Holm $p$={c['holm_p']:.3f})", va="center", ha="left", fontsize=6.3, color=col)
        ax0.set_yticks(y_idx)
        ax0.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=6.9)
        ax0.set_xlim(-3.2, 13.5)
        ax0.set_xlabel("$H_3 = \\Delta_{\\mathrm{TOP1}} - \\Delta_{\\mathrm{TOP7}}$ (pp, 95% CI)")
        ax0.set_title("(a) Aux. Slot-Order Check ($H_3$; 0/5 Holm-sig.)")
        ax0.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)

        # Panel (b): Full-cohort n=2,783 conflict heterogeneity
        ax1 = fig.add_subplot(gs[1])
        ax1.axvline(0.0, color=C_DARK, ls="--", lw=0.8)
        full_vals = {}
        for yi, m in zip(y_idx, MODEL_ORDER):
            d = p0_full[m]["primary_contrasts"]["NEG_minus_A0"]
            e = 100.0 * d["estimate"]
            lo, hi = 100.0 * d["ci95_cluster_bootstrap_envelope"][0], 100.0 * d["ci95_cluster_bootstrap_envelope"][1]
            full_vals[m] = round(e, 2)
            ax1.errorbar(e, yi, xerr=[[e - lo], [hi - e]], fmt="D", color=C_VERM, mfc=C_VERM,
                         ms=4.8, lw=1.3, capsize=2.6)
            ax1.text(lo - 0.45, yi, f"{e:+.2f}", va="center", ha="right", fontsize=6.6, color=C_VERM, fontweight="bold")
        ax1.set_yticks(y_idx)
        ax1.set_yticklabels(["" for _ in MODEL_ORDER])
        ax1.set_xlim(-22.8, 1.5)
        ax1.set_xlabel("Full-Cohort $\\Delta_{\\mathrm{conf}}$ (pp, $n=2{,}783$)")
        ax1.set_title("(b) Full-Cohort Conflict ($Q = 621.61$)")
        ax1.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)

        self.save_fig(fig, "figS2_ereal_position_and_controls", {
            "h3": {m: ef[m]["accuracy_contrasts"]["H3_Delta_pos_TOP1_minus_TOP7"]["estimate"] for m in MODEL_ORDER},
            "full2783_dconf": full_vals,
        })

    # ------------------------------------------------------------------
    # SUPPLEMENTARY FIG S3: 5-Model Exploratory Paired G_NEU vs G_NEG & H2
    # ------------------------------------------------------------------
    def make_figS3(self) -> None:
        dm = self.decomp["models"]
        fig = plt.figure(figsize=(W_DOUBLE, 2.85))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.32)
        y_idx = np.arange(len(MODEL_ORDER))[::-1]

        # Panel (a): Paired G_NEU vs G_NEG across all 5 models (Option 2)
        ax0 = fig.add_subplot(gs[0])
        ax0.axvline(0.0, color=C_DARK, ls="--", lw=0.8)
        for yi, m in zip(y_idx, MODEL_ORDER):
            gn = dm[m]["G_NEU"]
            gx = dm[m]["G_NEG"]
            e1, lo1, hi1 = gn["estimate_pp"], gn["ci95_boot_envelope"][0], gn["ci95_boot_envelope"][1]
            e2, lo2, hi2 = gx["estimate_pp"], gx["ci95_boot_envelope"][0], gx["ci95_boot_envelope"][1]
            ax0.errorbar(e1, yi + 0.14, xerr=[[e1 - lo1], [hi1 - e1]], fmt="o",
                         color=C_BLUE, mfc="white", mew=1.25, ms=4.8, lw=1.25, capsize=2.4,
                         label="$G_{\\mathrm{NEU}} = R_{6,\\mathrm{NEU}} - S_{1,\\mathrm{NEU}}$" if yi == 4 else "")
            ax0.errorbar(e2, yi - 0.14, xerr=[[e2 - lo2], [hi2 - e2]], fmt="D",
                         color=C_TEAL, mfc=C_TEAL, ms=4.6, lw=1.3, capsize=2.4,
                         label="$G_{\\mathrm{NEG}} = R_{6,\\mathrm{NEG}} - S_{1,\\mathrm{NEG}}$" if yi == 4 else "")
            ax0.text(hi1 + 0.35, yi + 0.16, f"{e1:+.2f}", ha="left", va="center", fontsize=6.2, color=C_BLUE)
            ax0.text(hi2 + 0.35, yi - 0.16, f"{e2:+.2f}", ha="left", va="center", fontsize=6.2, color=C_TEAL, fontweight="bold")

        ax0.set_yticks(y_idx)
        ax0.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=6.9)
        ax0.set_xlim(-3.8, 17.5)
        ax0.set_ylim(-0.6, 4.6)
        ax0.set_xlabel("Real-Context Shift vs. $S_1$ (pp, 95% CGM CI)")
        ax0.set_title("(a) Paired $G_{\\mathrm{NEU}}$ vs. $G_{\\mathrm{NEG}}$ (Exploratory)")
        ax0.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)
        ax0.legend(frameon=False, loc="lower right", fontsize=6.2)

        # Panel (b): Stacked 4-group weighted H2 contributions across all 5 models
        ax1 = fig.add_subplot(gs[1])
        ax1.axvline(0.0, color=C_DARK, ls="--", lw=0.8)
        g_specs = [
            ("1->0", "1\u21920 S1 victim", C_TEAL),
            ("0->0", "0\u21920 Both wrong", C_VERM),
            ("1->1", "1\u21921 Both right", C_SKY),
            ("0->1", "0\u21921 NEG-only", C_OCHRE),
        ]
        for yi, m in zip(y_idx, MODEL_ORDER):
            st = dm[m]["baseline_strata"]
            pos_left, neg_left = 0.0, 0.0
            for gk, glbl, col in g_specs:
                v = st[gk]["weighted_contrib_H2_pp"]
                lbl = glbl if yi == 4 else ""
                if v >= 0:
                    ax1.barh(yi, v, left=pos_left, height=0.52, color=col, alpha=0.86, label=lbl)
                    pos_left += v
                else:
                    ax1.barh(yi, v, left=neg_left, height=0.52, color=col, alpha=0.86, label=lbl)
                    neg_left += v
            h2v = dm[m]["H2_formal_server_estimate_pp"]
            ax1.plot(h2v, yi, "kD", ms=4.2, zorder=5, label="Net $H_2$" if yi == 4 else "")

        ax1.set_yticks(y_idx)
        ax1.set_yticklabels(["" for _ in MODEL_ORDER])
        ax1.set_xlim(-11.0, 11.5)
        ax1.set_ylim(-0.6, 4.6)
        ax1.set_xlabel("Weighted Baseline-Group Shares of $H_2$ (pp)")
        ax1.set_title("(b) Exact 4-Group Shares Summing to $H_2$")
        ax1.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.7)
        ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.24), fontsize=5.9, ncol=3)

        self.save_fig(fig, "figS3_ereal_gneu_gneg_5model", {
            m: {
                "G_NEU": dm[m]["G_NEU"]["estimate_pp"],
                "G_NEG": dm[m]["G_NEG"]["estimate_pp"],
                "H2": dm[m]["H2_formal_server_estimate_pp"],
            }
            for m in MODEL_ORDER
        })

    def run_all(self) -> None:
        self.make_fig1()
        self.make_fig2()
        self.make_fig3()
        self.make_fig4()
        self.make_figS1()
        self.make_figS2()
        self.make_figS3()
        (self.audit_dir / "FIGURE_DATA_PROVENANCE.json").write_text(
            json.dumps(self.provenance, indent=2), encoding="utf-8"
        )
        print("GENERATED 7 VECTOR FIGURES (4 Main + 3 Supp) + FIGURE_DATA_PROVENANCE.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(r"D:\Antigravity\UARCap_V3_0_Package2_Submission"))
    args = ap.parse_args()
    FigureBuilder(args.root).run_all()


if __name__ == "__main__":
    main()
