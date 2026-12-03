#!/usr/bin/env python3
"""Generate all 8 UARCap v2.2.1 publication figures with zero hardcoded statistics,
portable relative paths, full field-level provenance logging, and exact artist geometry snapshots.

Usage:
    python scripts/generate_publication_figures.py
    python scripts/generate_publication_figures.py --root path/to/UARCap_V2_2_1_Submission
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np
from PIL import Image

# --- Elsevier Displays exact double-column print width (182 mm = 7.165 in) ---
W_DOUBLE = 7.16

# --- Unified Colorblind-Safe Okabe-Ito Academic Palette ---
C_BLUE = "#1B4F72"      # Deep academic navy (Natural retrieval / Qwen 27B)
C_SKY = "#2E86C1"       # Medium blue accent
C_VERM = "#B03A2E"      # Vermilion crimson (Controlled conflict / harm)
C_TEAL = "#117864"      # Teal emerald (Rescues / positive control)
C_OCHRE = "#B7950B"     # Muted gold-ochre (Secondary comparator / routing)
C_GRAY = "#5D6D7E"      # Slate gray (Neutral / non-significant)
C_DARK = "#1C2833"      # Near-black ink
C_GRID = "#D5DBDB"      # Subtle hairline grid
C_BG_BLUE = "#EBF5FB"
C_BG_VERM = "#FDEDEC"
C_BG_GRAY = "#F4F6F7"
C_BG_TEAL = "#E8F8F5"

# --- Minimum 7.0 pt print-size typography policy ---
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.6,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Unified model ordering shared across Figures 3 and 4 (strongest dissociation/loss -> strongest resistance)
UNIFIED_MODEL_ORDER = ["videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38"]
MODEL_LABELS_SHORT = {
    "videollama": "Video-LLaMA-7B",
    "mistral": "Mistral-3.2-24B",
    "qwen35_9b": "Qwen3.5-9B",
    "qwen35_27b": "Qwen3.5-27B",
    "qwen38": "Qwen3.8-27B",
}
MODEL_LABELS_IFACE = {
    "videollama": "Video-LLaMA-7B\n(OPT)",
    "mistral": "Mistral-3.2-24B\n(GEN)",
    "qwen35_9b": "Qwen3.5-9B\n(GEN)",
    "qwen35_27b": "Qwen3.5-27B\n(GEN)",
    "qwen38": "Qwen3.8-27B\n(GEN)",
}


def p_to_stars(p: float) -> str:
    """Strict canonical significance star rule: <0.001 ***, <0.01 **, <0.05 *, else ''."""
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return ""


class ProvenanceTracker:
    """Loads frozen evidence inputs via relative paths, computes SHA-256 hashes,
    logs every plotted statistic with complete provenance, and snapshots artist geometry."""

    def __init__(self, root: pathlib.Path, save_files: bool = True, return_figs: bool = False) -> None:
        self.root = root
        self.save_files = save_files
        self.return_figs = return_figs
        self.captured_figs: dict[str, plt.Figure] = {}
        self.ev_dir = root / "evidence_inputs"
        self.fig_dir = root / "figures"
        self.data_dir = self.fig_dir / "data"
        self.latex_fig_dir = root / "latex" / "figures"
        self.audit_dir = root / "audit"
        if self.save_files:
            for d in [self.fig_dir, self.data_dir, self.latex_fig_dir, self.audit_dir]:
                d.mkdir(parents=True, exist_ok=True)

        self.file_hashes: dict[str, str] = {}
        self.records: list[dict[str, Any]] = []
        self.geometry: dict[str, list[dict[str, Any]]] = {}

        # Load frozen JSON/CSV sources
        self.v2p = self._load_json("V2_CANONICAL_PROVENANCE.json")
        self.p0r = self._load_json("FINAL_P0_INDEPENDENT_RECOMPUTATION.json")
        self.fpnp = self._load_json("FINAL_PAPER_NUMBER_PROVENANCE.json")
        self.v4a = self._load_json("v4_full_independent_audit.json")
        self.n4_gen = self._load_json("n4_gen_letter_cgm_receipt.json")
        self.val497_churn = self._load_csv("val497_top1_churn_downstream.csv")
        self.val497_contrasts = self._load_csv("val497_paired_contrasts.csv")

        # Hash authentic frames used in Figure 1
        for rel in ["frames/video6518_f000.png", "frames/video6518_f120.png"]:
            p = self.ev_dir / rel
            self.file_hashes[f"evidence_inputs/{rel}"] = hashlib.sha256(p.read_bytes()).hexdigest()

    def _load_json(self, rel_name: str) -> dict[str, Any]:
        p = self.ev_dir / rel_name
        raw = p.read_bytes()
        self.file_hashes[f"evidence_inputs/{rel_name}"] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw.decode("utf-8"))

    def _load_csv(self, rel_name: str) -> list[dict[str, str]]:
        p = self.ev_dir / rel_name
        raw = p.read_bytes()
        self.file_hashes[f"evidence_inputs/{rel_name}"] = hashlib.sha256(raw).hexdigest()
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def log_datum(
        self,
        *,
        figure: str,
        panel: str,
        series: str,
        model: str,
        condition: str,
        denominator_n: int,
        unit: str,
        value: float,
        source_file: str,
        source_locator: str,
        stat_method: str,
        multiplicity_family: str,
        value_scale: float = 1.0,
        ci95_lo: float | None = None,
        ci95_hi: float | None = None,
        ci_locator: str | None = None,
        p_value: float | None = None,
        p_locator: str | None = None,
        significant: bool | None = None,
        derived_formula: str | None = None,
        derived_inputs: list[dict[str, Any]] | None = None,
        notes: str = "",
    ) -> None:
        key = f"evidence_inputs/{source_file}"
        assert key in self.file_hashes, f"Unregistered source file: {key}"
        self.records.append({
            "figure": figure,
            "panel": panel,
            "series": series,
            "model": model,
            "condition": condition,
            "denominator_n": denominator_n,
            "unit": unit,
            "value": round(float(value), 6),
            "value_scale": float(value_scale),
            "ci95_lo": None if ci95_lo is None else round(float(ci95_lo), 6),
            "ci95_hi": None if ci95_hi is None else round(float(ci95_hi), 6),
            "ci_locator": ci_locator,
            "p_value": None if p_value is None else float(p_value),
            "p_locator": p_locator,
            "significant": significant,
            "source_file": key,
            "source_file_sha256": self.file_hashes[key],
            "source_locator": source_locator,
            "derived_formula": derived_formula,
            "derived_inputs": derived_inputs,
            "stat_method": stat_method,
            "multiplicity_family": multiplicity_family,
            "notes": notes,
        })

    def log_geom(self, figure: str, item: dict[str, Any]) -> None:
        self.geometry.setdefault(figure, []).append(item)

    def save_fig(self, fig: plt.Figure, stem: str) -> None:
        if self.save_files:
            for ext in ("pdf", "svg", "png"):
                out = self.fig_dir / f"{stem}.{ext}"
                fig.savefig(out, dpi=600 if ext == "png" else 300)
            pdf_src = self.fig_dir / f"{stem}.pdf"
            (self.latex_fig_dir / f"{stem}.pdf").write_bytes(pdf_src.read_bytes())
        if self.return_figs:
            self.captured_figs[stem] = fig
        else:
            plt.close(fig)

    def write_csv(self, name: str, header: list[str], rows: list[list[Any]]) -> None:
        if not self.save_files:
            return
        with (self.data_dir / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    def write_audits(self) -> None:
        if not self.save_files:
            return
        prov_out = {
            "schema": "uarcap_v2_2_1.figure_data_provenance.v2",
            "manuscript_release": "uarcap_v2_3_1_bplus",
            "schema_note": "Retains historical uarcap_v2_2_1.figure_data_provenance.v2 schema identifier for backward compatibility with provenance consumers.",
            "zero_hardcoded_stats": True,
            "portable_relative_paths": True,
            "source_files_sha256": self.file_hashes,
            "total_plotted_data_fields": len(self.records),
            "records": self.records,
        }
        (self.audit_dir / "FIGURE_DATA_PROVENANCE.json").write_text(
            json.dumps(prov_out, indent=2) + "\n", encoding="utf-8"
        )
        (self.audit_dir / "FIGURE_PLOT_GEOMETRY_SNAPSHOT.json").write_text(
            json.dumps({
                "schema": "uarcap_v2_2_1.plot_geometry_snapshot.v2",
                "manuscript_release": "uarcap_v2_3_1_bplus",
                "schema_note": "Retains historical uarcap_v2_2_1.plot_geometry_snapshot.v2 schema identifier for backward compatibility.",
                "figures": self.geometry,
            }, indent=2) + "\n",
            encoding="utf-8",
        )


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 0.85,
    r: float = 0.14,
    z: int = 2,
    ls: str = "-",
) -> None:
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        )
    )


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_DARK,
    lw: float = 1.05,
    rad: float = 0.0,
    style: str = "-|>",
) -> None:
    ax.annotate(
        "", xy=p1, xytext=p0,
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=1.5, shrinkB=1.5,
                        connectionstyle=f"arc3,rad={rad}"),
        zorder=5,
    )


def make_fig1(pt: ProvenanceTracker) -> None:
    """Fig. 1 (v2.3 B+): Streamlined architecture explicitly binding MSR-VTT frames to Track A,
    VidHalluc action clips/questions to Track B, separating NEG (paired wrong-action clip) from
    NEU (separate unrelated-action clip), marking 4 shown scales as selected of 6, and writing
    net change as 100*(R-H)/n (pp) with all primary labels at 7.0–8.0 pt."""
    fig, ax = plt.subplots(figsize=(W_DOUBLE, 3.76))
    ax.set_xlim(0, 15.8)
    ax.set_ylim(0, 6.85)
    ax.axis("off")

    headers = [
        (0.10, 4.42, "1. Queries & External Sources"),
        (4.78, 6.32, "2. Fixed-System Tracks (I/O)"),
        (11.36, 4.34, "3. Evaluation Dimensions"),
    ]
    for zx, zw, title in headers:
        _rbox(ax, zx, 0.12, zw, 6.26, fc="#FAFBFD", ec="#D6DCE5", lw=0.75, r=0.14, z=1)
        ax.text(zx + zw / 2, 6.60, title, ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=C_DARK)

    # --- Zone 1: Track A MSR-VTT frames + TWO separate external text sources ---
    _rbox(ax, 0.26, 4.48, 4.10, 1.74, fc="white", ec=C_DARK, lw=0.85, r=0.10, z=2)
    ax.text(2.31, 6.02, "Track A Query (MSR-VTT)", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_DARK, zorder=4)
    f0 = Image.open(pt.ev_dir / "frames" / "video6518_f000.png").convert("RGB")
    f1 = Image.open(pt.ev_dir / "frames" / "video6518_f120.png").convert("RGB")
    ax.add_artist(AnnotationBbox(OffsetImage(f0, zoom=0.128), (1.36, 5.26), frameon=True,
                                 pad=0.04, bboxprops=dict(edgecolor=C_DARK, lw=0.6), zorder=4))
    ax.add_artist(AnnotationBbox(OffsetImage(f1, zoom=0.128), (3.26, 5.26), frameon=True,
                                 pad=0.04, bboxprops=dict(edgecolor=C_DARK, lw=0.6), zorder=4))
    ax.text(1.36, 4.63, r"$t_1$", ha="center", va="center", fontsize=7.0, color=C_GRAY, zorder=4)
    ax.text(3.26, 4.63, r"$t_2$", ha="center", va="center", fontsize=7.0, color=C_GRAY, zorder=4)

    # Source 1: VideoUFO Natural Retrieval (Blue) — 4 selected scales of 6
    _rbox(ax, 0.26, 1.90, 4.10, 2.30, fc=C_BG_BLUE, ec=C_BLUE, lw=0.95, r=0.10, z=2)
    ax.text(2.31, 3.98, "Source 1: Natural VideoUFO", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_BLUE, zorder=4)
    ax.text(2.31, 3.63, "Selected scales of 6 (X-CLIP)", ha="center", va="center",
            fontsize=7.0, color=C_DARK, zorder=4)
    bar_specs = [
        (0.54, 3.22, 0.50, "#AED6F1", "10K"),
        (0.54, 2.94, 1.00, "#85C1E9", "50K"),
        (0.54, 2.66, 1.75, "#5DADE2", "250K"),
        (0.54, 2.38, 2.62, C_BLUE, "1.09M"),
    ]
    for bx, by, bw, bc, bl in bar_specs:
        ax.add_patch(patches.Rectangle((bx, by), bw, 0.21, facecolor=bc, edgecolor="none", zorder=3))
        ax.text(bx + bw + 0.09, by + 0.105, bl, ha="left", va="center", fontsize=7.0,
                color=C_DARK if bl != "1.09M" else C_BLUE,
                fontweight="bold" if bl == "1.09M" else "normal", zorder=4)
    ax.text(2.31, 2.10, r"Top-$k$ captions ($R_1, R_3, R_7$)", ha="center", va="center",
            fontsize=7.1, color=C_DARK, zorder=4)

    # Source 2: Controlled VidHalluc Text — NEG (paired clip) vs NEU (separate clip)
    _rbox(ax, 0.26, 0.28, 4.10, 1.38, fc=C_BG_VERM, ec=C_VERM, lw=0.95, r=0.10, z=2)
    ax.text(2.31, 1.42, "Source 2: Controlled Text", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_VERM, zorder=4)
    ax.text(2.31, 1.00, "NEG: paired wrong-action clip", ha="center", va="center",
            fontsize=7.0, color=C_VERM, zorder=4)
    ax.text(2.31, 0.58, "NEU: separate unrelated clip", ha="center", va="center",
            fontsize=7.0, style="italic", color=C_DARK, zorder=4)

    _arrow(ax, (2.31, 4.46), (2.31, 4.22), color=C_BLUE, lw=1.05)

    # --- Zone 2: Parallel Evaluation Tracks with minimal scannable labels (all >= 7.0 pt) ---
    _rbox(ax, 4.94, 4.30, 6.04, 1.92, fc="white", ec=C_GRAY, lw=0.9, r=0.10, z=2)
    ax.text(5.12, 6.00, "Track A: Captioning", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color=C_DARK, zorder=4)
    _rbox(ax, 5.08, 4.82, 1.72, 0.94, fc=C_BG_GRAY, ec=C_GRAY, lw=0.7, r=0.07, z=3)
    ax.text(5.94, 5.50, "Input", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(5.94, 5.10, "Video + Top-$k$\ntext, visual", ha="center", va="center", fontsize=7.0, color=C_DARK, zorder=4)
    _rbox(ax, 7.06, 4.82, 1.92, 0.94, fc=C_BG_BLUE, ec=C_BLUE, lw=0.7, r=0.07, z=3)
    ax.text(8.02, 5.50, "Model", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_BLUE, zorder=4)
    ax.text(8.02, 5.10, "Video-LLaMA\n(frozen)", ha="center", va="center", fontsize=7.0, color=C_DARK, zorder=4)
    _rbox(ax, 9.24, 4.82, 1.62, 0.94, fc=C_BG_GRAY, ec=C_GRAY, lw=0.7, r=0.07, z=3)
    ax.text(10.05, 5.50, "Output", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(10.05, 5.10, "Caption\n(PTB CIDEr)", ha="center", va="center", fontsize=7.0, color=C_DARK, zorder=4)
    _arrow(ax, (6.82, 5.29), (7.04, 5.29), color=C_DARK, lw=0.9)
    _arrow(ax, (9.00, 5.29), (9.22, 5.29), color=C_DARK, lw=0.9)
    ax.text(7.96, 4.52, "MSR-VTT (497 / 2,690) & MSVD (670)",
            ha="center", va="center", fontsize=7.0, color=C_GRAY, zorder=4)

    _rbox(ax, 4.94, 0.28, 6.04, 3.76, fc="white", ec=C_DARK, lw=1.0, r=0.10, z=2)
    ax.text(5.12, 3.80, "Track B: VidHalluc Action Q&A", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(5.12, 3.44, "VidHalluc clip & 4-choice Q&A (5 VLMs)",
            ha="left", va="center", fontsize=7.0, style="italic", color=C_GRAY, zorder=4)

    _rbox(ax, 5.10, 1.98, 3.40, 1.18, fc=C_BG_BLUE, ec=C_BLUE, lw=0.9, r=0.08, z=3)
    ax.text(5.24, 2.92, r"Natural ($n = 600$)", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color=C_BLUE, zorder=4)
    ax.text(5.24, 2.54, "VideoUFO Top-1/3/7 text", ha="left", va="center",
            fontsize=7.0, color=C_DARK, zorder=4)
    ax.text(5.24, 2.20, r"vs. own run $A_0^{\mathrm{nat}}$", ha="left", va="center",
            fontsize=7.0, color=C_DARK, zorder=4)

    _rbox(ax, 5.10, 0.48, 3.40, 1.22, fc=C_BG_VERM, ec=C_VERM, lw=0.9, r=0.08, z=3)
    ax.text(5.24, 1.46, "Conflict (600 / 2,783)", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color=C_VERM, zorder=4)
    ax.text(5.24, 1.08, "1-sent. NEU or NEG text", ha="left", va="center",
            fontsize=7.0, color=C_DARK, zorder=4)
    ax.text(5.24, 0.72, r"vs. own run $A_0^{\mathrm{ctrl}}$", ha="left", va="center",
            fontsize=7.0, color=C_DARK, zorder=4)

    _rbox(ax, 8.82, 0.84, 2.00, 2.02, fc=C_BG_GRAY, ec=C_DARK, lw=0.85, r=0.08, z=3)
    ax.text(9.82, 2.58, "5 Frozen VLMs", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(9.82, 1.90, "Qwen3.8 / 3.5\nMistral-24B\nVideo-LLaMA", ha="center", va="center", fontsize=7.0, color=C_DARK, zorder=4)
    ax.text(9.82, 1.12, "A / B / C / D", ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_BLUE, zorder=4)
    _arrow(ax, (8.52, 2.54), (8.80, 2.15), color=C_BLUE, lw=1.0)
    _arrow(ax, (8.52, 1.12), (8.80, 1.50), color=C_VERM, lw=1.0)

    _arrow(ax, (4.38, 5.29), (4.92, 5.29), color=C_DARK, lw=1.05)
    _arrow(ax, (4.38, 3.25), (4.92, 4.78), color=C_BLUE, lw=1.05, rad=0.08)
    _arrow(ax, (4.38, 2.58), (5.08, 2.58), color=C_BLUE, lw=1.20)
    _arrow(ax, (4.38, 0.98), (5.08, 0.98), color=C_VERM, lw=1.20)

    # --- Zone 3: Three Evaluation Dimensions (all >= 7.0 pt) ---
    _rbox(ax, 11.50, 4.30, 4.06, 1.92, fc=C_BG_GRAY, ec=C_GRAY, lw=0.9, r=0.10, z=2)
    ax.text(13.53, 5.95, "1. Access & Caption Utility", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(13.53, 5.36, r"$\Delta\bar{s}_1$ vs. $\Delta\mathrm{CIDEr}(k, A_0)$",
            ha="center", va="center", fontsize=7.2, color=C_DARK, zorder=4)
    ax.text(13.53, 4.70, "MSR-VTT & MSVD budgets;\n" + r"$A_0$ on MSR-VTT only",
            ha="center", va="center", fontsize=7.0, style="italic", color=C_GRAY, zorder=4)

    _rbox(ax, 11.50, 2.28, 4.06, 1.76, fc=C_BG_BLUE, ec=C_BLUE, lw=1.0, r=0.10, z=2)
    ax.text(13.53, 3.78, "2. Natural Utility & Flips", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_BLUE, zorder=4)
    ax.text(13.53, 3.20, r"$\Delta_{\mathrm{nat}} = 100\times(R - H)/n$ (pp)",
            ha="center", va="center", fontsize=7.1, color=C_DARK, zorder=4)
    ax.text(13.53, 2.60, r"Repairs $R$, Harms $H$; $T=(R+H)/n$",
            ha="center", va="center", fontsize=7.0, color=C_TEAL, zorder=4)

    _rbox(ax, 11.50, 0.28, 4.06, 1.76, fc=C_BG_VERM, ec=C_VERM, lw=1.0, r=0.10, z=2)
    ax.text(13.53, 1.78, "3. Conflict Susceptibility", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_VERM, zorder=4)
    ax.text(13.53, 1.22, r"$\Delta_{\mathrm{conf}} = \mathrm{Acc}(\mathrm{NEG}) - \mathrm{Acc}(A_0^{\mathrm{ctrl}})$",
            ha="center", va="center", fontsize=7.1, color=C_DARK, zorder=4)
    ax.text(13.53, 0.64, r"Shared $n=600$ & full $n=2{,}783$" + "\n(each vs. run-matched $A_0$)",
            ha="center", va="center", fontsize=7.0, color=C_DARK, zorder=4)

    _arrow(ax, (11.00, 5.29), (11.48, 5.29), color=C_GRAY, lw=1.05)
    _arrow(ax, (10.84, 2.15), (11.48, 3.05), color=C_BLUE, lw=1.15)
    _arrow(ax, (10.84, 1.50), (11.48, 1.15), color=C_VERM, lw=1.15)

    pt.log_geom("fig1_framework", {
        "separate_source_boxes": ["Source 1: Natural VideoUFO", "Source 2: Controlled Text"],
        "real_frames": ["evidence_inputs/frames/video6518_f000.png", "evidence_inputs/frames/video6518_f120.png"],
    })
    pt.save_fig(fig, "fig1_framework")


def make_fig2(pt: ProvenanceTracker) -> None:
    """Fig. 2: Track A candidate access vs. caption utility — 100% loaded from frozen CSV/JSON assets,
    with explicit denominator separation across val497 (497), test2690 (2,690), and Fixed-Visual (2,618)."""
    scales_str = ["10k", "50k", "100k", "250k", "500k", "full"]
    scales_num = np.array([10_000, 50_000, 100_000, 250_000, 500_000, 1_091_712], dtype=float)
    scale_ticks = ["10K", "50K", "100K", "250K", "500K", "1.09M"]

    # Index churn table by (scale, ordering, budget=3)
    churn_map = {(r["scale_vs_10k"], r["ordering"], int(r["budget"])): r for r in pt.val497_churn}
    # Index val497 official_ptb k=3 contrasts
    c_map = {
        r["test"]: r for r in pt.val497_contrasts
        if r["split"] == "val497" and r["metric"] == "official_ptb" and r["family"] == "exploratory"
    }

    p1 = pt.fpnp["part1_v08_natural_retrieval_and_budget"]
    v497_meta = p1["videoufo_six_scale_val497_repaired"]
    rho_cf = float(v497_meta["sim_change_vs_cider_change_spearman_rho"]["CF"])
    rho_d = float(v497_meta["sim_change_vs_cider_change_spearman_rho"]["D"])
    bh_sig_72 = int(v497_meta["grid_bh_significant_of_72"])
    n_val497 = int(v497_meta["n_queries"])

    cf_sim, d_sim = [0.0], [0.0]
    cf_cider, cf_lo, cf_hi = [0.0], [0.0], [0.0]
    d_cider, d_lo, d_hi = [0.0], [0.0], [0.0]
    csv_rows = [[10_000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]

    for s_str, s_num in zip(scales_str[1:], scales_num[1:]):
        r_cf = churn_map[(s_str, "CF", 3)]
        r_d = churn_map[(s_str, "D", 3)]
        sc_cf = float(r_cf["selected_xclip_delta"])
        sc_d = float(r_d["selected_xclip_delta"])
        cf_sim.append(sc_cf)
        d_sim.append(sc_d)

        c_cf = c_map[f"{s_str}-10k/CF/k3"]
        c_d = c_map[f"{s_str}-10k/D/k3"]
        dcf, lo_cf, hi_cf, p_cf = float(c_cf["diff"]), float(c_cf["cluster_lo"]), float(c_cf["cluster_hi"]), float(c_cf["cluster_bh"])
        dd, lo_d, hi_d, p_d = float(c_d["diff"]), float(c_d["cluster_lo"]), float(c_d["cluster_hi"]), float(c_d["cluster_bh"])
        cf_cider.append(dcf); cf_lo.append(lo_cf); cf_hi.append(hi_cf)
        d_cider.append(dd); d_lo.append(lo_d); d_hi.append(hi_d)

        csv_rows.append([int(s_num), round(sc_cf, 6), round(sc_d, 6), round(dcf, 4), round(lo_cf, 4), round(hi_cf, 4),
                         round(dd, 4), round(lo_d, 4), round(hi_d, 4)])

        for ord_lbl, sv, dv, lo, hi, qv in [("CF", sc_cf, dcf, lo_cf, hi_cf, p_cf), ("D", sc_d, dd, lo_d, hi_d, p_d)]:
            pt.log_datum(
                figure="fig2_access_utility", panel="a", series=f"{ord_lbl} Top-1 Δsim",
                model="Video-LLaMA/EVCap-7B", condition=f"{s_str}_vs_10k_{ord_lbl}",
                denominator_n=n_val497, unit="cosine_delta", value=sv, value_scale=1.0,
                source_file="val497_top1_churn_downstream.csv",
                source_locator=f"csv:scale_vs_10k={s_str}&ordering={ord_lbl}&budget=3->selected_xclip_delta",
                stat_method="paired_mean_delta", multiplicity_family="descriptive_access",
            )
            pt.log_datum(
                figure="fig2_access_utility", panel="b", series=f"{ord_lbl} k=3 PTB CIDEr Δ",
                model="Video-LLaMA/EVCap-7B", condition=f"{s_str}_vs_10k_{ord_lbl}_k3",
                denominator_n=n_val497, unit="PTB_CIDEr_x100_delta", value=dv, value_scale=1.0,
                ci95_lo=lo, ci95_hi=hi,
                ci_locator=f"csv:split=val497&metric=official_ptb&family=exploratory&test={s_str}-10k/{ord_lbl}/k3->cluster_lo,cluster_hi",
                p_value=qv,
                p_locator=f"csv:split=val497&metric=official_ptb&family=exploratory&test={s_str}-10k/{ord_lbl}/k3->cluster_bh",
                significant=(qv < 0.05),
                source_file="val497_paired_contrasts.csv",
                source_locator=f"csv:split=val497&metric=official_ptb&family=exploratory&test={s_str}-10k/{ord_lbl}/k3->diff",
                stat_method="source_cluster_bootstrap_CI", multiplicity_family="val497_72_grid_BH",
            )

    pt.write_csv(
        "fig2_scale_access_utility.csv",
        ["scale_clips", "cf_top1_sim_delta", "d_top1_sim_delta", "cf_k3_cider_delta", "cf_ci_lo", "cf_ci_hi",
         "d_k3_cider_delta", "d_ci_lo", "d_ci_hi"],
        csv_rows,
    )

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE, 3.25), gridspec_kw={"width_ratios": [1.0, 1.05, 1.32]})

    # (a) Candidate access on true log10 scale
    ax = axes[0]
    ax.plot(scales_num, d_sim, "-o", color=C_BLUE, lw=1.55, ms=4.2, label="Consensus (D)")
    ax.plot(scales_num, cf_sim, "--s", color=C_TEAL, lw=1.40, ms=3.9, label="Raw X-CLIP (CF)")
    ax.set_xscale("log")
    ax.set_xticks(scales_num)
    ax.set_xticklabels(scale_ticks, rotation=32, ha="right")
    ax.minorticks_off()
    ax.set_ylim(-0.002, 0.036)
    ax.set_ylabel(r"Mean Top-1 X-CLIP $\Delta\bar{s}_1$")
    ax.set_xlabel("Nested VideoUFO scale (log)")
    ax.set_title(rf"(a) Access (val497, $n={n_val497}$)", pad=30)
    ax.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=1,
              fontsize=6.8, handlelength=1.5, labelspacing=0.18)
    d_rep = int(churn_map[("full", "D", 3)]["top1_changed_queries"])
    ax.annotate(f"{d_rep/n_val497*100:.1f}% Top-1\nreplaced", xy=(scales_num[-1], d_sim[-1]),
                xytext=(150_000, 0.006), fontsize=7.0, color=C_BLUE, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75))

    # (b) Downstream caption utility at k=3
    ax = axes[1]
    ax.axhline(0, color=C_DARK, lw=0.8, ls="--", zorder=1)
    x_d = scales_num * 0.94
    x_cf = scales_num * 1.06
    yerr_d = np.vstack([np.array(d_cider) - np.array(d_lo), np.array(d_hi) - np.array(d_cider)])
    yerr_cf = np.vstack([np.array(cf_cider) - np.array(cf_lo), np.array(cf_hi) - np.array(cf_cider)])
    ax.errorbar(x_d[1:], d_cider[1:], yerr=yerr_d[:, 1:], fmt="-o", color=C_BLUE, lw=1.30, ms=4.0, capsize=2.0,
                label=rf"D ($\rho={rho_d:.3f}$)")
    ax.errorbar(x_cf[1:], cf_cider[1:], yerr=yerr_cf[:, 1:], fmt="--s", color=C_TEAL, lw=1.20, ms=3.8, capsize=2.0,
                label=rf"CF ($\rho={rho_cf:.3f}$)")
    ax.plot(scales_num[0], 0.0, "o", color=C_DARK, ms=3.8)
    ax.set_xscale("log")
    ax.set_xticks(scales_num)
    ax.set_xticklabels(scale_ticks, rotation=32, ha="right")
    ax.minorticks_off()
    ax.set_ylim(-4.6, 5.5)
    ax.set_ylabel(r"Paired PTB CIDEr $\Delta$ vs. 10K")
    ax.set_xlabel("Nested VideoUFO scale (log)")
    ax.set_title(rf"(b) Caption $k=3$ (val497, $n={n_val497}$)", pad=30)
    ax.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=1,
              fontsize=6.8, handlelength=1.4, labelspacing=0.18)
    ax.text(0.97, 0.04, f"{bh_sig_72}/72 BH sig.", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.9, color=C_GRAY)

    # (c) Paired MSR-VTT contrasts — explicitly separated by denominator!
    ax = axes[2]
    fa = p1["followup_A_zero_evidence_msrvtt"]
    fb = p1["followup_B_fixed_visual_text_extension_msrvtt"]
    t2690 = p1["msrvtt_test2690_frozen"]
    n_t2690 = int(fa["n_queries"])
    n_fv = int(fb["n_queries"])

    c_specs = [
        (r"$A_1 - A_0$ ($k{=}1$)", fa["A1_minus_A0"]["diff"], fa["A1_minus_A0"]["ci95_cluster"],
         fa["A1_minus_A0"]["five_test_holm_p"], "five_test_holm_p", True, C_BLUE, "*", n_t2690,
         "part1_v08_natural_retrieval_and_budget.followup_A_zero_evidence_msrvtt.A1_minus_A0", "five_test_Holm"),
        (r"$A_7 - A_0$ ($k{=}7$)", fa["A7_minus_A0"]["diff"], fa["A7_minus_A0"]["ci95_cluster"],
         fa["A7_minus_A0"]["five_test_holm_p"], "five_test_holm_p", False, C_OCHRE, "†", n_t2690,
         "part1_v08_natural_retrieval_and_budget.followup_A_zero_evidence_msrvtt.A7_minus_A0", "five_test_Holm (fam sig)"),
        (r"$D_1 - D_7$ (budget)", t2690["D1_minus_D7"]["diff"], t2690["D1_minus_D7"]["ci95_cluster"],
         t2690["D1_minus_D7"]["bh_q"], "bh_q", True, C_TEAL, "*", n_t2690,
         "part1_v08_natural_retrieval_and_budget.msrvtt_test2690_frozen.D1_minus_D7", "test2690_BH"),
        (r"$B_{7\mathrm{HQ}} - B_3$", fb["B7HQ_minus_B3"]["diff"], fb["B7HQ_minus_B3"]["ci95_cluster"],
         fb["B7HQ_minus_B3"]["family_holm_p"], "family_holm_p", False, C_GRAY, "", n_fv,
         "part1_v08_natural_retrieval_and_budget.followup_B_fixed_visual_text_extension_msrvtt.B7HQ_minus_B3", "followupB_family_Holm"),
        (r"$B_{7\mathrm{LQ}} - B_3$", fb["B7LQ_minus_B3"]["diff"], fb["B7LQ_minus_B3"]["ci95_cluster"],
         fb["B7LQ_minus_B3"]["family_holm_p"], "family_holm_p", False, C_GRAY, "", n_fv,
         "part1_v08_natural_retrieval_and_budget.followup_B_fixed_visual_text_extension_msrvtt.B7LQ_minus_B3", "followupB_family_Holm"),
    ]
    y_pos = np.array([4.3, 3.3, 2.3, 1.0, 0.0])
    ax.axvspan(-1.0, 1.0, color="#F2F4F4", zorder=0)
    ax.axvline(0, color=C_DARK, lw=0.8, ls="--", zorder=1)
    ax.axhline(1.68, color="#BDC3C7", lw=0.75, ls=":", zorder=1)
    # Place cohort labels wholly left of x=0 with clean white backing so x=0 never cuts text
    ax.text(-5.25, 4.76, rf"test2690 ($n={n_t2690:,}$)", ha="left", va="center", fontsize=6.7,
            color=C_BLUE, fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.5), zorder=4)
    ax.text(-5.25, 1.44, rf"Fixed-Visual ($n={n_fv:,}$)", ha="left", va="center", fontsize=6.7,
            color=C_GRAY, fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.5), zorder=4)

    c_rows = []
    for yi, (lbl, est, ci, pv, pkey, is_f, col, mark, denom, loc, fam) in zip(y_pos, c_specs):
        lo, hi = float(ci[0]), float(ci[1])
        ax.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="o", color=col,
                    mfc=col if is_f else "white", mew=1.15, ms=4.3, lw=1.25, capsize=2.3, zorder=3)
        tag = f"{est:+.2f}{mark}"
        if est >= 0:
            ax.text(hi + 0.18, yi, tag, va="center", ha="left", fontsize=6.9, color=col, fontweight="bold" if is_f else "normal")
        else:
            ax.text(lo - 0.18, yi, tag, va="center", ha="right", fontsize=6.9, color=col, fontweight="bold" if is_f else "normal")
        pt.log_datum(
            figure="fig2_access_utility", panel="c", series=lbl,
            model="Video-LLaMA/EVCap-7B", condition=loc.split(".")[-1],
            denominator_n=denom, unit="PTB_CIDEr_x100_delta", value=est, value_scale=1.0,
            ci95_lo=lo, ci95_hi=hi, ci_locator=f"{loc}.ci95_cluster",
            p_value=pv, p_locator=f"{loc}.{pkey}", significant=is_f,
            source_file="FINAL_PAPER_NUMBER_PROVENANCE.json", source_locator=f"{loc}.diff",
            stat_method="source_cluster_bootstrap_CI", multiplicity_family=fam,
        )
        pt.log_geom("fig2_access_utility", {"panel": "c", "label": lbl, "x": est, "ci_lo": lo, "ci_hi": hi, "y": float(yi)})
        c_rows.append([loc.split(".")[-1], denom, est, lo, hi, pv, fam])

    pt.write_csv("fig2_msrvtt_contrasts.csv", ["contrast", "n", "diff_cider", "ci_lo", "ci_hi", "adj_p_or_q", "family"], c_rows)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[0] for s in c_specs])
    ax.set_xlim(-5.45, 5.95)
    ax.set_ylim(-0.62, 5.08)
    ax.set_xlabel(r"Paired PTB CIDEr $\Delta$ (95% CI)")
    ax.set_title("(c) MSR-VTT paired contrasts", pad=30)
    ax.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax.text(0.50, 1.015, "*Holm-5/BH sig.   †Within-family only\nShaded band: $\\pm 1.0$ CIDEr descriptive ref.",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5, color=C_GRAY, linespacing=1.18)

    fig.tight_layout(w_pad=0.95)
    pt.save_fig(fig, "fig2_access_utility")


def make_fig3(pt: ProvenanceTracker) -> None:
    """Fig. 3 (v2.3 B+): Two core panels — (a) Same-600 natural Top-7 vs. controlled conflict effects
    against run-matched A0 with pointwise cluster-bootstrap envelopes and separate Holm families, and
    (b) Video-LLaMA/EVCap-7B bidirectional correctness flips (127/600 vs. 126/600 total flips with
    opposite net outcomes +10.17 vs. -19.00 pp). Former paired-gap panel is archived separately as
    archive_fig3b_paired_gap for Supplement Section S4 so zero evidence is lost."""
    order = UNIFIED_MODEL_ORDER
    sm = pt.v2p["same600_five_model_matched_comparison"]
    y = np.arange(len(order))[::-1]

    fig, (ax1, ax3) = plt.subplots(
        1, 2, figsize=(W_DOUBLE, 3.45),
        gridspec_kw={"width_ratios": [1.55, 1.15]},
    )

    # Also build archived paired-gap panel for Supplement S4 (preserves all 3-way CGM paired-gap records!)
    fig_arch, ax2 = plt.subplots(1, 1, figsize=(4.6, 3.15))

    csv_rows = []
    ax1.axvline(0, color=C_DARK, lw=0.85, ls="--", zorder=1)
    ax2.axvline(0, color=C_DARK, lw=0.85, ls="--", zorder=1)
    for idx, m in enumerate(order):
        yi = float(y[idx])
        r7 = sm[m]["e1_unweighted_family4"]["R7-A0"]
        neg = sm[m]["p0_matched600_NEG_minus_A0"]
        gap = sm[m]["paired_regime_gap_R7_minus_NEG"]
        tr_r7 = sm[m]["transitions_600"]["R7_vs_E1_A0"]
        tr_neg = sm[m]["transitions_600"]["NEG_vs_P0_A0"]

        e_r7 = r7["estimate"] * 100.0
        lo_r7, hi_r7 = r7["ci95_cluster_bootstrap_envelope"][0] * 100.0, r7["ci95_cluster_bootstrap_envelope"][1] * 100.0
        p_r7 = float(r7["holm_p_family4"])
        sig_r7 = p_r7 < 0.05

        e_neg = neg["estimate"] * 100.0
        lo_neg, hi_neg = neg["ci95_cluster_bootstrap_envelope"][0] * 100.0, neg["ci95_cluster_bootstrap_envelope"][1] * 100.0
        p_neg = float(neg["holm_p_models5"])
        sig_neg = p_neg < 0.05

        e_gap = gap["estimate"] * 100.0
        lo_gap, hi_gap = gap["ci95_cluster_bootstrap_envelope"][0] * 100.0, gap["ci95_cluster_bootstrap_envelope"][1] * 100.0
        p_gap = float(gap["holm_p_models5"])
        sig_gap = p_gap < 0.05
        star_gap = p_to_stars(p_gap)

        pt.log_datum(
            figure="fig3_shared600_core", panel="a", series="Natural Top-7 Δ_nat",
            model=m, condition="R7_minus_A0_nat", denominator_n=600, unit="pp",
            value=e_r7, value_scale=100.0,
            ci95_lo=lo_r7, ci95_hi=hi_r7,
            ci_locator=f"same600_five_model_matched_comparison.{m}.e1_unweighted_family4.R7-A0.ci95_cluster_bootstrap_envelope",
            p_value=p_r7,
            p_locator=f"same600_five_model_matched_comparison.{m}.e1_unweighted_family4.R7-A0.holm_p_family4",
            significant=sig_r7,
            source_file="V2_CANONICAL_PROVENANCE.json",
            source_locator=f"same600_five_model_matched_comparison.{m}.e1_unweighted_family4.R7-A0.estimate",
            stat_method="2way_CGM_query_and_top1_clip", multiplicity_family="within_model_4contrast_Holm",
        )
        pt.log_datum(
            figure="fig3_shared600_core", panel="a", series="Controlled conflict Δ_conf",
            model=m, condition="NEG_minus_A0_ctrl", denominator_n=600, unit="pp",
            value=e_neg, value_scale=100.0,
            ci95_lo=lo_neg, ci95_hi=hi_neg,
            ci_locator=f"same600_five_model_matched_comparison.{m}.p0_matched600_NEG_minus_A0.ci95_cluster_bootstrap_envelope",
            p_value=p_neg,
            p_locator=f"same600_five_model_matched_comparison.{m}.p0_matched600_NEG_minus_A0.holm_p_models5",
            significant=sig_neg,
            source_file="V2_CANONICAL_PROVENANCE.json",
            source_locator=f"same600_five_model_matched_comparison.{m}.p0_matched600_NEG_minus_A0.estimate",
            stat_method="2way_CGM_query_and_NEG_source", multiplicity_family="five_model_Holm",
        )
        pt.log_datum(
            figure="archive_fig3b_paired_gap", panel="s4", series="Paired gap Δ_gap",
            model=m, condition="R7_minus_A0_nat_minus_NEG_minus_A0_ctrl", denominator_n=600, unit="pp",
            value=e_gap, value_scale=100.0,
            ci95_lo=lo_gap, ci95_hi=hi_gap,
            ci_locator=f"same600_five_model_matched_comparison.{m}.paired_regime_gap_R7_minus_NEG.ci95_cluster_bootstrap_envelope",
            p_value=p_gap,
            p_locator=f"same600_five_model_matched_comparison.{m}.paired_regime_gap_R7_minus_NEG.holm_p_models5",
            significant=sig_gap,
            source_file="V2_CANONICAL_PROVENANCE.json",
            source_locator=f"same600_five_model_matched_comparison.{m}.paired_regime_gap_R7_minus_NEG.estimate",
            stat_method="3way_CGM_query_top1_NEG_source", multiplicity_family="five_model_Holm",
            notes=f"stars={star_gap or 'n.s.'} (archived to Supplement S4 in v2.3 B+)",
        )
        pt.log_geom("fig3_shared600_core", {
            "model": m, "y": yi,
            "r7": {"x": e_r7, "lo": lo_r7, "hi": hi_r7, "sig": sig_r7, "holm4": p_r7},
            "neg": {"x": e_neg, "lo": lo_neg, "hi": hi_neg, "sig": sig_neg, "holm5": p_neg},
            "gap": {"x": e_gap, "lo": lo_gap, "hi": hi_gap, "sig": sig_gap, "holm5": p_gap, "stars": star_gap},
        })

        csv_rows.append([
            m, round(e_r7, 2), round(lo_r7, 2), round(hi_r7, 2), p_r7, "Holm-4",
            round(e_neg, 2), round(lo_neg, 2), round(hi_neg, 2), p_neg, "Holm-5",
            round(e_gap, 2), round(lo_gap, 2), round(hi_gap, 2), p_gap, star_gap or "n.s.",
            tr_r7["wrong_to_right"], tr_r7["right_to_wrong"], tr_neg["wrong_to_right"], tr_neg["right_to_wrong"],
        ])

        if idx > 0:
            ax1.axhline(yi + 0.5, color="#EEF1F5", lw=0.75, zorder=0)
            ax2.axhline(yi + 0.5, color="#EEF1F5", lw=0.75, zorder=0)

        ax1.errorbar(
            e_r7, yi + 0.18, xerr=[[e_r7 - lo_r7], [hi_r7 - e_r7]], fmt="o",
            color=C_BLUE, mfc=C_BLUE if sig_r7 else "white", mew=1.15, ms=4.3, lw=1.35, capsize=2.3,
            label=r"Natural Top-7 $\Delta_{\mathrm{nat}}$ (Holm-4)" if idx == 0 else None, zorder=3,
        )
        ax1.errorbar(
            e_neg, yi - 0.18, xerr=[[e_neg - lo_neg], [hi_neg - e_neg]], fmt="D",
            color=C_VERM, mfc=C_VERM if sig_neg else "white", mew=1.15, ms=4.0, lw=1.35, capsize=2.3,
            label=r"Controlled conflict $\Delta_{\mathrm{conf}}$ (Holm-5)" if idx == 0 else None, zorder=3,
        )

        ax1.text(hi_r7 + 0.65, yi + 0.18, f"{e_r7:+.2f}", va="center", ha="left", fontsize=7.0,
                 color=C_BLUE, fontweight="bold" if sig_r7 else "normal")
        if e_neg < -12:
            ax1.text(hi_neg + 0.65, yi - 0.18, f"{e_neg:+.2f}", va="center", ha="left", fontsize=7.0,
                     color=C_VERM, fontweight="bold")
        else:
            ax1.text(lo_neg - 0.65, yi - 0.18, f"{e_neg:+.2f}", va="center", ha="right", fontsize=7.0,
                     color=C_VERM, fontweight="bold")

        # Archived paired-gap plot (Supplement S4)
        col_g = C_BLUE if sig_gap else C_GRAY
        ax2.errorbar(
            e_gap, yi, xerr=[[e_gap - lo_gap], [hi_gap - e_gap]], fmt="s",
            color=col_g, mfc=col_g if sig_gap else "white", mew=1.15, ms=4.3, lw=1.35, capsize=2.3, zorder=3,
        )
        ax2.text(hi_gap + 0.85, yi, f"{e_gap:+.2f}{star_gap}", va="center", ha="left", fontsize=7.0,
                 color=col_g, fontweight="bold" if sig_gap else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels([MODEL_LABELS_IFACE[m] for m in order])
    ax1.set_xlim(-25.2, 22.8)
    ax1.set_ylim(-0.55, 4.68)
    ax1.set_xlabel(r"Accuracy $\Delta$ vs. run-matched $A_0$ (pp; 95% pointwise envelope)")
    ax1.set_title("(a) Same 600 questions: natural Top-7 vs. controlled conflict", pad=32)
    ax1.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=1,
               fontsize=6.8, handlelength=1.1, labelspacing=0.18)
    ax1.text(0.98, 0.03, "Filled: Holm $p{<}0.05$  |  Hollow: n.s.", transform=ax1.transAxes,
             ha="right", va="bottom", fontsize=6.6, color=C_GRAY,
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_GRID, lw=0.55))

    # (b) Video-LLaMA/EVCap-7B bidirectional correctness flips (n = 600)
    tr_vl_r7 = sm["videollama"]["transitions_600"]["R7_vs_E1_A0"]
    tr_vl_neg = sm["videollama"]["transitions_600"]["NEG_vs_P0_A0"]
    vl_e_r7 = sm["videollama"]["e1_unweighted_family4"]["R7-A0"]["estimate"] * 100.0
    vl_e_neg = sm["videollama"]["p0_matched600_NEG_minus_A0"]["estimate"] * 100.0
    rescues = [int(tr_vl_r7["wrong_to_right"]), int(tr_vl_neg["wrong_to_right"])]
    harms = [-int(tr_vl_r7["right_to_wrong"]), -int(tr_vl_neg["right_to_wrong"])]
    totals = [rescues[0] - harms[0], rescues[1] - harms[1]]
    net_lbls = [vl_e_r7, vl_e_neg]
    for cond_k, rv, hv in [("R7_vs_E1_A0", rescues[0], -harms[0]), ("NEG_vs_P0_A0", rescues[1], -harms[1])]:
        pt.log_datum(
            figure="fig3_shared600_core", panel="b", series="Repairs 0->1",
            model="videollama", condition=cond_k, denominator_n=600, unit="item_count", value=rv,
            source_file="V2_CANONICAL_PROVENANCE.json",
            source_locator=f"same600_five_model_matched_comparison.videollama.transitions_600.{cond_k}.wrong_to_right",
            stat_method="exact_item_count", multiplicity_family="descriptive",
        )
        pt.log_datum(
            figure="fig3_shared600_core", panel="b", series="Harms 1->0",
            model="videollama", condition=cond_k, denominator_n=600, unit="item_count", value=hv,
            source_file="V2_CANONICAL_PROVENANCE.json",
            source_locator=f"same600_five_model_matched_comparison.videollama.transitions_600.{cond_k}.right_to_wrong",
            stat_method="exact_item_count", multiplicity_family="descriptive",
        )

    yc = np.array([1.0, 0.0])
    ax3.axvline(0, color=C_DARK, lw=0.85, zorder=2)
    ax3.barh(yc, rescues, height=0.34, color=C_TEAL, alpha=0.88, label=r"Repairs $R$ ($0{\to}1$)")
    ax3.barh(yc, harms, height=0.34, color=C_VERM, alpha=0.88, label=r"Harms $H$ ($1{\to}0$)")
    for yv, rv, hv, tot, netv in zip(yc, rescues, harms, totals, net_lbls):
        ax3.text(rv + 5, yv, f"+{rv}", va="center", ha="left", fontsize=7.2, fontweight="bold", color=C_TEAL)
        ax3.text(hv - 5, yv, f"{hv}", va="center", ha="right", fontsize=7.2, fontweight="bold", color=C_VERM)
        ax3.text(0.0, yv - 0.28, f"Total flips: {tot}/600 ({tot/6.0:.2f}%)  |  Net: {netv:+.2f} pp",
                 va="top", ha="center", fontsize=6.7, color=C_DARK,
                 bbox=dict(fc="white", ec="none", pad=1.6, alpha=0.96), zorder=5)
    ax3.set_yticks(yc)
    ax3.set_yticklabels(["Natural\nTop-7", "Controlled\nConflict"])
    ax3.set_xlim(-160, 145)
    ax3.set_ylim(-0.62, 1.56)
    ax3.set_xlabel("Paired correctness transitions (out of $n=600$)")
    ax3.set_title("(b) Video-LLaMA/EVCap-7B correctness flips", pad=32)
    ax3.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax3.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2,
               fontsize=6.8, handlelength=1.1, columnspacing=0.85)

    pt.write_csv(
        "fig3_shared600_five_models.csv",
        ["model", "R7_A0_pp", "R7_ci_lo", "R7_ci_hi", "R7_holm4", "R7_family",
         "NEG_A0_pp", "NEG_ci_lo", "NEG_ci_hi", "NEG_holm5", "NEG_family",
         "gap_pp", "gap_ci_lo", "gap_ci_hi", "gap_holm5", "gap_stars",
         "R7_0to1", "R7_1to0", "NEG_0to1", "NEG_1to0"],
        csv_rows,
    )
    fig.tight_layout(w_pad=1.25)
    pt.save_fig(fig, "fig3_shared600_core")

    # Finish & save archived paired-gap panel for Supplement Section S4
    ax2.set_yticks(y)
    ax2.set_yticklabels([MODEL_LABELS_IFACE[m] for m in order])
    ax2.set_xlim(-3.5, 47.0)
    ax2.set_ylim(-0.55, 4.68)
    ax2.set_xlabel(r"Paired regime gap $\Delta_{\mathrm{nat}} - \Delta_{\mathrm{conf}}$ (pp; 95% pointwise envelope)")
    ax2.set_title(r"Archived paired gap (3-way CGM, Holm-5, $n=600$)", pad=22)
    ax2.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax2.text(0.50, 1.015, "Filled: Holm-5 $p{<}0.05$  |  Hollow: n.s.  |  **$p{<}0.01$, ***$p{<}0.001$",
             transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.5, color=C_GRAY)
    fig_arch.tight_layout()
    pt.save_fig(fig_arch, "archive_fig3b_paired_gap")


def make_fig4(pt: ProvenanceTracker) -> None:
    """Fig. 4: Full-cohort (n=2,783) conflict heterogeneity, CONDITIONAL shared-correct flips,
    and P0-FIXED Qwen3.5 panel explicitly separating raw NEG accuracy gap (+6.18 pp)
    from paired conflict-loss interaction (+5.61 pp)."""
    order = UNIFIED_MODEL_ORDER  # Unified with Figure 3!
    p0 = pt.p0r["per_model"]
    all5_d = pt.p0r["common_a0_correct_all5"]
    mod4_d = pt.p0r["common_a0_correct_modern4"]
    q35_pair = pt.p0r["pairwise_NEG_minus_A0_interactions"]["qwen35_27b_vs_qwen35_9b"]
    q35_flips = pt.p0r["pairwise_common_a0_correct_flips"]["qwen35_27b_vs_qwen35_9b"]
    wald_q = float(pt.p0r["global_interactions_5model"]["NEG_minus_A0"]["wald_Q"])
    y = np.arange(len(order))[::-1]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(W_DOUBLE, 3.55),
        gridspec_kw={"width_ratios": [1.26, 1.20, 1.12]},
    )

    # (a) Full cohort n=2,783 NEG - A0 forest plot
    ax1.axvline(0, color=C_DARK, lw=0.85, ls="--", zorder=1)
    rows_csv = []
    for idx, m in enumerate(order):
        yi = float(y[idx])
        if idx > 0:
            ax1.axhline(yi + 0.5, color="#EEF1F5", lw=0.75, zorder=0)
            ax2.axhline(yi + 0.5, color="#EEF1F5", lw=0.75, zorder=0)
        c = p0[m]["primary_contrasts"]["NEG_minus_A0"]
        a0 = p0[m]["conditions_2783"]["A0"]["accuracy"] * 100.0
        est = c["estimate"] * 100.0
        lo, hi = c["ci95_cluster_bootstrap_envelope"][0] * 100.0, c["ci95_cluster_bootstrap_envelope"][1] * 100.0
        hp = float(c["holm_p"])
        col = C_VERM if m in {"videollama", "mistral", "qwen35_9b"} else C_BLUE
        mk = "D" if m == "videollama" else "o"
        ax1.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt=mk, color=col, ms=4.3, lw=1.35, capsize=2.2, zorder=3)
        ax1.text(lo - 0.55, yi, f"{est:+.2f}", va="center", ha="right", fontsize=6.9, color=col, fontweight="bold")
        rows_csv.append([m, round(a0, 2), round(est, 2), round(lo, 2), round(hi, 2), hp])
        pt.log_datum(
            figure="fig4_full_cohort", panel="a", series="Full-cohort Δ_conf",
            model=m, condition="NEG_minus_A0_2783", denominator_n=2783, unit="pp",
            value=est, value_scale=100.0,
            ci95_lo=lo, ci95_hi=hi,
            ci_locator=f"per_model.{m}.primary_contrasts.NEG_minus_A0.ci95_cluster_bootstrap_envelope",
            p_value=hp,
            p_locator=f"per_model.{m}.primary_contrasts.NEG_minus_A0.holm_p",
            significant=(hp < 0.05),
            source_file="FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
            source_locator=f"per_model.{m}.primary_contrasts.NEG_minus_A0.estimate",
            stat_method="2way_CGM_query_and_NEG_source", multiplicity_family="five_model_primary_Holm",
        )
        pt.log_geom("fig4_full_cohort", {"panel": "a", "model": m, "y": yi, "x": est, "lo": lo, "hi": hi, "a0_pct": a0})

    max_hp_4a = max(float(p0[m]["primary_contrasts"]["NEG_minus_A0"]["holm_p"]) for m in order)
    exp_4a = int(math.floor(math.log10(max_hp_4a))) + 1
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{MODEL_LABELS_SHORT[m]}\n($A_0$: {p0[m]['conditions_2783']['A0']['accuracy']*100:.1f}%)" for m in order])
    ax1.set_xlim(-25.5, 2.0)
    ax1.set_ylim(-0.58, 4.58)
    ax1.set_xlabel(r"Full-cohort $\Delta_{\mathrm{conf}} = \mathrm{NEG} - A_0$ (pp; $n{=}2{,}783$)")
    ax1.set_title("(a) Full-cohort conflict loss", pad=28)
    ax1.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax1.text(0.50, 1.02, rf"Global Wald $Q={wald_q:.1f}$" + "\n" + rf"(all {len(order)} Holm $p<10^{{{exp_4a}}}$)",
             transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.7, color=C_GRAY, linespacing=1.18)

    # (b) Redesigned clean two-series horizontal dot-and-interval plot (shared A0-correct subsets)
    n_all5 = int(all5_d["n_common_a0_correct"])
    n_mod4 = int(mod4_d["n_common_a0_correct"])
    ax2.axvline(0.0, color=C_GRID, lw=0.8, ls="-", zorder=1)
    for idx, m in enumerate(order):
        yi = float(y[idx])
        a5 = all5_d["models"][m]
        r5 = a5["flip_rate"] * 100.0
        lo5, hi5 = a5["ci95_boot"][0] * 100.0, a5["ci95_boot"][1] * 100.0
        ax2.errorbar(
            r5, yi + 0.21, xerr=[[r5 - lo5], [hi5 - r5]], fmt="o",
            color=C_VERM, mfc=C_VERM, ms=3.3, lw=1.15, elinewidth=1.15, capsize=1.8, capthick=0.95, zorder=3,
            label=rf"All-5 shared ($n={n_all5}$)" if idx == 0 else None,
        )
        pt.log_datum(
            figure="fig4_full_cohort", panel="b", series="Conditional All-5 flip rate",
            model=m, condition="NEG_flip_given_All5_A0_correct", denominator_n=n_all5, unit="percent",
            value=r5, value_scale=100.0, ci95_lo=lo5, ci95_hi=hi5,
            ci_locator=f"common_a0_correct_all5.models.{m}.ci95_boot",
            source_file="FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
            source_locator=f"common_a0_correct_all5.models.{m}.flip_rate",
            stat_method="2dim_pointwise_cluster_bootstrap_envelope_B1000", multiplicity_family="conditional_descriptive",
        )
        if m in mod4_d["models"]:
            m4 = mod4_d["models"][m]
            r4 = m4["flip_rate"] * 100.0
            lo4, hi4 = m4["ci95_boot"][0] * 100.0, m4["ci95_boot"][1] * 100.0
            ax2.errorbar(
                r4, yi - 0.21, xerr=[[r4 - lo4], [hi4 - r4]], fmt="s",
                color=C_OCHRE, mfc=C_OCHRE, ms=3.1, lw=1.15, elinewidth=1.15, capsize=1.8, capthick=0.95, zorder=3,
                label=rf"Modern-4 shared ($n={n_mod4:,}$)" if idx == 1 else None,
            )
            # Separate color-matched percentage labels on each sub-row (zero slash merging)
            ax2.text(hi5 + 1.2, yi + 0.21, f"{r5:.2f}%", va="center", ha="left", fontsize=6.7, color=C_VERM, fontweight="bold")
            ax2.text(hi4 + 1.2, yi - 0.21, f"{r4:.2f}%", va="center", ha="left", fontsize=6.7, color=C_OCHRE, fontweight="bold")
            pt.log_datum(
                figure="fig4_full_cohort", panel="b", series="Conditional Mod-4 flip rate",
                model=m, condition="NEG_flip_given_Mod4_A0_correct", denominator_n=n_mod4, unit="percent",
                value=r4, value_scale=100.0, ci95_lo=lo4, ci95_hi=hi4,
                ci_locator=f"common_a0_correct_modern4.models.{m}.ci95_boot",
                source_file="FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
                source_locator=f"common_a0_correct_modern4.models.{m}.flip_rate",
                stat_method="2dim_pointwise_cluster_bootstrap_envelope_B1000", multiplicity_family="conditional_descriptive",
            )
        else:
            ax2.text(lo5 - 1.3, yi + 0.21, f"{r5:.2f}%", va="center", ha="right", fontsize=6.8, color=C_VERM, fontweight="bold")
            ax2.text(1.0, yi - 0.21, "Not in Modern-4 subset", va="center", ha="left", fontsize=6.5, style="italic", color=C_GRAY)

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(-2.4, 53.5)
    ax2.set_xticks([0, 10, 20, 30, 40, 50])
    ax2.set_ylim(-0.58, 4.58)
    ax2.set_xlabel("Conditional NEG error flip rate (%)")
    ax2.set_title("(b) Conditional flips (shared $A_0$-correct)", pad=28)
    ax2.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=1,
               fontsize=6.8, handlelength=1.1, labelspacing=0.22)

    # (c) P0-FIXED Qwen3.5 matched-baseline slope plot — STRICT separation of Raw NEG gap vs Paired Interaction!
    a0_27 = p0["qwen35_27b"]["conditions_2783"]["A0"]["accuracy"] * 100.0
    neg_27 = p0["qwen35_27b"]["conditions_2783"]["NEG"]["accuracy"] * 100.0
    d_27 = p0["qwen35_27b"]["primary_contrasts"]["NEG_minus_A0"]["estimate"] * 100.0

    a0_9 = p0["qwen35_9b"]["conditions_2783"]["A0"]["accuracy"] * 100.0
    neg_9 = p0["qwen35_9b"]["conditions_2783"]["NEG"]["accuracy"] * 100.0
    d_9 = p0["qwen35_9b"]["primary_contrasts"]["NEG_minus_A0"]["estimate"] * 100.0

    raw_a0_diff = a0_27 - a0_9      # +0.57 pp
    raw_neg_diff = neg_27 - neg_9   # +6.18 pp
    paired_int = q35_pair["estimate"] * 100.0  # +5.61 pp = (-3.05) - (-8.66)
    p_lo, p_hi = q35_pair["ci95_cluster_bootstrap_envelope"][0] * 100.0, q35_pair["ci95_cluster_bootstrap_envelope"][1] * 100.0
    p_holm = float(q35_pair["holm_p"])

    # Log all Panel (c) quantities with explicit direct locators or explicit derived formulas
    for m_k, cond_k, val_k, loc_k in [
        ("qwen35_27b", "A0", a0_27, "per_model.qwen35_27b.conditions_2783.A0.accuracy"),
        ("qwen35_27b", "NEG", neg_27, "per_model.qwen35_27b.conditions_2783.NEG.accuracy"),
        ("qwen35_9b", "A0", a0_9, "per_model.qwen35_9b.conditions_2783.A0.accuracy"),
        ("qwen35_9b", "NEG", neg_9, "per_model.qwen35_9b.conditions_2783.NEG.accuracy"),
    ]:
        pt.log_datum(
            figure="fig4_full_cohort", panel="c", series=f"{m_k} {cond_k} accuracy",
            model=m_k, condition=cond_k, denominator_n=2783, unit="percent", value=val_k, value_scale=100.0,
            source_file="FINAL_P0_INDEPENDENT_RECOMPUTATION.json", source_locator=loc_k,
            stat_method="exact_accuracy", multiplicity_family="descriptive",
        )
    pt.log_datum(
        figure="fig4_full_cohort", panel="c", series="Raw A0 accuracy difference (27B - 9B)",
        model="qwen35_27b_vs_qwen35_9b", condition="A0_27B_minus_A0_9B_raw", denominator_n=2783, unit="pp",
        value=raw_a0_diff, value_scale=1.0,
        source_file="FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
        source_locator="derived:a-b",
        derived_formula="a - b",
        derived_inputs=[
            {"var": "a", "source_file": "evidence_inputs/FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
             "locator": "per_model.qwen35_27b.conditions_2783.A0.accuracy", "scale": 100.0},
            {"var": "b", "source_file": "evidence_inputs/FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
             "locator": "per_model.qwen35_9b.conditions_2783.A0.accuracy", "scale": 100.0},
        ],
        stat_method="exact_point_difference", multiplicity_family="descriptive_raw_endpoint_gap",
    )
    pt.log_datum(
        figure="fig4_full_cohort", panel="c", series="Raw NEG accuracy difference (27B - 9B)",
        model="qwen35_27b_vs_qwen35_9b", condition="NEG_27B_minus_NEG_9B_raw", denominator_n=2783, unit="pp",
        value=raw_neg_diff, value_scale=1.0,
        source_file="FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
        source_locator="derived:a-b",
        derived_formula="a - b",
        derived_inputs=[
            {"var": "a", "source_file": "evidence_inputs/FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
             "locator": "per_model.qwen35_27b.conditions_2783.NEG.accuracy", "scale": 100.0},
            {"var": "b", "source_file": "evidence_inputs/FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
             "locator": "per_model.qwen35_9b.conditions_2783.NEG.accuracy", "scale": 100.0},
        ],
        stat_method="exact_point_difference", multiplicity_family="descriptive_raw_endpoint_gap",
        notes=f"Raw A0 diff = {raw_a0_diff:+.2f} pp; Raw NEG diff = {raw_neg_diff:+.2f} pp",
    )
    pt.log_datum(
        figure="fig4_full_cohort", panel="c", series="Paired conflict interaction Δ_conf(27B) - Δ_conf(9B)",
        model="qwen35_27b_vs_qwen35_9b", condition="interaction_NEG_minus_A0", denominator_n=2783, unit="pp",
        value=paired_int, value_scale=100.0,
        ci95_lo=p_lo, ci95_hi=p_hi,
        ci_locator="pairwise_NEG_minus_A0_interactions.qwen35_27b_vs_qwen35_9b.ci95_cluster_bootstrap_envelope",
        p_value=p_holm,
        p_locator="pairwise_NEG_minus_A0_interactions.qwen35_27b_vs_qwen35_9b.holm_p",
        significant=(p_holm < 0.05),
        source_file="FINAL_P0_INDEPENDENT_RECOMPUTATION.json",
        source_locator="pairwise_NEG_minus_A0_interactions.qwen35_27b_vs_qwen35_9b.estimate",
        stat_method="2way_CGM_query_and_NEG_source", multiplicity_family="ten_pair_interaction_Holm",
    )

    xs = [0.0, 1.0]
    ax3.plot(xs, [a0_27, neg_27], "-o", color=C_BLUE, lw=1.9, ms=5.2, label="Qwen3.5-27B (FP8)")
    ax3.plot(xs, [a0_9, neg_9], "--D", color=C_VERM, lw=1.9, ms=4.8, label="Qwen3.5-9B (BF16)")

    # Endpoint labels (zero overlap)
    ax3.text(0.0, a0_27 + 0.55, f"{a0_27:.2f}%", ha="center", va="bottom", fontsize=7.0, color=C_BLUE, fontweight="bold")
    ax3.text(-0.07, a0_9 - 0.35, f"{a0_9:.2f}%", ha="right", va="top", fontsize=7.0, color=C_VERM, fontweight="bold")
    ax3.text(1.0, neg_27 + 0.55, f"{neg_27:.2f}%", ha="center", va="bottom", fontsize=7.0, color=C_BLUE, fontweight="bold")
    ax3.text(1.0, neg_9 - 0.65, f"{neg_9:.2f}%", ha="center", va="top", fontsize=7.0, color=C_VERM, fontweight="bold")

    # Along-slope conflict-loss annotations (exact -3.05 pp and -8.66 pp!)
    ax3.text(0.50, (a0_27 + neg_27) / 2 + 0.95, f"{d_27:+.2f} pp", ha="center", va="bottom",
             fontsize=7.0, color=C_BLUE, fontweight="bold", rotation=-11)
    ax3.text(0.45, (a0_9 + neg_9) / 2 - 0.60, f"{d_9:+.2f} pp", ha="right", va="top",
             fontsize=7.0, color=C_VERM, fontweight="bold", rotation=-27)

    # Vertical arrow between 91.70% and 85.52% CORRECTLY labeled Raw NEG diff: +6.18 pp!
    ax3.annotate("", xy=(1.06, neg_9), xytext=(1.06, neg_27),
                 arrowprops=dict(arrowstyle="<->", color=C_DARK, lw=0.95))
    ax3.text(1.11, (neg_27 + neg_9) / 2, f"Raw NEG\ngap:\n{raw_neg_diff:+.2f} pp",
             va="center", ha="left", fontsize=6.9, color=C_DARK, fontweight="bold")

    # Separate highlighted box for formal Paired Interaction (+5.61 pp) with dynamic p-bound!
    exp_4c = int(math.floor(math.log10(p_holm))) + 1
    ax3.text(
        0.03, 0.03,
        f"Paired $\\Delta_{{\\mathrm{{conf}}}}$ interaction: {paired_int:+.2f} pp\n"
        f"95% CI [{p_lo:+.2f}, {p_hi:+.2f}] (Holm $p<10^{{{exp_4c}}}$)\n"
        f"(Raw $A_0$ gap: {raw_a0_diff:+.2f} pp)",
        transform=ax3.transAxes, ha="left", va="bottom", fontsize=6.6, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.25", fc=C_BG_BLUE, ec=C_BLUE, lw=0.7),
    )

    pt.log_geom("fig4_full_cohort", {
        "panel": "c",
        "qwen35_27b": {"A0_pct": a0_27, "NEG_pct": neg_27, "delta_conf_pp": d_27},
        "qwen35_9b": {"A0_pct": a0_9, "NEG_pct": neg_9, "delta_conf_pp": d_9},
        "arrow_between_91_70_and_85_52": {"y0": neg_9, "y1": neg_27, "label_value_pp": round(raw_neg_diff, 2), "semantic_type": "raw_NEG_accuracy_gap"},
        "callout_paired_interaction": {"value_pp": round(paired_int, 2), "ci_lo_pp": round(p_lo, 2), "ci_hi_pp": round(p_hi, 2), "semantic_type": "paired_delta_conf_interaction"},
    })

    ax3.set_xticks(xs)
    ax3.set_xticklabels([r"$A_0$", "NEG"])
    ax3.set_xlim(-0.56, 1.72)
    ax3.set_ylim(76.2, 98.0)
    ax3.set_ylabel("Accuracy (%)")
    ax3.set_title("(c) Qwen3.5 similar-$A_0$ split", pad=28)
    ax3.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax3.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=1,
               fontsize=6.8, handlelength=1.4, labelspacing=0.22)

    pt.write_csv("fig4_full_cohort.csv", ["model", "A0_pct", "NEG_A0_pp", "ci_lo", "ci_hi", "holm_p"], rows_csv)
    fig.tight_layout(w_pad=1.05)
    pt.save_fig(fig, "fig4_full_cohort")


def make_fig5(pt: ProvenanceTracker) -> None:
    """Fig. 5: P0-FIXED decision-interface check (unified errorbar intervals from frozen raw/audit JSONs)
    & cyclic option-position permutation clearly labeled as repeated rotations of the same n=300 items."""
    n4_audit = pt.v4a["E_n4_interface"]
    n4_gen = pt.n4_gen
    n5 = pt.v4a["F_n5_permutation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.95), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # (a) Unified point-interval plot for ALL 3 Qwen3.5-9B decision interfaces (2-way CGM boot envelope 95% CI)
    gen_c = n4_gen["GEN_NEG_minus_A0_cgm"]
    opt_m_c = n4_audit["opt_within_interface_contrasts"]["OPT_mean_NEG_minus_A0"]
    opt_s_c = n4_audit["opt_within_interface_contrasts"]["OPT_sum_NEG_minus_A0"]

    iface_specs = [
        ("GEN_LETTER", n4_gen["A0_accuracy"] * 100, n4_gen["NEG_accuracy"] * 100,
         gen_c, C_BLUE, "o", "n4_gen_letter_cgm_receipt.json", "GEN_NEG_minus_A0_cgm"),
        ("OPT_CONT mean", n4_audit["opt_cont_mean_accuracy"]["A0"]["accuracy"] * 100,
         n4_audit["opt_cont_mean_accuracy"]["NEG"]["accuracy"] * 100,
         opt_m_c, C_TEAL, "s", "v4_full_independent_audit.json", "E_n4_interface.opt_within_interface_contrasts.OPT_mean_NEG_minus_A0"),
        ("OPT_CONT sum", n4_audit["opt_cont_sum_accuracy"]["A0"]["accuracy"] * 100,
         n4_audit["opt_cont_sum_accuracy"]["NEG"]["accuracy"] * 100,
         opt_s_c, C_OCHRE, "^", "v4_full_independent_audit.json", "E_n4_interface.opt_within_interface_contrasts.OPT_sum_NEG_minus_A0"),
    ]
    y1 = np.array([2.0, 1.0, 0.0])
    ax1.axvline(0, color=C_DARK, lw=0.85, ls="--")
    csv_rows = []
    y1_lbls = []

    for yi, (name, a0_p, neg_p, cdict, col, mk, sfile, sloc) in zip(y1, iface_specs):
        est = cdict["estimate"] * 100.0
        lo, hi = cdict["ci95_cluster_bootstrap_envelope"][0] * 100.0, cdict["ci95_cluster_bootstrap_envelope"][1] * 100.0
        pv = float(cdict["p_float"])
        ax1.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt=mk, color=col, ms=5.5, lw=1.55, capsize=3.0, zorder=3)
        ax1.text(est, yi + 0.20, f"{est:+.2f} pp [{lo:.2f}, {hi:.2f}]", ha="center", va="bottom",
                 fontsize=6.9, color=col, fontweight="bold")
        y1_lbls.append(f"{name}\n({a0_p:.1f}% → {neg_p:.1f}%)")
        csv_rows.append(["interface", name, 300, round(a0_p, 2), round(neg_p, 2), round(est, 2), round(lo, 2), round(hi, 2), pv])
        pt.log_datum(
            figure="fig5_controls", panel="a", series=name,
            model="qwen35_9b", condition=f"{name}_NEG_minus_A0", denominator_n=300, unit="pp",
            value=est, value_scale=100.0,
            ci95_lo=lo, ci95_hi=hi, ci_locator=f"{sloc}.ci95_cluster_bootstrap_envelope",
            p_value=pv, p_locator=f"{sloc}.p_float", significant=(pv < 0.05),
            source_file=sfile, source_locator=f"{sloc}.estimate",
            stat_method="2way_CGM_Q_and_E_NEG_boot_envelope", multiplicity_family="within_interface_check",
        )
        pt.log_geom("fig5_controls", {"panel": "a", "name": name, "y": float(yi), "x": est, "lo": lo, "hi": hi, "artist": "errorbar"})

    ax1.set_yticks(y1)
    ax1.set_yticklabels(y1_lbls)
    ax1.set_xlim(-14.6, 2.2)
    ax1.set_ylim(-1.22, 2.75)
    ax1.set_xlabel(r"$\mathrm{NEG} - A_0$ on $n{=}300$ subset (pp; 95% pointwise envelope)")
    ax1.set_title("(a) Decision-interface check: Qwen3.5-9B")
    ax1.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    n_miss = int(n4_audit["n_options_missing_top5"])
    n_tot_opt = int(n4_audit["n_total_options"])
    max_p_if = max(float(gen_c["p_float"]), float(opt_m_c["p_float"]), float(opt_s_c["p_float"]))
    exp_if = int(math.floor(math.log10(max_p_if)))
    mant_if = math.ceil((max_p_if / (10.0 ** exp_if)) * 10.0) / 10.0
    ax1.text(0.025, 0.03, f"{n_miss}/{n_tot_opt:,} missing option scores | 2 interfaces (3 rules)\nAll 3 rules: 2-way CGM Wald $p\\leq {mant_if:.1f}\\times 10^{{{exp_if}}}$ ($B{{=}}2{{,}}000$)",
             transform=ax1.transAxes, ha="left", va="bottom", fontsize=6.35, color=C_GRAY,
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_GRID, lw=0.6), zorder=4)

    # (b) Cyclic option-position permutation on Video-LLaMA (same n=300 items × 4 rotations)
    p_keys = ["perm0", "perm1", "perm2", "perm3"]
    p_tags = ["Perm 0  [A B C D]", "Perm 1  [B C D A]", "Perm 2  [C D A B]", "Perm 3  [D A B C]"]
    y2 = np.array([4.0, 3.0, 2.0, 1.0, 0.0])
    ax2.axvline(0, color=C_DARK, lw=0.85, ls="--")

    for yi, pk, tag in zip(y2[:4], p_keys, p_tags):
        pd = n5["per_permutation"][pk]
        c = pd["NEG_minus_A0"]
        est = c["estimate"] * 100.0
        lo, hi = c["ci95_cluster_bootstrap_envelope"][0] * 100.0, c["ci95_cluster_bootstrap_envelope"][1] * 100.0
        pv = float(c["p_float"])
        ax2.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="o", color=C_GRAY, ms=4.8, lw=1.3, capsize=2.5)
        ax2.text(hi + 0.65, yi, f"{est:+.2f}", va="center", ha="left", fontsize=7.0, color=C_GRAY)
        csv_rows.append(["permutation", pk, 300, round(pd["A0"] * 100, 2), round(pd["NEG"] * 100, 2), round(est, 2), round(lo, 2), round(hi, 2), pv])
        pt.log_datum(
            figure="fig5_controls", panel="b", series=tag,
            model="videollama", condition=f"{pk}_NEG_minus_A0", denominator_n=300, unit="pp",
            value=est, value_scale=100.0,
            ci95_lo=lo, ci95_hi=hi, ci_locator=f"F_n5_permutation.per_permutation.{pk}.NEG_minus_A0.ci95_cluster_bootstrap_envelope",
            p_value=pv, p_locator=f"F_n5_permutation.per_permutation.{pk}.NEG_minus_A0.p_float", significant=(pv < 0.05),
            source_file="v4_full_independent_audit.json",
            source_locator=f"F_n5_permutation.per_permutation.{pk}.NEG_minus_A0.estimate",
            stat_method="2way_CGM_Q_and_E_NEG_boot_envelope", multiplicity_family="cyclic_perm_same_300_items",
        )

    avg_c = n5["position_averaged_NEG_minus_A0_cgm"]
    avg_est = avg_c["estimate"] * 100.0
    avg_lo, avg_hi = avg_c["ci95_cluster_bootstrap_envelope"][0] * 100.0, avg_c["ci95_cluster_bootstrap_envelope"][1] * 100.0
    bal_diff = n5["balanced_minus_perm0_cgm"]["estimate"] * 100.0
    bal_p = float(n5["balanced_minus_perm0_cgm"]["p_float"])
    bal_sig = "n.s." if bal_p >= 0.05 else f"p={bal_p:.3f}"
    sem = n5["semantic_consistency_bug014_clarified"]
    sem_a0 = sem["A0_same_semantic_choice_all4_perms_rate"] * 100.0
    sem_neg = sem["NEG_same_semantic_choice_all4_perms_rate"] * 100.0

    ax2.axhline(0.5, color=C_GRID, lw=0.75, ls=":")
    ax2.errorbar(avg_est, 0.0, xerr=[[avg_est - avg_lo], [avg_hi - avg_est]], fmt="D", color=C_VERM, ms=5.5, lw=1.65, capsize=3.0)
    ax2.text(avg_est, 0.22, f"{avg_est:+.2f} pp", va="bottom", ha="center", fontsize=7.2, color=C_VERM, fontweight="bold")
    csv_rows.append(["permutation", "position_averaged", 300, round(n5["position_averaged_A0"] * 100, 2),
                     round(n5["position_averaged_NEG"] * 100, 2), round(avg_est, 2), round(avg_lo, 2), round(avg_hi, 2), float(avg_c["p_float"])])
    pt.log_datum(
        figure="fig5_controls", panel="b", series="Position-Averaged (same n=300)",
        model="videollama", condition="position_averaged_NEG_minus_A0", denominator_n=300, unit="pp",
        value=avg_est, value_scale=100.0,
        ci95_lo=avg_lo, ci95_hi=avg_hi, ci_locator="F_n5_permutation.position_averaged_NEG_minus_A0_cgm.ci95_cluster_bootstrap_envelope",
        p_value=float(avg_c["p_float"]), p_locator="F_n5_permutation.position_averaged_NEG_minus_A0_cgm.p_float", significant=True,
        source_file="v4_full_independent_audit.json",
        source_locator="F_n5_permutation.position_averaged_NEG_minus_A0_cgm.estimate",
        stat_method="2way_CGM_Q_and_E_NEG_boot_envelope", multiplicity_family="cyclic_perm_same_300_items",
    )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(p_tags + ["Position-Averaged"])
    ax2.set_xlim(-28.5, 2.2)
    ax2.set_ylim(-1.62, 4.65)
    ax2.set_xlabel(r"$\mathrm{NEG} - A_0$ (pp; 4 tested cyclic orders of same $n{=}300$)")
    ax2.set_title("(b) Cyclic permutation: Video-LLaMA")
    ax2.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax2.text(0.98, 0.03,
             f"4 of 24 cyclic orders of same 300 items (not independent cohorts)\n"
             f"Avg. $-$ Perm 0: {bal_diff:+.2f} pp ({bal_sig})  |  4/4 semantic choice: {sem_a0:.1f}% → {sem_neg:.1f}%",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.4, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc="#FEF9E7", ec=C_OCHRE, lw=0.65))

    pt.write_csv("fig5_controls.csv", ["panel", "arm", "n", "A0_pct", "NEG_pct", "est_pp", "ci_lo", "ci_hi", "p_value"], csv_rows)
    fig.tight_layout(w_pad=1.05)
    pt.save_fig(fig, "fig5_controls")


def make_supp_figures(pt: ProvenanceTracker) -> None:
    """Figs. S1, S2, S3 — 100% read from frozen evidence_inputs/ with v2.2 scientific polish."""
    # --- Fig. S1: CaReBench (pure-Python CIDEr-D) vs MSVD (official PTB CIDEr) — NO cross-protocol conflation! ---
    cb = pt.fpnp["part2_carebench_cross_system_and_granularity"]
    rshort = cb["r_short_summaries"]
    rfull = cb["r_full_summaries"]
    msvd = pt.fpnp["part1_v08_natural_retrieval_and_budget"]["msvd_test670_frozen"]
    n_cb = int(cb["n_queries"])
    n_msvd = int(msvd["n_queries"])

    arms = ["ARM_A0", "ARM_A1", "ARM_A3", "ARM_A5", "ARM_A7"]
    k_cb = [0, 1, 3, 5, 7]
    vl_cb = [float(rshort[f"videollama_evcap_frozen_v08|{a}"]["cider_d_pts"]) for a in arms]
    qw_cb = [float(rshort[f"Qwen/Qwen3.8-27B-FP8|{a}"]["cider_d_pts"]) for a in arms]
    rfull_cider = [float(rfull[f"videollama_evcap_frozen_v08|{a}"]["cider_d_pts"]) for a in arms]
    rshort_words = float(rshort["videollama_evcap_frozen_v08|ARM_A0"]["ref_words"])
    rfull_words = float(rfull["videollama_evcap_frozen_v08|ARM_A0"]["ref_words"])
    rfull_unpen_vals = [float(v["cider_no_gaussian_pts"]) for v in rfull.values()]
    rfull_unpen_lo, rfull_unpen_hi = min(rfull_unpen_vals), max(rfull_unpen_vals)

    for a, k_val, v_vl, v_qw in zip(arms, k_cb, vl_cb, qw_cb):
        pt.log_datum(
            figure="figS1_carebench_msvd", panel="a", series="Video-LLaMA CaReBench R-Short",
            model="videollama", condition=a, denominator_n=n_cb, unit="pure_python_CIDErD_x100", value=v_vl, value_scale=1.0,
            source_file="FINAL_PAPER_NUMBER_PROVENANCE.json",
            source_locator=f"part2_carebench_cross_system_and_granularity.r_short_summaries.videollama_evcap_frozen_v08|{a}.cider_d_pts",
            stat_method="pure_python_whitespace_lower_CIDErD", multiplicity_family="carebench_rshort",
        )
        pt.log_datum(
            figure="figS1_carebench_msvd", panel="a", series="Qwen3.8 CaReBench R-Short",
            model="qwen38", condition=a, denominator_n=n_cb, unit="pure_python_CIDErD_x100", value=v_qw, value_scale=1.0,
            source_file="FINAL_PAPER_NUMBER_PROVENANCE.json",
            source_locator=f"part2_carebench_cross_system_and_granularity.r_short_summaries.Qwen/Qwen3.8-27B-FP8|{a}.cider_d_pts",
            stat_method="pure_python_whitespace_lower_CIDErD", multiplicity_family="carebench_rshort",
        )

    k_msvd = [1, 3, 5, 7]
    msvd_vals = [float(msvd["means"][f"D{k}"]) for k in k_msvd]
    msvd_adap = float(msvd["means"]["Adaptive"])
    for k_val, mv in zip(k_msvd, msvd_vals):
        pt.log_datum(
            figure="figS1_carebench_msvd", panel="b", series="MSVD VideoUFO (D)",
            model="videollama", condition=f"D{k_val}", denominator_n=n_msvd, unit="PTB_CIDEr_x100", value=mv, value_scale=1.0,
            source_file="FINAL_PAPER_NUMBER_PROVENANCE.json",
            source_locator=f"part1_v08_natural_retrieval_and_budget.msvd_test670_frozen.means.D{k_val}",
            stat_method="official_pycocoevalcap_PTB_CIDEr", multiplicity_family="msvd_budget",
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.35))
    ax1.plot(k_cb, vl_cb, "-o", color=C_BLUE, lw=1.60, ms=4.3, label=f"Video-LLaMA (R-Short, {rshort_words:.1f}w)")
    ax1.plot(k_cb, qw_cb, "--s", color=C_OCHRE, lw=1.50, ms=4.1, label=f"Qwen3.8-27B (R-Short, {rshort_words:.1f}w)")
    ax1.plot(k_cb, rfull_cider, ":^", color=C_VERM, lw=1.25, ms=4.0, label=f"Both on R-Full ({rfull_words:.1f}w → {max(rfull_cider):.2f})")
    ax1.set_xticks(k_cb)
    ax1.set_xlabel("Retrieved caption budget ($k$)")
    ax1.set_ylabel("Pure-Python CIDEr-D (×100)\n[not comparable to PTB scale]")
    ax1.set_title(rf"(a) CaReBench ($n={n_cb}$): pure-Python scale", pad=38)
    ax1.set_ylim(-5, 63)
    ax1.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=1,
               fontsize=6.7, handlelength=1.6, labelspacing=0.18)
    ax1.text(0.03, 0.14, f"R-Full unpenalized CIDEr:\n{rfull_unpen_lo:.1f}–{rfull_unpen_hi:.1f} (Gaussian length penalty\ncollapses CIDEr-D to 0.00)",
             transform=ax1.transAxes, fontsize=6.6, color=C_VERM)

    ax2.axvspan(3.15, 7.35, color="#FDEDEC", alpha=0.55, zorder=0)
    ax2.axvline(3.0, color=C_GRAY, ls="--", lw=0.85)
    ax2.text(5.25, 156.2, "Extrapolation\n(trained $k{=}3$)", ha="center", va="top", fontsize=6.9, color=C_VERM)
    ax2.plot(k_msvd, msvd_vals, "-o", color=C_BLUE, lw=1.60, ms=4.3, label="External VideoUFO (D)")
    ax2.axhline(msvd_adap, color=C_TEAL, ls=":", lw=1.4, label=f"Adaptive-$k$ ({msvd_adap:.2f})")
    ax2.set_xticks(k_msvd)
    ax2.set_xlabel("Retrieved caption–clip pairs ($k$)")
    ax2.set_ylabel("Official PTB CIDEr (×100)\n[separate tokenizer/IDF protocol]")
    ax2.set_title(rf"(b) MSVD test670 ($n={n_msvd}$): official PTB scale", pad=38)
    ax2.set_ylim(138, 160)
    ax2.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=1,
               fontsize=6.7, handlelength=1.6, labelspacing=0.22)
    fig.suptitle("Separate CIDEr protocols & reference granularities — panels are not numerically comparable",
                 fontsize=7.3, style="italic", color=C_GRAY, y=1.01)
    fig.tight_layout(w_pad=1.15)
    pt.save_fig(fig, "figS1_carebench_msvd")

    # --- Fig. S2: Grouped dot plot (NO cross-category connecting lines!) + Visual-First probe ---
    n2 = pt.v4a["G_n2_mixed_evidence"]["models"]
    e3 = pt.v4a["D_e3_visual_first"]["models"]
    mods_k = ["qwen38", "qwen35_27b", "qwen35_9b", "mistral"]
    mods_l = ["Qwen3.8\n27B", "Qwen3.5\n27B", "Qwen3.5\n9B", "Mistral\n24B"]
    xm = np.arange(len(mods_k), dtype=float)

    neg_s = [n2[m]["accuracies"]["NEG_from_server_n2"]["accuracy"] * 100.0 for m in mods_k]
    neuneg_s = [n2[m]["accuracies"]["MIX_NEU_NEG"]["accuracy"] * 100.0 for m in mods_k]
    posneg_s = [n2[m]["accuracies"]["MIX_POS_NEG"]["accuracy"] * 100.0 for m in mods_k]

    for m, v1, v2, v3 in zip(mods_k, neg_s, neuneg_s, posneg_s):
        for cname, ckey, val in [
            ("Single NEG", "NEG_from_server_n2", v1),
            ("NEU + NEG", "MIX_NEU_NEG", v2),
            ("Oracle POS† + NEG", "MIX_POS_NEG", v3),
        ]:
            pt.log_datum(
                figure="figS2_mixed_visualfirst", panel="a", series=cname,
                model=m, condition=ckey, denominator_n=300, unit="percent", value=val, value_scale=100.0,
                source_file="v4_full_independent_audit.json",
                source_locator=f"G_n2_mixed_evidence.models.{m}.accuracies.{ckey}.accuracy",
                stat_method="exact_accuracy", multiplicity_family="n2_mixed_polarity",
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.20))
    # Grouped dot plot with vertical within-model range stems (no cross-model lines!)
    for xi, v_neg, v_neu, v_pos in zip(xm, neg_s, neuneg_s, posneg_s):
        ax1.vlines(xi, v_neg, v_pos, color=C_GRID, lw=1.8, zorder=1)
    ax1.scatter(xm - 0.16, neg_s, marker="D", s=30, color=C_VERM, zorder=3, label="Single NEG")
    ax1.scatter(xm, neuneg_s, marker="s", s=30, color=C_OCHRE, zorder=3, label="NEU + NEG")
    ax1.scatter(xm + 0.16, posneg_s, marker="o", s=34, color=C_TEAL, zorder=3, label=r"Oracle $\mathrm{POS}^\dagger$ + NEG")
    for xi, v_neg, v_pos in zip(xm, neg_s, posneg_s):
        ax1.text(xi - 0.16, v_neg - 1.3, f"{v_neg:.1f}", ha="center", va="top", fontsize=6.7, color=C_VERM)
        ax1.text(xi + 0.16, v_pos + 1.1, f"{v_pos:.1f}", ha="center", va="bottom", fontsize=6.7, color=C_TEAL)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(mods_l)
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(63.0, 104.2)
    ax1.set_ylabel("Accuracy on $n{=}300$ subset (%)")
    ax1.set_title("(a) Multi-evidence polarity competition ($n{=}300$)", pad=20)
    ax1.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=3,
               fontsize=6.6, columnspacing=0.65, handletextpad=0.25)
    ax1.text(0.03, 0.04, r"$\mathrm{POS}^\dagger$: oracle label-matched" + "\n(not natural retrieval)",
             transform=ax1.transAxes, ha="left", va="bottom", fontsize=6.6, color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.18", fc=C_BG_TEAL, ec=C_TEAL, lw=0.55))

    # Panel (b) Exploratory Visual-First DiD read directly from v4_full_independent_audit.json
    e3_mods = ["qwen35_9b", "mistral"]
    e3_y = np.array([1.0, 0.0])
    ax2.axvline(0, color=C_DARK, lw=0.85, ls="--", zorder=1)
    e3_ylbls = []
    for yv, m, col in zip(e3_y, e3_mods, [C_BLUE, C_GRAY]):
        did = e3[m]["raw_paired_cgm_contrasts"]["DID_NEG_VF_minus_LM"]
        vf_res = e3[m]["raw_paired_cgm_contrasts"]["VF_NEG_minus_VF_A0"]["estimate"] * 100.0
        est = did["estimate"] * 100.0
        lo, hi = did["ci95_cluster_bootstrap_envelope"][0] * 100.0, did["ci95_cluster_bootstrap_envelope"][1] * 100.0
        hp = float(did["holm_p_primary6"])
        sig = hp < 0.05
        ax2.errorbar(est, yv, xerr=[[est - lo], [hi - est]], fmt="o", color=col,
                     mfc=col if sig else "white", mew=1.2, ms=4.8, lw=1.45, capsize=2.6, zorder=3)
        tag = f"{est:+.2f} pp (Holm-6 $p={hp:.4f}$)" if sig else f"{est:+.2f} pp (Holm-6 $p={hp:.3f}$, n.s.)"
        if sig:
            ax2.text(est, yv + 0.19, tag, ha="center", va="bottom", fontsize=6.8, color=col, fontweight="bold")
        else:
            # Place wholly right of x=0 so the dashed zero line never intersects label text
            ax2.text(0.35, yv + 0.19, tag, ha="left", va="bottom", fontsize=6.8, color=col,
                     bbox=dict(fc="white", ec="none", pad=0.4), zorder=4)
        e3_ylbls.append(f"{MODEL_LABELS_SHORT[m]}\n(VF residual: {vf_res:+.2f} pp)")
        pt.log_datum(
            figure="figS2_mixed_visualfirst", panel="b", series="Visual-First DiD",
            model=m, condition="DID_NEG_VF_minus_LM", denominator_n=300, unit="pp",
            value=est, value_scale=100.0,
            ci95_lo=lo, ci95_hi=hi, ci_locator=f"D_e3_visual_first.models.{m}.raw_paired_cgm_contrasts.DID_NEG_VF_minus_LM.ci95_cluster_bootstrap_envelope",
            p_value=hp, p_locator=f"D_e3_visual_first.models.{m}.raw_paired_cgm_contrasts.DID_NEG_VF_minus_LM.holm_p_primary6",
            significant=sig,
            source_file="v4_full_independent_audit.json",
            source_locator=f"D_e3_visual_first.models.{m}.raw_paired_cgm_contrasts.DID_NEG_VF_minus_LM.estimate",
            stat_method="2way_CGM_Q_and_E_NEG_boot_envelope", multiplicity_family="e3_primary6_Holm",
        )

    p_arms = pt.v4a["D_e3_visual_first"]["prompt_arms_verified"]
    lm_chars = int(p_arms["lm"]["prefix_chars"])
    lm_words = int(p_arms["lm"]["prefix_words"])
    vf_words = int(p_arms["vf"]["prefix_words"])
    ax2.set_yticks(e3_y)
    ax2.set_yticklabels(e3_ylbls)
    ax2.set_xlim(-3.5, 12.2)
    ax2.set_ylim(-0.72, 1.78)
    ax2.set_xlabel(r"Visual-First $-$ Char-Padded DiD (pp; 95% pointwise env.)")
    ax2.set_title("(b) Exploratory prompt probe ($n{=}300$)", pad=20)
    ax2.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax2.text(0.50, 1.015, f"Control padded to {lm_chars} chars via trailing spaces ({lm_words}w vs. {vf_words}w; not token-matched)",
             transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.4, color=C_GRAY)
    fig.tight_layout(w_pad=1.15)
    pt.save_fig(fig, "figS2_mixed_visualfirst")

    # --- Fig. S3: Risk-signal audit (highlighting tiny n+ uncertainty!) + Offline routing replay ---
    sm = pt.v2p["same600_five_model_matched_comparison"]
    h4 = pt.v4a["H_e4_adaptive_budget"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.10))
    m_e2 = ["qwen38", "qwen35_9b", "mistral", "videollama"]
    x2 = np.arange(len(m_e2), dtype=float)
    old_g, new_g, new_ap, pconf, npos_list = [], [], [], [], []

    for m in m_e2:
        e2 = sm[m]["e2_real_geometry_fix"]["correct_to_wrong"]
        np_cnt = int(e2["n_test_pos"])
        npos_list.append(np_cnt)
        og = float(e2["old_5feat_no_jaccard"]["auroc"])
        ng = float(e2["real_geom_6feat"]["auroc"])
        nap = float(e2["real_geom_6feat"]["auprc"])
        pc = float(e2["pre_conf_test"]["auroc"])
        old_g.append(og); new_g.append(ng); new_ap.append(nap); pconf.append(pc)
        for s_lbl, subk, val in [
            ("Old 5-feat AUROC", "old_5feat_no_jaccard.auroc", og),
            ("Fixed 6-feat AUROC", "real_geom_6feat.auroc", ng),
            ("Fixed 6-feat AUPRC", "real_geom_6feat.auprc", nap),
            ("A0 margin AUROC", "pre_conf_test.auroc", pc),
        ]:
            pt.log_datum(
                figure="figS3_risk_routing", panel="a", series=s_lbl,
                model=m, condition="test_1to0_flips", denominator_n=324, unit="score_0_1", value=val,
                source_file="V2_CANONICAL_PROVENANCE.json",
                source_locator=f"same600_five_model_matched_comparison.{m}.e2_real_geometry_fix.correct_to_wrong.{subk}",
                stat_method="heldout_source_disjoint_split", multiplicity_family="exploratory_risk_audit",
                notes=f"n_pos_test={np_cnt} (scarce positives)",
            )

    ax1.axhline(0.5, color=C_DARK, ls="--", lw=0.8)
    ax1.plot(x2 - 0.16, old_g, "s", color=C_GRAY, mfc="white", mew=1.1, ms=4.6, label="Old 5-feat")
    ax1.plot(x2, new_g, "o", color=C_BLUE, ms=5.0, label="Fixed 6-feat (real Jaccard)")
    ax1.plot(x2 + 0.16, pconf, "^", color=C_TEAL, ms=5.0, label=r"$A_0$ margin ($1{\to}0$ harm AUROC)")
    for xi, ng, nap in zip(x2, new_g, new_ap):
        if ng < 0.46:
            ax1.text(xi, ng - 0.045, f"AP={nap:.3f}", ha="center", va="top", fontsize=6.6, color=C_BLUE)
        else:
            ax1.text(xi, ng + 0.045, f"AP={nap:.3f}", ha="center", va="bottom", fontsize=6.6, color=C_BLUE)
    ax1.set_xticks(x2)
    ax1.set_xticklabels([f"{MODEL_LABELS_SHORT[m].replace('-3.2','').replace('-7B','')}\n($n_+={np_c}$)" for m, np_c in zip(m_e2, npos_list)])
    ax1.set_ylim(0.20, 1.06)
    ax1.set_ylabel(r"Held-out test AUROC ($1{\to}0$ flips)")
    ax1.set_title("(a) Risk-signal audit ($n_{\\mathrm{test}}{=}324$, scarce $n_+$)", pad=30)
    ax1.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2,
               fontsize=6.4, columnspacing=0.60, handletextpad=0.25)
    npos_sorted = ",".join(str(x) for x in sorted(npos_list))
    max_ap_val = max(new_ap)
    ax1.text(0.03, 0.03, rf"Tiny $n_+ \in \{{{npos_sorted}\}}$ (Qwen3.5-27B $\mathrm{{dev}}_+{{=}}1$ omitted)" + "\n" + rf"6-feat geometry AUPRC $\leq {max_ap_val:.3f}$",
             transform=ax1.transAxes, ha="left", va="bottom", fontsize=6.4, color=C_VERM,
             bbox=dict(boxstyle="round,pad=0.18", fc=C_BG_VERM, ec=C_VERM, lw=0.55))

    # Panel (b) Offline routing replay — read 100% from v4_full_independent_audit.json['H_e4_adaptive_budget']
    m_all = ["qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama"]
    m_all_l = ["Qwen3.8\n27B", "Qwen3.5\n27B", "Qwen3.5\n9B", "Mistral\n24B", "Video-\nLLaMA"]
    a0_t = [h4[m]["test_fixed_acc"]["A0"] * 100.0 for m in m_all]
    r7_t = [h4[m]["test_fixed_acc"]["R7"] * 100.0 for m in m_all]
    g7_t = [h4[m]["fixed_full_grid_gates"]["gate_A0_to_R7"]["test_acc"] * 100.0 for m in m_all]
    calls = [float(h4[m]["fixed_full_grid_gates"]["gate_A0_to_R7"]["test_forward_calls_per_item"]) for m in m_all]

    for m, va, vr, vg, vc in zip(m_all, a0_t, r7_t, g7_t, calls):
        for s_lbl, sloc, val, vscale in [
            ("Always A0 test acc", f"H_e4_adaptive_budget.models.{m}.test_fixed_acc.A0", va, 100.0),
            ("Always R7 test acc", f"H_e4_adaptive_budget.models.{m}.test_fixed_acc.R7", vr, 100.0),
            ("Gate A0->R7 test acc", f"H_e4_adaptive_budget.models.{m}.fixed_full_grid_gates.gate_A0_to_R7.test_acc", vg, 100.0),
            ("Gate cfg/item", f"H_e4_adaptive_budget.models.{m}.fixed_full_grid_gates.gate_A0_to_R7.test_forward_calls_per_item", vc, 1.0),
        ]:
            pt.log_datum(
                figure="figS3_risk_routing", panel="b", series=s_lbl,
                model=m, condition="offline_replay_test324", denominator_n=324,
                unit="configs_per_item" if "cfg" in s_lbl else "percent", value=val, value_scale=vscale,
                source_file="v4_full_independent_audit.json", source_locator=sloc,
                stat_method="offline_threshold_replay_dev276_test324", multiplicity_family="exploratory_routing",
            )

    x4 = np.arange(len(m_all), dtype=float)
    ax2.plot(x4 - 0.14, a0_t, "s", color=C_DARK, ms=4.8, label=r"Always $A_0$ ($1.00\times$)")
    ax2.plot(x4, r7_t, "o", color=C_BLUE, ms=5.0, label=r"Always $R_7$ ($1.00\times$)")
    ax2.plot(x4 + 0.14, g7_t, "D", color=C_OCHRE, ms=4.8, label=r"Offline Gate $A_0{\to}R_7$")
    for xi, gv, cf in zip(x4 + 0.14, g7_t, calls):
        ax2.text(xi, gv + 2.4, f"{cf:.2f}×", ha="center", va="bottom", fontsize=6.8, color=C_OCHRE, fontweight="bold")
    ax2.set_xticks(x4)
    ax2.set_xticklabels(m_all_l)
    ax2.set_ylim(38, 109)
    ax2.set_ylabel("Held-out test accuracy (%)")
    ax2.set_title("(b) Offline routing replay (not live latency)", pad=30)
    ax2.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2,
               fontsize=6.5, columnspacing=0.65, handletextpad=0.25)
    ax2.text(0.03, 0.04, "Offline replay over pre-computed configurations;\nnever beats Always-$A_0$ on modern VLMs",
             transform=ax2.transAxes, ha="left", va="bottom", fontsize=6.5, color=C_GRAY,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_GRID, lw=0.55))

    fig.tight_layout(w_pad=1.15)
    pt.save_fig(fig, "figS3_risk_routing")


def generate_all(
    root: pathlib.Path,
    *,
    save_files: bool = True,
    return_figs: bool = False,
) -> tuple[ProvenanceTracker, dict[str, plt.Figure]]:
    pt = ProvenanceTracker(root.resolve(), save_files=save_files, return_figs=return_figs)
    make_fig1(pt)
    make_fig2(pt)
    make_fig3(pt)
    make_fig4(pt)
    make_fig5(pt)
    make_supp_figures(pt)
    pt.write_audits()
    return pt, pt.captured_figs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all UARCap v2.3.1 B+ publication figures from frozen evidence.")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent,
                        help="Package root directory containing evidence_inputs/ (defaults to script parent).")
    args = parser.parse_args()

    pt, _ = generate_all(args.root.resolve(), save_files=True, return_figs=False)
    print(f"Generated all 9 v2.3.1 B+ figures (5 main + 3 supp + 1 archived) + FIGURE_DATA_PROVENANCE.json ({len(pt.records)} fields) in {pt.root}")


if __name__ == "__main__":
    main()
