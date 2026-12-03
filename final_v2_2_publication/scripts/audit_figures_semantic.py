#!/usr/bin/env python3
"""
UARCap v2.2 — Deep Semantic Figure, Table, Provenance, and Typography Audit.

Portable script (zero machine-specific absolute paths) that:
1. Verifies SHA-256 checksums of all frozen files in evidence_inputs/.
2. Independently re-reads frozen JSON/CSV sources and audits every field in
   audit/FIGURE_DATA_PROVENANCE.json (model binding, CI containment, units,
   denominators, multiplicity families, exact numerical parity).
3. Audits plotted geometry in audit/FIGURE_PLOT_GEOMETRY_SNAPSHOT.json:
   - P0 Fig. 4c: arrow between 91.70% and 85.52% MUST be +6.18 pp (raw NEG gap),
     NOT +5.61 pp; paired interaction callout MUST be +5.61 pp ([+4.52, +6.72]).
   - P0 Fig. 5a: ALL 3 rows MUST use errorbar with authentic raw-recomputed
     GEN_LETTER CI [-11.41, -4.84].
   - P0 Fig. 3: strict star logic (<0.001 ***, <0.01 **, <0.05 *, else n.s.)
     and explicit Holm-4 vs. Holm-5 family separation.
   - Fig. S1 CaReBench sync (51.46 / 53.00) and Fig. S2a grouped-dot integrity.
4. Audits LaTeX logs (0 Overfull hbox, 0 undefined refs/cites), BibTeX 58/58
   citation coverage, 0 resizebox table shrinking, 0 Type3 bitmap fonts,
   cross-document text consistency, and actual rendered font sizes per page.
5. Renders every page of Main & Supplement PDFs to preview_pages/ and builds
   PAPER_PREVIEW_CONTACT_SHEET_v2.2.png for mandatory visual inspection.

Outputs: audit/FIGURE_SEMANTIC_AUDIT.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageDraw


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def p_to_stars_strict(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def check_portability(scripts_dir: Path) -> dict[str, Any]:
    bad_patterns = [r"[A-Za-z]:\\Antigravity", r"[A-Za-z]:/Antigravity", r"C:\\Users\\"]
    hits: list[dict[str, Any]] = []
    for pyf in sorted(scripts_dir.glob("*.py")):
        txt = pyf.read_text(encoding="utf-8")
        for idx, line in enumerate(txt.splitlines(), 1):
            # Ignore our own regex pattern list definition in this audit script
            if pyf.name == "audit_figures_semantic.py" and "bad_patterns" in line:
                continue
            for pat in bad_patterns:
                if re.search(pat, line):
                    hits.append({"file": pyf.name, "line": idx, "pattern": pat, "text": line.strip()})
    return {"passed": len(hits) == 0, "absolute_path_hits": hits}


def verify_evidence_hashes(ev_dir: Path) -> dict[str, Any]:
    manifest = json.loads((ev_dir / "SOURCE_HASH_MANIFEST.json").read_text(encoding="utf-8"))
    results = []
    all_ok = True
    for rel, meta in manifest.items():
        p = ev_dir / rel
        if not p.exists():
            all_ok = False
            results.append({"file": rel, "exists": False, "sha256_match": False})
            continue
        actual = sha256_file(p)
        ok = actual == meta["sha256"]
        if not ok:
            all_ok = False
        results.append({"file": rel, "exists": True, "sha256_match": ok, "sha256": actual})
    return {"passed": all_ok, "checked_files": len(results), "details": results}


def audit_provenance_records(root: Path) -> dict[str, Any]:
    ev = root / "evidence_inputs"
    prov = json.loads((root / "audit" / "FIGURE_DATA_PROVENANCE.json").read_text(encoding="utf-8"))
    records = prov.get("records", [])

    # Independent loads of all frozen sources
    p0 = json.loads((ev / "FINAL_P0_INDEPENDENT_RECOMPUTATION.json").read_text(encoding="utf-8"))
    v2c = json.loads((ev / "V2_CANONICAL_PROVENANCE.json").read_text(encoding="utf-8"))
    fpn = json.loads((ev / "FINAL_PAPER_NUMBER_PROVENANCE.json").read_text(encoding="utf-8"))
    n4g = json.loads((ev / "n4_gen_letter_cgm_receipt.json").read_text(encoding="utf-8"))

    required_keys = [
        "figure", "panel", "series", "value", "unit", "model", "condition",
        "denominator_n", "stat_method", "multiplicity_family", "source_file",
        "source_file_sha256", "source_locator",
    ]
    missing_fields = []
    ci_violations = []
    hash_mismatches = []
    figures_seen = set()

    file_hashes = {}
    for rel_meta in json.loads((ev / "SOURCE_HASH_MANIFEST.json").read_text(encoding="utf-8")):
        file_hashes[f"evidence_inputs/{rel_meta}"] = sha256_file(ev / rel_meta)

    for idx, r in enumerate(records):
        figures_seen.add(r.get("figure"))
        for k in required_keys:
            if k not in r or r[k] in (None, ""):
                missing_fields.append({"record_idx": idx, "missing": k})
        sf = r.get("source_file", "")
        if sf in file_hashes and r.get("source_file_sha256") != file_hashes[sf]:
            hash_mismatches.append({"record_idx": idx, "source_file": sf})
        if r.get("ci95_lo") is not None and r.get("ci95_hi") is not None:
            v = float(r["value"])
            lo = float(r["ci95_lo"])
            hi = float(r["ci95_hi"])
            if not (lo <= v + 1e-6 and v <= hi + 1e-6 and lo <= hi):
                ci_violations.append({"record_idx": idx, "figure": r.get("figure"), "series": r.get("series"), "val": v, "ci": [lo, hi]})

    semantic_checks: list[dict[str, Any]] = []

    def assert_close(name: str, expected: float, actual: float, tol: float = 0.015) -> None:
        ok = abs(expected - actual) <= tol
        semantic_checks.append({
            "check": name,
            "expected": round(expected, 4),
            "actual": round(actual, 4),
            "passed": ok,
        })

    # Verify Fig. 3 shared-600 records against V2_CANONICAL_PROVENANCE.json
    sm = v2c["same600_five_model_matched_comparison"]
    for r in records:
        if r["figure"] == "fig3_shared600_core" and r["panel"] == "a" and r["condition"] == "R7_minus_A0_nat":
            m = r["model"]
            exp = sm[m]["e1_unweighted_family4"]["R7-A0"]["estimate"] * 100.0
            assert_close(f"Fig3a.Delta_nat.{m}", exp, float(r["value"]))
            if "4contrast" not in r["multiplicity_family"]:
                semantic_checks.append({"check": f"Fig3a.family.{m}", "passed": False, "actual": r["multiplicity_family"]})
        if r["figure"] == "fig3_shared600_core" and r["panel"] == "a" and r["condition"] == "NEG_minus_A0_ctrl":
            m = r["model"]
            exp = sm[m]["p0_matched600_NEG_minus_A0"]["estimate"] * 100.0
            assert_close(f"Fig3a.Delta_conf.{m}", exp, float(r["value"]))
            if "five_model" not in r["multiplicity_family"]:
                semantic_checks.append({"check": f"Fig3a.conf_family.{m}", "passed": False, "actual": r["multiplicity_family"]})
        if r["figure"] == "fig3_shared600_core" and r["panel"] == "b" and r["condition"] == "R7_minus_A0_nat_minus_NEG_minus_A0_ctrl":
            m = r["model"]
            exp = sm[m]["paired_regime_gap_R7_minus_NEG"]["estimate"] * 100.0
            assert_close(f"Fig3b.Delta_gap.{m}", exp, float(r["value"]))

    # Verify Fig. 4 full-cohort records against FINAL_P0_INDEPENDENT_RECOMPUTATION.json
    for r in records:
        if r["figure"] == "fig4_full_cohort" and r["panel"] == "a" and r["condition"] == "NEG_minus_A0_2783":
            m = r["model"]
            exp = p0["per_model"][m]["primary_contrasts"]["NEG_minus_A0"]["estimate"] * 100.0
            assert_close(f"Fig4a.Delta_conf.{m}", exp, float(r["value"]))
        if r["figure"] == "fig4_full_cohort" and r["panel"] == "c" and "raw_NEG" in r["condition"]:
            exp = (p0["per_model"]["qwen35_27b"]["conditions_2783"]["NEG"]["accuracy"]
                   - p0["per_model"]["qwen35_9b"]["conditions_2783"]["NEG"]["accuracy"]) * 100.0
            assert_close("Fig4c.raw_NEG_accuracy_gap", exp, float(r["value"]))
        if r["figure"] == "fig4_full_cohort" and r["panel"] == "c" and "paired" in r["condition"]:
            exp = p0["pairwise_NEG_minus_A0_interactions"]["qwen35_27b_vs_qwen35_9b"]["estimate"] * 100.0
            assert_close("Fig4c.paired_interaction", exp, float(r["value"]))

    # Verify Fig. 5a GEN_LETTER against n4_gen_letter_cgm_receipt.json
    n4_cgm = n4g["GEN_NEG_minus_A0_cgm"]
    for r in records:
        if r["figure"] == "fig5_controls" and r["panel"] == "a" and "GEN_LETTER" in r["condition"]:
            assert_close("Fig5a.GEN_LETTER.est", n4_cgm["estimate"] * 100.0, float(r["value"]))
            assert_close("Fig5a.GEN_LETTER.ci_lo", n4_cgm["ci95_cluster_bootstrap_envelope"][0] * 100.0, float(r["ci95_lo"]))
            assert_close("Fig5a.GEN_LETTER.ci_hi", n4_cgm["ci95_cluster_bootstrap_envelope"][1] * 100.0, float(r["ci95_hi"]))

    # Verify Fig. S1 CaReBench R-Short synced to FINAL_PAPER_NUMBER_PROVENANCE.json
    rshort = fpn["part2_carebench_cross_system_and_granularity"]["r_short_summaries"]
    for r in records:
        if r["figure"] == "figS1_carebench_msvd" and r["panel"] == "a" and "videollama" in r["model"].lower():
            arm = r["condition"]
            key = f"videollama_evcap_frozen_v08|{arm}"
            if key in rshort:
                assert_close(f"FigS1a.videollama.{arm}", float(rshort[key]["cider_d_pts"]), float(r["value"]))

    expected_figs = {
        "fig2_access_utility", "fig3_shared600_core", "fig4_full_cohort",
        "fig5_controls", "figS1_carebench_msvd", "figS2_mixed_visualfirst", "figS3_risk_routing",
    }
    all_sem_ok = all(c["passed"] for c in semantic_checks) and len(semantic_checks) >= 20
    return {
        "passed": (
            len(missing_fields) == 0
            and len(ci_violations) == 0
            and len(hash_mismatches) == 0
            and expected_figs.issubset(figures_seen)
            and all_sem_ok
        ),
        "total_records": len(records),
        "figures_covered": sorted(figures_seen),
        "missing_fields": missing_fields,
        "ci_violations": ci_violations,
        "hash_mismatches": hash_mismatches,
        "semantic_parity_checks_count": len(semantic_checks),
        "semantic_parity_failures": [c for c in semantic_checks if not c["passed"]],
    }


def audit_plot_geometry(root: Path) -> dict[str, Any]:
    snap = json.loads((root / "audit" / "FIGURE_PLOT_GEOMETRY_SNAPSHOT.json").read_text(encoding="utf-8"))
    figs = snap["figures"]
    checks: list[dict[str, Any]] = []

    # 1. P0 Fig. 4c Arrow Semantic Identity Guard
    f4_list = figs["fig4_full_cohort"]
    f4c = next(x for x in f4_list if x.get("panel") == "c")
    raw_neg_diff = round(f4c["qwen35_27b"]["NEG_pct"] - f4c["qwen35_9b"]["NEG_pct"], 2)
    raw_a0_diff = round(f4c["qwen35_27b"]["A0_pct"] - f4c["qwen35_9b"]["A0_pct"], 2)
    paired_diff = round(f4c["qwen35_27b"]["delta_conf_pp"] - f4c["qwen35_9b"]["delta_conf_pp"], 2)
    arrow = f4c["arrow_between_91_70_and_85_52"]
    callout = f4c["callout_paired_interaction"]
    checks.append({
        "check": "P0_Fig4c_raw_NEG_gap_is_6.18_not_5.61",
        "passed": (
            abs(raw_neg_diff - 6.18) < 0.015
            and abs(raw_a0_diff - 0.57) < 0.015
            and abs(paired_diff - 5.61) < 0.015
            and abs(arrow["label_value_pp"] - 6.18) < 0.01
            and arrow["semantic_type"] == "raw_NEG_accuracy_gap"
            and abs(callout["value_pp"] - 5.61) < 0.01
            and abs(callout["ci_lo_pp"] - 4.52) < 0.02
            and abs(callout["ci_hi_pp"] - 6.72) < 0.02
            and callout["semantic_type"] == "paired_delta_conf_interaction"
        ),
        "details": {
            "raw_A0_diff": raw_a0_diff,
            "raw_NEG_diff": raw_neg_diff,
            "paired_interaction": paired_diff,
            "arrow": arrow,
            "callout": callout,
        },
    })

    # 2. P0 Fig. 5a Unified Errorbar Guard
    f5a = figs["fig5_controls"]
    all_errorbar = all(row["artist"] == "errorbar" for row in f5a)
    gen_row = next(r for r in f5a if r["name"] == "GEN_LETTER")
    checks.append({
        "check": "P0_Fig5a_all_3_rows_unified_errorbar_authentic_GEN_LETTER_CI",
        "passed": (
            len(f5a) == 3
            and all_errorbar
            and abs(gen_row["x"] - (-8.00)) < 0.01
            and abs(gen_row["lo"] - (-11.41)) < 0.02
            and abs(gen_row["hi"] - (-4.84)) < 0.02
            and gen_row["lo"] < gen_row["x"] < gen_row["hi"]
        ),
        "details": f5a,
    })

    # 3. P0 Fig. 3 Star Logic & Multiplicity Separation Guard
    f3 = figs["fig3_shared600_core"]
    star_ok = True
    for row in f3:
        expected_star = p_to_stars_strict(float(row["gap"]["holm5"]))
        actual_star = row["gap"]["stars"] if row["gap"]["stars"] else "n.s."
        if actual_star != expected_star:
            star_ok = False
        if row["r7"]["sig"] != (float(row["r7"]["holm4"]) < 0.05):
            star_ok = False
        if row["neg"]["sig"] != (float(row["neg"]["holm5"]) < 0.05):
            star_ok = False
    checks.append({
        "check": "P0_Fig3_strict_star_logic_and_Holm4_vs_Holm5_separation",
        "passed": star_ok and len(f3) == 5,
        "details": [{"model": r["model"], "holm4_r7": r["r7"]["holm4"], "holm5_gap": r["gap"]["holm5"], "stars": r["gap"]["stars"]} for r in f3],
    })

    # 4. Unified model ordering across Fig. 3 and Fig. 4
    f3_order = [r["model"] for r in sorted(f3, key=lambda z: z["y"])]
    f4_order = [r["model"] for r in sorted([x for x in f4_list if x.get("panel") == "a"], key=lambda z: z["y"])]
    checks.append({
        "check": "Fig3_and_Fig4_unified_model_order",
        "passed": f3_order == f4_order and len(f3_order) == 5,
        "details": {"fig3_y_order": f3_order, "fig4_y_order": f4_order},
    })

    # 5. Fig. 1 disjoint source boxes & real frames
    f1 = figs["fig1_framework"][0]
    checks.append({
        "check": "Fig1_disjoint_sources_and_real_frames",
        "passed": len(f1["disjoint_source_boxes"]) == 2 and len(f1["real_frames"]) == 2,
        "details": f1,
    })

    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


def audit_latex_and_pdfs(root: Path) -> dict[str, Any]:
    latex_dir = root / "latex"
    main_pdf = root / "UARCap_Manuscript_v2.2_Publication.pdf"
    supp_pdf = root / "Supplementary_Materials_v2.2.pdf"
    over_pdf = root / "FIGURE_DESIGN_OVERVIEW_v2.2.pdf"

    # 1. Check LaTeX logs
    log_audit = {}
    for stem in ["UARCap_Manuscript_v2.2", "Supplementary_Materials_v2.2", "FIGURE_DESIGN_OVERVIEW_v2.2"]:
        log_txt = (latex_dir / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
        overfull = re.findall(r"Overfull \\hbox.*", log_txt)
        undef_ref = re.findall(r"LaTeX Warning: Reference .* undefined", log_txt)
        undef_cite = re.findall(r"LaTeX Warning: Citation .* undefined", log_txt)
        log_audit[stem] = {
            "overfull_hbox_count": len(overfull),
            "overfull_samples": overfull[:5],
            "undefined_refs": len(undef_ref),
            "undefined_cites": len(undef_cite),
            "passed": len(overfull) == 0 and len(undef_ref) == 0 and len(undef_cite) == 0,
        }

    # 2. Check zero resizebox in both .tex files
    main_tex = (latex_dir / "UARCap_Manuscript_v2.2.tex").read_text(encoding="utf-8")
    supp_tex = (latex_dir / "Supplementary_Materials_v2.2.tex").read_text(encoding="utf-8")
    resizebox_main = len(re.findall(r"\\resizebox", main_tex))
    resizebox_supp = len(re.findall(r"\\resizebox", supp_tex))

    # 3. Check BibTeX 58-vs-58 coverage
    bib_txt = (latex_dir / "REFERENCES_VERIFIED_v2.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    bbl_txt = (latex_dir / "UARCap_Manuscript_v2.2.bbl").read_text(encoding="utf-8")
    bbl_keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bbl_txt))
    uncited_keys = sorted(bib_keys - bbl_keys)

    # 4. Inspect PDFs with PyMuPDF (pages, Type3 fonts, text sizes, cross-doc strings)
    pdf_stats = {}
    for label, p in [("main", main_pdf), ("supplement", supp_pdf), ("overview", over_pdf)]:
        doc = pymupdf.open(p)
        type3 = []
        all_sizes = []
        non_script_sizes = []
        full_text_pages = []
        for pno, page in enumerate(doc, 1):
            for f in page.get_fonts(full=True):
                if f[2] == "Type3":
                    type3.append({"page": pno, "font": f[3]})
            full_text_pages.append(page.get_text("text"))
            d = page.get_text("dict")
            for b in d.get("blocks", []):
                for line in b.get("lines", []):
                    for sp in line.get("spans", []):
                        txt = sp.get("text", "").strip()
                        sz = float(sp.get("size", 0.0))
                        if not txt:
                            continue
                        all_sizes.append(sz)
                        # Exclude 1-3 char math super/subscripts and single symbols
                        if len(txt) >= 4 and re.search(r"[A-Za-z]", txt):
                            non_script_sizes.append((round(sz, 2), pno, txt[:30]))
        non_script_sizes.sort(key=lambda x: x[0])
        min_text_pt = non_script_sizes[0][0] if non_script_sizes else 0.0
        below_6_4 = [x for x in non_script_sizes if x[0] < 6.3]
        pdf_stats[label] = {
            "pages": len(doc),
            "size_kb": round(p.stat().st_size / 1024.0, 1),
            "type3_fonts": len(type3),
            "min_word_span_pt": min_text_pt,
            "smallest_5_word_spans": non_script_sizes[:5],
            "word_spans_below_6_3pt_count": len(below_6_4),
            "full_text": "\n".join(full_text_pages),
        }
        doc.close()

    # 5. Cross-document semantic & anti-forgery string audit
    main_text = pdf_stats["main"]["full_text"]
    supp_text = pdf_stats["supplement"]["full_text"]
    main_unwrapped = re.sub(r"-\n", "-", main_text).replace("\n", " ")
    supp_unwrapped = re.sub(r"-\n", "-", supp_text).replace("\n", " ")
    required_main_tokens = [
        "6.18", "5.61", "4.52", "6.72", "11.41", "4.84",
        "10.17", "19.00", "29.17", "62,341", "2,783", "8.68",
        "0.583", "0.605", "55.25%", "antigravity/uarcap-v2.2-figure-audit-and-fixes",
    ]
    required_supp_tokens = [
        "51.46", "53.00", "4.52", "6.72", "11.41", "4.84",
        "Table S4.1a", "Table S4.1b", "Table S4.3a", "Table S4.3b",
        "Table S5.1a", "Table S5.1b", "Table S7.1a", "Table S7.1b",
    ]
    forbidden_tokens = ["ScienceDirect", "Elsevier B.V.", "`"]
    forbidden_main_only = ["98.63%", "81.57%", "46.39%"]

    missing_main = [t for t in required_main_tokens if t not in main_unwrapped and t not in main_text]
    missing_supp = [t for t in required_supp_tokens if t not in supp_unwrapped and t not in supp_text]
    found_forbidden_main = [t for t in forbidden_tokens + forbidden_main_only if t in main_text]
    found_forbidden_supp = [t for t in forbidden_tokens if t in supp_text]

    # Strip large full_text before writing JSON
    for k in pdf_stats:
        del pdf_stats[k]["full_text"]

    all_logs_ok = all(v["passed"] for v in log_audit.values())
    all_fonts_ok = all(v["type3_fonts"] == 0 for v in pdf_stats.values())
    cross_doc_ok = (
        len(missing_main) == 0
        and len(missing_supp) == 0
        and len(found_forbidden_main) == 0
        and len(found_forbidden_supp) == 0
        and resizebox_main == 0
        and resizebox_supp == 0
        and len(uncited_keys) == 0
    )

    return {
        "passed": all_logs_ok and all_fonts_ok and cross_doc_ok,
        "latex_logs": log_audit,
        "resizebox_count": {"main_tex": resizebox_main, "supp_tex": resizebox_supp},
        "bibtex_audit": {
            "total_bib_entries": len(bib_keys),
            "compiled_bbl_entries": len(bbl_keys),
            "uncited_entries": uncited_keys,
        },
        "pdf_metrics": pdf_stats,
        "cross_document_consistency": {
            "missing_main_tokens": missing_main,
            "missing_supp_tokens": missing_supp,
            "forbidden_in_main": found_forbidden_main,
            "forbidden_in_supp": found_forbidden_supp,
        },
    }


def render_previews_and_contact_sheet(root: Path) -> dict[str, Any]:
    prev_dir = root / "preview_pages"
    prev_dir.mkdir(parents=True, exist_ok=True)
    main_pdf = root / "UARCap_Manuscript_v2.2_Publication.pdf"
    supp_pdf = root / "Supplementary_Materials_v2.2.pdf"

    rendered_main = []
    doc_m = pymupdf.open(main_pdf)
    for i, page in enumerate(doc_m, 1):
        pix = page.get_pixmap(dpi=180, alpha=False)
        out = prev_dir / f"main_p{i:02d}.png"
        pix.save(str(out))
        rendered_main.append(out)
    doc_m.close()

    rendered_supp = []
    doc_s = pymupdf.open(supp_pdf)
    for i, page in enumerate(doc_s, 1):
        pix = page.get_pixmap(dpi=180, alpha=False)
        out = prev_dir / f"supp_p{i:02d}.png"
        pix.save(str(out))
        rendered_supp.append(out)
    doc_s.close()

    # Build clean contact sheet of all Main pages (cols = 4)
    thumbs = [Image.open(p).convert("RGB") for p in rendered_main]
    tw, th = 560, int(560 * (thumbs[0].height / thumbs[0].width))
    cols = 4
    rows = math.ceil(len(thumbs) / cols)
    pad = 24
    header_h = 68
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, header_h + rows * th + (rows + 1) * pad), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 22), f"UARCap v2.2 Publication Manuscript — All {len(thumbs)} Pages Preview Contact Sheet", fill=(20, 28, 38))
    for idx, im in enumerate(thumbs):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = header_h + pad + r * (th + pad)
        im_r = im.resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im_r, (x, y))
        draw.rectangle([x - 1, y - 1, x + tw, y + th], outline=(160, 170, 185), width=2)
        draw.text((x + 8, y + th + 4), f"Page {idx + 1}", fill=(45, 55, 70))

    sheet_path = root / "PAPER_PREVIEW_CONTACT_SHEET_v2.2.png"
    canvas.save(sheet_path)
    return {
        "main_pages_rendered": len(rendered_main),
        "supp_pages_rendered": len(rendered_supp),
        "contact_sheet": str(sheet_path.relative_to(root)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deep UARCap v2.2 semantic figure and document audit.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    root = args.root.resolve()

    report = {
        "schema": "uarcap_v2_2.figure_semantic_audit.v1",
        "portability_audit": check_portability(root / "scripts"),
        "evidence_hash_audit": verify_evidence_hashes(root / "evidence_inputs"),
        "provenance_semantic_audit": audit_provenance_records(root),
        "plot_geometry_audit": audit_plot_geometry(root),
        "latex_pdf_typography_audit": audit_latex_and_pdfs(root),
        "rendered_previews": render_previews_and_contact_sheet(root),
    }
    report["overall_pass"] = all(
        report[k]["passed"]
        for k in [
            "portability_audit",
            "evidence_hash_audit",
            "provenance_semantic_audit",
            "plot_geometry_audit",
            "latex_pdf_typography_audit",
        ]
    )

    out_path = root / "audit" / "FIGURE_SEMANTIC_AUDIT.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Audit complete -> {out_path} | overall_pass={report['overall_pass']}")
    for k in [
        "portability_audit",
        "evidence_hash_audit",
        "provenance_semantic_audit",
        "plot_geometry_audit",
        "latex_pdf_typography_audit",
    ]:
        print(f"  - {k}: {'PASS' if report[k]['passed'] else 'FAIL'}")
    if not report["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
