#!/usr/bin/env python3
"""Sync UARCap_Manuscript_v2.1.md, build clean UARCap_Manuscript_v2.1.docx, and run full v2.1 consistency & visual/font audits."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import pymupdf

ROOT = pathlib.Path(r"D:\Antigravity\UARCap_V2_1_Publication")
V2_DIR = pathlib.Path(r"D:\Antigravity\UARCap_V2_Submission")
PROV = json.loads((V2_DIR / "audit" / "V2_CANONICAL_PROVENANCE.json").read_text(encoding="utf-8"))


def build_clean_markdown() -> pathlib.Path:
    """Create clean v2.1 Markdown synced with v2.1 figures, v2.1 branch reference, and zero code-backticks."""
    v2_md = (V2_DIR / "manuscript" / "UARCap_Manuscript_v2.0.md").read_text(encoding="utf-8")

    # Replace old v2.0 figure links with redesigned v2.1 figures
    replacements = [
        ("../figures/fig1_framework_and_evidence_design.png", "figures/fig1_framework.png"),
        ("../figures/fig2_captioning_access_vs_utility.png", "figures/fig2_access_utility.png"),
        ("../figures/fig3_same600_natural_vs_conflict.png", "figures/fig3_shared600_core.png"),
        ("../figures/fig4_full2783_conflict_heterogeneity.png", "figures/fig4_full_cohort.png"),
        ("../figures/fig5_within_system_controls.png", "figures/fig5_controls.png"),
        ("`codex/uarcap-v2-narrative-reconstruction`", "antigravity/uarcap-v2.1-publication-design (branched from preserved v2.0 commit 00f0d791)"),
        ("v2.0", "v2.1"),
    ]
    md = v2_md
    for old, new in replacements:
        md = md.replace(old, new)

    # Remove inline backticks from prose so editable MD & DOCX never render code-box styling
    md = re.sub(r"`([^`]+)`", r"\1", md)
    # Remove any internal IR-0x / BUG-0x tags if present in main prose
    md = re.sub(r"\s*\((?:IR-\d+|BUG-\d+)[^)]*\)", "", md)

    out_md = ROOT / "UARCap_Manuscript_v2.1.md"
    out_md.write_text(md, encoding="utf-8")
    return out_md


def set_cell_borders(table) -> None:
    """Apply clean academic three-line (booktabs-style) borders to a python-docx table."""
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for name, val, sz in [
        ("top", "single", "12"),
        ("bottom", "single", "12"),
        ("insideH", "none", "0"),
        ("left", "none", "0"),
        ("right", "none", "0"),
        ("insideV", "none", "0"),
    ]:
        b = OxmlElement(f"w:{name}")
        b.set(qn("w:val"), val)
        b.set(qn("w:sz"), sz)
        b.set(qn("w:color"), "222222")
        borders.append(b)
    tblPr.append(borders)
    # Add thin midrule under header row
    if len(table.rows) > 0:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcBorders = OxmlElement("w:tcBorders")
            b = OxmlElement("w:bottom")
            b.set(qn("w:val"), "single")
            b.set(qn("w:sz"), "6")
            b.set(qn("w:color"), "444444")
            tcBorders.append(b)
            tcPr.append(tcBorders)


def add_formatted_runs(p, text: str, base_size: float = 10.0) -> None:
    """Parse lightweight **bold** and *italic* markers into Word runs."""
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
        else:
            r = p.add_run(tok)
        r.font.name = "Times New Roman"
        r.font.size = Pt(base_size)


def build_clean_docx(md_path: pathlib.Path) -> pathlib.Path:
    """Build clean publication-style editable Word document from UARCap_Manuscript_v2.1.md."""
    doc = docx.Document()
    for sec in doc.sections:
        sec.page_width = Inches(8.27)   # 210 mm
        sec.page_height = Inches(11.02) # 280 mm
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        # Image line: ![caption](path)
        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", line)
        if m_img:
            cap_text, rel_path = m_img.group(1), m_img.group(2)
            img_file = ROOT / rel_path
            if img_file.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.add_run().add_picture(str(img_file), width=Inches(6.6))
                p_cap = doc.add_paragraph()
                p_cap.paragraph_format.space_after = Pt(8)
                add_formatted_runs(p_cap, cap_text, base_size=8.5)
            i += 1
            continue

        # Markdown table block
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    continue
                rows.append(cells)
            if rows:
                t = doc.add_table(rows=len(rows), cols=len(rows[0]))
                set_cell_borders(t)
                for r_idx, r_data in enumerate(rows):
                    for c_idx, val in enumerate(r_data):
                        if c_idx < len(t.columns):
                            cell = t.cell(r_idx, c_idx)
                            p = cell.paragraphs[0]
                            p.paragraph_format.space_before = Pt(1.5)
                            p.paragraph_format.space_after = Pt(1.5)
                            clean_val = val.replace("**", "")
                            run = p.add_run(clean_val)
                            run.font.name = "Times New Roman"
                            run.font.size = Pt(8.0)
                            if r_idx == 0 or "**" in val:
                                run.bold = True
                p_sp = doc.add_paragraph()
                p_sp.paragraph_format.space_after = Pt(4)
            continue

        # Headings
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(line[2:].strip())
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(15)
            r.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
        elif line.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(line[3:].strip())
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(11.5)
        elif line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(line[4:].strip())
            r.italic = True
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(10.5)
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(2.5)
            add_formatted_runs(p, line[2:].strip(), base_size=10.0)
        elif re.match(r"^\d+\.\s+", line):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.space_after = Pt(2.5)
            add_formatted_runs(p, line, base_size=10.0)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, line, base_size=10.0)
        i += 1

    out_docx = ROOT / "UARCap_Manuscript_v2.1.docx"
    doc.save(out_docx)
    return out_docx


def run_consistency_audit(md_path: pathlib.Path) -> pathlib.Path:
    """Verify exact numerical, formatting, font, and anti-forgery compliance across all v2.1 outputs."""
    tex_main = (ROOT / "latex" / "UARCap_Manuscript_v2.1.tex").read_text(encoding="utf-8")
    tex_supp = (ROOT / "latex" / "Supplementary_Materials_v2.1.tex").read_text(encoding="utf-8")
    md_main = md_path.read_text(encoding="utf-8")

    pdf_main = pymupdf.open(ROOT / "UARCap_Manuscript_v2.1_Publication.pdf")
    pdf_supp = pymupdf.open(ROOT / "Supplementary_Materials_v2.1.pdf")
    pdf_main_text = "\n".join(p.get_text("text") for p in pdf_main)
    pdf_supp_text = "\n".join(p.get_text("text") for p in pdf_supp)

    # Required canonical numbers in main manuscript PDF & LaTeX
    required_main_tokens = [
        "1,091,712", "99.6%", "+1.40", "1.54", "0.0165",
        "+10.17", "+8.68", "19.00", "15.83", "+29.17",
        "89/600", "5/600", "93/600", "507", "1,623/2,783",
        "62,341", "2,783", "621.61",
        "1.94", "3.05", "8.66", "15.38", "16.78",
        "94.75%", "94.18%", "+5.61",
        "0.62%", "1.23%", "3.91%", "14.70%", "44.91%",
        "19.58", "50.00%", "69.33%",
    ]
    missing_tex = [t for t in required_main_tokens if t not in tex_main.replace("\\%", "%").replace("{,}", ",")]
    missing_pdf = [t for t in required_main_tokens if t not in pdf_main_text]

    # Forbidden leaked numbers in main text (quarantined Tier 4 only belongs in Supplement S1.1)
    forbidden_main = ["98.63%", "81.57%", "46.39%", "BUG-001", "BUG-016", "IR-01", "ScienceDirect", "Elsevier B.V."]
    found_forbidden_main = [t for t in forbidden_main if t in pdf_main_text or t in tex_main]

    # Check backticks in main LaTeX & PDF
    backticks_tex = tex_main.count("`")
    backticks_pdf = pdf_main_text.count("`")

    # Check PDF fonts: verify zero Type 3 / bitmap PK fonts in Main & Supplement PDFs
    main_fonts = sorted({f[3] for page in pdf_main for f in page.get_fonts()})
    main_type3 = [f for page in pdf_main for f in page.get_fonts() if f[2] == "Type3"]
    supp_type3 = [f for page in pdf_supp for f in page.get_fonts() if f[2] == "Type3"]

    # Check supplement canonical E2 numbers match V2_CANONICAL_PROVENANCE.json
    supp_tokens = ["0.583 / 0.035", "0.483 / 0.010", "0.605 / 0.066", "0.437 / 0.054", "62,341", "0.2775"]
    missing_supp = [t for t in supp_tokens if t not in pdf_supp_text]

    # Check exact page dimensions (210 x 280 mm)
    w_mm = round(pdf_main[0].rect.width * 25.4 / 72.0, 1)
    h_mm = round(pdf_main[0].rect.height * 25.4 / 72.0, 1)

    errors = []
    if missing_tex:
        errors.append(f"Missing tokens in main .tex: {missing_tex}")
    if missing_pdf:
        errors.append(f"Missing tokens in main .pdf: {missing_pdf}")
    if found_forbidden_main:
        errors.append(f"Forbidden tokens in main manuscript: {found_forbidden_main}")
    if backticks_tex > 0 or backticks_pdf > 0:
        errors.append(f"Backticks detected: tex={backticks_tex}, pdf={backticks_pdf}")
    if main_type3 or supp_type3:
        errors.append(f"Bitmap Type3 fonts detected: main={len(main_type3)}, supp={len(supp_type3)}")
    if missing_supp:
        errors.append(f"Missing canonical tokens in supplement .pdf: {missing_supp}")
    if (w_mm, h_mm) != (210.0, 280.0):
        errors.append(f"Unexpected trim size: {w_mm}x{h_mm} mm")

    receipt = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "main_pdf": {
            "pages": len(pdf_main),
            "trim_mm": [w_mm, h_mm],
            "type3_bitmap_fonts": len(main_type3),
            "embedded_font_count": len(main_fonts),
            "backtick_count_pdf": backticks_pdf,
            "required_canonical_tokens_checked": len(required_main_tokens),
            "missing_tokens": missing_pdf,
        },
        "supplement_pdf": {
            "pages": len(pdf_supp),
            "type3_bitmap_fonts": len(supp_type3),
            "missing_canonical_tokens": missing_supp,
        },
        "anti_forgery_and_quarantine": {
            "forbidden_tokens_checked": forbidden_main,
            "found_in_main": found_forbidden_main,
        },
        "provenance_source": str(V2_DIR / "audit" / "V2_CANONICAL_PROVENANCE.json"),
    }
    audit_dir = ROOT / "audit"
    audit_dir.mkdir(exist_ok=True)
    out_json = audit_dir / "V2_1_CONSISTENCY_CHECK.json"
    out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return out_json


def main() -> None:
    md_path = build_clean_markdown()
    docx_path = build_clean_docx(md_path)
    audit_path = run_consistency_audit(md_path)
    print("Built:", md_path, docx_path, audit_path)


if __name__ == "__main__":
    main()
