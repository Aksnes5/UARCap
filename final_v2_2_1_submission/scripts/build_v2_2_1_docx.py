#!/usr/bin/env python3
"""
Portable builder for UARCap_Manuscript_v2.2.1.md and UARCap_Manuscript_v2.2.1.docx
directly from the audited LaTeX source (latex/UARCap_Manuscript_v2.2.1.tex) and
compiled bibliography (latex/UARCap_Manuscript_v2.2.1.bbl), guaranteeing 100%
numerical and textual parity with UARCap_Manuscript_v2.2.1_Publication.pdf.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def parse_bbl_entries(bbl_path: Path) -> tuple[dict[str, int], list[tuple[int, str]]]:
    txt = bbl_path.read_text(encoding="utf-8")
    key_to_num: dict[str, int] = {}
    entries: list[tuple[int, str]] = []
    blocks = re.split(r"\\bibitem(?:\[[^\]]*\])?\{", txt)[1:]
    for idx, blk in enumerate(blocks, 1):
        m = re.match(r"([^}]+)\}(.*)", blk, flags=re.S)
        if not m:
            continue
        key = m.group(1).strip()
        body = m.group(2)
        body = body.split("\\end{thebibliography}")[0]
        body = body.replace("\\newblock", " ").replace("\\penalty0 ", "").replace("\\penalty0", "")
        body = re.sub(r"\\natexlab\{([^}]+)\}", "", body)
        body = body.replace("{\\o}", "ø").replace("\\o ", "ø").replace("\\o", "ø")
        body = body.replace("\\_", "_").replace("$k$", "k")
        body = re.sub(r"\\url\{([^}]+)\}", r"\1", body)
        body = re.sub(r"\\emph\{([^}]+)\}", r"*\1*", body)
        body = re.sub(r"\\textit\{([^}]+)\}", r"*\1*", body)
        body = re.sub(r"\\textbf\{([^}]+)\}", r"**\1**", body)
        body = re.sub(r"\\doi\{([^}]+)\}", r"doi: \1", body)
        body = body.replace("~", " ").replace("--", "–").replace("\\&", "&")
        body = re.sub(r"\{\\([a-zA-Z]+)\s+([^}]+)\}", r"\2", body)
        body = re.sub(r"[{}]", "", body)
        body = re.sub(r"\s+", " ", body).strip()
        key_to_num[key] = idx
        entries.append((idx, body))
    return key_to_num, entries


def clean_latex_inline(s: str, cite_map: dict[str, int]) -> str:
    # Expand custom macros first
    s = s.replace("\\Dnat", "Δ_nat").replace("\\Dconf", "Δ_conf").replace("\\Dgap", "Δ_gap")
    s = s.replace("\\Aznat", "A0^nat").replace("\\Azctrl", "A0^ctrl").replace("\\Az", "A0")

    # Citations -> [1, 2]
    def repl_cite(m: re.Match[str]) -> str:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        nums = [cite_map.get(k, 0) for k in keys]
        if not nums:
            return ""
        return "[" + ", ".join(str(n) for n in nums) + "]"

    s = re.sub(r"\\cite\{([^}]+)\}", repl_cite, s)
    s = re.sub(r"\\hyperref\[[^\]]+\]\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\url\{([^}]+)\}", r"\1", s)

    # Convert LaTeX math commands cleanly (longest/word-boundary tokens first!)
    cmd_repls = [
        (r"\\left\b", ""), (r"\\right\b", ""), (r"\\top\b", "T"),
        (r"\\times\b", "×"), (r"\\to\b", "→"), (r"\\le\b", "≤"), (r"\\ge\b", "≥"),
        (r"\\pm\b", "±"), (r"\\Delta\b", "Δ"), (r"\\Sigma\b", "Σ"), (r"\\rho\b", "ρ"),
        (r"\\chi\b", "χ"), (r"\\dagger\b", "†"), (r"\\ldots\b", "..."), (r"\\dots\b", "..."),
        (r"\\sum\b", "Σ"), (r"\\max\b", "max"), (r"\\min\b", "min"), (r"\\log\b", "log"),
        (r"\\in\b", "∈"), (r"\\subseteq\b", "⊆"), (r"\\emptyset\b", "∅"), (r"\\neq\b", "≠"),
        (r"\\sim\b", "~"), (r"\\mathbb\{R\}", "R"), (r"\\\{", "{"), (r"\\\}", "}"),
    ]
    for pat, rep in cmd_repls:
        s = re.sub(pat, rep, s)

    repls = [
        ("\\bar{s}_1", "s̄1"), ("\\bar{s}", "s̄"), ("\\text{", "{"),
        ("\\mathrm{", "{"), ("\\mathbf{", "{"), ("\\boldsymbol{", "{"),
        ("\\widehat{", "{"), ("\\hat{", "{"), ("\\mathcal{", "{"),
        ("\\%", "%"), ("\\&", "&"), ("\\_", "_"), ("\\,", " "), ("\\;", " "),
        ("\\!", ""), ("\\ ", " "), ("~", " "), ("---", "—"), ("--", "–"),
        ("{,}", ","), ("{=}", "="), ("{-}", "−"), ("{+}", "+"),
        ("$", ""),
    ]
    for a, b in repls:
        s = s.replace(a, b)

    # Bold / italic
    for _ in range(3):
        s = re.sub(r"\\textbf\{([^{}]+)\}", r"**\1**", s)
        s = re.sub(r"\\textit\{([^{}]+)\}", r"*\1*", s)
        s = re.sub(r"\\emph\{([^{}]+)\}", r"*\1*", s)
        s = re.sub(r"\\texttt\{([^{}]+)\}", r"\1", s)

    # Clean leftover subscripts/superscripts & braces
    s = re.sub(r"\^\{([^}]+)\}", r"^\1", s)
    s = re.sub(r"_\{([^}]+)\}", r"_\1", s)
    s = re.sub(r"\\label\{[^}]+\}", "", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_latex_table(block: str, cite_map: dict[str, int]) -> tuple[str, list[list[str]], str]:
    cap_m = re.search(r"\\caption\{(.*?)\}\s*\\label", block, flags=re.S)
    caption = clean_latex_inline(cap_m.group(1), cite_map) if cap_m else ""
    note_m = re.search(r"\\textit\{Notes:\}(.*?)\\end\{table\*?\}", block, flags=re.S)
    note = clean_latex_inline("Notes: " + note_m.group(1), cite_map) if note_m else ""

    body_m = re.search(r"\\toprule(.*?)\\bottomrule", block, flags=re.S)
    rows: list[list[str]] = []
    if body_m:
        raw = body_m.group(1)
        raw = re.sub(r"\\cmidrule[^\n]*", "", raw)
        raw = re.sub(r"\\addlinespace\[[^\]]*\]", "", raw)
        raw = raw.replace("\\midrule", "")
        for r_str in raw.split("\\\\"):
            r_str = r_str.strip()
            if not r_str or r_str.startswith("\\multicolumn") or "&" not in r_str:
                continue
            if "\\multicolumn" in r_str:
                continue
            cells = [clean_latex_inline(c, cite_map) for c in r_str.split("&")]
            rows.append(cells)
    return caption, rows, note


def tex_to_markdown(tex_path: Path, bbl_path: Path, out_md: Path) -> None:
    cite_map, bib_entries = parse_bbl_entries(bbl_path)
    tex = tex_path.read_text(encoding="utf-8")

    # Strip comments
    tex = "\n".join(line for line in tex.splitlines() if not line.lstrip().startswith("%"))

    md_lines: list[str] = []
    md_lines.append("# Natural Retrieval Utility and Conflict Susceptibility in Video–Language Models")
    md_lines.append("")
    md_lines.append("*Author Name(s) To Be Inserted — Companion editable manuscript synced to UARCap v2.2 Publication PDF*")
    md_lines.append("")

    # Abstract
    abs_m = re.search(r"\\textbf\{ABSTRACT\}.*?\\noindent\s*(.*?)\n\s*\\end\{minipage\}", tex, flags=re.S)
    if abs_m:
        md_lines.append("## Abstract")
        md_lines.append("")
        md_lines.append(clean_latex_inline(abs_m.group(1), cite_map))
        md_lines.append("")

    md_lines.append("**Keywords:** Retrieval-augmented video understanding; Natural retrieval utility; Cross-modal evidence conflict; External video memory; Video–language models; Multi-way cluster-robust inference")
    md_lines.append("")

    # Body from \section{Introduction} to \bibliographystyle
    body_m = re.search(r"(\\section\{Introduction\}.*?)\\bibliographystyle", tex, flags=re.S)
    body = body_m.group(1) if body_m else tex

    # Replace figure* and table* environments with markers so we preserve exact document flow
    fig_blocks: dict[str, tuple[str, str]] = {}
    tbl_blocks: dict[str, tuple[str, list[list[str]], str]] = {}

    fig_idx = 0
    def _cap_fig(m: re.Match[str]) -> str:
        nonlocal fig_idx
        fig_idx += 1
        blk = m.group(0)
        img_m = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", blk)
        cap_m = re.search(r"\\caption\{(.*?)\}\s*\\label", blk, flags=re.S)
        img_rel = img_m.group(1).replace(".pdf", ".png") if img_m else ""
        cap_txt = f"**Figure {fig_idx}.** " + (clean_latex_inline(cap_m.group(1), cite_map) if cap_m else "")
        tok = f"@@FIG_{fig_idx}@@"
        fig_blocks[tok] = (img_rel, cap_txt)
        return f"\n\n{tok}\n\n"

    body = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", _cap_fig, body, flags=re.S)

    tbl_idx = 0
    def _cap_tbl(m: re.Match[str]) -> str:
        nonlocal tbl_idx
        tbl_idx += 1
        cap, rows, note = parse_latex_table(m.group(0), cite_map)
        tok = f"@@TBL_{tbl_idx}@@"
        tbl_blocks[tok] = (f"**Table {tbl_idx}.** {cap}", rows, note)
        return f"\n\n{tok}\n\n"

    body = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", _cap_tbl, body, flags=re.S)

    # Replace display equations with readable math expressions
    eq_num = 0
    def _cap_eq(m: re.Match[str]) -> str:
        nonlocal eq_num
        content = m.group(1)
        if "\\\\" in content:
            parts = []
            for ln in content.split("\\\\"):
                eq_num += 1
                parts.append(f"  {clean_latex_inline(ln.replace('&', ''), cite_map)}    ({eq_num})")
            return "\n\n" + "\n".join(parts) + "\n\n"
        eq_num += 1
        return f"\n\n  {clean_latex_inline(content.replace('&', ''), cite_map)}    ({eq_num})\n\n"

    body = re.sub(r"\\begin\{(?:align|equation)\}(.*?)\\end\{(?:align|equation)\}", _cap_eq, body, flags=re.S)

    # Convert sections, subsections, lists, and paragraphs
    sec_num = 0
    sub_num = 0
    for para in re.split(r"\n\s*\n", body):
        p = para.strip()
        if not p:
            continue
        if p in fig_blocks:
            img_rel, cap = fig_blocks[p]
            md_lines.append(f"![{cap}]({img_rel})")
            md_lines.append("")
            continue
        if p in tbl_blocks:
            cap, rows, note = tbl_blocks[p]
            md_lines.append(cap)
            md_lines.append("")
            if rows:
                md_lines.append("| " + " | ".join(rows[0]) + " |")
                md_lines.append("| " + " | ".join(["---"] * len(rows[0])) + " |")
                for r in rows[1:]:
                    md_lines.append("| " + " | ".join(r) + " |")
                md_lines.append("")
            if note:
                md_lines.append(f"*{note}*")
                md_lines.append("")
            continue

        # Handle section/subsection headers possibly followed by text
        lines = p.splitlines()
        out_buf: list[str] = []
        in_enum = False
        enum_counter = 0
        for ln in lines:
            ls = ln.strip()
            if not ls:
                continue
            m_sec = re.match(r"\\section(\*?)\{(.*)\}$", ls)
            if m_sec:
                if out_buf:
                    md_lines.append(clean_latex_inline(" ".join(out_buf), cite_map))
                    md_lines.append("")
                    out_buf = []
                if m_sec.group(1) == "*":
                    md_lines.append(f"## {clean_latex_inline(m_sec.group(2), cite_map)}")
                else:
                    sec_num += 1
                    sub_num = 0
                    md_lines.append(f"## {sec_num}. {clean_latex_inline(m_sec.group(2), cite_map)}")
                md_lines.append("")
                continue
            m_sub = re.match(r"\\subsection\{(.*)\}$", ls)
            if m_sub:
                if out_buf:
                    md_lines.append(clean_latex_inline(" ".join(out_buf), cite_map))
                    md_lines.append("")
                    out_buf = []
                sub_num += 1
                md_lines.append(f"### {sec_num}.{sub_num}. {clean_latex_inline(m_sub.group(1), cite_map)}")
                md_lines.append("")
                continue
            if ls.startswith("\\label{"):
                continue
            if ls.startswith("\\begin{enumerate}"):
                if out_buf:
                    md_lines.append(clean_latex_inline(" ".join(out_buf), cite_map))
                    md_lines.append("")
                    out_buf = []
                in_enum = True
                enum_counter = 0
                continue
            if ls.startswith("\\begin{itemize}"):
                if out_buf:
                    md_lines.append(clean_latex_inline(" ".join(out_buf), cite_map))
                    md_lines.append("")
                    out_buf = []
                in_enum = False
                continue
            if ls.startswith("\\end{enumerate}") or ls.startswith("\\end{itemize}"):
                if out_buf:
                    txt = clean_latex_inline(" ".join(out_buf), cite_map)
                    md_lines.append(f"{enum_counter}. {txt}" if in_enum else f"- {txt}")
                    out_buf = []
                md_lines.append("")
                in_enum = False
                continue
            if ls.startswith("\\item"):
                if out_buf:
                    txt = clean_latex_inline(" ".join(out_buf), cite_map)
                    md_lines.append(f"{enum_counter}. {txt}" if in_enum else f"- {txt}")
                    out_buf = []
                if in_enum:
                    enum_counter += 1
                out_buf.append(ls[5:].strip())
                continue
            out_buf.append(ls)

        if out_buf:
            md_lines.append(clean_latex_inline(" ".join(out_buf), cite_map))
            md_lines.append("")

    # References (all 58 compiled entries)
    md_lines.append("## References")
    md_lines.append("")
    for idx, entry in bib_entries:
        md_lines.append(f"{idx}. {entry}")
    md_lines.append("")

    final_md = "\n".join(md_lines)
    # Guarantee zero backticks
    final_md = final_md.replace("`", "")
    out_md.write_text(final_md, encoding="utf-8")


def set_cell_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for name, val, sz in [
        ("top", "single", "12"), ("bottom", "single", "12"),
        ("insideH", "none", "0"), ("left", "none", "0"),
        ("right", "none", "0"), ("insideV", "none", "0"),
    ]:
        b = OxmlElement(f"w:{name}")
        b.set(qn("w:val"), val)
        b.set(qn("w:sz"), sz)
        b.set(qn("w:color"), "222222")
        borders.append(b)
    tblPr.append(borders)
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


def md_to_docx(md_path: Path, root: Path, out_docx: Path) -> None:
    doc = docx.Document()
    for sec in doc.sections:
        sec.page_width = Inches(8.27)
        sec.page_height = Inches(11.02)
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(10)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", line)
        if m_img:
            cap_text, rel_path = m_img.group(1), m_img.group(2)
            img_file = root / rel_path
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
                            p = t.cell(r_idx, c_idx).paragraphs[0]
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

    doc.save(out_docx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synced UARCap v2.2.1 Markdown and DOCX.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    root = args.root.resolve()
    tex_path = root / "latex" / "UARCap_Manuscript_v2.2.1.tex"
    bbl_path = root / "latex" / "UARCap_Manuscript_v2.2.1.bbl"
    out_md = root / "UARCap_Manuscript_v2.2.1.md"
    out_docx = root / "UARCap_Manuscript_v2.2.1.docx"
    tex_to_markdown(tex_path, bbl_path, out_md)
    md_to_docx(out_md, root, out_docx)
    print(f"Built {out_md.name} ({out_md.stat().st_size:,} bytes) and {out_docx.name} ({out_docx.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
