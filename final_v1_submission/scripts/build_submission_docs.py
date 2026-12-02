"""Build publication-grade DOCX and PDF from UARCap Markdown manuscripts.

Uses:
- python-docx for clean, styled Word (.docx) with tables, headings, figures, and footnotes.
- Microsoft Edge headless (--print-to-pdf) over clean academic HTML/CSS with embedded
  high-DPI figures and crisp booktabs-style tables for PDF output.
"""
from __future__ import annotations

import base64
import html
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _inline_md_to_html(text: str) -> str:
    # Escape HTML first
    s = html.escape(text)
    # Bold + italic
    s = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    # Convert simple inline math $...$ cleanly to italic/Unicode spans
    def _math_repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        inner = inner.replace(r"\times", "×").replace(r"\pm", "±").replace(r"\le", "≤").replace(r"\ge", "≥")
        inner = inner.replace(r"\approx", "≈").replace(r"\neq", "≠").replace(r"\Delta", "Δ").replace(r"\rho", "ρ")
        inner = inner.replace(r"\alpha", "α").replace(r"\tau", "τ").replace(r"\cdot", "·")
        inner = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", inner)
        inner = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", inner)
        return f"<span class='math'>{inner}</span>"
    s = re.sub(r"\$([^$]+)\$", _math_repl, s)
    return s


def _img_to_data_uri(img_path: Path) -> str:
    ext = img_path.suffix.lower()
    mime = "image/png" if ext == ".png" else ("image/svg+xml" if ext == ".svg" else "image/jpeg")
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def markdown_to_html(md_text: str, base_dir: Path, title: str = "UARCap Manuscript") -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    in_ul = False
    in_ol = False
    in_code = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            close_lists()
            if not in_code:
                out.append("<pre><code>")
                in_code = True
            else:
                out.append("</code></pre>")
                in_code = False
            i += 1
            continue
        if in_code:
            out.append(html.escape(line))
            i += 1
            continue

        if not stripped:
            close_lists()
            i += 1
            continue

        if stripped == "---":
            close_lists()
            out.append("<hr/>")
            i += 1
            continue

        # Image line ![caption](path)
        m_img = re.match(r"^!\[(.*?)\]\((.+?)\)$", stripped)
        if m_img:
            close_lists()
            cap, rel = m_img.group(1), m_img.group(2)
            p = (base_dir / rel).resolve()
            if p.is_file():
                uri = _img_to_data_uri(p)
                out.append(
                    f"<figure><img src='{uri}' alt='{html.escape(cap)}'/>"
                    f"<figcaption>{_inline_md_to_html(cap)}</figcaption></figure>"
                )
            else:
                out.append(f"<p><em>[Missing figure: {html.escape(rel)}]</em></p>")
            i += 1
            continue

        # Headings
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            close_lists()
            lvl = len(m_h.group(1))
            cls = " class='doc-title'" if lvl == 1 else ""
            out.append(f"<h{lvl}{cls}>{_inline_md_to_html(m_h.group(2))}</h{lvl}>")
            i += 1
            continue

        # Table block
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            close_lists()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows_html = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tds = "".join(f"<td>{_inline_md_to_html(c)}</td>" for c in cells)
                rows_html.append(f"<tr>{tds}</tr>")
                i += 1
            ths = "".join(f"<th>{_inline_md_to_html(h)}</th>" for h in headers)
            out.append(f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>")
            continue

        # Blockquote
        if stripped.startswith("> "):
            close_lists()
            bq_lines = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                bq_lines.append(lines[i].strip()[2:])
                i += 1
            out.append(f"<blockquote>{_inline_md_to_html(' '.join(bq_lines))}</blockquote>")
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            item_txt = re.sub(r"^[-*]\s+", "", stripped)
            out.append(f"<li>{_inline_md_to_html(item_txt)}</li>")
            i += 1
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            item_txt = re.sub(r"^\d+\.\s+", "", stripped)
            out.append(f"<li>{_inline_md_to_html(item_txt)}</li>")
            i += 1
            continue

        # Normal paragraph (merge consecutive plain lines)
        close_lists()
        para = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("> ")
                or nxt.startswith("![")
                or nxt == "---"
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para.append(nxt)
            i += 1
        out.append(f"<p>{_inline_md_to_html(' '.join(para))}</p>")

    close_lists()

    css = """
    @page { size: A4; margin: 20mm 18mm 20mm 18mm; }
    body {
      font-family: 'Times New Roman', Georgia, serif;
      font-size: 10.5pt;
      line-height: 1.48;
      color: #111;
      max-width: 100%;
    }
    h1.doc-title {
      font-size: 16pt;
      line-height: 1.25;
      text-align: center;
      margin: 0 0 10pt 0;
      font-weight: 700;
    }
    h2 {
      font-size: 12.5pt;
      margin: 14pt 0 6pt 0;
      border-bottom: 0.75pt solid #444;
      padding-bottom: 2pt;
      page-break-after: avoid;
    }
    h3 { font-size: 11pt; margin: 10pt 0 4pt 0; page-break-after: avoid; }
    h4 { font-size: 10.5pt; margin: 8pt 0 3pt 0; font-style: italic; page-break-after: avoid; }
    p { margin: 0 0 7pt 0; text-align: justify; }
    ul, ol { margin: 4pt 0 8pt 18pt; padding: 0; }
    li { margin-bottom: 3pt; text-align: justify; }
    blockquote {
      margin: 8pt 12pt;
      padding: 6pt 10pt;
      border-left: 2.5pt solid #2b547e;
      background: #f6f8fa;
      font-size: 9.8pt;
    }
    code {
      font-family: 'Times New Roman', Georgia, serif;
      font-size: 10.3pt;
      background: transparent;
      padding: 0;
    }
    pre {
      background: #f6f8fa;
      padding: 8pt;
      font-size: 8.5pt;
      overflow-x: auto;
      border: 0.5pt solid #ddd;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin: 8pt 0 10pt 0;
      font-size: 8.6pt;
      line-height: 1.32;
      page-break-inside: auto;
    }
    thead { display: table-header-group; }
    tr { page-break-inside: avoid; }
    th {
      border-top: 1.2pt solid #222;
      border-bottom: 0.8pt solid #222;
      padding: 4pt 4.5pt;
      text-align: left;
      background: #f4f6f8;
      font-weight: 700;
    }
    td {
      border-bottom: 0.4pt solid #ccc;
      padding: 3.5pt 4.5pt;
      vertical-align: top;
    }
    tbody tr:last-child td { border-bottom: 1.2pt solid #222; }
    figure {
      margin: 10pt 0 12pt 0;
      text-align: center;
      page-break-inside: avoid;
    }
    figure img {
      max-width: 98%;
      max-height: 195mm;
      height: auto;
      display: block;
      margin: 0 auto 4pt auto;
    }
    figcaption {
      font-size: 9pt;
      line-height: 1.35;
      color: #222;
      text-align: justify;
      margin: 3pt 4pt 0 4pt;
    }
    hr { border: none; border-top: 0.6pt solid #aaa; margin: 10pt 0; }
    .math { font-style: italic; }
    """
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<title>{html.escape(title)}</title><style>{css}</style></head>"
        f"<body>{''.join(out)}</body></html>"
    )


def html_to_pdf_edge(html_path: Path, pdf_path: Path) -> None:
    if not EDGE_EXE.is_file():
        raise FileNotFoundError(f"Edge not found at {EDGE_EXE}")
    url = html_path.resolve().as_uri()
    cmd = [
        str(EDGE_EXE),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(f"Edge PDF export failed (rc={res.returncode}): {res.stderr}")


def _add_formatted_runs(p: Any, text: str) -> None:
    # Simple inline parser for **bold**, *italic*, `code`
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9)
        else:
            p.add_run(tok)


def _style_table_borders(table: Any) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="222222"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="222222"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def markdown_to_docx(md_text: str, base_dir: Path, docx_path: Path) -> None:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.15

    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped or stripped == "---":
            i += 1
            continue

        m_img = re.match(r"^!\[(.*?)\]\((.+?)\)$", stripped)
        if m_img:
            cap, rel = m_img.group(1), m_img.group(2)
            p_img = (base_dir / rel).resolve()
            if p_img.is_file() and p_img.suffix.lower() in (".png", ".jpg", ".jpeg"):
                par = doc.add_paragraph()
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                par.add_run().add_picture(str(p_img), width=Inches(6.4))
                pcap = doc.add_paragraph()
                pcap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                r = pcap.add_run(cap)
                r.font.size = Pt(9)
                r.italic = True
            i += 1
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            txt = m_h.group(2)
            if lvl == 1:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(txt)
                r.bold = True
                r.font.size = Pt(15)
            else:
                h = doc.add_heading(txt, level=min(lvl, 4))
                for run in h.runs:
                    run.font.name = "Times New Roman"
                    run.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            data_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                data_rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = doc.add_table(rows=1 + len(data_rows), cols=len(headers))
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            _style_table_borders(tbl)
            for j, h in enumerate(headers):
                cell = tbl.rows[0].cells[j]
                p = cell.paragraphs[0]
                r = p.add_run(re.sub(r"\*\*", "", h))
                r.bold = True
                r.font.size = Pt(8.5)
                r.font.name = "Times New Roman"
                shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F2F4F8"/>')
                cell._tc.get_or_add_tcPr().append(shading)
            for r_idx, row_vals in enumerate(data_rows, start=1):
                for j in range(min(len(headers), len(row_vals))):
                    p = tbl.rows[r_idx].cells[j].paragraphs[0]
                    _add_formatted_runs(p, row_vals[j])
                    for run in p.runs:
                        run.font.size = Pt(8.5)
                        run.font.name = "Times New Roman"
            doc.add_paragraph()
            continue

        if re.match(r"^[-*]\s+", stripped):
            p = doc.add_paragraph(style="List Bullet")
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _add_formatted_runs(p, re.sub(r"^[-*]\s+", "", stripped))
            i += 1
            continue

        if re.match(r"^\d+\.\s+", stripped):
            p = doc.add_paragraph(style="List Number")
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _add_formatted_runs(p, re.sub(r"^\d+\.\s+", "", stripped))
            i += 1
            continue

        if stripped.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            _add_formatted_runs(p, stripped[2:])
            i += 1
            continue

        para = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("> ")
                or nxt.startswith("![")
                or nxt == "---"
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para.append(nxt)
            i += 1
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _add_formatted_runs(p, " ".join(para))

    doc.save(str(docx_path))


def build_pair(md_path: Path, out_docx: Path, out_pdf: Path, title: str) -> None:
    text = md_path.read_text(encoding="utf-8")
    markdown_to_docx(text, md_path.parent, out_docx)
    html_str = markdown_to_html(text, md_path.parent, title=title)
    tmp_html = out_pdf.with_suffix(".render.html")
    tmp_html.write_text(html_str, encoding="utf-8")
    html_to_pdf_edge(tmp_html, out_pdf)


if __name__ == "__main__":
    md = Path(sys.argv[1])
    build_pair(md, Path(sys.argv[2]), Path(sys.argv[3]), title=sys.argv[4] if len(sys.argv) > 4 else md.stem)
    print(f"Built {sys.argv[2]} and {sys.argv[3]}")
