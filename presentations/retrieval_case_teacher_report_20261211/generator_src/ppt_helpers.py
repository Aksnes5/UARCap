import re
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml

# ==============================================================================
# Palette (Academic Research Theme)
# ==============================================================================
NAVY      = RGBColor(0x0F, 0x29, 0x42)  # Deep academic navy
NAVY_MID  = RGBColor(0x1E, 0x3A, 0x5F)
BLUE      = RGBColor(0x1D, 0x4E, 0xD8)  # MSR-VTT Cobalt Blue
BLUE_DARK = RGBColor(0x1E, 0x40, 0xAF)
BLUE_BG   = RGBColor(0xEF, 0xF6, 0xFF)
BLUE_BD   = RGBColor(0x93, 0xC5, 0xFD)

ORANGE    = RGBColor(0xEA, 0x58, 0x0C)  # VideoUFO Warm Orange
ORANGE_DK = RGBColor(0x9A, 0x34, 0x12)
ORANGE_BG = RGBColor(0xFF, 0xF7, 0xED)
ORANGE_BD = RGBColor(0xFD, 0xBA, 0x74)

GREEN     = RGBColor(0x15, 0x80, 0x3D)  # Valid / Correct entity
GREEN_BG  = RGBColor(0xF0, 0xFD, 0xF4)
GREEN_BD  = RGBColor(0x86, 0xEF, 0xAC)

RED       = RGBColor(0xDC, 0x26, 0x26)  # Misleading / Risk word
RED_DK    = RGBColor(0x99, 0x1B, 0x1B)
RED_BG    = RGBColor(0xFE, 0xF2, 0xF2)
RED_BD    = RGBColor(0xFC, 0xA5, 0xA5)

AMBER_BG  = RGBColor(0xFE, 0xFB, 0xE8)
AMBER_BD  = RGBColor(0xFC, 0xD3, 0x4D)
AMBER_DK  = RGBColor(0x92, 0x40, 0x0E)

TEAL      = RGBColor(0x0F, 0x76, 0x6E)
TEAL_BG   = RGBColor(0xF0, 0xFD, 0xFA)
TEAL_BD   = RGBColor(0x5E, 0xEA, 0xD4)

BG_CANVAS = RGBColor(0xF8, 0xFA, 0xFC)
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
SLATE_900 = RGBColor(0x0F, 0x17, 0x2A)
SLATE_800 = RGBColor(0x1E, 0x29, 0x3B)
SLATE_700 = RGBColor(0x33, 0x41, 0x55)
SLATE_600 = RGBColor(0x47, 0x55, 0x69)
SLATE_500 = RGBColor(0x64, 0x74, 0x8B)
SLATE_200 = RGBColor(0xE2, 0xE8, 0xF0)
SLATE_300 = RGBColor(0xCB, 0xD5, 0xE1)
SLATE_100 = RGBColor(0xF1, 0xF5, 0xF9)

FONT_CN = "Microsoft YaHei"
FONT_EN = "Segoe UI"


def new_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def set_slide_bg(slide, color=BG_CANVAS):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_notes(slide, text: str):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_rect(slide, left, top, width, height, fill=WHITE, border=SLATE_300,
             border_pt=0.8, rounded=False, radius=0.06):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        try:
            sh.adjustments[0] = radius
        except Exception:
            pass
    if fill is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    else:
        sh.fill.background()
    if border is not None and border_pt > 0:
        sh.line.color.rgb = border
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    return sh


def add_pill(slide, left, top, width, height, text, fill=NAVY, text_color=WHITE,
             font_size=9.5, bold=True, border=None):
    sh = add_rect(slide, left, top, width, height, fill=fill, border=border,
                  border_pt=0.75 if border else 0, rounded=True, radius=0.35)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = text_color
    return sh


def add_textbox(slide, left, top, width, height, text="", font_size=12, color=SLATE_800,
                bold=False, italic=False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
                font_name=FONT_CN, line_spacing=1.18, margin=(0.04, 0.04, 0.02, 0.02)):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin[0])
    tf.margin_right = Inches(margin[1])
    tf.margin_top = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = text
        r.font.name = font_name
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, font_size=11.5, color=SLATE_800,
                bullet_color=BLUE, space_after=4, line_spacing=1.18, bullet_char="▪ "):
    """items: list of str or tuple(bold_prefix, rest_text) or tuple(bold_prefix, rest_text, prefix_color)."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        rb = p.add_run()
        rb.text = bullet_char
        rb.font.name = FONT_CN
        rb.font.size = Pt(font_size)
        rb.font.bold = True
        rb.font.color.rgb = bullet_color

        if isinstance(item, tuple):
            prefix = item[0]
            rest = item[1]
            pcol = item[2] if len(item) > 2 else NAVY
            r1 = p.add_run()
            r1.text = prefix
            r1.font.name = FONT_CN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = pcol
            if rest:
                r2 = p.add_run()
                r2.text = rest
                r2.font.name = FONT_CN
                r2.font.size = Pt(font_size)
                r2.font.color.rgb = color
        else:
            r1 = p.add_run()
            r1.text = item
            r1.font.name = FONT_CN
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = color
    return tb


def add_highlighted_runs(p, text: str, highlights: list, base_size=10.5, base_color=SLATE_900,
                         font_name=FONT_EN, base_bold=False, base_italic=False):
    """Add verbatim text into paragraph p, bolding & coloring exact phrase matches (case-insensitive).
    highlights: list of (phrase, RGBColor) sorted longest-first automatically.
    NEVER alters text characters!"""
    if not highlights:
        r = p.add_run()
        r.text = text
        r.font.name = font_name
        r.font.size = Pt(base_size)
        r.font.color.rgb = base_color
        r.font.bold = base_bold
        r.font.italic = base_italic
        return

    # Sort phrases longest first to prefer multi-word phrases like "robotic arm" over "robot"
    hl_sorted = sorted(highlights, key=lambda x: len(x[0]), reverse=True)
    # Build word-boundary regex for phrases
    patterns = []
    color_map = {}
    for phrase, col in hl_sorted:
        patterns.append(r"\b" + re.escape(phrase) + r"\b")
        color_map[phrase.lower()] = col
    regex = re.compile("(" + "|".join(patterns) + ")", re.IGNORECASE)

    pos = 0
    for m in regex.finditer(text):
        if m.start() > pos:
            r = p.add_run()
            r.text = text[pos:m.start()]
            r.font.name = font_name
            r.font.size = Pt(base_size)
            r.font.color.rgb = base_color
            r.font.bold = base_bold
            r.font.italic = base_italic
        matched = m.group(0)
        r = p.add_run()
        r.text = matched
        r.font.name = font_name
        r.font.size = Pt(base_size)
        r.font.color.rgb = color_map[matched.lower()]
        r.font.bold = True
        r.font.italic = base_italic
        pos = m.end()
    if pos < len(text):
        r = p.add_run()
        r.text = text[pos:]
        r.font.name = font_name
        r.font.size = Pt(base_size)
        r.font.color.rgb = base_color
        r.font.bold = base_bold
        r.font.italic = base_italic


def add_chrome(slide, section_label: str, title: str, subtitle: str,
               slide_num_label: str, section_color=NAVY):
    """Consistent academic slide header & footer."""
    set_slide_bg(slide, BG_CANVAS)
    # Top thin navy accent stripe
    add_rect(slide, 0, 0, 13.333, 0.08, fill=NAVY, border=None, border_pt=0)
    # Section badge (top right)
    badge_w = max(1.55, min(2.85, len(section_label) * 0.145 + 0.35))
    add_pill(slide, 13.333 - 0.45 - badge_w, 0.20, badge_w, 0.30, section_label,
             fill=section_color, text_color=WHITE, font_size=9.2, bold=True)
    # Main title with smart auto-fit sizing so title NEVER wraps onto subtitle
    title_w = 13.333 - 1.05 - badge_w
    vis_units = sum(1.0 if ord(ch) > 127 else 0.56 for ch in title)
    max_units_at_21 = title_w / 0.325  # ~29.5 units for standard width
    if vis_units <= max_units_at_21 * 0.90:
        t_size = 21.5
    elif vis_units <= max_units_at_21 * 1.02:
        t_size = 19.5
    else:
        t_size = 18.0
    add_textbox(slide, 0.45, 0.16, title_w, 0.46, title,
                font_size=t_size, color=NAVY, bold=True, line_spacing=1.05,
                valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
    # Subtitle / core takeaway
    add_textbox(slide, 0.45, 0.62, 12.43, 0.34, subtitle,
                font_size=11.8, color=SLATE_600, bold=False, line_spacing=1.08, margin=(0, 0, 0, 0))
    # Divider line
    add_rect(slide, 0.45, 0.99, 12.433, 0.015, fill=SLATE_300, border=None, border_pt=0)

    # Footer hairline & text
    add_rect(slide, 0.45, 7.12, 12.433, 0.01, fill=SLATE_200, border=None, border_pt=0)
    add_textbox(slide, 0.45, 7.16, 9.8, 0.26,
                "UARCap 检索案例专题汇报 · 面向姜老师  |  源数据提交：910de359 (bn/uarcap-v3-stage1-preflight-20261206 · test2690)",
                font_size=8.6, color=SLATE_500, margin=(0, 0, 0, 0))
    add_textbox(slide, 10.6, 7.16, 2.28, 0.26, slide_num_label,
                font_size=9.0, color=NAVY_MID, bold=True, align=PP_ALIGN.RIGHT, margin=(0, 0, 0, 0))


def add_card(slide, left, top, width, height, title=None, header_fill=NAVY,
             fill=WHITE, border=SLATE_300, title_size=11.5, header_h=0.34, accent_top=False):
    """Card with optional colored header bar or thin top accent bar."""
    add_rect(slide, left, top, width, height, fill=fill, border=border, border_pt=0.85, rounded=True, radius=0.04)
    if title is not None:
        if accent_top:
            add_rect(slide, left, top, width, 0.06, fill=header_fill, border=None, border_pt=0)
            add_textbox(slide, left + 0.12, top + 0.10, width - 0.24, 0.30, title,
                        font_size=title_size, color=header_fill, bold=True, margin=(0, 0, 0, 0))
        else:
            add_rect(slide, left, top, width, header_h, fill=header_fill, border=None, border_pt=0)
            add_textbox(slide, left + 0.12, top + 0.03, width - 0.24, header_h - 0.04, title,
                        font_size=title_size, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))


def add_arrow(slide, left, top, width, height, direction="right", fill=NAVY_MID):
    shape_map = {
        "right": MSO_SHAPE.RIGHT_ARROW,
        "down": MSO_SHAPE.DOWN_ARROW,
        "left": MSO_SHAPE.LEFT_ARROW,
    }
    sh = slide.shapes.add_shape(shape_map[direction], Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    return sh


def set_cell_border(cell, color_hex="CBD5E1", sz="6"):
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for existing in tcPr.findall(qn(f"a:{edge}")):
            tcPr.remove(existing)
        ln = parse_xml(
            f'<a:{edge} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" w="{int(sz)*1270}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill></a:{edge}>'
        )
        tcPr.append(ln)


def add_styled_table(slide, left, top, width, height, headers, rows, col_widths=None,
                     header_fill=NAVY, font_size=10.0, header_size=10.2,
                     aligns=None, row_bg_alt=SLATE_100, highlight_rows=None):
    """Add crisp editable native PowerPoint table."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    # Header row
    for c_idx, htext in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        set_cell_border(cell, "94A3B8", "6")
        p = cell.text_frame.paragraphs[0]
        p.alignment = aligns[c_idx] if aligns else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(htext)
        r.font.name = FONT_CN
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    highlight_rows = highlight_rows or {}
    for r_idx, rdata in enumerate(rows):
        bg = highlight_rows.get(r_idx, WHITE if r_idx % 2 == 0 else row_bg_alt)
        for c_idx, val in enumerate(rdata):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            set_cell_border(cell, "CBD5E1", "5")
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[c_idx] if aligns else PP_ALIGN.CENTER
            p.line_spacing = 1.08

            # Allow tuple (text, color, bold) for styled cell text
            if isinstance(val, tuple):
                txt, col, is_b = val
                r = p.add_run()
                r.text = str(txt)
                r.font.name = FONT_CN
                r.font.size = Pt(font_size)
                r.font.color.rgb = col
                r.font.bold = is_b
            else:
                r = p.add_run()
                r.text = str(val)
                r.font.name = FONT_CN
                r.font.size = Pt(font_size)
                r.font.color.rgb = SLATE_800
                r.font.bold = (c_idx == 0)
    return shape


def add_keyframe_strip(slide, kf_paths, t_fracs, left, top, img_w=1.80, gap=0.12, label_prefix="关键帧"):
    """Embed 4 real 4:3 keyframes cleanly with borders and time labels."""
    img_h = img_w * 0.75  # Exact 320x240 aspect ratio (4:3)
    for i, (p, tf) in enumerate(zip(kf_paths, t_fracs)):
        x = left + i * (img_w + gap)
        # Subtle backing frame
        add_rect(slide, x - 0.02, top - 0.02, img_w + 0.04, img_h + 0.04,
                 fill=WHITE, border=SLATE_300, border_pt=0.9, rounded=False)
        slide.shapes.add_picture(str(p), Inches(x), Inches(top), width=Inches(img_w), height=Inches(img_h))
        add_textbox(slide, x, top + img_h + 0.02, img_w, 0.20,
                    f"{label_prefix} {i+1}（t≈{int(round(tf*100))}%）",
                    font_size=8.3, color=SLATE_500, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
    return img_h + 0.24


def add_top5_panel(slide, left, top, width, height, db_name, header_fill, tint_bg, border_col,
                   items, cn_glosses, highlights=None, font_en=9.6, font_cn=8.6):
    """Render complete verbatim Top-5 reranked evidence captions with RR, Raw rank, and CN gloss."""
    add_card(slide, left, top, width, height, title=db_name, header_fill=header_fill,
             fill=tint_bg, border=border_col, title_size=11.0, header_h=0.33)
    tb = slide.shapes.add_textbox(Inches(left + 0.10), Inches(top + 0.37),
                                  Inches(width - 0.20), Inches(height - 0.41))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)

    for idx, (item, gloss) in enumerate(zip(items[:5], cn_glosses[:5])):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_before = Pt(3 if idx > 0 else 1)
        p.space_after = Pt(1.5)
        p.line_spacing = 1.09

        r_tag = p.add_run()
        r_tag.text = f"[{idx+1}] "
        r_tag.font.name = FONT_EN
        r_tag.font.size = Pt(font_en)
        r_tag.font.bold = True
        r_tag.font.color.rgb = header_fill

        add_highlighted_runs(p, item["caption"], highlights or [], base_size=font_en,
                             base_color=SLATE_900, font_name=FONT_EN)

        r_meta = p.add_run()
        r_meta.text = f"  (RR={item['rerank_score']:.3f}, Raw#{item['retrieval_rank']})"
        r_meta.font.name = FONT_EN
        r_meta.font.size = Pt(8.3)
        r_meta.font.color.rgb = SLATE_500

        # Chinese gloss line
        p2 = tf.add_paragraph()
        p2.space_after = Pt(5.0)
        p2.line_spacing = 1.08
        r_cn = p2.add_run()
        r_cn.text = f"     译意：{gloss}"
        r_cn.font.name = FONT_CN
        r_cn.font.size = Pt(font_cn)
        r_cn.font.color.rgb = SLATE_600
