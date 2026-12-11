from pathlib import Path
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from ppt_helpers import (
    NAVY, NAVY_MID, BLUE, BLUE_DARK, BLUE_BG, BLUE_BD,
    ORANGE, ORANGE_DK, ORANGE_BG, ORANGE_BD,
    GREEN, GREEN_BG, GREEN_BD, RED, RED_DK, RED_BG, RED_BD,
    AMBER_BG, AMBER_BD, AMBER_DK, TEAL, TEAL_BG, TEAL_BD,
    BG_CANVAS, WHITE, SLATE_900, SLATE_800, SLATE_700, SLATE_600,
    SLATE_500, SLATE_300, SLATE_200, SLATE_100, FONT_CN, FONT_EN,
    set_slide_bg, set_notes, add_rect, add_pill, add_textbox, add_bullets,
    add_highlighted_runs, add_chrome, add_card, add_arrow,
    add_styled_table, add_keyframe_strip, add_top5_panel,
)
from case_translations import CASE_CN_DATA


def _get_kf_paths(case_obj, kf_dir: Path):
    kfs = case_obj["video_probe"][0]["keyframes"]
    paths = [kf_dir / Path(k["path"]).name for k in kfs]
    t_fracs = [k["t_frac"] for k in kfs]
    return paths, t_fracs


def _build_case_evidence_slide(prs, slide_idx, case_obj, kf_dir: Path,
                               section_label, section_color,
                               title, subtitle,
                               msr_hl, vufo_hl, note_text):
    """Reusable clean layout for 2-page cases (Page 1: 4 real keyframes + GT + full Top-5 verbatim)."""
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, section_label, title, subtitle, f"Slide {slide_idx} / 26", section_color=section_color)

    vid = case_obj["video_id"]
    cn = CASE_CN_DATA[vid]
    paths, t_fracs = _get_kf_paths(case_obj, kf_dir)

    # Top strip: Left 4 keyframes (x=0.45..7.95), Right Official GT card (x=8.12..12.88)
    add_keyframe_strip(sl, paths, t_fracs, left=0.45, top=1.10, img_w=1.78, gap=0.11, label_prefix="真实帧")

    # Right GT Card
    add_card(sl, 8.12, 1.08, 4.76, 1.60, title=f"视频 {vid} · 官方参考字幕（20 条摘录）",
             header_fill=NAVY_MID, fill=WHITE, border=SLATE_300, title_size=10.2, header_h=0.30)
    gt_tb = sl.shapes.add_textbox(Inches(8.22), Inches(1.40), Inches(4.56), Inches(1.24))
    gt_tf = gt_tb.text_frame
    gt_tf.word_wrap = True
    gt_tf.margin_left = gt_tf.margin_right = Inches(0.02)
    gt_tf.margin_top = gt_tf.margin_bottom = Inches(0.01)
    p0 = gt_tf.paragraphs[0]
    p0.space_after = Pt(2)
    r0 = p0.add_run()
    r0.text = f"中文概括：{cn['gt_summary_zh']}"
    r0.font.name = FONT_CN; r0.font.size = Pt(8.9); r0.font.bold = True; r0.font.color.rgb = NAVY
    for g_idx, gt_cap in enumerate(case_obj["official_gt_captions"][:3], 1):
        pg = gt_tf.add_paragraph()
        pg.space_after = Pt(1.5)
        pg.line_spacing = 1.05
        rg = pg.add_run()
        rg.text = f"• GT{g_idx}: {gt_cap}"
        rg.font.name = FONT_EN; rg.font.size = Pt(8.5); rg.font.color.rgb = SLATE_700

    # Bottom dual panels: MSR-VTT Top-5 (left) vs VideoUFO Top-5 (right)
    msr_items = case_obj["retrieval"]["msrvtt"]["reranked_top20"][:5]
    vufo_items = case_obj["retrieval"]["videoufo"]["reranked_top20"][:5]
    ef_m = case_obj["evidence_features"]["msrvtt"]["k5"]
    ef_v = case_obj["evidence_features"]["videoufo"]["k5"]

    add_top5_panel(
        sl, 0.45, 2.78, 6.10, 4.24,
        db_name=f"MSR-VTT 原库 · 实际输入 Top-5（重排序后，共 {ef_m['total_words']} 词）",
        header_fill=BLUE, tint_bg=BLUE_BG, border_col=BLUE_BD,
        items=msr_items, cn_glosses=cn["msr_top5_zh"], highlights=msr_hl,
        font_en=10.0, font_cn=8.9
    )
    add_top5_panel(
        sl, 6.78, 2.78, 6.10, 4.24,
        db_name=f"VideoUFO FULL 百万库 · 实际输入 Top-5（重排序后，共 {ef_v['total_words']} 词）",
        header_fill=ORANGE, tint_bg=ORANGE_BG, border_col=ORANGE_BD,
        items=vufo_items, cn_glosses=cn["vufo_top5_zh"], highlights=vufo_hl,
        font_en=10.0, font_cn=8.9
    )
    set_notes(sl, note_text)
    return sl


def _build_case_analysis_slide(prs, slide_idx, case_obj,
                               section_label, section_color,
                               title, subtitle,
                               msr_gen_hl, vufo_gen_hl,
                               mid_banner_text, mid_banner_bg, mid_banner_bd, mid_banner_fg,
                               bottom_cards, note_text):
    """Reusable clean layout for 2-page cases (Page 2: Generated comparison + deep diagnostic cards)."""
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, section_label, title, subtitle, f"Slide {slide_idx} / 26", section_color=section_color)

    vid = case_obj["video_id"]
    cn = CASE_CN_DATA[vid]
    sc = case_obj["sample_cider"]
    fg = case_obj["final_generated_captions"]

    # Top comparison row: MSR-VTT Generated (left) vs Score Delta Center vs VideoUFO Generated (right)
    # Left card: MSR-VTT
    add_card(sl, 0.45, 1.12, 5.25, 1.88,
             title=f"MSR-VTT 最终生成字幕（k=5）  |  样本级 CIDEr = {sc['msrvtt_k5']:.4f}",
             header_fill=BLUE, fill=BLUE_BG, border=BLUE_BD, title_size=10.8, header_h=0.34)
    tb_m = sl.shapes.add_textbox(Inches(0.60), Inches(1.56), Inches(4.95), Inches(1.36))
    tf_m = tb_m.text_frame; tf_m.word_wrap = True
    pm1 = tf_m.paragraphs[0]; pm1.space_after = Pt(6); pm1.line_spacing = 1.18
    rm_q = pm1.add_run(); rm_q.text = "“"; rm_q.font.name = FONT_CN; rm_q.font.size = Pt(14); rm_q.font.color.rgb = BLUE
    add_highlighted_runs(pm1, fg["msrvtt_k5"], msr_gen_hl, base_size=14.0, base_color=SLATE_900, font_name=FONT_EN, base_bold=True)
    rm_q2 = pm1.add_run(); rm_q2.text = "”"; rm_q2.font.name = FONT_CN; rm_q2.font.size = Pt(14); rm_q2.font.color.rgb = BLUE
    pm2 = tf_m.add_paragraph(); pm2.line_spacing = 1.15
    rm_cn = pm2.add_run(); rm_cn.text = f"中文解释：{cn['msr_gen_zh']}"
    rm_cn.font.name = FONT_CN; rm_cn.font.size = Pt(10.2); rm_cn.font.color.rgb = SLATE_700

    # Center Delta Pill Box
    delta = sc["delta_k5"]
    d_col = GREEN if delta > 0 else RED
    d_bg = GREEN_BG if delta > 0 else RED_BG
    d_bd = GREEN_BD if delta > 0 else RED_BD
    add_rect(sl, 5.84, 1.24, 1.65, 1.64, fill=d_bg, border=d_bd, border_pt=1.4, rounded=True, radius=0.08)
    add_textbox(sl, 5.88, 1.32, 1.57, 0.28, "样本级 ΔCIDEr", font_size=9.5, color=SLATE_600, bold=True, align=PP_ALIGN.CENTER, margin=(0,0,0,0))
    add_textbox(sl, 5.88, 1.60, 1.57, 0.46, f"{delta:+.4f}", font_size=18.5, color=d_col, bold=True, align=PP_ALIGN.CENTER, font_name=FONT_EN, margin=(0,0,0,0))
    add_textbox(sl, 5.88, 2.08, 1.57, 0.32, "(原始量纲 ×1)", font_size=8.6, color=SLATE_500, align=PP_ALIGN.CENTER, margin=(0,0,0,0))
    add_textbox(sl, 5.88, 2.40, 1.57, 0.36, f"k=7 差值:\n{sc['delta_k7']:+.4f}", font_size=8.6, color=SLATE_700, bold=True, align=PP_ALIGN.CENTER, margin=(0,0,0,0))

    # Right card: VideoUFO
    vufo_score_str = "≈ 0.0000 (3e-6)" if sc["videoufo_k5"] < 1e-4 else f"= {sc['videoufo_k5']:.4f}"
    add_card(sl, 7.63, 1.12, 5.25, 1.88,
             title=f"VideoUFO 最终生成字幕（k=5）  |  样本级 CIDEr {vufo_score_str}",
             header_fill=ORANGE, fill=ORANGE_BG, border=ORANGE_BD, title_size=10.8, header_h=0.34)
    tb_v = sl.shapes.add_textbox(Inches(7.78), Inches(1.56), Inches(4.95), Inches(1.36))
    tf_v = tb_v.text_frame; tf_v.word_wrap = True
    pv1 = tf_v.paragraphs[0]; pv1.space_after = Pt(6); pv1.line_spacing = 1.18
    rv_q = pv1.add_run(); rv_q.text = "“"; rv_q.font.name = FONT_CN; rv_q.font.size = Pt(14); rv_q.font.color.rgb = ORANGE
    add_highlighted_runs(pv1, fg["videoufo_k5"], vufo_gen_hl, base_size=13.5, base_color=SLATE_900, font_name=FONT_EN, base_bold=True)
    rv_q2 = pv1.add_run(); rv_q2.text = "”"; rv_q2.font.name = FONT_CN; rv_q2.font.size = Pt(14); rv_q2.font.color.rgb = ORANGE
    pv2 = tf_v.add_paragraph(); pv2.line_spacing = 1.15
    rv_cn = pv2.add_run(); rv_cn.text = f"中文解释：{cn['vufo_gen_zh']}"
    rv_cn.font.name = FONT_CN; rv_cn.font.size = Pt(10.2); rv_cn.font.color.rgb = SLATE_700

    # Middle diagnostic callout strip
    add_rect(sl, 0.45, 3.12, 12.43, 0.56, fill=mid_banner_bg, border=mid_banner_bd, border_pt=1.0, rounded=True, radius=0.08)
    add_textbox(sl, 0.62, 3.17, 12.10, 0.46, mid_banner_text, font_size=11.0, color=mid_banner_fg,
                bold=True, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))

    # Bottom diagnostic cards (2 or 3 equal-width cards)
    n_cards = len(bottom_cards)
    gap = 0.22
    cw = (12.43 - gap * (n_cards - 1)) / n_cards
    for i, card in enumerate(bottom_cards):
        cx = 0.45 + i * (cw + gap)
        add_card(sl, cx, 3.82, cw, 3.16, title=card["title"], header_fill=card["accent"],
                 fill=WHITE, border=SLATE_300, title_size=11.2, accent_top=True)
        add_bullets(sl, cx + 0.10, 4.28, cw - 0.20, 2.60, card["bullets"],
                    font_size=10.5, color=SLATE_800, bullet_color=card["accent"],
                    space_after=6, line_spacing=1.22)

    set_notes(sl, note_text)
    return sl


def build_main_part1(prs, data):
    dist = data["dist"]
    cases = data["cases_by_id"]
    kf_dir = data["kf_dir"]
    chart_dir = data["chart_dir"]

    # ==========================================================================
    # SLIDE 1: 封面
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(sl, WHITE)
    # Deep academic navy left vertical band & top accent bar
    add_rect(sl, 0, 0, 0.34, 7.5, fill=NAVY, border=None, border_pt=0)
    add_rect(sl, 0.34, 0, 12.993, 0.10, fill=BLUE, border=None, border_pt=0)
    # Subtle top-right light geometric frame
    add_rect(sl, 0.34, 0.10, 12.993, 4.35, fill=BG_CANVAS, border=None, border_pt=0)
    add_rect(sl, 0.34, 4.45, 12.993, 0.02, fill=SLATE_300, border=None, border_pt=0)

    # Top tag pills
    add_pill(sl, 0.85, 0.62, 2.55, 0.34, "UARCap 专题科研汇报", fill=NAVY, text_color=WHITE, font_size=10.5)
    add_pill(sl, 3.55, 0.62, 3.10, 0.34, "面向姜老师 · 检索案例专题回应", fill=BLUE_BG, text_color=BLUE_DARK, font_size=10.2, border=BLUE_BD)

    # Main Title
    add_textbox(sl, 0.85, 1.25, 11.8, 1.15,
                "大规模外部检索库为何未能提升视频字幕生成性能？",
                font_size=33, color=NAVY, bold=True, line_spacing=1.18, margin=(0,0,0,0))
    # Subtitle
    add_textbox(sl, 0.85, 2.38, 11.4, 0.55,
                "基于 MSR-VTT 与百万级 VideoUFO 的真实检索案例及全测试集统计分析",
                font_size=18.5, color=BLUE_DARK, bold=False, margin=(0,0,0,0))

    # Advisor question quote box
    add_rect(sl, 0.85, 3.15, 11.6, 0.96, fill=WHITE, border=ORANGE_BD, border_pt=1.2, rounded=True, radius=0.06)
    add_rect(sl, 0.85, 3.15, 0.10, 0.96, fill=ORANGE, border=None, border_pt=0)
    add_textbox(sl, 1.12, 3.24, 11.1, 0.28, "本汇报直接回应姜老师提出的核心问题：",
                font_size=10.5, color=ORANGE_DK, bold=True, margin=(0,0,0,0))
    add_textbox(sl, 1.12, 3.54, 11.1, 0.48,
                "“为什么换成新数据库之后，效果不如原来的 MSR-VTT？可以找几个例子，看看新数据库检索出来的都是些什么。”",
                font_size=13.5, color=SLATE_900, bold=True, margin=(0,0,0,0))

    # 4 Evidence Summary Cards at bottom
    cards = [
        ("独立评估口径", "test2690 (N = 2,690)", "排除 dev300 开发集，避免数据重叠", BLUE),
        ("结构化真实案例", "40 例抽样 · 8 例精讲", "10 负 + 10 正 + 10 近零 + 10 随机互斥", ORANGE),
        ("真实视觉与文本证据", "160 张真实视频帧", "全部 Top-5 原文直取自已验证运行产出", GREEN),
        ("严格科学边界", "零重新推理 · 零新标注", "区分语义错误与风格差异，不夸大因果", NAVY_MID),
    ]
    cw = 2.75; gap = 0.20
    for idx, (k_lbl, big_v, desc, col) in enumerate(cards):
        cx = 0.85 + idx * (cw + gap)
        add_card(sl, cx, 4.80, cw, 1.75, title=k_lbl, header_fill=col, fill=WHITE, border=SLATE_300,
                 title_size=10.5, accent_top=True)
        add_textbox(sl, cx + 0.12, 5.26, cw - 0.24, 0.44, big_v, font_size=14.2, color=NAVY, bold=True, margin=(0,0,0,0))
        add_textbox(sl, cx + 0.12, 5.76, cw - 0.24, 0.68, desc, font_size=9.8, color=SLATE_600, line_spacing=1.22, margin=(0,0,0,0))

    # Footer metadata
    add_textbox(sl, 0.85, 6.86, 11.6, 0.34,
                "汇报人：UARCap 研究团队   |   汇报时间：2026 年 12 月   |   数据与校验基线：Aksnes5/UARCap @ 910de359 (SHA-256 170/170 验证通过)",
                font_size=10.0, color=SLATE_500, margin=(0,0,0,0))
    set_notes(sl, """姜老师好！今天这份汇报不是泛泛的项目总进度，而是专门针对您上次提出的一个非常关键的问题做专题回答：为什么把检索库换成百万级的 VideoUFO 之后，模型最终生成字幕的评分反而不如原来的 MSR-VTT？新数据库到底检索出来了一些什么内容？
今天汇报大约 20 到 25 分钟，全部案例、视频关键帧和统计数据都直接取自服务器上已经跑完并校验通过的真实产出，没有重新跑任何模型，也没有人为挑选迎合某个结论的例子。下面我们从问题背景和实验控制变量说起。""")

    # ==========================================================================
    # SLIDE 2: 研究背景与导师提出的问题
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "一 · 研究问题", "研究背景与导师提出的核心问题",
               "扩大检索库本意是补充更丰富的开放世界知识，但在严格控制其余变量后，平均字幕评分反而低于原始库。",
               "Slide 2 / 26", section_color=NAVY)

    # Left Card: Original Paper & Expansion Motivation
    add_card(sl, 0.45, 1.14, 6.00, 4.35, title="原论文方法与扩大外部检索库的初衷",
             header_fill=BLUE, fill=WHITE, border=BLUE_BD, title_size=12.0, header_h=0.38)
    add_bullets(sl, 0.62, 1.66, 5.66, 3.70, [
        ("原论文基线（Displays 2026）：", "在检索增强视频字幕生成（EVCap Text-only）中，用 X-CLIP 从训练库检索相似视频字幕，再经短语级质量重排序后送入生成模型。"),
        ("原始 MSR-VTT 检索库规模有限：", "仅包含数千级同域视频与人工标注短句，覆盖的场景与长尾实体相对有限。"),
        ("引入百万级 VideoUFO 的初衷：", "VideoUFO 包含约 109 万（1,091,712）段开放域视频片段，理论上能够提供原库缺失的实体、场景与动作知识。"),
        ("合理预期：", "在保持原论文完整方法不变的前提下，更大、更丰富的外部库应当带来更相关的候选字幕和更高的生成质量。"),
    ], font_size=11.5, bullet_color=BLUE, space_after=10, line_spacing=1.24)

    # Right Card: Counter-Intuitive Experimental Observation
    add_card(sl, 6.88, 1.14, 6.00, 4.35, title="严格控制变量后的反直觉现象",
             header_fill=ORANGE, fill=WHITE, border=ORANGE_BD, title_size=12.0, header_h=0.38)
    # Mini KPI boxes inside right card
    add_rect(sl, 7.12, 1.72, 2.65, 1.18, fill=BLUE_BG, border=BLUE_BD, border_pt=1.0, rounded=True, radius=0.06)
    add_textbox(sl, 7.20, 1.80, 2.50, 0.28, "MSR-VTT 原库 (k=5, test2690)", font_size=9.5, color=BLUE_DARK, bold=True, align=PP_ALIGN.CENTER, margin=(0,0,0,0))
    add_textbox(sl, 7.20, 2.08, 2.50, 0.46, "71.774", font_size=24, color=BLUE, bold=True, align=PP_ALIGN.CENTER, font_name=FONT_EN, margin=(0,0,0,0))
    add_textbox(sl, 7.20, 2.56, 2.50, 0.24, "k=7: 71.699（几乎持平）", font_size=9.0, color=SLATE_600, align=PP_ALIGN.CENTER, margin=(0,0,0,0))

    add_rect(sl, 10.00, 1.72, 2.65, 1.18, fill=ORANGE_BG, border=ORANGE_BD, border_pt=1.0, rounded=True, radius=0.06)
    add_textbox(sl, 10.08, 1.80, 2.50, 0.28, "VideoUFO FULL (k=5, test2690)", font_size=9.5, color=ORANGE_DK, bold=True, align=PP_ALIGN.CENTER, margin=(0,0,0,0))
    add_textbox(sl, 10.08, 2.08, 2.50, 0.46, "70.567", font_size=24, color=ORANGE, bold=True, align=PP_ALIGN.CENTER, font_name=FONT_EN, margin=(0,0,0,0))
    add_textbox(sl, 10.08, 2.56, 2.50, 0.24, "k=7: 69.364（明显下滑 -1.20）", font_size=9.0, color=RED_DK, bold=True, align=PP_ALIGN.CENTER, margin=(0,0,0,0))

    add_bullets(sl, 7.05, 3.08, 5.68, 2.28, [
        ("全面落后：", "在 k=1, 3, 5, 7 全部四个预算下，百万级 VideoUFO 的平均 CIDEr 均低于原 MSR-VTT 检索库。"),
        ("且随 k 增大差距扩大：", "k=5 时差距为 -1.21；扩充至 k=7 时差距扩大到 -2.34（跨库 × 预算交互显著，p=0.022）。"),
        ("仅看总分无法诊断原因：", "无法分辨是“检索完全找错了”，还是“找得更长更细导致风格偏离或局部误导”。"),
    ], font_size=11.2, bullet_color=ORANGE, space_after=8, line_spacing=1.22)

    # Bottom core question banner
    add_rect(sl, 0.45, 5.72, 12.43, 1.24, fill=NAVY, border=None, border_pt=0, rounded=True, radius=0.06)
    add_pill(sl, 0.68, 5.88, 1.65, 0.30, "本汇报核心追问", fill=ORANGE, text_color=WHITE, font_size=9.8)
    add_textbox(sl, 0.68, 6.24, 11.95, 0.62,
                "1. 两个数据库实际检索并重排序送入模型的内容，究竟有什么本质不同？\n2. 这些内容与表达上的差异，是如何影响最终生成字幕及自动评价指标的？",
                font_size=13.2, color=WHITE, bold=True, line_spacing=1.24, margin=(0,0,0,0))

    set_notes(sl, """首先回顾一下问题的由来。在原论文的 Text-only 检索增强框架中，系统先用 X-CLIP 检索相似视频字幕，再经由短语级质量重排序选出 Top-k 条送入 EVCap 生成字幕。
因为原始 MSR-VTT 检索库规模较小，我们的初衷是引入包含约 109 万片段的 VideoUFO 外部库，期望补充更丰富的开放世界知识。
然而严格复现原方法并控制其他条件后，我们观察到一个明显的反直觉现象：在 k=1、3、5、7 所有输入条数下，百万级 VideoUFO 的平均 CIDEr 都低于原始 MSR-VTT；特别是在 k=5 到 k=7 阶段，VideoUFO 下滑了 1.20 分，而 MSR-VTT 几乎保持稳定。
只看语料平均分是看不出原因的，所以今天我们直接打开黑箱，看两个库实际送进模型的到底是什么句子，以及它们怎么影响最终生成。""")

    # ==========================================================================
    # SLIDE 3: 原论文方法与控制变量（可编辑矢量流程图）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "一 · 实验设计", "原论文方法流程与严格控制变量设计",
               "两路分支共享完全相同的查询视频、检索编码器、重排序算法、生成模型与评估协议，唯一变量是外部检索库。",
               "Slide 3 / 26", section_color=NAVY)

    # Native Editable Vector Flowchart (y=1.18 to y=4.05)
    # Stage 1: Query Video (left center)
    add_rect(sl, 0.45, 2.02, 1.48, 1.10, fill=NAVY, border=None, rounded=True, radius=0.08)
    add_textbox(sl, 0.50, 2.12, 1.38, 0.90, "Query Video\n查询视频\n(16 帧视觉输入)",
                font_size=10.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))

    # Branch Split Arrows (to MSR-VTT top row y=1.35 and VideoUFO bottom row y=2.95)
    add_arrow(sl, 2.00, 1.72, 0.34, 0.24, "right", BLUE)
    add_arrow(sl, 2.00, 3.16, 0.34, 0.24, "right", ORANGE)

    # Row A: MSR-VTT Branch (Blue, y=1.22..2.42)
    add_rect(sl, 2.40, 1.24, 2.05, 1.12, fill=BLUE_BG, border=BLUE, border_pt=1.3, rounded=True, radius=0.08)
    add_textbox(sl, 2.46, 1.30, 1.93, 1.00, "分支 A：MSR-VTT 原库\nX-CLIP 检索\n→ Top-20 候选字幕",
                font_size=10.2, color=BLUE_DARK, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))
    add_arrow(sl, 4.52, 1.68, 0.30, 0.24, "right", BLUE)

    # Row B: VideoUFO Branch (Orange, y=2.72..3.92)
    add_rect(sl, 2.40, 2.74, 2.05, 1.12, fill=ORANGE_BG, border=ORANGE, border_pt=1.3, rounded=True, radius=0.08)
    add_textbox(sl, 2.46, 2.80, 1.93, 1.00, "分支 B：VideoUFO FULL\nX-CLIP 检索\n→ Top-20 候选字幕",
                font_size=10.2, color=ORANGE_DK, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))
    add_arrow(sl, 4.52, 3.18, 0.30, 0.24, "right", ORANGE)

    # Stage 3: Original Phrase-ROUGE Reranking (shared tall box)
    add_rect(sl, 4.90, 1.24, 2.15, 2.62, fill=WHITE, border=NAVY_MID, border_pt=1.4, rounded=True, radius=0.06)
    add_rect(sl, 4.90, 1.24, 2.15, 0.36, fill=NAVY_MID, border=None)
    add_textbox(sl, 4.94, 1.27, 2.07, 0.30, "原论文质量重排序", font_size=10.2, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))
    add_textbox(sl, 4.98, 1.68, 1.99, 2.10,
                "spaCy 提取候选短语\n↓\n跨候选 ROUGE 质量打分\n↓\n对 Top-20 整句重新排序\n（严格复用原论文算法）",
                font_size=9.8, color=SLATE_800, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.24, margin=(0,0,0,0))

    add_arrow(sl, 7.12, 2.42, 0.30, 0.26, "right", NAVY_MID)

    # Stage 4: Top-k Whole Captions Input
    add_rect(sl, 7.48, 1.24, 1.92, 2.62, fill=AMBER_BG, border=AMBER_BD, border_pt=1.3, rounded=True, radius=0.06)
    add_rect(sl, 7.48, 1.24, 1.92, 0.36, fill=AMBER_DK, border=None)
    add_textbox(sl, 7.52, 1.27, 1.84, 0.30, "Top-k 完整字幕", font_size=10.2, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))
    add_textbox(sl, 7.56, 1.68, 1.76, 2.10,
                "取重排序后前 k 条\n(k = 1, 3, 5, 7)\n\n【关键特征】\n送入模型的是\n完整检索句子，\n尚未做句内裁剪",
                font_size=9.8, color=SLATE_900, bold=False, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22, margin=(0,0,0,0))

    add_arrow(sl, 9.46, 2.42, 0.30, 0.26, "right", NAVY_MID)

    # Stage 5: EVCap Generation
    add_rect(sl, 9.82, 1.24, 1.56, 2.62, fill=WHITE, border=NAVY, border_pt=1.3, rounded=True, radius=0.06)
    add_rect(sl, 9.82, 1.24, 1.56, 0.36, fill=NAVY, border=None)
    add_textbox(sl, 9.85, 1.27, 1.50, 0.30, "EVCap 生成", font_size=10.2, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))
    add_textbox(sl, 9.88, 1.68, 1.44, 2.10,
                "同一冻结权重\nText-only 接口\n（关闭外部视觉）\n\n保持查询视频自身\n视觉编码不变",
                font_size=9.5, color=SLATE_800, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22, margin=(0,0,0,0))

    add_arrow(sl, 11.44, 2.42, 0.26, 0.26, "right", NAVY_MID)

    # Stage 6: Official Eval
    add_rect(sl, 11.75, 1.24, 1.13, 2.62, fill=GREEN_BG, border=GREEN_BD, border_pt=1.3, rounded=True, radius=0.06)
    add_textbox(sl, 11.80, 1.38, 1.03, 2.34, "官方评估\n\nCIDEr\nBLEU-4\nMETEOR\nROUGE-L\n\n(pycoco\nevalcap)",
                font_size=9.5, color=GREEN, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18, margin=(0,0,0,0))

    # Bottom 2 cards: Controlled variables checklist (left) + Crucial conceptual distinction (right)
    add_card(sl, 0.45, 4.16, 6.90, 2.82, title="严格锁定的控制变量（唯一变化：外部检索库）",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=11.2, accent_top=True)
    add_bullets(sl, 0.60, 4.62, 6.60, 2.28, [
        ("同一查询集与模型：", "相同 2,690 条测试视频，同一冻结权重 train_evcap_top7_bs1_prompt.pt（SHA 校验一致）。"),
        ("同一 Prompt 与解码：", "相同原论文 Prompt 模板、相同 16 帧抽帧与束搜索解码配置，关闭外部视觉检索。"),
        ("同一重排序与预算：", "均在各自 Top-20 候选上运行原论文短语级 ROUGE 重排序，再比较同 k（1/3/5/7）结果。"),
        ("同一官方指标实现：", "直接使用已验证运行产出的 METRICS_SPLITS（官方 pycocoevalcap），零重新推理。"),
    ], font_size=10.4, bullet_color=NAVY, space_after=6, line_spacing=1.20)

    add_card(sl, 7.55, 4.16, 5.33, 2.82, title="重要概念区分：勿与后续 QFES 混淆",
             header_fill=RED, fill=RED_BG, border=RED_BD, title_size=11.2, accent_top=True)
    add_bullets(sl, 7.70, 4.62, 5.03, 2.28, [
        ("原论文“细粒度”仅用于重排序打分：", "利用短语质量分数给候选整句排序，但最终拼接进 Prompt 的依然是完整的检索句子。"),
        ("因此整句冗余与无关修饰语仍会全部进入模型：", "这正是长句数据库（如 VideoUFO）可能引入干扰的重要入口。"),
        ("后续 QFES 的区别：", "QFES 是在句内层面实际删除低相关修饰片段（在最后展望部分介绍），与本阶段对比的原论文重排序机制不同。"),
    ], font_size=10.3, color=SLATE_900, bullet_color=RED, space_after=6, line_spacing=1.20)

    set_notes(sl, """这张图展示我们严格控制的实验流程。左端输入同一个查询视频，唯一改变的变量是中间的检索数据库：蓝色分支查原论文 MSR-VTT 库，橙色分支查百万级 VideoUFO FULL 库。
两条分支的其余全部环节严格锁定：同一个 X-CLIP 检索器取 Top-20，同一套原论文短语级 ROUGE 质量重排序算法，取相同条数 k 送入同一个冻结权重的 EVCap Text-only 模型，最后用同一套官方 pycocoevalcap 评估。
这里要特别强调一个容易混淆的细节：虽然原论文的重排序采用了短语级 ROUGE 来估算候选质量，但最终送给语言模型的仍然是“完整的检索字幕”，并没有做句内片段删减。这一点和我们后面探讨的 QFES 细粒度证据选择有本质区别。""")

    # ==========================================================================
    # SLIDE 4: 为什么要重新分析 test2690
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "一 · 评估口径", "为什么要使用独立测试集 test2690 进行本次分析？",
               "排除用于方法开发和超参冻结的 300 条 dev300 样本，确保本次案例与统计分析在更严格的独立测试口径下完成。",
               "Slide 4 / 26", section_color=NAVY)

    # Top editable split diagram card
    add_card(sl, 0.45, 1.14, 12.43, 2.25, title="MSR-VTT 测试集划分关系图（无重新随机抽样，严格按冻结 ID 划分）",
             header_fill=NAVY_MID, fill=WHITE, border=SLATE_300, title_size=11.2, header_h=0.34)

    # Outer bar representing test2990
    add_rect(sl, 0.72, 1.66, 11.88, 0.44, fill=SLATE_100, border=NAVY_MID, border_pt=1.2, rounded=True, radius=0.06)
    add_textbox(sl, 0.78, 1.70, 11.76, 0.36, "原始 MSR-VTT 官方测试集：test2990（共 2,990 条视频，用于原论文历史复现对齐：70.792 vs 论文 70.75）",
                font_size=11.0, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))

    # Down arrows to split
    add_arrow(sl, 1.85, 2.16, 0.24, 0.20, "down", ORANGE)
    add_arrow(sl, 7.65, 2.16, 0.24, 0.20, "down", BLUE)

    # Left sub-bar: dev300 (~10% visual width expanded slightly to 2.8 in for legibility)
    add_rect(sl, 0.72, 2.42, 3.00, 0.78, fill=ORANGE_BG, border=ORANGE, border_pt=1.4, rounded=True, radius=0.06)
    add_textbox(sl, 0.80, 2.46, 2.84, 0.70, "dev300（300 条，10.0%）\n冻结开发集 · 仅用于后续\nQFES 参数选择与门禁检查",
                font_size=10.0, color=ORANGE_DK, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.15, margin=(0,0,0,0))

    # Right sub-bar: test2690 (~90%)
    add_rect(sl, 3.90, 2.42, 8.70, 0.78, fill=BLUE_BG, border=BLUE, border_pt=1.6, rounded=True, radius=0.06)
    add_textbox(sl, 4.02, 2.46, 8.46, 0.70, "test2690（2,690 条，90.0%）—— 本次专题案例与全测试集统计口径\n完全排除 dev300 · 直接按视频 ID 从已有 2,990 条预测切分统计，零重复 GPU 推理",
                font_size=11.0, color=BLUE_DARK, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20, margin=(0,0,0,0))

    # Bottom Left: 3 Explanation Cards
    add_card(sl, 0.45, 3.58, 6.75, 3.38, title="采用 test2690 的三点科学原则",
             header_fill=BLUE, fill=WHITE, border=SLATE_300, title_size=11.5, accent_top=True)
    add_bullets(sl, 0.62, 4.05, 6.42, 2.80, [
        ("避免开发集重叠污染：", "后续方法研究（如 QFES 筛选）会在 dev300 上调参和过门禁；提前将 dev300 从评估中剥离，可保证诊断统计与未来方法评估口径统一。"),
        ("并非否定此前 test2990 结果：", "原有 test2990 结果完全有效，且用于与原论文历史 70.75 分做严格复现对齐；本次仅是在此基础上采用更严格的独立测试子集。"),
        ("两口径结论方向高度一致：", "无论在 test2990 还是 test2690 上，VideoUFO FULL 均低于 MSR-VTT，且 k=5→7 跌幅扩大趋势完全吻合。"),
    ], font_size=10.8, bullet_color=BLUE, space_after=10, line_spacing=1.24)

    # Bottom Right: Cross-split consistency mini-table
    add_card(sl, 7.42, 3.58, 5.46, 3.38, title="test2990 vs test2690 两口径核对（CIDEr ×100）",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=11.2, accent_top=True)
    headers = ["配置", "test2990\n(原全量)", "test2690\n(本次口径)", "两口径差"]
    rows = [
        ["MSR-VTT k=5", "70.863", ("71.774", BLUE_DARK, True), "+0.911"],
        ["VideoUFO k=5", "69.714", ("70.567", ORANGE_DK, True), "+0.853"],
        ["k=5 跨库差 Δ", ("-1.149", RED_DK, True), ("-1.207", RED_DK, True), "方向一致"],
        ["MSR-VTT k=7", "70.792", ("71.699", BLUE_DARK, True), "+0.907"],
        ["VideoUFO k=7", "68.531", ("69.364", ORANGE_DK, True), "+0.833"],
        ["k=7 跨库差 Δ", ("-2.261", RED_DK, True), ("-2.335", RED_DK, True), "方向一致"],
    ]
    add_styled_table(sl, 7.58, 4.06, 5.14, 2.38, headers, rows,
                     col_widths=[1.48, 1.18, 1.24, 1.24], font_size=9.5, header_size=9.5,
                     highlight_rows={2: RED_BG, 5: RED_BG})
    add_textbox(sl, 7.58, 6.52, 5.14, 0.36,
                "注：test2690 绝对分略高于 test2990，是因 dev300 子集本身偏难（MSR-VTT k=7 在 dev300 约 64.45），跨库差值方向与幅度高度一致。",
                font_size=8.6, color=SLATE_500, line_spacing=1.15, margin=(0,0,0,0))

    set_notes(sl, """在看具体分数前，简短说明一下样本口径。MSR-VTT 官方测试集一共 2,990 条视频，之前我们已经用完整 2,990 条对齐了原论文 70.75 的历史基线（我们复现为 70.792）。
不过为了给后续方法开发预留独立调参空间，我们按照冻结名单划出了 300 条作为 dev300，其余 2,690 条构成 test2690。本次案例分析和全测试集统计全部基于 test2690，直接按视频 ID 从已有预测中切分统计，没有重复跑推理。
这里不是说之前的 test2990 结果无效——右下角表格可以看到，无论是 k=5 还是 k=7，两个口径的跨库差距方向和幅度几乎完全一致，使用 test2690 只是为了采取更严格、无开发集重叠的评估纪律。""")

    # ==========================================================================
    # SLIDE 5: 更换数据库后的整体实验结果
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "二 · 整体结果", "更换数据库后的整体实验结果（test2690, N=2,690）",
               "所有输入预算下 VideoUFO FULL 平均 CIDEr 均低于 MSR-VTT，且当 k 从 5 增至 7 时回落幅度显著更大。",
               "Slide 5 / 26", section_color=BLUE)

    # Left Chart
    add_rect(sl, 0.45, 1.12, 7.15, 4.92, fill=WHITE, border=SLATE_300, border_pt=0.85, rounded=True, radius=0.04)
    sl.shapes.add_picture(str(chart_dir / "chart_s5_cider_by_k.png"), Inches(0.55), Inches(1.20), width=Inches(6.95))

    # Right Top: Exact Verified Metrics Table
    add_card(sl, 7.80, 1.12, 5.08, 2.48, title="test2690 精确评分汇总（语料级 CIDEr × 100）",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=10.8, header_h=0.34)
    agg = dist["aggregate_test2690_verified_metrics"]
    t_rows = []
    for k in (1, 3, 5, 7):
        m_v = agg["msrvtt"][f"k{k}"]["CIDEr_x100"]
        v_v = agg["videoufo"][f"k{k}"]["CIDEr_x100"]
        d_v = v_v - m_v
        t_rows.append([
            f"k = {k}",
            (f"{m_v:.3f}", BLUE_DARK, True),
            (f"{v_v:.3f}", ORANGE_DK, True),
            (f"{d_v:+.3f}", RED_DK, True),
        ])
    add_styled_table(sl, 7.94, 1.56, 4.80, 1.88,
                     ["预算 k", "MSR-VTT", "VideoUFO FULL", "差值 Δ (VU−M)"],
                     t_rows, col_widths=[0.88, 1.24, 1.44, 1.24], font_size=10.2, header_size=9.8,
                     highlight_rows={2: AMBER_BG, 3: RED_BG})

    # Right Bottom: Key Observations Card
    add_card(sl, 7.80, 3.74, 5.08, 3.24, title="三条核心观察与审慎表述",
             header_fill=ORANGE, fill=WHITE, border=ORANGE_BD, title_size=11.0, accent_top=True)
    add_bullets(sl, 7.94, 4.20, 4.80, 2.68, [
        ("全预算一致偏低：", "从 k=1 到 k=7，VideoUFO 均落后于 MSR-VTT，差值区间为 -0.40 至 -2.34 CIDEr。"),
        ("k=5→7 明显分化：", "MSR-VTT 从 71.774 微降至 71.699（-0.075）；VideoUFO 从 70.567 骤降至 69.364（-1.202），说明增加第 6–7 条外库证据更易引入负作用。"),
        ("避免事后最优表述：", "两库均在 k=5 取得当前测试集最高均值，但这是事后观察现象，不可宣称 k=5 是预先确定的全局最优策略。"),
        ("补充指标趋势：", "BLEU-4 与 ROUGE-L 趋势一致；METEOR 在 k=1,3,5 略高于或持平原库（见附录 A5）。"),
    ], font_size=9.9, bullet_color=ORANGE, space_after=6, line_spacing=1.18)

    # Bottom left caption note
    add_rect(sl, 0.45, 6.18, 7.15, 0.80, fill=SLATE_100, border=SLATE_300, border_pt=0.8, rounded=True, radius=0.06)
    add_textbox(sl, 0.60, 6.24, 6.85, 0.68,
                "【显著性与量纲】test2690 上 k=7 跨库差 -2.335 的 2,000 次配对自助法 95% CI 为 [-3.470, -1.151]（p < 0.001）；"
                "语料级指标按惯例采用 ×100 标度，后续单案例采用官方样本级原始标度（×1）。",
                font_size=9.2, color=SLATE_700, line_spacing=1.20, margin=(0,0,0,0))

    set_notes(sl, """这张图给出 test2690 独立测试集上的整体结果。蓝色折线是 MSR-VTT，橙色折线是百万级 VideoUFO FULL。
可以看到三个关键现象：第一，在全部四个输入条数 k=1、3、5、7 下，VideoUFO 的平均 CIDEr 都低于 MSR-VTT，差距在 -0.40 到 -2.34 分之间。
第二，两个库在当前测试设置下都是在 k=5 取得最高分——这里我们严谨地说明，这是测试集上的事后观察，不将其宣传成预先选定的最优策略——但进入 k=7 后两库出现明显分化：MSR-VTT 几乎纹丝不动（仅降 0.075），而 VideoUFO 大幅下滑 1.20 分，跨库差距直接拉大到 -2.335。
这给我们一个重要线索：为什么多加两条 VideoUFO 检索字幕，性能就会掉得这么快？接下来先看样本级分布。""")

    # ==========================================================================
    # SLIDE 6: 所有视频都变差了吗？
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "二 · 样本分布", "所有视频都变差了吗？——2,690 条样本级分布诊断（k=5）",
               "超过半数视频输出完全一致，正负收益视频数量接近；平均分下降主要来自负尾样本单次损失幅度更大。",
               "Slide 6 / 26", section_color=BLUE)

    # Left: Real 2,690-sample Stacked Bar + Histogram Chart
    add_rect(sl, 0.45, 1.12, 7.65, 5.18, fill=WHITE, border=SLATE_300, border_pt=0.85, rounded=True, radius=0.04)
    sl.shapes.add_picture(str(chart_dir / "chart_s6_delta_dist.png"), Inches(0.55), Inches(1.20), width=Inches(7.45))

    # Right Top: Key Numbers Summary Card
    add_card(sl, 8.28, 1.12, 4.60, 2.74, title="k=5 样本级 ΔCIDEr 精确统计（N=2,690）",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=10.8, header_h=0.34)
    d5 = dist["delta_cider_k5"]
    s6_rows = [
        ["变好（Δ > 0）", ("629 条", GREEN, True), ("23.4%", GREEN, True)],
        ["无差异（Δ = 0）*", ("1,414 条", SLATE_700, True), ("52.6%", SLATE_700, True)],
        ["变差（Δ < 0）", ("647 条", RED, True), ("24.1%", RED, True)],
        ["均值 / 标准差", f"{d5['mean']:+.4f}", f"SD = {d5['std']:.4f}"],
        ["p5 / p50 / p95", f"{d5['p5']:+.3f} / 0.000", f"{d5['p95']:+.3f}"],
        ["极值 [最差, 最好]", (f"{d5['min']:+.3f}", RED, True), (f"{d5['max']:+.3f}", GREEN, True)],
    ]
    add_styled_table(sl, 8.40, 1.54, 4.36, 2.22,
                     ["统计维度", "数值", "占比 / 参照"],
                     s6_rows, col_widths=[1.72, 1.38, 1.26], font_size=9.4, header_size=9.5,
                     highlight_rows={0: GREEN_BG, 2: RED_BG})

    # Right Bottom: Core Diagnostic Insights
    add_card(sl, 8.28, 4.00, 4.60, 2.98, title="分布特征说明了什么？",
             header_fill=ORANGE, fill=WHITE, border=ORANGE_BD, title_size=11.0, accent_top=True)
    add_bullets(sl, 8.42, 4.46, 4.32, 2.42, [
        ("不是“全面变差”：", "629 条变好（23.4%）与 647 条变差（24.1%）数量几乎打平，仅差 18 条视频。"),
        ("超半数样本稳健不变：", "1,414 条（52.6%）ΔCIDEr 为 0，其中 1,413 条（52.5%）两库最终生成字幕逐字相同（另 1 条 video7382 不同词但双零分）。"),
        ("负尾部不对称拖累均分：", "p5 = -0.426 绝对值大于 p95 = +0.353，最差单样本跌 -3.23，是拉低语料均分的主因。"),
        ("k=7 时负向扩大：", "k=7 变差增至 779 条（29.0%），无差异降至 1,260 条（46.8%），负偏移加重。"),
    ], font_size=9.8, bullet_color=ORANGE, space_after=6, line_spacing=1.18)

    # Bottom left scale note
    add_rect(sl, 0.45, 6.42, 7.65, 0.56, fill=AMBER_BG, border=AMBER_BD, border_pt=0.9, rounded=True, radius=0.06)
    add_textbox(sl, 0.60, 6.47, 7.35, 0.46,
                "* 量纲提示：样本级 CIDEr 使用 pycocoevalcap 原始输出（均值 -0.0121 × 100 = -1.21 语料分），极端单样本可超过 3.0；"
                "变好与变差样本并存，因此必须同时检查两类真实案例。",
                font_size=9.1, color=AMBER_DK, bold=True, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))

    set_notes(sl, """很多时候看到均分下降，容易产生“是不是大部分视频都变差了”的错觉。我们把 2,690 条视频在 k=5 下的逐样本分数差画出来，事实恰恰相反：
超过一半的视频——准确说是 1,414 条，占 52.6%——两个库生成的分数完全相同，其中 1,413 条是连最终生成字幕都一字不差（只有 1 条 video7382 文字略异但两库得分恰好均为 0）。
而在发生变化的 1,276 条视频里，VideoUFO 变好的有 629 条（23.4%），变差的有 647 条（24.1%），胜负数量几乎持平！
那为什么整体均分还是低了 1.21 分呢？看下面的真实直方图就能直观明白：负向尾部的幅度和厚重程度高于正向尾部——比如 p5 是 -0.426，而 p95 只有 +0.353，最差单样本甚至跌了 -3.23。也就是说，核心矛盾在于少数严重失分案例以及部分温和下滑的累积，而非全盘劣化。""")

    # ==========================================================================
    # SLIDE 7: 如何选取真实案例（40 例抽样协议 + 8 例代表规则）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "三 · 抽样协议", "如何客观选取真实案例？——40 例结构化抽样与 8 例精讲规则",
               "全部案例按确定性规则在 test2690 上自动抽取且严格互斥，杜绝“为了支持某个结论而挑选案例”的樱桃采摘偏差。",
               "Slide 7 / 26", section_color=TEAL)

    # 4 Disjoint Sampling Group Cards (Top Row)
    groups = [
        ("① 下降最明显", "10 例", "按 k=5 ΔCIDEr 从小到大取前 10\n（Δ 区间：-3.23 至 -1.29）",
         "代表精讲（前 3）：\nvideo9141 · video9422 · video7711", RED, RED_BG, RED_BD),
        ("② 提升最明显", "10 例", "按 k=5 ΔCIDEr 从大到小取前 10\n（Δ 区间：+2.66 至 +1.05）",
         "代表精讲（前 3）：\nvideo7361 · video7846 · video9145", GREEN, GREEN_BG, GREEN_BD),
        ("③ 差异最小", "10 例", "在 |ΔCIDEr| 最小（=0）集合中\n按视频 ID 确定性取前 10",
         "代表精讲（前 2）：\nvideo7011 · video7012", BLUE, BLUE_BG, BLUE_BD),
        ("④ 固定随机抽样", "10 例", "从剩余 2,660 条中以固定种子\nseed=20261211 无放回抽 10",
         "用于验证非极端常态分布\n（完整 40 例清单见附录 A1–A2）", NAVY_MID, SLATE_100, SLATE_300),
    ]
    gw = 2.94; ggap = 0.22
    for idx, (gtit, gcnt, gdesc, grep, col, bg, bd) in enumerate(groups):
        gx = 0.45 + idx * (gw + ggap)
        add_card(sl, gx, 1.14, gw, 2.86, title=f"{gtit}（{gcnt}）", header_fill=col,
                 fill=bg, border=bd, title_size=11.0, header_h=0.36)
        add_textbox(sl, gx + 0.12, 1.60, gw - 0.24, 1.05, gdesc, font_size=10.2, color=SLATE_800,
                    line_spacing=1.24, margin=(0,0,0,0))
        add_rect(sl, gx + 0.12, 2.82, gw - 0.24, 1.04, fill=WHITE, border=bd, border_pt=0.8, rounded=True, radius=0.06)
        add_textbox(sl, gx + 0.18, 2.90, gw - 0.36, 0.88, grep, font_size=9.6, color=col, bold=True,
                    line_spacing=1.22, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))

    # Bottom Left: Evidence Verification Guarantees
    add_card(sl, 0.45, 4.22, 6.20, 2.74, title="每条案例均绑定可核验的完整证据链",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=11.2, accent_top=True)
    add_bullets(sl, 0.60, 4.68, 5.90, 2.20, [
        ("严格互斥无重叠：", "4 组 × 10 例 = 40 条完全不同视频，零重复，全部记录在 ALL_CASES.json / ALL_CASES.csv。"),
        ("真实视频关键帧：", "每条视频等距抽取 4 张真实原视频帧（t≈10%, 35%, 60%, 85%），共 160 张 JPG 均通过 SHA-256 校验。"),
        ("真实重排序输入：", "展示的是经原论文重排序后真正喂给 EVCap 的 Top-5 英文原句，而非原始 Top-20 粗排列表。"),
    ], font_size=10.3, bullet_color=NAVY, space_after=7, line_spacing=1.20)

    # Bottom Right: Scientific Boundary Warning
    add_card(sl, 6.88, 4.22, 6.00, 2.74, title="重要方法论声明：典型案例能证明什么、不能证明什么？",
             header_fill=AMBER_DK, fill=AMBER_BG, border=AMBER_BD, title_size=11.2, accent_top=True)
    add_bullets(sl, 7.04, 4.68, 5.68, 2.20, [
        ("用于“看清现象机制”，不可推算全集比例：", "接下来精讲的 8 个案例包含极端正负样本，目的是直观展现不同作用模式，绝不能用 8 例的占比去估计全集 2,690 条视频中各类错误的真实频率。"),
        ("全集结论仍以 2,690 条统计为准：", "所有整体趋势将在第 20–23 页结合全测试集定量统计相互印证。"),
        ("客观对称呈现：", "既看 VideoUFO 失分案例，也看 VideoUFO 显著得分与无差异案例，不带预设倾向。"),
    ], font_size=10.2, color=SLATE_900, bullet_color=AMBER_DK, space_after=7, line_spacing=1.20)

    set_notes(sl, """为了让案例检查客观可复现，我们在 test2690 上执行了严格互斥的四层确定性抽样：
下降最明显的 10 条、提升最明显的 10 条、差异最小的 10 条，以及用固定随机种子从其余 2,660 条中抽取的 10 条，总共 40 条零重复案例，并给每条视频等距提取了 4 张真实视频关键帧。
主汇报里我们按确定性规则挑选 8 个代表案例详细展开：3 个最大负收益案例、3 个最大正收益案例和 2 个完全无差异案例。
这里特别向姜老师说明一个科学原则：典型极端案例是用来把现象机制看清楚的，不能拿极端案例里的现象去估算全数据集里“语义错误占比多少”。全集规律我们会在案例之后用 2,690 条统计数据来校验。下面先看第一个也是分差最大的案例。""")

    # ==========================================================================
    # SLIDES 8–9: 案例一 爬墙机器人 video9141
    # ==========================================================================
    _build_case_evidence_slide(
        prs, 8, cases["video9141"], kf_dir,
        section_label="四 · 负收益案例 1/3", section_color=RED,
        title="案例一（上）：爬墙机器人 video9141 — 真实画面与 Top-5 检索证据",
        subtitle="MSR-VTT 前四条竟是明显无关的选秀节目，仅第五条含 robot；VideoUFO 全是科技/电脑场景，但具体装置并不匹配。",
        msr_hl=[("robot", GREEN), ("the voice", SLATE_500)],
        vufo_hl=[("robotic arm", RED), ("computer", RED), ("laboratory", RED), ("screens", ORANGE_DK), ("medical images", RED)],
        note_text="""先看第一个也是全测试集分差最大的案例：video9141。上方 4 张是原视频真实抽帧，展示的是一名男子拿着一台能够爬树、爬杆的小型爬墙机器人进行讲解。
看下方两库实际送进模型的 Top-5 英文原句，非常有意思：
左边蓝框 MSR-VTT，前四条居然全是电视选秀节目《美国好声音》，和机器人风马牛不相及，直到第五条才出现一句 "the robot playing musing" 提到了 robot。
右边橙框 VideoUFO，看起来科技感强得多——电脑、多屏医学影像、数据屏幕，尤其是第三条："A robotic arm is being controlled by a computer in a laboratory."（实验室里由电脑控制的机械臂）。注意看，视频里并不是实验室机械臂，但主题非常贴近科技装置。下面看模型最终生成了什么。"""
    )

    _build_case_analysis_slide(
        prs, 9, cases["video9141"],
        section_label="四 · 负收益案例 1/3", section_color=RED,
        title="案例一（下）：video9141 — 最终生成对比与“部分相关误导”分析",
        subtitle="VideoUFO 生成句几乎完整沿用了第 3 条检索证据，导致样本 CIDEr 从 3.2275 跌至接近 0（Δ = -3.2275）。",
        msr_gen_hl=[("robot", GREEN)],
        vufo_gen_hl=[("robotic arm", RED), ("computer", RED), ("laboratory", RED)],
        mid_banner_text="核心对照：VideoUFO 最终输出 “a robotic arm is being controlled by a computer in a laboratory” 与其第 3 条检索证据高度一致！",
        mid_banner_bg=RED_BG, mid_banner_bd=RED_BD, mid_banner_fg=RED_DK,
        bottom_cards=[
            {
                "title": "① 为什么 MSR-VTT 没被选秀节目带偏？",
                "accent": BLUE,
                "bullets": [
                    ("明显不相关易于视觉过滤：", "《美国好声音》与画面中手持机械装置反差极大，模型并未采纳前四条选秀文本。"),
                    ("第五条精准提供核心锚词：", "仅凭 R5 中的 robot 与自身视觉识别（男子讲解），即生成与 GT 高度吻合的句子（CIDEr 3.2275）。"),
                ],
            },
            {
                "title": "② 为什么 VideoUFO 反而失分最重？",
                "accent": ORANGE,
                "bullets": [
                    ("“部分相关”具更强迷惑性：", "VideoUFO 命中了科技/机械大主题（robotic arm / computer / laboratory），却把爬树机器人错位为实验室机械臂。"),
                    ("高风险候选整句注入：", "第 3 条结构完整、语义流畅，在整句直接拼接模式下被模型大段吸收，导致参考 n-gram 匹配几乎归零。"),
                ],
            },
            {
                "title": "③ 审慎的科学边界说明",
                "accent": NAVY_MID,
                "bullets": [
                    ("重要启示：", "部分相关但具体装置/场景错位的检索证据，可能比明显风马牛不相及的噪音更值得警惕。"),
                    ("严守非因果边界：", "当前展示的是检索内容与最终生成高度重合的个案观察，尚无受控反事实消融，不能将其直接宣称为已证明的内部因果机制。"),
                ],
            },
        ],
        note_text="""来看 video9141 的最终生成结果。MSR-VTT 生成的是 "a man is talking about a robot"，与 20 条人工参考字幕高度吻合，样本级 CIDEr 高达 3.2275。
反观 VideoUFO，生成的竟然是 "a robotic arm is being controlled by a computer in a laboratory"——几乎一字不差地照搬了刚才右边第 3 条检索字幕，样本 CIDEr 直接跌到接近 0（3×10⁻⁶），单条分差高达 -3.2275！
这里有一个非常值得思考的现象：MSR-VTT 的前 4 条虽然彻底无关，但正因为它们和画面反差太大，模型反而容易凭视觉把它们过滤掉，只吸收了第 5 条里的 robot；而 VideoUFO 找来的都是“科技、电脑、机械臂、实验室”这类看似相关、句式又极其完整的句子，结果具体装置和场景与原视频错位，反而产生强烈误导。当然我们严谨地说明：这目前是个案层面的现象观察，还不能直接宣称为已证明的因果机制，但为我们后续做细粒度过滤提供了极强直觉。"""
    )

    # ==========================================================================
    # SLIDES 10–11: 案例二 奥巴马演讲 video9422
    # ==========================================================================
    _build_case_evidence_slide(
        prs, 10, cases["video9422"], kf_dir,
        section_label="四 · 负收益案例 2/3", section_color=RED,
        title="案例二（上）：奥巴马演讲 video9422 — 真实画面与 Top-5 检索证据",
        subtitle="MSR-VTT 五条全部精准锁定 Obama；VideoUFO 虽命中“演讲”大场景，但人物实体高度混杂。",
        msr_hl=[("president obama", GREEN), ("obama", GREEN), ("speech", GREEN)],
        vufo_hl=[("barack obama", GREEN), ("vladimir putin", RED), ("mark zuckerberg", RED),
                 ("graduation ceremony", ORANGE_DK), ("computer screen", RED), ("speech", GREEN)],
        note_text="""接着看第二个大幅下降的案例：video9422，画面非常清楚，是美国前总统奥巴马在户外发表演讲，官方参考字幕中绝大多数都直接点名 Barack Obama。
对比下方两个库的实际 Top-5：
左边 MSR-VTT 五条全部聚焦在 Obama 身上——"president obama gives a speech"、"talking on dias"、"iran deal" 等，人物实体非常纯粹。
右边 VideoUFO 也捕捉到了“演讲”这个大场景，第 2 条里甚至包含了 "barack obama"，但其余几条混入了完全不同的人物与场合：第 1 条是泛化的 "speaker" 与 "graduation ceremony"（毕业典礼），第 3 条是无关的电脑感谢页，第 4 条变成了俄罗斯总统普京（Vladimir Putin），第 5 条又变成了扎克伯格（Mark Zuckerberg）。下面看这种多主体混杂带来了什么后果。"""
    )

    _build_case_analysis_slide(
        prs, 11, cases["video9422"],
        section_label="四 · 负收益案例 2/3", section_color=RED,
        title="案例二（下）：video9422 — 主体混杂、实体退化与事实性区分",
        subtitle="VideoUFO 未必产生事实错误，但丢失具体人名 Obama、转向笼统头衔，导致样本 CIDEr 从 2.6331 降至 0.6615。",
        msr_gen_hl=[("president obama", GREEN), ("speech", GREEN)],
        vufo_gen_hl=[("the president of the united states", ORANGE_DK), ("speech", GREEN)],
        mid_banner_text="跨 k 演化线索：VideoUFO 在 k=1 仍生成 “president obama is giving a speech”(2.6331)；到 k=5 混入 Putin/Zuckerberg 后退化为 “the president of the united states”(0.6615)！",
        mid_banner_bg=AMBER_BG, mid_banner_bd=AMBER_BD, mid_banner_fg=AMBER_DK,
        bottom_cards=[
            {
                "title": "① 开放域大库的多实体竞争",
                "accent": ORANGE,
                "bullets": [
                    ("主题对、主体散：", "VideoUFO 百万库中“政要/名人演讲”片段极多，检索召回了 Obama、Putin、Zuckerberg、Netanyahu（R6）等众多同场景不同人物。"),
                    ("同质句式稀释特指实体：", "R4 的 “The president of russia...” 句式结构与 R1/R5 的泛化场合相互竞争，削弱了具体人名信号。"),
                ],
            },
            {
                "title": "② 关键区分：笼统描述 ≠ 事实错误",
                "accent": BLUE,
                "bullets": [
                    ("语义上并未说错：", "“the president of the united states is giving a speech” 描述奥巴马演讲，从事实角度并不错误。"),
                    ("为何 CIDEr 暴跌 -1.97？", "官方参考字幕高频直接出现 “obama / barack obama”，失去人名特指后高权重 n-gram 匹配大幅下降。"),
                ],
            },
            {
                "title": "③ 对评估与建模的双重启示",
                "accent": NAVY_MID,
                "bullets": [
                    ("建模启示：", "当大库检索出多名相似场景下的不同名人时，需要识别并压制与当前查询人物不符的实体干扰。"),
                    ("评估启示：", "高幅度的 CIDEr 下降并不自动等同于模型“产生幻觉”——它可能反映的是实体描述粒度变粗。"),
                ],
            },
        ],
        note_text="""来看 video9422 的生成结果，非常具有启发性：
MSR-VTT 生成 "president obama is giving a speech"（2.6331），而 VideoUFO 在 k=5 下生成的是 "the president of the united states is giving a speech"（0.6615），整整低了 1.97 分。
注意一个很有力的对照细节：当只给 1 条 VideoUFO 证据（k=1）时，模型生成的还是 "president obama is giving a speech"，分数同样是 2.6331；直到增加到 k=5 混入普京、扎克伯格等不同人物后，输出才退化为更保守、更笼统的头衔 "the president of the united states"。
但我们必须客观指出：说“美国总统正在演讲”其实并不存在事实错误！分数大跌是因为参考字幕普遍直接点名 Obama，描述变笼统导致 n-gram 重合急剧下降。这已经提醒我们，不能把 CIDEr 跌分简单等同于幻觉。接下来的第三个案例会把这一点推得更彻底。"""
    )

    # ==========================================================================
    # SLIDES 12–13: 案例三 排球比赛 video7711（重要转折点！）
    # ==========================================================================
    _build_case_evidence_slide(
        prs, 12, cases["video7711"], kf_dir,
        section_label="四 · 核心转折案例 3/3", section_color=AMBER_DK,
        title="案例三（上）：排球比赛 video7711 — 真实画面与 Top-5 检索证据",
        subtitle="两库均准确命中排球比赛主题，但 MSR-VTT 以简洁主动句为主，VideoUFO 频繁夹杂屏幕、图片与广告等载体词。",
        msr_hl=[("playing volleyball", GREEN), ("play volleyball", GREEN), ("people", GREEN), ("women", GREEN)],
        vufo_hl=[("volleyball game", ORANGE_DK), ("television screen", RED), ("tv screen", RED),
                 ("picture", RED), ("advertisement", RED), ("subscribe", RED)],
        note_text="""第三个负收益案例 video7711 是今天汇报的一个重要转折点。画面是室内奥运排球比赛。
先看两个库的检索结果：两边其实全都 100% 命中了排球主题！但仔细读措辞风格，差异扑面而来：
左边 MSR-VTT 五条全部是非常简短、MSR-VTT 原生标注风格的主动动词句："a woman plays volleyball"、"people playing volleyball"、"women are playing volleyball"，总长度只有 19 个词。
右边 VideoUFO 总长 49 个词，一方面反复把动作名词化为 "volleyball game"，另一方面前五条全部带有互联网视频特有的“载体/平台包装词”——"television screen"、"tv screen"、"picture of... subscribe"、"advertisement for a volleyball game"。看看这种表达风格差异对最终字幕造成了什么影响。"""
    )

    _build_case_analysis_slide(
        prs, 13, cases["video7711"],
        section_label="四 · 核心转折案例 3/3", section_color=AMBER_DK,
        title="案例三（下）：video7711 — 转折点：语义准确，仅因风格偏离低分",
        subtitle="两条生成字幕的核心语义几乎等价，但 CIDEr 却相差 1.9030——不能将此类失分简单归类为 VideoUFO 产生幻觉！",
        msr_gen_hl=[("people", GREEN), ("playing volleyball", GREEN)],
        vufo_gen_hl=[("volleyball game", ORANGE_DK), ("being played", ORANGE_DK)],
        mid_banner_text="关键转折结论：3.0763 vs 1.1733 的巨大分差几乎完全来自“主动人物句”与“被动事件句”的表达风格差异，而非内容看错！",
        mid_banner_bg=TEAL_BG, mid_banner_bd=TEAL_BD, mid_banner_fg=TEAL,
        bottom_cards=[
            {
                "title": "必须严格区分四类不同现象",
                "accent": TEAL,
                "bullets": [
                    ("① 实际语义错误：", "如 video9141 将爬树机器人错为实验室机械臂，确偏离视频事实。"),
                    ("② 描述粒度变化：", "如 video9422 丢掉具体人名 Obama 改说美国总统，语义属实但信息变粗。"),
                    ("③ 表达方式/语态差异：", "如本例 “people are playing volleyball” vs “a volleyball game is being played”，完全属实！"),
                    ("④ 参考字幕匹配指标下降：", "CIDEr 高度奖励与人工参考一致的常用 n-gram，会同时惩罚以上所有差异。"),
                ],
            },
            {
                "title": "为何 VideoUFO 容易诱导风格迁移？",
                "accent": ORANGE,
                "bullets": [
                    ("语料标注分布不同：", "VideoUFO 由现代长描述/网络视频标注构成，偏好 “A volleyball game is being played / tv screen” 等客观旁白体。"),
                    ("跨库同主题迁移：", "即便模型过滤掉了 “tv screen / advertisement” 等载体词，仍吸收了 “volleyball game + 被动语态” 模板（且从 k=1 到 k=7 均稳定如此）。"),
                    ("核心警示：", "仅凭 CIDEr 下降就下结论“VideoUFO 质量差、到处产生幻觉”，在科学上是站不住脚的！"),
                ],
            },
        ],
        note_text="""请姜老师特别留意这一页，它是我们整场汇报的核心转折点。
MSR-VTT 生成 "people are playing volleyball"，得分 3.0763；VideoUFO 生成 "a volleyball game is being played"，得分 1.1733，整整低了 1.90 分——这个跌幅甚至排进了全测试集前 3 差！
但只要我们用人眼读一下这两句话，就会立刻发现：两句话的核心语义几乎完全等价，VideoUFO 根本没有看错视频，也没有产生任何幻觉！它只是受 VideoUFO 检索文本中反复出现的 "volleyball game" 影响，把 MSR-VTT 偏好的主动句改写成了被动句。
因此，如果只看 CIDEr 总分，我们很容易把完全不同性质的问题混为一谈。实际上，评分下降至少包含四个需要严格区分的层面：真正的语义错误（如案例一）、实体粒度变粗（如案例二）、纯表达风格与语态偏移（如案例三），以及参考字幕 n-gram 指标本身的敏感性。看清这一点后，我们再来看看 VideoUFO 表现明显更好的正收益案例。"""
    )

    # ==========================================================================
    # SLIDES 14–15: 案例四 女子抚摸骆驼 video7361
    # ==========================================================================
    _build_case_evidence_slide(
        prs, 14, cases["video7361"], kf_dir,
        section_label="五 · 正收益案例 1/3", section_color=GREEN,
        title="案例四（上）：女子抚摸骆驼 video7361 — 真实画面与 Top-5 检索证据",
        subtitle="MSR-VTT Top-5 出现袋鼠与羊驼等误导动物；VideoUFO 百万库五条全部精准命中 camel！",
        msr_hl=[("kangaroo", RED), ("llama", RED), ("llamas", RED), ("petting", GREEN)],
        vufo_hl=[("camel", GREEN), ("petting", GREEN), ("woman", GREEN), ("screen shot", SLATE_500), ("caption", SLATE_500)],
        note_text="""接下来看三个 VideoUFO 明显优于 MSR-VTT 的真实案例，用来说明为什么我们不能简单否定百万级外部库。
首先是案例四 video7361：画面是一名红发女子在户外沙地抚摸一只骆驼。
看左边 MSR-VTT 的 Top-5：原库里关于骆驼的近邻非常稀缺，结果重排序前五条排上来的是袋鼠（kangaroo）、笼统的动物（animal），以及两条直接提到“抚摸羊驼（petting a llama / petting llamas）”的句子。
再看右边百万级 VideoUFO：因为库容量大了上百倍，对长尾动物的覆盖明显更强——Top-5 五条全部命中了 "camel"，其中第 2 条 "A woman in a blue shirt petting a camel." 甚至连主体、动作和动物实体全部对上了！"""
    )

    _build_case_analysis_slide(
        prs, 15, cases["video7361"],
        section_label="五 · 正收益案例 1/3", section_color=GREEN,
        title="案例四（下）：video7361 — 百万库的真实实体补全价值与 k=7 恢复现象",
        subtitle="VideoUFO 借精准实体检索大胜 +1.8894；当 MSR-VTT 扩至 k=7 终于命中 camel 后，差距立刻收窄至 +0.1341。",
        msr_gen_hl=[("llama", RED), ("petting", GREEN)],
        vufo_gen_hl=[("camel", GREEN), ("petting", GREEN)],
        mid_banner_text="直接印证大库长尾价值：MSR-VTT 在 k=5 被 R4/R5 的 “llama” 误导；直到 rank-7 才出现 “camel”，分数才恢复至 2.1393！",
        mid_banner_bg=GREEN_BG, mid_banner_bd=GREEN_BD, mid_banner_fg=GREEN,
        bottom_cards=[
            {
                "title": "① VideoUFO 的正向实体补全能力",
                "accent": GREEN,
                "bullets": [
                    ("原库稀缺，大库富集：", "在骆驼等原库覆盖较少的细粒度实体上，百万级 VideoUFO 能够稳定召回多条包含正确核心实体的候选句。"),
                    ("全集证据呼应：", "在 2,690 条测试视频中，有 2,227 条的 VideoUFO Top-5 提供了 MSR-VTT 未覆盖的官方参考词（均值 2.23 词/条），且 933 条最终字幕实际采用了其中至少 1 词（41.9%）。"),
                ],
            },
            {
                "title": "② k=5 → k=7 跨预算动态印证",
                "accent": BLUE,
                "bullets": [
                    ("MSR-VTT k=5 (0.3840)：", "R4/R5 出现 llama/llamas，生成 “a woman is petting a llama”。"),
                    ("MSR-VTT k=7（2.1393）：", "第 7 条终于引入 “the desert animal is a miniature of the camel very cute” → 输出立刻修正为 “a girl is petting a camel”，两库差距从 +1.8894 骤缩至 +0.1341！"),
                ],
            },
            {
                "title": "③ 对研究方向的核心含义",
                "accent": NAVY_MID,
                "bullets": [
                    ("绝不应退回小库：", "这个案例清晰说明，百万级外部库确实拥有小库缺乏的宝贵长尾实体知识。"),
                    ("真正挑战在于“去噪留真”：", "VideoUFO R4/R5 里也夹杂 “screen shot / blue background / caption on it” 等无关修饰，但核心实体 “camel” 极有价值——如何只留实体、滤除噪音才是核心课题。"),
                ],
            },
        ],
        note_text="""看 video7361 的生成对比：MSR-VTT 受第 4、5 条羊驼句子影响，把骆驼错说成了 "a woman is petting a llama"（0.3840）；而 VideoUFO 精准生成 "a woman is petting a camel"（2.2734），单条高出 +1.89 分！
更有意思的是 k=7 的对照验证：在 MSR-VTT 里，直到重排序第 7 条才终于出现一条带 "camel" 的句子，于是 k=7 时 MSR-VTT 的生成立刻修正回 "a girl is petting a camel"（2.1393），两库分差从 +1.89 一下子缩到 +0.13。
这非常有说服力地说明两点：第一，百万级 VideoUFO 确实能在原库薄弱的长尾实体上提供真正有价值的新知识——全集里有 2,227 条视频，VideoUFO 提供了原库没检到的参考词；第二，因此我们不应该把故事讲成“新库质量差、换回 MSR-VTT”，而应该思考如何保留新库的有效实体、同时过滤掉它夹带的冗余修饰语。"""
    )
