"""V3.0 Main Slides Part 2 (Slides 13-23 out of 23 Main Slides):
- S13-S17: Preserves spotless V2.5 full-dataset statistics & unified explanation framework (updated page denominator / 23)
- S18: Compressed 1-page Stage-1 QFES Exploration Summary (archiving V2.5 full QFES charts & case verification to Appendix A13-A14 + hidden B6/B7)
- S19: NEW Slide 1 — Five Nested Scaling Chains Replication (test2690, k=5, A-E + A/B/C Bootstrap 95% CI)
- S20: NEW Slide 2 — P8A Set Complementarity Real Experiment (VideoUFO FULL k=5 +1.2036, k=7 +1.5277) + Labeled Schematic + Exploratory Caveat
- S21: NEW Slide 3 — Scale-QDPP Quality-Weighted Set Selection Architecture, 3 Core Designs, Simplified Objective & GPU-Pending Notice
- S22: NEW Slide 4 — Real-Generation Feedback Retrieval Learning Pipeline, Labeled Slate Preference Schematic & V4.2/Scale-QDPP Unity
- S23: Rewritten Dual-Column Final Summary & Next-Step Advisor Discussion ("向老师请教").
"""

from __future__ import annotations

from pptx.util import Inches
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

from ppt_helpers_v2 import (
    NAVY, NAVY_MID, BLUE, BLUE_DARK, BLUE_TINT,
    ORANGE, ORANGE_DK, ORANGE_TN,
    GREEN, GREEN_TN, RED, RED_DK, RED_TN,
    TEAL, TEAL_TN, AMBER_DK, AMBER_TN,
    WHITE, GRAY_BG, SLATE_900, SLATE_800, SLATE_700, SLATE_600,
    SLATE_500, SLATE_300, SLATE_200, FONT_EN,
    set_notes, add_flat_rect, add_line_bar, add_accent_panel,
    add_top_accent_zone, add_arrow, add_textbox, add_bullets,
    add_chrome_v21 as add_chrome, add_clean_table,
)
from v30_speech_and_notes import format_v30_speaker_notes

TOTAL_MAIN = 23


def build_v30_main_part2(prs, data):
    chart_dir = data["chart_dir"]
    chart_v30_dir = data["chart_v30_dir"]
    bundle = data["bundle"]
    v30 = data["v30_data"]
    script_by_num = {e["slide_num"]: e for e in data["script_entries"]}

    def _title(n):
        return script_by_num[n]["title"]

    def _notes(n):
        return format_v30_speaker_notes(script_by_num[n])

    # ==========================================================================
    # SLIDE 13: 全量统计（一）证据长度（保留 V2.5）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "四 · 全量统计 1/4", _title(13), f"13 / {TOTAL_MAIN}", kicker_color=ORANGE)
    sl.shapes.add_picture(str(chart_dir / "v2_chart_s13_evidence_length.png"), Inches(0.42), Inches(1.12), width=Inches(7.62))

    add_top_accent_zone(sl, 8.24, 1.16, 4.59, 5.78, accent_color=ORANGE)
    add_textbox(sl, 8.24, 1.30, 4.59, 0.40, "文字预算不对等背后的研究意义", font_size=18.2, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 8.24, 1.80, 4.59, 3.60, [
        ("同样条数，字数多出近六成：", "k=5 时 MSR-VTT 平均 33.84 词，VideoUFO 达 53.38 词（+57.7%）；k=7 达 49.88 vs 77.94 词（+56.3%）。"),
        ("开放域长句打包了多类成分：", "结合前文案例，长描述往往在同一句话里同时塞进主体、动作、背景环境（laboratory）与屏幕载体（tv screen / caption）。"),
        ("仅靠固定 k 管不住文字负载：", "相同的检索条数不代表相同的文字预算，需要兼顾上下文代价与候选集合质量。"),
    ], font_size=15.2, bullet_color=ORANGE, space_after=10, line_spacing=1.22)

    add_accent_panel(sl, 8.24, 5.52, 4.59, 1.18, accent_color=TEAL, tint=TEAL_TN, left_bar=0.07)
    add_textbox(sl, 8.42, 5.60, 4.30, 1.02,
                "直接衔接后续方法演进：\n阶段性句内筛选总结（S18）与自适应知识数量控制（S21）。",
                font_size=14.6, color=NAVY, bold=True, line_spacing=1.22, margin=(0, 0, 0, 0))
    add_textbox(sl, 8.24, 6.76, 4.59, 0.24,
                "注：真实 Vicuna Token 预算实测与估算口径详列于附录 A9。",
                font_size=10.8, color=SLATE_500, margin=(0, 0, 0, 0))
    set_notes(sl, _notes(13))

    # ==========================================================================
    # SLIDE 14: 全量统计（二）双向互补性（保留 V2.5）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "四 · 全量统计 2/4", _title(14), f"14 / {TOTAL_MAIN}", kicker_color=GREEN)
    sl.shapes.add_picture(str(chart_dir / "v2_chart_s14_complementarity.png"), Inches(0.42), Inches(1.12), width=Inches(7.62))

    add_top_accent_zone(sl, 8.24, 1.16, 4.59, 5.78, accent_color=GREEN)
    add_textbox(sl, 8.24, 1.30, 4.59, 0.40, "两个数据库如何形成互补？", font_size=18.5, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 8.24, 1.80, 4.59, 3.68, [
        ("双向提供独有参考词（k=5）：", "VideoUFO 在 2,227 条视频上补出原库缺席词，MSR-VTT 在 2,364 条上补出对方缺席词；子集内最终字幕出现比例达 41.9% 与 37.6%。"),
        ("优势来源各不相同：", "大库擅长长尾实体覆盖（如骆驼案全中 camel）；原库胜在域内简洁表达，参考词精确率更高（0.367 vs 0.277）且句间冗余更低（0.222 vs 0.291）。"),
    ], font_size=15.4, bullet_color=GREEN, space_after=11, line_spacing=1.22)

    add_accent_panel(sl, 8.24, 5.56, 4.59, 1.36, accent_color=BLUE, tint=BLUE_TINT, left_bar=0.07)
    add_textbox(sl, 8.42, 5.64, 4.30, 0.32, "重要线索：大库句间冗余更高（0.291 vs 0.222）", font_size=14.6, color=BLUE_DARK, bold=True, margin=(0, 0, 0, 0))
    add_textbox(sl, 8.42, 5.98, 4.30, 0.88,
                "大库既拥有大量新增实体词，又存在更高句间重复——如何保留独有新增知识、抑制重复噪声，成为后续扩库研究的核心。",
                font_size=14.2, color=SLATE_900, line_spacing=1.20, margin=(0, 0, 0, 0))
    set_notes(sl, _notes(14))

    # ==========================================================================
    # SLIDE 15: 全量统计（三）最终生成字幕变化（保留 V2.5）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "四 · 全量统计 3/4", _title(15), f"15 / {TOTAL_MAIN}", kicker_color=ORANGE)
    sl.shapes.add_picture(str(chart_dir / "v2_chart_s15_gen_shift.png"), Inches(0.84), Inches(1.04), width=Inches(11.65))

    add_top_accent_zone(sl, 0.50, 4.74, 5.95, 2.24, accent_color=ORANGE)
    add_textbox(sl, 0.50, 4.86, 5.95, 0.36, "全集随 k 增大的输出变化趋势", font_size=17.8, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 0.50, 5.28, 5.95, 1.62, [
        ("输出明显拉长：", "VideoUFO 生成句长从 k=5 的 7.93 词增至 k=7 的 8.34 词（MSR-VTT 稳在 ~7.3 词），参考词精确率同步偏低。"),
        ("证据重合参考外词攀升：", "k=5 为 13.6% vs 7.8%，k=7 拉大至 17.5% vs 10.3%，与 k=5→7 评分下滑高度呼应。"),
    ], font_size=15.2, bullet_color=ORANGE, space_after=7, line_spacing=1.18)

    add_top_accent_zone(sl, 6.88, 4.74, 5.95, 2.24, accent_color=TEAL, tint=TEAL_TN)
    add_textbox(sl, 7.04, 4.84, 5.65, 0.34, "结合案例理解：多出来的词是什么？", font_size=17.4, color=TEAL, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 7.04, 5.24, 5.65, 1.66, [
        ("并非单一成分，而是四类并存：", "包括合理细节、无关背景修饰（颜料罐 purple）、错位实体（机器人 robotic arm）及表达迁移（排球 game is being played）。"),
        ("外部文本牵引增强：", "随 k 增大，模型承受的外部词面压力上升，单纯堆叠更多检索句难以稳定提分。"),
    ], font_size=14.3, bullet_color=TEAL, space_after=6, line_spacing=1.16)
    set_notes(sl, _notes(15))

    # ==========================================================================
    # SLIDE 16: 全量统计（四）相关性分析（保留 V2.5）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "四 · 全量统计 4/4", _title(16), f"16 / {TOTAL_MAIN}", kicker_color=ORANGE)
    sl.shapes.add_picture(str(chart_dir / "v2_chart_s16_spearman.png"), Inches(0.38), Inches(1.12), width=Inches(7.45))

    add_top_accent_zone(sl, 7.96, 1.12, 4.87, 5.84, accent_color=NAVY)
    layers = [
        ("① 简单检索特征的预测力很弱", ORANGE_DK, ORANGE_TN,
         "证据词数差 (-0.041)、句间重叠差 (+0.039) 与证据参考词精确率差 (+0.081) 相关性均极弱，说明单靠长度或词面覆盖难以预测换库后的单条涨跌。"),
        ("② 检索到生成之间存在选择与转化", BLUE_DARK, BLUE_TINT,
         "检索端参考词精确率差仅 +0.081，而生成端跃升至 +0.441——提示研究不能只停留在静态检索分数，还要直接对齐最终字幕生成效用。"),
        ("③ 区分“单库内部”与“跨库差值”", TEAL, TEAL_TN,
         "单库内检索召回与 CIDEr 相关性达 0.418 / 0.371（哪些视频更容易描述）；跨库召回差与分差仅 +0.059（同一视频换证据是否跟着变好）。"),
    ]
    yl = 1.24
    for lt, lc, lbg, ltxt in layers:
        add_accent_panel(sl, 7.96, yl, 4.87, 1.46, accent_color=lc, tint=lbg, left_bar=0.06)
        add_textbox(sl, 8.12, yl + 0.05, 4.62, 0.30, lt, font_size=14.6, color=lc, bold=True, margin=(0, 0, 0, 0))
        add_textbox(sl, 8.12, yl + 0.36, 4.62, 1.06, ltxt, font_size=13.2, color=SLATE_900, line_spacing=1.18, margin=(0, 0, 0, 0))
        yl += 1.56

    add_flat_rect(sl, 7.96, 5.92, 4.87, 0.72, fill=GRAY_BG, border=SLATE_300, border_pt=0.7, rounded=True, radius=0.05)
    add_textbox(sl, 8.08, 5.96, 4.64, 0.64,
                "引出深层问题：检索端特征与生成端收益并不线性一致——后续检索优化需引入真实生成效用反馈。",
                font_size=13.0, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.16, margin=(0, 0, 0, 0))
    add_textbox(sl, 7.96, 6.72, 4.87, 0.24,
                "注：生成端指标与 CIDEr 共用生成与参考字幕，此处相关性仅用于现象诊断。",
                font_size=10.0, color=SLATE_500, margin=(0, 0, 0, 0))
    set_notes(sl, _notes(16))

    # ==========================================================================
    # SLIDE 17: 统一科研解释框架（保留 V2.5，底部收束平滑衔接 V3.0）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "五 · 统一解释框架", _title(17), f"17 / {TOTAL_MAIN}", kicker_color=NAVY)
    add_textbox(sl, 0.50, 1.06, 12.33, 0.34,
                "将全量统计与典型案例串联为一套传导链条，解释“换用百万级开放域大库后表现为何明显分化”：",
                font_size=15.5, color=SLATE_700, margin=(0, 0, 0, 0))

    stages = [
        ("① 检索库变化", NAVY, WHITE, NAVY, "6.5K 域内小库\n↓ 切换至\n109 万开放域大库", "受控对照前提：\n同一视频、同一冻结 EVCap，仅替换文本检索库。"),
        ("② 证据特征变化", ORANGE, ORANGE_TN, ORANGE_DK, "输入长度 +58%\n长尾实体增多\n冗余升至 0.291", "全量统计支撑：\nk=5 达 53.4 vs 33.8 词；2,227 条补出独有词，冗余显著升高。"),
        ("③ 模型选择与整合", BLUE, BLUE_TINT, BLUE_DARK, "检索文本与视觉特征、\n语言先验动态交互\n选择性吸收或忽略", "案例与相关性支撑：\n检索→生成精度差落差（0.081→0.441）；折纸剑与沙袋显示视觉交互。"),
        ("④ 四类传递效应", TEAL, TEAL_TN, TEAL, "• 信息互补（骆驼）\n• 信息污染（机器人）\n• 信息稀释（奥巴马）\n• 表达迁移（排球）", "机制工作假设：\n不同视频上正负效应并存，且随 k 增加风险累积。"),
        ("⑤ 最终字幕表现", RED, RED_TN, RED_DK, "52.6% 无差异\n23.4% 升 vs 24.1% 降\n负尾更重、k=5→7 分叉", "宏观结果呼应：\nk=7 差距扩至 -2.34；证据重合参考外词升至 17.5%。"),
    ]
    bw = 2.22; gap_x = 0.308
    for i, (st_title, st_col, st_bg, st_fg, st_body, st_ev) in enumerate(stages):
        bx = 0.50 + i * (bw + gap_x)
        add_flat_rect(sl, bx, 1.52, bw, 2.38, fill=st_bg, border=st_col, border_pt=1.5, rounded=True, radius=0.06)
        add_flat_rect(sl, bx, 1.52, bw, 0.44, fill=st_col, border=None, border_pt=0)
        add_textbox(sl, bx + 0.06, 1.55, bw - 0.12, 0.38, st_title, font_size=14.2, color=WHITE,
                    bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
        add_textbox(sl, bx + 0.08, 2.02, bw - 0.16, 1.80, st_body, font_size=13.5, color=SLATE_900,
                    bold=True, align=PP_ALIGN.LEFT if "•" in st_body else PP_ALIGN.CENTER,
                    valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22, margin=(0, 0, 0, 0))
        if i < len(stages) - 1:
            add_arrow(sl, bx + bw + 0.04, 2.58, 0.22, 0.24, "right", NAVY_MID)
        add_top_accent_zone(sl, bx, 4.06, bw, 1.72, accent_color=st_col, tint=GRAY_BG)
        add_textbox(sl, bx + 0.08, 4.16, bw - 0.16, 1.54, st_ev, font_size=12.6, color=SLATE_800,
                    line_spacing=1.20, margin=(0, 0, 0, 0))

    add_accent_panel(sl, 0.50, 5.96, 12.33, 1.00, accent_color=TEAL, tint=TEAL_TN, left_bar=0.09)
    add_textbox(sl, 0.72, 6.04, 11.95, 0.34, "由此推进的两阶段方法探索：从“检索后句内修剪”走向“面向大库的知识集合学习”",
                font_size=16.2, color=TEAL, bold=True, margin=(0, 0, 0, 0))
    add_textbox(sl, 0.72, 6.38, 11.95, 0.52,
                "下一页先用 1 页收束上一阶段 QFES 句内筛选的收益与边界，随后重点汇报本轮多链扩库验证、集合互补真实实验与下一代检索学习方法。",
                font_size=14.6, color=SLATE_900, line_spacing=1.18, margin=(0, 0, 0, 0))
    set_notes(sl, _notes(17))

    # ==========================================================================
    # SLIDE 18: 压缩后的阶段性方法探索总结（原 V2.5 S18-S23 浓缩为 1 页，完整图表归档附录 A13-A14）
    # ==========================================================================
    vr = bundle["vufo_rows"]
    f2_5 = 0.5 * (vr["F2A"]["test2690_k5"] + vr["F2B"]["test2690_k5"])
    f2_7 = 0.5 * (vr["F2A"]["test2690_k7"] + vr["F2B"]["test2690_k7"])

    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "六 · 阶段性方法探索总结（QFES）", _title(18), f"18 / {TOTAL_MAIN}", kicker_color=TEAL)

    # Left column: Mechanism ribbon + compact VideoUFO FULL formal table + statistical takeaway
    add_accent_panel(sl, 0.50, 1.08, 6.95, 0.68, accent_color=TEAL, tint=TEAL_TN, left_bar=0.07)
    add_textbox(sl, 0.68, 1.12, 6.68, 0.60,
                "上一阶段探索（QFES 句内筛选）：冻结主谓宾核心句法，基于视觉相关 V 与文本共识 S（F5 = 0.65·Z(V)+0.35·Z(S)）在匹配预算下删减低分修饰片段。",
                font_size=11.6, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18, margin=(0, 0, 0, 0))

    qfes_rows = [
        [("Original 原论文基线", NAVY, True), f"{vr['Original']['test2690_k5']:.2f} (基准)", f"{vr['Original']['test2690_k7']:.2f} (基准)", ("-1.20", RED_DK, True)],
        ["F1 整句预算控制", f"{vr['F1']['test2690_k5']:.2f} ({vr['F1']['test2690_k5']-vr['Original']['test2690_k5']:+.2f})", f"{vr['F1']['test2690_k7']:.2f} ({vr['F1']['test2690_k7']-vr['Original']['test2690_k7']:+.2f})", f"{vr['F1']['test2690_k7']-vr['F1']['test2690_k5']:+.2f}"],
        ["F2 随机删减均值 (A/B)", f"{f2_5:.2f} ({f2_5-vr['Original']['test2690_k5']:+.2f})", f"{f2_7:.2f} ({f2_7-vr['Original']['test2690_k7']:+.2f})", f"{f2_7-f2_5:+.2f}"],
        ["F3 纯文本共识", f"{vr['F3']['test2690_k5']:.2f} ({vr['F3']['test2690_k5']-vr['Original']['test2690_k5']:+.2f})", f"{vr['F3']['test2690_k7']:.2f} ({vr['F3']['test2690_k7']-vr['Original']['test2690_k7']:+.2f})", f"{vr['F3']['test2690_k7']-vr['F3']['test2690_k5']:+.2f}"],
        [("F4 纯视觉相关", TEAL, True), (f"{vr['F4']['test2690_k5']:.2f} (+0.32) ★", TEAL, True), f"{vr['F4']['test2690_k7']:.2f} (+1.34)", f"{vr['F4']['test2690_k7']-vr['F4']['test2690_k5']:+.2f}"],
        [("F5 完整 QFES 联合", GREEN, True), (f"{vr['F5']['test2690_k5']:.2f} (-0.18)", RED_DK, True), (f"{vr['F5']['test2690_k7']:.2f} (+1.43) ★", GREEN, True), (f"{vr['F5']['test2690_k7']-vr['F5']['test2690_k5']:+.2f}", GREEN, True)],
    ]
    add_clean_table(
        sl, 0.50, 1.88, 6.95, 3.36,
        headers=["VideoUFO FULL (test2690)", "k=5 CIDEr (Δ)", "k=7 CIDEr (Δ)", "k5→k7 绝对差"],
        rows=qfes_rows,
        col_widths=[2.50, 1.65, 1.65, 1.15],
        header_fill=NAVY, font_size=10.2, header_size=10.4,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={4: TEAL_TN, 5: GREEN_TN},
    )

    add_accent_panel(sl, 0.50, 5.38, 6.95, 1.56, accent_color=NAVY_MID, tint=GRAY_BG, left_bar=0.07)
    add_textbox(sl, 0.68, 5.44, 6.66, 0.28, "核心实证收束（完整图表、逐样本与配对统计已归档至附录 A13–A14 及备用页 B6–B7）",
                font_size=11.4, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 0.68, 5.76, 6.66, 1.12, [
        ("相对增益受基线大跌放大：", "k=7 随机删减 +1.00 相对优势很大程度源于原基线自身大跌 -1.20（F2 自身仍微跌 -0.15）。"),
        ("k 敏感与正负贡献分化：", "k=5 下 F5 低于 F4（-0.50, 95% CI [-0.81, -0.21]）；k=7 扭转主要来自 211 条改写样本正贡献由 +0.37 增至 +0.91。"),
    ], font_size=11.2, bullet_color=NAVY_MID, space_after=5, line_spacing=1.16)

    # Right column: Case boundary + Paradigm shift to next-gen retrieval learning
    add_top_accent_zone(sl, 7.66, 1.08, 5.17, 2.74, accent_color=ORANGE, tint=ORANGE_TN)
    add_textbox(sl, 7.82, 1.18, 4.86, 0.34, "真实案例暴露出的“句内修剪”能力边界", font_size=15.6, color=ORANGE_DK, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 7.82, 1.58, 4.86, 2.16, [
        ("可缓解局部修饰干扰：", "颜料罐 video7011 在 k=7 稳保 can of paint，未偏移至 purple。"),
        ("难纠正核心实体错误：", "机器人 video9141 虽删去 laboratory，但受句法保护的主语 robotic arm 仍被保留。"),
        ("标准化与高 k 稀释约束：", "奥巴马 k=5 保名、k=7 仍泛化；池内 Z 标准化使 173/174 共享段分值随 k 波动（见 B6）。"),
    ], font_size=12.6, bullet_color=ORANGE, space_after=6, line_spacing=1.16)

    add_top_accent_zone(sl, 7.66, 3.98, 5.17, 2.96, accent_color=GREEN, tint=GREEN_TN)
    add_textbox(sl, 7.82, 4.08, 4.86, 0.34, "范式转向：从“句内修剪”走向“集合检索学习”", font_size=14.8, color=GREEN, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 7.82, 4.48, 4.86, 2.38, [
        ("源头替换优于事后删词：", "若检索选入整条噪声或高度重复句子，仅在句内删修饰无法更换候选集合。"),
        ("不再停留在诊断与手工规则：", "后续核心转向构建具有可学习能力、面向大规模扩容的原创检索方法。"),
        ("围绕两个前置实证问题展开：", "① 多链验证扩库是否确有新增有效知识？（S19）\n② 集合结构与低冗余组合能否带来真实收益？（S20）"),
    ], font_size=12.6, bullet_color=GREEN, space_after=6, line_spacing=1.18)
    set_notes(sl, _notes(18))

    # ==========================================================================
    # SLIDE 19: 【V3.0 新增页面一】五条嵌套扩库链的重复验证
    # ==========================================================================
    chains = v30["chains_k5_test2690"]
    abc = v30["chains_abc_mean_k5_test2690"]

    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "七 · 跨规模扩库重复验证", _title(19), f"19 / {TOTAL_MAIN}", kicker_color=GREEN)

    # Left: 5-chain scaling line chart (y=1.08..6.18)
    sl.shapes.add_picture(str(chart_v30_dir / "v30_chart_s19_five_chains.png"), Inches(0.38), Inches(1.08), width=Inches(7.55))

    # Bottom-left methodological distinction note (y=6.28..6.96)
    add_flat_rect(sl, 0.50, 6.26, 7.40, 0.68, fill=GRAY_BG, border=SLATE_300, border_pt=0.8, rounded=True, radius=0.05)
    add_textbox(
        sl, 0.64, 6.30, 7.12, 0.60,
        "与附录 A7 单链曲线的区别：本页新增 B–E 共 4 条嵌套构建链做重复验证（完整全表及 k=7 见附录 A15）。\n"
        "严谨口径：五条链共享测试查询与百万供体池，证明趋势非单次抽样偶然，但并非五个完全独立的测试集。",
        font_size=9.8, color=SLATE_700, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22, margin=(0, 0, 0, 0),
    )

    # Right top: Exact 5-chain table anchored at 10K = 0 (y=1.10..3.32)
    ch_rows = []
    for ch in ("A", "B", "C", "D", "E"):
        c = chains[ch]
        ch_rows.append([
            (f"链 {ch}", NAVY, True),
            "0",
            (f"+{c['delta_100k']:.3f}", BLUE_DARK, True),
            (f"+{c['delta_500k']:.3f}", GREEN, True),
        ])
    add_clean_table(
        sl, 8.10, 1.10, 4.73, 2.28,
        headers=["扩库链", "10K", "100K", "500K"],
        rows=ch_rows,
        col_widths=[1.05, 0.88, 1.40, 1.40],
        header_fill=NAVY, font_size=10.6, header_size=10.8,
        aligns=[PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={0: BLUE_TINT, 3: ORANGE_TN, 4: GREEN_TN},
    )

    # Right bottom: Core conclusions panel (y=3.54..6.94)
    add_accent_panel(sl, 8.10, 3.54, 4.73, 3.40, accent_color=GREEN, tint=GREEN_TN, left_bar=0.08)
    add_textbox(sl, 8.30, 3.64, 4.40, 0.34, "多链重复验证核心结论", font_size=16.5, color=GREEN, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 8.30, 4.04, 4.40, 2.82, [
        ("五条链全部取得正向净收益：", "从 10K 扩至 500K，A–E 五条嵌套链净增益全部大于零（+0.677 至 +1.712，五链均值 +1.248）。"),
        ("扩至 FULL 的统计复核稳健：", f"A/B/C 三链由 10K 扩至 FULL（109万）平均提升 +{abc['delta_full_vs_10k']:.3f} CIDEr，来源聚类 Bootstrap 95% CI 为 [{abc['ci95_full_vs_10k'][0]:.3f}, {abc['ci95_full_vs_10k'][1]:.3f}]（2,004 来源）。"),
        ("后续规模收益需新方法释放：", "100K 之后常规检索增益趋缓，说明大库确含可用新增知识，需要更有效的检索方法充分释放。"),
    ], font_size=12.8, bullet_color=GREEN, space_after=8, line_spacing=1.18)
    set_notes(sl, _notes(19))

    # ==========================================================================
    # SLIDE 20: 【V3.0 新增页面二】知识集合互补性的真实实验（P8A，本轮最重要新增结果！）
    # ==========================================================================
    p8a_v = v30["p8a"]["videoufo_full"]

    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "八 · 知识集合互补性真实实验（P8A）", _title(20), f"20 / {TOTAL_MAIN}", kicker_color=GREEN)

    # Left: Paired dot plot modeled on V2.5 S20 style (y=1.06..5.78)
    sl.shapes.add_picture(str(chart_v30_dir / "v30_chart_s20_p8a_complementarity.png"), Inches(0.38), Inches(1.06), width=Inches(7.22))

    # Compact exact P8A summary strip under chart (y=5.82..6.22)
    add_flat_rect(sl, 0.50, 5.82, 7.05, 0.40, fill=BLUE_TINT, border=BLUE, border_pt=0.8, rounded=True, radius=0.08)
    add_textbox(
        sl, 0.58, 5.85, 6.90, 0.34,
        f"VideoUFO FULL (test2690)：k=5: {p8a_v['k5']['high_rel_high_red']['test2690']['CIDEr_x100']:.4f}→{p8a_v['k5']['high_rel_low_red']['test2690']['CIDEr_x100']:.4f} (+{p8a_v['k5']['delta_low_minus_high_test2690']:.4f}) ｜ "
        f"k=7: {p8a_v['k7']['high_rel_high_red']['test2690']['CIDEr_x100']:.4f}→{p8a_v['k7']['high_rel_low_red']['test2690']['CIDEr_x100']:.4f} (+{p8a_v['k7']['delta_low_minus_high_test2690']:.4f})",
        font_size=9.3, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0),
    )

    # Right top: Knowledge-Set Schematic — EXPLICITLY LABELED 【方法示意】! (y=1.06..3.88)
    add_top_accent_zone(sl, 7.74, 1.06, 5.09, 2.82, accent_color=NAVY, tint=GRAY_BG)
    add_textbox(sl, 7.88, 1.14, 4.82, 0.28, "知识集合结构对比【方法示意 · 人工构造非真实检索记录】",
                font_size=12.4, color=NAVY, bold=True, margin=(0, 0, 0, 0))

    # High-Redundancy Box
    add_accent_panel(sl, 7.88, 1.48, 4.81, 1.08, accent_color=ORANGE, tint=ORANGE_TN, left_bar=0.07)
    add_textbox(sl, 8.04, 1.52, 4.55, 0.24, "高冗余集合：多条相似描述重复同一信息", font_size=11.4, color=ORANGE_DK, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl, 8.04, 1.77, 4.55, 0.74,
        "[1] A chef is chopping carrots on a wooden board.\n"
        "[2] A cook is slicing carrots on a cutting board.\n"
        "[3] Someone cuts carrots on a board in a kitchen.",
        font_size=9.7, color=SLATE_900, font_name=FONT_EN, line_spacing=1.15, margin=(0, 0, 0, 0),
    )

    # Low-Redundancy Box
    add_accent_panel(sl, 7.88, 2.66, 4.81, 1.12, accent_color=GREEN, tint=GREEN_TN, left_bar=0.07)
    add_textbox(sl, 8.04, 2.70, 4.55, 0.24, "低冗余集合：不同高相关描述提供互补细节", font_size=11.4, color=GREEN, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl, 8.04, 2.95, 4.55, 0.78,
        "[1] A chef is chopping carrots on a wooden board.\n"
        "[2] Fresh onions and a sharp knife sit beside a pot.\n"
        "[3] A person prepares ingredients for soup on a stove.",
        font_size=9.7, color=SLATE_900, font_name=FONT_EN, line_spacing=1.15, margin=(0, 0, 0, 0),
    )

    # Right bottom: 3 Core Conclusions (y=4.00..6.22)
    add_accent_panel(sl, 7.74, 4.00, 5.09, 2.22, accent_color=TEAL, tint=TEAL_TN, left_bar=0.08)
    add_textbox(sl, 7.92, 4.08, 4.80, 0.30, "核心实验结论（小库对照与 test2990 详列于附录 A16）",
                font_size=13.2, color=TEAL, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 7.92, 4.42, 4.80, 1.74, [
        ("1. 集合组合方式影响生成：", "在固定知识条数 k 下，外部知识的组合结构会实质改变最终字幕表现。"),
        ("2. 兼顾单条相关与集合互补：", "大库检索不能只看单条相似度，必须同时平衡相关性与集合内部互补性。"),
        ("3. 直接提供方法研究动机：", "为下一代“质量加权集合选择”算法提供直接实证基础。"),
    ], font_size=12.0, bullet_color=TEAL, space_after=5, line_spacing=1.15)

    # Mandatory Footer Caveat across full width (y=6.32..6.96)
    add_flat_rect(sl, 0.50, 6.32, 12.33, 0.62, fill=GRAY_BG, border=SLATE_300, border_pt=0.8, rounded=True, radius=0.05)
    add_textbox(
        sl, 0.66, 6.36, 12.02, 0.54,
        "注：当前为受控集合构造的探索性均值差，尚缺新增逐视频配对区间及实际相关性、长度平衡审计；"
        "低冗余臂（k=5: 69.71 / k=7: 68.17）目前尚未超过同 k 原始检索基线（70.57 / 69.36），不能声称已超越原始检索基线。",
        font_size=10.6, color=SLATE_700, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.16, margin=(0, 0, 0, 0),
    )
    set_notes(sl, _notes(20))

    # ==========================================================================
    # SLIDE 21: 【V3.0 新增页面三】下一代方法 Scale-QDPP
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "九 · 下一代核心方法（Scale-QDPP）", _title(21), f"21 / {TOTAL_MAIN}", kicker_color=BLUE)

    # Top Horizontal Architecture Pipeline (y=1.10..2.38, 6 flat boxes + 5 arrows)
    pipe_21 = [
        ("① 查询视频", "16 帧视觉输入", NAVY, WHITE, NAVY, True),
        ("② X-CLIP 召回", "大库候选池 Top-M", BLUE_TINT, BLUE_DARK, BLUE, False),
        ("③ 跨规模质量校准", "相关性 · 枢纽度 · 长度", ORANGE_TN, ORANGE_DK, ORANGE, False),
        ("④ 互补集合选择", "语料中心化 + QDPP", TEAL_TN, TEAL, TEAL, False),
        ("⑤ 自适应停止", "边际收益 vs 上下文代价", GREEN_TN, GREEN, GREEN, False),
        ("⑥ 冻结 EVCap", "生成最终视频字幕", GRAY_BG, NAVY, SLATE_300, False),
    ]
    pw21 = 1.84; pgap21 = 0.258
    for idx, (ptit, psub, pbg, pfg, pbd, is_dark) in enumerate(pipe_21):
        px = 0.50 + idx * (pw21 + pgap21)
        add_flat_rect(sl, px, 1.12, pw21, 1.24, fill=pbg, border=pbd, border_pt=1.4, rounded=True, radius=0.08)
        add_textbox(sl, px + 0.06, 1.20, pw21 - 0.12, 0.42, ptit, font_size=13.2, color=pfg,
                    bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
        add_textbox(sl, px + 0.06, 1.66, pw21 - 0.12, 0.60, psub, font_size=11.0,
                    color=WHITE if is_dark else SLATE_800,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.14, margin=(0, 0, 0, 0))
        if idx < len(pipe_21) - 1:
            add_arrow(sl, px + pw21 + 0.04, 1.63, 0.18, 0.22, "right", NAVY_MID)

    # Middle 3 Core Design Cards (y=2.56..4.68)
    designs_21 = [
        ("1. 质量加权（防无关多样性）", BLUE, BLUE_TINT,
         "综合查询视频与候选的相关性、枢纽集中度（hubness / 局部密度）及文本长度构造单条质量分，避免为了追求多样性而引入低质量无关描述。"),
        ("2. 集合互补性建模（QDPP）", TEAL, TEAL_TN,
         "对大库文本表示进行语料几何中心化（缓解高维锥形聚集），再结合质量加权行列式点过程（QDPP），联合挑选高相关且彼此互补的知识集合。"),
        ("3. 自适应知识数量控制", GREEN, GREEN_TN,
         "每步权衡新增候选带来的边际集合收益与上下文长度成本，当边际净收益不再为正时提前停止检索，克服固定 k 在大库上的过载风险。"),
    ]
    dw21 = 3.94; dgap21 = 0.255
    for idx, (dtit, dcol, dbg, dtxt) in enumerate(designs_21):
        dx = 0.50 + idx * (dw21 + dgap21)
        add_top_accent_zone(sl, dx, 2.56, dw21, 2.12, accent_color=dcol, tint=dbg)
        add_textbox(sl, dx + 0.16, 2.70, dw21 - 0.30, 0.34, dtit, font_size=15.0, color=dcol, bold=True, margin=(0, 0, 0, 0))
        add_textbox(sl, dx + 0.16, 3.12, dw21 - 0.30, 1.46, dtxt, font_size=13.0, color=SLATE_900, line_spacing=1.22, margin=(0, 0, 0, 0))

    # Simplified Objective Formula + Visual Feature Precision Row (y=4.84..6.06)
    add_accent_panel(sl, 0.50, 4.84, 7.66, 1.24, accent_color=NAVY, tint=GRAY_BG, left_bar=0.08)
    add_textbox(sl, 0.70, 4.90, 7.36, 0.28, "核心集合目标的简化表达（轻量参数设计）", font_size=13.0, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl, 0.70, 5.20, 7.36, 0.42,
        "集合效用  =  质量加权多样性收益  +  视觉方面覆盖收益  −  上下文成本",
        font_size=15.0, color=BLUE_DARK, bold=True, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0),
    )
    add_textbox(
        sl, 0.70, 5.66, 7.36, 0.34,
        "核心选择模型仅包含 8–9 个可学习标量参数，完全不修改冻结的 7B 大语言模型（Vicuna / EVCap）。",
        font_size=11.6, color=SLATE_700, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0),
    )

    add_accent_panel(sl, 8.36, 4.84, 4.47, 1.24, accent_color=ORANGE, tint=ORANGE_TN, left_bar=0.08)
    add_textbox(sl, 8.54, 4.90, 4.18, 0.28, "视觉输入特征的严谨区分", font_size=13.0, color=ORANGE_DK, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl, 8.54, 5.22, 4.18, 0.78,
        "视觉方面覆盖基于 X-CLIP 时序均值池化后的空间图块特征（空间视觉方面），而非细粒度时序事件特征；二者在方法定义中严格区分。",
        font_size=11.5, color=SLATE_900, line_spacing=1.18, margin=(0, 0, 0, 0),
    )

    # Bottom Explicit Status Callout Banner (y=6.24..6.94)
    add_accent_panel(sl, 0.50, 6.24, 12.33, 0.68, accent_color=AMBER_DK, tint=AMBER_TN, left_bar=0.09)
    add_textbox(
        sl, 0.72, 6.28, 11.98, 0.60,
        "当前进展与严谨声明：Scale-QDPP 的数学性质与本地代码已完成验证；真实视频字幕生成性能尚待服务器 GPU 正式实验检验（详见附录 A17）。",
        font_size=12.4, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0),
    )
    set_notes(sl, _notes(21))

    # ==========================================================================
    # SLIDE 22: 【V3.0 新增页面四】真实字幕生成反馈驱动的检索学习
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "十 · 真实生成反馈检索学习", _title(22), f"22 / {TOTAL_MAIN}", kicker_color=TEAL)

    # Top Horizontal Training Loop Pipeline (y=1.10..2.36)
    pipe_22 = [
        ("① 不同规模知识库", "10K / 100K\n500K / FULL", NAVY, WHITE, NAVY, True),
        ("② 构造多组集合", "跨规模 · 低冗余 · 原始", BLUE_TINT, BLUE_DARK, BLUE, False),
        ("③ 冻结生成字幕", "真实 EVCap 自由解码", GRAY_BG, NAVY, SLATE_300, False),
        ("④ 官方 CIDEr 评分", "直接度量真实字幕效用", ORANGE_TN, ORANGE_DK, ORANGE, False),
        ("⑤ 构造集合偏好", "高效用组合 > 低效用", TEAL_TN, TEAL, TEAL, False),
        ("⑥ 学习检索参数", "仅更新轻量选择参数", GREEN_TN, GREEN, GREEN, False),
    ]
    for idx, (ptit, psub, pbg, pfg, pbd, is_dark) in enumerate(pipe_22):
        px = 0.50 + idx * (pw21 + pgap21)
        add_flat_rect(sl, px, 1.12, pw21, 1.24, fill=pbg, border=pbd, border_pt=1.4, rounded=True, radius=0.08)
        add_textbox(sl, px + 0.06, 1.20, pw21 - 0.12, 0.42, ptit, font_size=12.8, color=pfg,
                    bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
        add_textbox(sl, px + 0.06, 1.66, pw21 - 0.12, 0.60, psub, font_size=10.8,
                    color=WHITE if is_dark else SLATE_800,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.14, margin=(0, 0, 0, 0))
        if idx < len(pipe_22) - 1:
            add_arrow(sl, px + pw21 + 0.04, 1.63, 0.18, 0.22, "right", TEAL)

    # Left bottom: Candidate-Slate Scoring Contrast Schematic — EXPLICITLY LABELED 【方法示意】!
    add_top_accent_zone(sl, 0.50, 2.58, 6.18, 4.36, accent_color=NAVY, tint=GRAY_BG)
    add_textbox(sl, 0.68, 2.68, 5.84, 0.34, "候选集合评分对比【方法示意 · 非真实 GPU 实验分数】",
                font_size=14.0, color=NAVY, bold=True, margin=(0, 0, 0, 0))

    # Slate A (Higher similarity, lower real captioning utility)
    add_accent_panel(sl, 0.68, 3.12, 5.82, 1.46, accent_color=ORANGE, tint=ORANGE_TN, left_bar=0.08)
    add_textbox(sl, 0.86, 3.18, 5.52, 0.30, "候选集合 A：传统相似度最高（Top-k 原序）", font_size=13.2, color=ORANGE_DK, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl, 0.86, 3.52, 5.52, 0.94,
        "• 平均图文相似度：0.292（第 1）｜ 特点：多条冗余 + 背景修饰\n"
        "• 冻结生成器真实得分：CIDEr = 68.1（示意）→ 标记为较弱集合",
        font_size=11.8, color=SLATE_900, line_spacing=1.32, margin=(0, 0, 0, 0),
    )

    # Slate B (Slightly lower similarity, higher real captioning utility)
    add_accent_panel(sl, 0.68, 4.70, 5.82, 1.46, accent_color=GREEN, tint=GREEN_TN, left_bar=0.08)
    add_textbox(sl, 0.86, 4.76, 5.52, 0.30, "候选集合 B：低冗余互补 / 跨规模优质组合 ★", font_size=13.2, color=GREEN, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl, 0.86, 5.10, 5.52, 0.94,
        "• 平均图文相似度：0.278（略低）｜ 特点：实体互补 + 减少重复噪声\n"
        "• 冻结生成器真实得分：CIDEr = 72.4（示意）→ 优选集合 (+4.3)",
        font_size=11.8, color=SLATE_900, line_spacing=1.32, margin=(0, 0, 0, 0),
    )

    add_textbox(
        sl, 0.68, 6.26, 5.82, 0.60,
        "核心直觉：图文相似度最高的候选组合并不必然最有助于字幕生成；训练目标正是学习“哪些知识组合真正带来更高质量字幕”。",
        font_size=11.8, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18, margin=(0, 0, 0, 0),
    )

    # Right bottom: 5 Key Principles & V4.2 + Scale-QDPP Unification
    add_top_accent_zone(sl, 6.92, 2.58, 5.91, 4.36, accent_color=TEAL, tint=WHITE)
    add_textbox(sl, 7.08, 2.68, 5.62, 0.34, "训练机制的核心特征与统一科研逻辑", font_size=15.6, color=TEAL, bold=True, margin=(0, 0, 0, 0))
    add_bullets(sl, 7.08, 3.12, 5.62, 3.70, [
        ("直接使用真实字幕质量反馈：", "基于冻结 EVCap 自由解码后的官方 CIDEr 形成训练信号，贴合最终评测目标。"),
        ("零新增人工标注与人工仲裁：", "全程依托官方训练集参考字幕与自动评分，不依赖任何额外人工成本。"),
        ("零 7B LLM 反向传播：", "大语言模型完全冻结，仅更新检索侧极少量选择参数，计算与显存可控。"),
        ("统一 V4.2 与 Scale-QDPP：", "保留 V4.2 的“跨规模竞争配对”思想，与 Scale-QDPP 的“集合级选择”形成统一学习框架。"),
        ("以真实扩库收益为检验准绳：", "核心验证扩大知识库时新方法能否超越固定 Top-k（不将 CPU 仿真成绩混入 GPU 对比表）。"),
    ], font_size=12.6, bullet_color=TEAL, space_after=8, line_spacing=1.18)
    set_notes(sl, _notes(22))

    # ==========================================================================
    # SLIDE 23: 重写最后一页（严格沿用原 S24 左右双栏风格，"向老师请教"！）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "十一 · 阶段性成果与下一步计划", _title(23), f"23 / {TOTAL_MAIN}", kicker_color=NAVY)

    # Left column: 一、阶段性科研成果
    add_textbox(sl, 0.50, 1.06, 6.00, 0.34, "一、阶段性科研成果", font_size=18.0, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    takes = [
        ("1. 多链重复验证：大规模知识库具有新增有效知识", BLUE, BLUE_TINT,
         "在 test2690、固定 k=5、同一冻结模型下，A–E 五条嵌套扩库链从 10K 扩至 500K 均获正向净收益（+0.677 至 +1.712）；A/B/C 扩至 FULL 均值 +1.418（来源聚类 95% CI [0.478, 2.358]）。"),
        ("2. 真实受控实验：知识集合互补性能够实际影响字幕质量", GREEN, GREEN_TN,
         "百万级 VideoUFO FULL 上，P8A 实测高相关低冗余组合较同 k 高相关高冗余组合分别提升 +1.2036（k=5）与 +1.5277（k=7），明确确立从“单条相关性”转向“集合效用”的方法动机。"),
        ("3. 下一代原创方法开发与本地代码验证已完成", TEAL, TEAL_TN,
         "已完成面向扩库场景的质量加权集合选择（Scale-QDPP）与真实生成反馈学习（融合 V4.2 跨规模竞争思想）的全部源码实现、数学核验与冻结实验协议准备。"),
    ]
    yc = 1.48
    hs = [1.74, 1.76, 1.72]
    for (tit, col, bg, txt), bh in zip(takes, hs):
        add_accent_panel(sl, 0.50, yc, 6.00, bh, accent_color=col, tint=bg, left_bar=0.07)
        add_textbox(sl, 0.68, yc + 0.10, 5.70, 0.32, tit, font_size=14.6, color=col, bold=True, margin=(0, 0, 0, 0))
        add_textbox(sl, 0.68, yc + 0.46, 5.70, bh - 0.54, txt, font_size=12.8, color=SLATE_900, line_spacing=1.20, margin=(0, 0, 0, 0))
        yc += bh + 0.12

    # Right column: 二、下一步验证重点与向老师请教
    add_textbox(sl, 6.84, 1.06, 5.99, 0.34, "二、下一步验证重点与向老师请教", font_size=18.0, color=ORANGE_DK, bold=True, margin=(0, 0, 0, 0))
    qs = [
        ("重点 1 · 完成百万级媒体来源与近重复内容隔离", TEAL,
         "全库约 109 万视频的媒体指纹提取已完成，服务器正运行最终近重复隔离；完成后立即启用严格无泄漏的训练与嵌套规模评估资产。"),
        ("重点 2 · 验证 V4.2 与 Scale-QDPP 的真实 GPU 性能", BLUE,
         "隔离完成后即启动已就绪的服务器 GPU 实验队列，优先取得真实字幕生成成绩，用实测结果而非离线仿真检验核心创新。"),
        ("重点 3 · 与原始 X-CLIP 及传统多样性重排公平对照", NAVY,
         "在相同隔离数据、相同候选池与匹配计算预算下，系统对比原始 X-CLIP、传统多样性重排（MMR 等）及其他强基线，厘清各模块真实贡献。"),
        ("重点 4 · 检验跨规模收益保持能力与跨数据集泛化", ORANGE,
         "评估新方法在 10K、100K、500K、FULL 全尺度能否稳定释放扩库收益，并进一步扩展至跨数据集（如 MSVD）验证；恳请老师指正方法主线与验证优先级。"),
    ]
    yq = 1.48
    for qt, qcol, qtxt in qs:
        add_top_accent_zone(sl, 6.84, yq, 5.99, 1.24, accent_color=qcol, tint=GRAY_BG)
        add_textbox(sl, 7.00, yq + 0.08, 5.70, 0.28, qt, font_size=13.8, color=qcol, bold=True, margin=(0, 0, 0, 0))
        add_textbox(sl, 7.00, yq + 0.38, 5.70, 0.80, qtxt, font_size=12.2, color=SLATE_800, line_spacing=1.16, margin=(0, 0, 0, 0))
        yq += 1.36

    set_notes(sl, _notes(23))
