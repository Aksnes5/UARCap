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
    set_notes, add_rect, add_pill, add_textbox, add_bullets,
    add_highlighted_runs, add_chrome, add_card, add_arrow,
    add_styled_table, add_keyframe_strip,
)
from case_translations import CASE_CN_DATA


def _get_kf_paths(case_obj, kf_dir: Path):
    kfs = case_obj["video_probe"][0]["keyframes"]
    return [kf_dir / Path(k["path"]).name for k in kfs], [k["t_frac"] for k in kfs]


def _add_compact_top5(slide, left, top, width, height, title, header_fill, tint_bg, border_col,
                      items, cn_glosses, highlights):
    """Compact verbatim Top-5 card for 1-slide cases (Slides 16 & 17)."""
    add_card(slide, left, top, width, height, title=title, header_fill=header_fill,
             fill=tint_bg, border=border_col, title_size=10.0, header_h=0.29)
    tb = slide.shapes.add_textbox(Inches(left + 0.08), Inches(top + 0.31),
                                  Inches(width - 0.16), Inches(height - 0.34))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    for idx, (item, gloss) in enumerate(zip(items[:5], cn_glosses[:5])):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(3.0)
        p.line_spacing = 1.10
        r1 = p.add_run(); r1.text = f"[{idx+1}] "
        r1.font.name = FONT_EN; r1.font.size = Pt(9.2); r1.font.bold = True; r1.font.color.rgb = header_fill
        add_highlighted_runs(p, item["caption"], highlights, base_size=9.2, base_color=SLATE_900, font_name=FONT_EN)
        r2 = p.add_run(); r2.text = f"  [{gloss}]"
        r2.font.name = FONT_CN; r2.font.size = Pt(8.3); r2.font.color.rgb = SLATE_600


def build_main_part2(prs, data):
    dist = data["dist"]
    cases = data["cases_by_id"]
    kf_dir = data["kf_dir"]
    chart_dir = data["chart_dir"]
    p2_gate = data["chart_data"]["p2_gate"]

    # ==========================================================================
    # SLIDE 16: 案例五 男子击打沙袋 video7846
    # ==========================================================================
    c = cases["video7846"]
    cn = CASE_CN_DATA["video7846"]
    sc = c["sample_cider"]
    fg = c["final_generated_captions"]
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "五 · 正收益案例 2/3", "案例五：男子击打沙袋 video7846 — 视觉主导抗噪音，近义误导危害更大",
               "VideoUFO 多为无关手机/广告文本，模型凭视觉准确说出 punching bag（2.6976）；MSR-VTT 的 another man 反造成误导（0.7900）。",
               "Slide 16 / 26", section_color=GREEN)

    paths, t_fracs = _get_kf_paths(c, kf_dir)
    add_keyframe_strip(sl, paths, t_fracs, left=0.45, top=1.08, img_w=1.68, gap=0.10, label_prefix="帧")

    # Right GT + Generated summary box beside keyframes
    add_card(sl, 7.62, 1.06, 5.26, 1.50, title="video7846 · 官方参考与最终生成对比（k=5 / k=7）",
             header_fill=GREEN, fill=WHITE, border=GREEN_BD, title_size=10.0, header_h=0.28)
    tb = sl.shapes.add_textbox(Inches(7.72), Inches(1.36), Inches(5.06), Inches(1.18))
    tf = tb.text_frame; tf.word_wrap = True; tf.margin_top = tf.margin_bottom = Inches(0.01)
    p0 = tf.paragraphs[0]; p0.space_after = Pt(2)
    r = p0.add_run(); r.text = f"参考字幕：{c['official_gt_captions'][2]} / {c['official_gt_captions'][4]}"
    r.font.name = FONT_EN; r.font.size = Pt(8.5); r.font.color.rgb = SLATE_600
    p1 = tf.add_paragraph(); p1.space_after = Pt(2)
    r = p1.add_run(); r.text = f"MSR-VTT (0.7900): "; r.font.name = FONT_EN; r.font.size = Pt(9.2); r.font.bold = True; r.font.color.rgb = BLUE
    add_highlighted_runs(p1, fg["msrvtt_k5"], [("another man", RED), ("boxing ring", RED)], base_size=9.2, base_color=SLATE_900, base_bold=True)
    p2 = tf.add_paragraph(); p2.space_after = Pt(2)
    r = p2.add_run(); r.text = f"VideoUFO (2.6976): "; r.font.name = FONT_EN; r.font.size = Pt(9.2); r.font.bold = True; r.font.color.rgb = ORANGE
    add_highlighted_runs(p2, fg["videoufo_k5"], [("punching bag", GREEN)], base_size=9.2, base_color=SLATE_900, base_bold=True)
    p3 = tf.add_paragraph()
    r = p3.add_run(); r.text = f"k=5 差值 Δ = {sc['delta_k5']:+.4f}；k=7 时 MSR-VTT 进一步退化为 “two men are boxing”，Δ 扩大至 {sc['delta_k7']:+.4f}！"
    r.font.name = FONT_CN; r.font.size = Pt(8.8); r.font.bold = True; r.font.color.rgb = GREEN

    # Middle dual Top-5 verbatim
    _add_compact_top5(
        sl, 0.45, 2.66, 6.10, 2.72,
        title="MSR-VTT 实际输入 Top-5（均与出拳相关，但宾语为 robot / another man / dummy）",
        header_fill=BLUE, tint_bg=BLUE_BG, border_col=BLUE_BD,
        items=c["retrieval"]["msrvtt"]["reranked_top20"], cn_glosses=cn["msr_top5_zh"],
        highlights=[("robot", RED), ("another man", RED), ("another", RED), ("dummy", RED), ("punching", GREEN)]
    )
    _add_compact_top5(
        sl, 6.78, 2.66, 6.10, 2.72,
        title="VideoUFO 实际输入 Top-5（仅 R2 含 punching，其余为心脏/血压计/手机广告）",
        header_fill=ORANGE, tint_bg=ORANGE_BG, border_col=ORANGE_BD,
        items=c["retrieval"]["videoufo"]["reranked_top20"], cn_glosses=cn["vufo_top5_zh"],
        highlights=[("punching", GREEN), ("heart", SLATE_500), ("blood pressure", SLATE_500),
                    ("iphone", SLATE_500), ("huawei", SLATE_500)]
    )

    # Bottom takeaway strip
    add_card(sl, 0.45, 5.48, 12.43, 1.52, title="本案例揭示的关键机制：生成字幕不是检索文本的机械复制，视觉输入仍起核心约束作用",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=10.8, accent_top=True)
    add_bullets(sl, 0.60, 5.90, 12.12, 1.04, [
        ("无关广告容易被视觉排除：", "VideoUFO Top-5 充斥心脏、血压计、iPhone 与华为广告，与视频画面反差极大，模型没有采纳任何一条广告词，而借助自身视觉 + R2 的 “punching” 准确输出 “punching bag”。"),
        ("与案例一形成镜像印证：", "MSR-VTT 检出的 “punches another man / boxing another” 看似主题很近，反而把单人打沙袋拉偏成双人拳击；再次提示“似是而非的局部错误证据”比“明显无关噪音”更具干扰性。"),
    ], font_size=10.0, bullet_color=NAVY, space_after=4, line_spacing=1.18)

    set_notes(sl, """再来看案例五 video7846，画面是一名男子在慢动作击打拳击沙袋。这个案例和案例一刚好形成一组非常精彩的镜像对照！
先看右边 VideoUFO 的 Top-5：除了第 2 条 "punching the air"，其余四条分别是人类心脏、血压计广告、越南语 iPhone 12 广告和华为 P30 广告——看起来乱七八糟。但结果模型完全没有被这些离谱广告带偏，靠视频本身的视觉特征稳稳输出了 "a man is punching a punching bag"，样本级 CIDEr 高达 2.6976！
反观左边 MSR-VTT，检索全都是拳击主题，但具体宾语是 "robot"、"another man"、"dummy"，结果模型被这个看似合理的错误宾语带偏，生成了 "a man is punching another man in a boxing ring"（0.7900），到 k=7 甚至直接退化成 "two men are boxing"，差距拉大到 +2.61。
这说明两点：生成模型并非简单照抄检索文本，自身视觉依然发挥重要作用；而且与案例一类似，明显无关的噪音往往容易被视觉挡掉，反而是场景相似但宾语错位的证据最容易带偏生成。""")

    # ==========================================================================
    # SLIDE 17: 案例六 手工折纸剑 video9145（审慎归因反例）
    # ==========================================================================
    c = cases["video9145"]
    cn = CASE_CN_DATA["video9145"]
    sc = c["sample_cider"]
    fg = c["final_generated_captions"]
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "五 · 正收益案例 3/3", "案例六：折纸剑 video9145 — 审慎归因：两库 Top-5 均无 sword!",
               "VideoUFO 取得全集最大正分差（+2.6637），但双方检索均不含 sword；绝不可错误归功于 VideoUFO 检索到了该词。",
               "Slide 17 / 26", section_color=GREEN)

    paths, t_fracs = _get_kf_paths(c, kf_dir)
    add_keyframe_strip(sl, paths, t_fracs, left=0.45, top=1.08, img_w=1.68, gap=0.10, label_prefix="帧")

    add_card(sl, 7.62, 1.06, 5.26, 1.50, title="video9145 · 官方参考与最终生成对比（全集最大 Δ=+2.6637）",
             header_fill=GREEN, fill=WHITE, border=GREEN_BD, title_size=10.0, header_h=0.28)
    tb = sl.shapes.add_textbox(Inches(7.72), Inches(1.36), Inches(5.06), Inches(1.18))
    tf = tb.text_frame; tf.word_wrap = True; tf.margin_top = tf.margin_bottom = Inches(0.01)
    p0 = tf.paragraphs[0]; p0.space_after = Pt(2)
    r = p0.add_run(); r.text = f"参考字幕：{c['official_gt_captions'][0]} / {c['official_gt_captions'][5]}"
    r.font.name = FONT_EN; r.font.size = Pt(8.5); r.font.color.rgb = SLATE_600
    p1 = tf.add_paragraph(); p1.space_after = Pt(2)
    r = p1.add_run(); r.text = f"MSR-VTT (0.6352): "; r.font.name = FONT_EN; r.font.size = Pt(9.2); r.font.bold = True; r.font.color.rgb = BLUE
    add_highlighted_runs(p1, fg["msrvtt_k5"], [("folding paper", ORANGE_DK)], base_size=9.2, base_color=SLATE_900, base_bold=True)
    p2 = tf.add_paragraph(); p2.space_after = Pt(2)
    r = p2.add_run(); r.text = f"VideoUFO (3.2989): "; r.font.name = FONT_EN; r.font.size = Pt(9.2); r.font.bold = True; r.font.color.rgb = ORANGE
    add_highlighted_runs(p2, fg["videoufo_k5"], [("make a paper", GREEN), ("sword", GREEN)], base_size=9.2, base_color=SLATE_900, base_bold=True)
    p3 = tf.add_paragraph()
    r = p3.add_run(); r.text = "关键核查：MSR-VTT 与 VideoUFO 的 k=1 均能输出 paper sword（2.9389）；k=5 时 MSR-VTT 退化为泛化句！"
    r.font.name = FONT_CN; r.font.size = Pt(8.6); r.font.bold = True; r.font.color.rgb = RED_DK

    _add_compact_top5(
        sl, 0.45, 2.66, 6.10, 2.72,
        title="MSR-VTT 实际输入 Top-5（折纸 / 纸飞机，全集 0 次出现 sword）",
        header_fill=BLUE, tint_bg=BLUE_BG, border_col=BLUE_BD,
        items=c["retrieval"]["msrvtt"]["reranked_top20"], cn_glosses=cn["msr_top5_zh"],
        highlights=[("folds", BLUE_DARK), ("airplane", ORANGE_DK), ("plane paper", ORANGE_DK), ("paper", GREEN)]
    )
    _add_compact_top5(
        sl, 6.78, 2.66, 6.10, 2.72,
        title="VideoUFO 实际输入 Top-5（全是折纸花 flower / origami，同样 0 次出现 sword！）",
        header_fill=ORANGE, tint_bg=ORANGE_BG, border_col=ORANGE_BD,
        items=c["retrieval"]["videoufo"]["reranked_top20"], cn_glosses=cn["vufo_top5_zh"],
        highlights=[("making a flower", ORANGE_DK), ("flower", ORANGE_DK), ("origami flowers", ORANGE_DK), ("paper", GREEN)]
    )

    add_card(sl, 0.45, 5.48, 12.43, 1.52, title="严谨的方法论警示：为什么我们不能只看生成差异就盲目归因于检索实体命中？",
             header_fill=RED, fill=RED_BG, border=RED_BD, title_size=10.8, accent_top=True)
    add_bullets(sl, 0.60, 5.90, 12.12, 1.04, [
        ("绝不可错误宣称“VideoUFO 检出了 sword”：", "经核查，两个库不仅 Top-5 均不含 sword，甚至在 k=1 时两库都能输出 “a man demonstrates how to make a paper sword”（2.9389），说明 “sword” 来自视频视觉表征与模型自身语言先验！"),
        ("真正差异在于提示句式交互：", "MSR-VTT k=5 密集出现 “a person folds a piece of paper”，使输出坍缩为泛化句 “a person is folding paper”；而 VideoUFO 保持了 “making ... out of paper” 结构且未覆盖视觉对剑形的识别。"),
    ], font_size=10.0, color=SLATE_900, bullet_color=RED, space_after=4, line_spacing=1.18)

    set_notes(sl, """案例六 video9145 是全测试集里 VideoUFO 得分领先最大的一条视频（+2.6637），画面是一名男子演示折一把纸剑。
MSR-VTT 只输出了非常笼统的 "a person is folding paper"（0.6352），而 VideoUFO 输出了极其精准的 "a man is showing how to make a paper sword"（3.2989）。
但是！如果我们不打开真实 Top-5 检索列表，很容易想当然地夸奖“VideoUFO 检索到了纸剑”。实际核查发现，两个库的 Top-5 里一次都没出现过 "sword"——MSR-VTT 找的是折纸飞机，VideoUFO 五条找的竟然全是折纸花（flower / origami flowers）！
进一步核查 k=1 发现，两库在 k=1 时其实都输出了 paper sword（2.9389），证明 "sword" 本身来自模型对视频画面的视觉理解；只是到 k=5 后，MSR-VTT 五条高频重复 "person folds paper" 的短句把模型拉向了过于笼统的表达。这个例子再次提醒我们做案例归因必须看原文、守边界。""")

    # ==========================================================================
    # SLIDE 18: 案例七与八 video7011 & video7012（无差异与 k=7 变化）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "五 · 无差异案例", "案例七与八：video7011 & 7012 — 检索迥异但输出一致（52.6% 缩影）",
               "超过半数视频尽管两库检索内容大相径庭，最终仍生成完全相同字幕；但 k=7 扩张时部分稳健样本开始发生漂移。",
               "Slide 18 / 26", section_color=BLUE)

    # Row 1: video7011 (y=1.12..3.94)
    c711 = cases["video7011"]
    p711, _ = _get_kf_paths(c711, kf_dir)
    add_card(sl, 0.45, 1.12, 12.43, 2.86,
             title="案例七：彩色颜料罐广告 video7011   |   k=5 两库输出完全一致（Δ=0.0000），但 k=7 VideoUFO 明显漂移（Δ=-0.6164）",
             header_fill=NAVY_MID, fill=WHITE, border=SLATE_300, title_size=10.5, header_h=0.33)
    # 2 keyframes on left
    for i, kp in enumerate([p711[0], p711[2]]):
        kx = 0.58 + i * 1.56
        add_rect(sl, kx - 0.02, 1.54, 1.48, 1.12, fill=WHITE, border=SLATE_300, border_pt=0.8)
        sl.shapes.add_picture(str(kp), Inches(kx), Inches(1.56), width=Inches(1.44), height=Inches(1.08))
    add_textbox(sl, 0.58, 2.70, 3.04, 1.18,
                "GT 参考：commercial for paint / purple paint can\n"
                "k=5 生成（两库完全相同，0.6251）：\n“an advertisement for a can of paint”",
                font_size=8.8, color=NAVY, bold=True, line_spacing=1.18, margin=(0,0,0,0))
    # Middle retrieval diff
    add_rect(sl, 3.74, 1.54, 4.90, 2.32, fill=SLATE_100, border=SLATE_200, border_pt=0.8, rounded=True, radius=0.05)
    add_bullets(sl, 3.84, 1.60, 4.70, 2.20, [
        ("MSR-VTT Top-5：", "purple cartoon character (R1–R3) + purple paint can walking around / umbrella (R4–R5)，贴近颜料罐主题。", BLUE_DARK),
        ("VideoUFO Top-5：", "yellow and blue outfit / pouring drink into blue bucket / painting a yellow bucket (R1–R5)，颜色与物体均明显不同。", ORANGE_DK),
        ("k=5 稳健性：", "尽管两库检索文本差异巨大，EVCap 仍稳定输出同一句 “an advertisement for a can of paint”。", SLATE_800),
    ], font_size=9.1, bullet_color=BLUE, space_after=4, line_spacing=1.15)
    # Right k=7 shift alert box
    add_rect(sl, 8.78, 1.54, 3.96, 2.32, fill=RED_BG, border=RED_BD, border_pt=1.0, rounded=True, radius=0.05)
    add_textbox(sl, 8.90, 1.60, 3.72, 0.28, "⚠ 扩至 k=7 时的临界漂移现象：", font_size=9.8, color=RED_DK, bold=True, margin=(0,0,0,0))
    add_bullets(sl, 8.90, 1.90, 3.72, 1.90, [
        ("VideoUFO R6–R7 引入：", "“purple glasses and a bottle of alcohol” 与 “purple gloves holding a paint brush”。", RED_DK),
        ("VideoUFO k=7 输出骤变：", "变为 “an advertisement for the word purple”（CIDEr 0.6251→0.0902，Δ=-0.6164）。"),
        ("呼应整体曲线：", "解释为何 VideoUFO 在 k=5→7 跌幅达 -1.20！"),
    ], font_size=8.9, color=SLATE_900, bullet_color=RED, space_after=3.5, line_spacing=1.15)

    # Row 2: video7012 (y=4.12..6.98)
    c712 = cases["video7012"]
    p712, _ = _get_kf_paths(c712, kf_dir)
    add_card(sl, 0.45, 4.12, 12.43, 2.86,
             title="案例八：心理学/精神障碍访谈 video7012   |   k=1, 3, 5, 7 全预算输出一字不差（Δ=0.0000）",
             header_fill=BLUE, fill=WHITE, border=BLUE_BD, title_size=10.5, header_h=0.33)
    for i, kp in enumerate([p712[0], p712[2]]):
        kx = 0.58 + i * 1.56
        add_rect(sl, kx - 0.02, 4.54, 1.48, 1.12, fill=WHITE, border=SLATE_300, border_pt=0.8)
        sl.shapes.add_picture(str(kp), Inches(kx), Inches(4.56), width=Inches(1.44), height=Inches(1.08))
    add_textbox(sl, 0.58, 5.70, 3.04, 1.18,
                "GT 参考：discusses mental health / psychological disorders\n"
                "k=1,3,5,7 生成（全部一致，0.0818）：\n“a man is talking about psychology”",
                font_size=8.8, color=NAVY, bold=True, line_spacing=1.18, margin=(0,0,0,0))
    add_rect(sl, 3.74, 4.54, 4.90, 2.32, fill=SLATE_100, border=SLATE_200, border_pt=0.8, rounded=True, radius=0.05)
    add_bullets(sl, 3.84, 4.60, 4.70, 2.20, [
        ("MSR-VTT Top-5：", "clips from a talk show / tv show review / spanish hosts（均未出现 psychology）。", BLUE_DARK),
        ("VideoUFO Top-5：", "red arrow pointing to youtube / podcast speech bubble / black screen with red heart / token economics（完全离题，同样无 psychology）。", ORANGE_DK),
        ("全预算零变化：", "k=1/3/5/7 四个设置下两库均输出 “a man is talking about psychology”。", SLATE_800),
    ], font_size=9.1, bullet_color=BLUE, space_after=4, line_spacing=1.15)
    add_rect(sl, 8.78, 4.54, 3.96, 2.32, fill=BLUE_BG, border=BLUE_BD, border_pt=1.0, rounded=True, radius=0.05)
    add_textbox(sl, 8.90, 4.60, 3.72, 0.28, "与全测试集 52.6% 无差异率的联系：", font_size=9.8, color=BLUE_DARK, bold=True, margin=(0,0,0,0))
    add_bullets(sl, 8.90, 4.90, 3.72, 1.90, [
        ("检索并不总能左右解码：", "当视频视觉线索明确且外部检索未提供高竞争性的替代词时，模型在两库下会收敛到相同生成。"),
        ("解释“低检索相关性”：", "正因一半以上样本输出完全不变，任何只看检索端单指标的统计量与全集 ΔCIDEr 的相关性都必然被稀释（第 23 页验证）。"),
    ], font_size=8.9, color=SLATE_900, bullet_color=BLUE, space_after=4, line_spacing=1.16)

    set_notes(sl, """看完了 3 负 3 正六个极端案例，别忘了全测试集里占 52.6% 的大多数——无差异样本。这一页展示两个代表：
上面是 video7011（颜料罐广告），虽然 MSR-VTT 找的是紫色颜料罐、VideoUFO 找的是蓝黄水桶，k=5 时模型依然输出完全相同的 "an advertisement for a can of paint"。但很有意思的是，当预算扩到 k=7 后，VideoUFO 第 6、7 条引入了带 "purple" 的眼镜和手套，模型就被带偏成了 "an advertisement for the word purple"，分数骤降 0.62——这正好直观解释了为什么整体曲线上 VideoUFO 从 k=5 到 k=7 掉得格外快！
下面是 video7012（心理学访谈），两个库都没检出 psychology，VideoUFO 甚至全是 YouTube 箭头、红心、代币经济课，但 k=1、3、5、7 全部输出一字不差的 "a man is talking about psychology"。这和前面 52.6% 的零变化比例一起说明：检索只是影响生成的因素之一，模型是否真的采纳外部词，才是决定分数变化的关键。""")

    # ==========================================================================
    # SLIDE 19: 八个代表案例汇总与现象归纳
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "五 · 案例综合", "八个代表案例全景汇总与六类解释性现象归纳",
               "更换数据库带来的不是单一方向的“质量下降”，而是语义误导、粒度变化、风格偏移、实体补全与视觉抗噪并存。",
               "Slide 19 / 26", section_color=NAVY)

    # Left: 8-row structured comparison table
    headers = ["视频 ID", "画面场景", "MSR k5", "VUFO k5", "Δk5", "Δk7", "核心现象归纳（解释性）"]
    sum_rows = [
        ["video9141", "爬墙机器人", "3.228", "0.000", ("-3.228", RED, True), "-3.228", ("部分相关科技词误导（直接沿用 R3）", RED_DK, True)],
        ["video9422", "奥巴马演讲", "2.633", "0.662", ("-1.972", RED, True), "-1.972", ("多人物混杂致实体退化（非必错）", ORANGE_DK, True)],
        ["video7711", "排球比赛", "3.076", "1.173", ("-1.903", RED, True), "-1.903", ("语义正确，主动→被动风格偏移", TEAL, True)],
        ["video7361", "抚摸骆驼", "0.384", "2.273", ("+1.889", GREEN, True), "+0.134", ("长尾实体精准补全（k=7 原库追平）", GREEN, True)],
        ["video7846", "击打沙袋", "0.790", "2.698", ("+1.908", GREEN, True), "+2.610", ("视觉过滤无关广告；避开近义错宾", GREEN, True)],
        ["video9145", "折纸剑", "0.635", "3.299", ("+2.664", GREEN, True), "+2.553", ("两库均无 sword，视觉/先验主导", BLUE_DARK, True)],
        ["video7011", "颜料罐广告", "0.625", "0.625", ("0.000", SLATE_600, False), ("-0.616", RED, True), ("k=5 一致；k=7 受外库新词漂移", SLATE_700, False)],
        ["video7012", "心理学访谈", "0.082", "0.082", ("0.000", SLATE_600, False), "0.000", ("检索均离题，全 k 输出完全不变", SLATE_700, False)],
    ]
    add_styled_table(sl, 0.45, 1.12, 8.28, 4.96, headers, sum_rows,
                     col_widths=[0.95, 1.12, 0.68, 0.72, 0.74, 0.72, 3.35],
                     font_size=9.0, header_size=9.2,
                     aligns=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT],
                     highlight_rows={0: RED_BG, 1: ORANGE_BG, 2: TEAL_BG, 3: GREEN_BG, 4: GREEN_BG, 5: GREEN_BG})

    # Right: 6 Interpretive Patterns Card
    add_card(sl, 8.92, 1.12, 3.96, 4.96, title="六类解释性现象模式（非人工认证标签）",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=10.4, header_h=0.35)
    add_bullets(sl, 9.04, 1.56, 3.72, 4.44, [
        ("① 部分相关实体/场景误导：", "主题相近但装置错位（video9141），最具破坏力。", RED_DK),
        ("② 多实体混杂致描述变粗：", "同场景多名人竞争使专名丢失（video9422）。", ORANGE_DK),
        ("③ 语义等价的表达风格偏移：", "载体/名词化语料诱发被动句式（video7711）。", TEAL),
        ("④ 长尾实体精准补全收益：", "大库覆盖小库稀缺实体（video7361）。", GREEN),
        ("⑤ 视觉抗无关噪音与审慎归因：", "离题广告易过滤，好词未必来自检索（7846/9145）。", BLUE_DARK),
        ("⑥ 稳健不变与 k 扩张敏感：", "半数稳健，但 k=7 更易触及偏移阈值（7011/7012）。", SLATE_700),
    ], font_size=9.5, bullet_color=NAVY, space_after=7, line_spacing=1.18)

    # Bottom Boundary Bar
    add_rect(sl, 0.45, 6.22, 12.43, 0.76, fill=AMBER_BG, border=AMBER_BD, border_pt=1.0, rounded=True, radius=0.06)
    add_textbox(sl, 0.62, 6.27, 12.10, 0.66,
                "【严格边界声明】上述六类模式是基于真实案例文本归纳的“解释性分类框架”，未经独立多人人工标注与一致性检验；"
                "因此不可宣称全数据集中各模式的具体占比。接下来我们将把视角从 8 个案例扩展到全部 2,690 条测试视频的定量分布。",
                font_size=9.8, color=AMBER_DK, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20, margin=(0,0,0,0))

    set_notes(sl, """这一页把刚才 8 个代表案例汇总在一张总表里，提炼出六种解释性现象模式：
负向方面，至少存在三种性质截然不同的原因——部分相关误导（video9141）、多主体混杂致粒度退化（video9422）、以及语义完全正确但句式风格偏离（video7711）。
正向和中性方面，大库确实能补全长尾实体（video7361），模型视觉能过滤掉离谱广告（video7846），好词未必来自检索（video9145），并且超过一半样本保持稳健不变但在 k=7 更易触发临界漂移（video7011）。
再次强调底部黄框的边界：这六类模式是辅助理解的解释性归纳，并非经过多人验证的人工标注类别。下面进入定量部分：在全部 2,690 条测试视频上，两个数据库检索出来的文本究竟存在哪些系统性统计差异？""")

    # ==========================================================================
    # SLIDE 20: 全测试集统计（一）：检索证据长度与信息预算
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "六 · 全集统计 1/4", "全测试集统计（一）：检索证据长度与输入信息预算",
               "相同 k 下，VideoUFO 输入模型的英文总词数比 MSR-VTT 多出 56%–63%，系统性增加了上下文长度与非核心修饰词。",
               "Slide 20 / 26", section_color=ORANGE)

    # Left: Chart s20
    add_rect(sl, 0.45, 1.12, 7.80, 4.86, fill=WHITE, border=SLATE_300, border_pt=0.85, rounded=True, radius=0.04)
    sl.shapes.add_picture(str(chart_dir / "chart_s20_evidence_length.png"), Inches(0.54), Inches(1.22), width=Inches(7.62))

    # Right Top: Key Takeaways
    add_card(sl, 8.42, 1.12, 4.46, 3.22, title="为什么 VideoUFO 证据长了近六成？",
             header_fill=ORANGE, fill=WHITE, border=ORANGE_BD, title_size=10.8, header_h=0.35)
    add_bullets(sl, 8.54, 1.56, 4.22, 2.70, [
        ("k=5 总词数 +57.7%：", "MSR-VTT 平均 33.84 词（单句 6.77 词），VideoUFO 达 53.38 词（单句 10.68 词）。"),
        ("k=7 膨胀至 77.94 词：", "比 MSR-VTT（49.88 词）多出 28 个词，相当于在同样 k=7 下多塞进约 4 条 MSR-VTT 句子的文本量。"),
        ("句长随 k 递增：", "两库均呈现“排名越靠后句子越长”趋势，VideoUFO 单句均长从 k=1 的 9.37 词升至 k=7 的 11.13 词。"),
        ("额外词多为背景/载体修饰：", "如 “on a television screen / with a blue background / an advertisement for...”。"),
    ], font_size=9.8, bullet_color=ORANGE, space_after=6, line_spacing=1.18)

    # Right Bottom: Word Count vs Real Vicuna Token distinction
    add_card(sl, 8.42, 4.48, 4.46, 2.50, title="严格口径区分：词数 ≠ 真实 Token 数",
             header_fill=NAVY_MID, fill=SLATE_100, border=SLATE_300, title_size=10.4, accent_top=True)
    add_bullets(sl, 8.54, 4.92, 4.22, 1.98, [
        ("本图计量为英文词数（Word Count）：", "源于 RETRIEVAL_DISTRIBUTION_STATS.json，不混称为 Token 数。"),
        ("真实 Vicuna Tokenizer 参照（dev300, k=7）：", "在 P2 门禁实测中，VideoUFO k=7 完整渲染 Prompt 经真实 Vicuna 分词器裁剪 20% 后仍达 105.1 tokens（过滤前约 134 tokens），印证真实输入预算负担显著更重。"),
    ], font_size=9.3, color=SLATE_800, bullet_color=NAVY_MID, space_after=5, line_spacing=1.18)

    # Bottom left insight bar
    add_rect(sl, 0.45, 6.10, 7.80, 0.88, fill=ORANGE_BG, border=ORANGE_BD, border_pt=0.9, rounded=True, radius=0.06)
    add_textbox(sl, 0.60, 6.16, 7.50, 0.76,
                "【核心启示】名义上两边都输入 k=5 或 k=7 条字幕，但实际上喂给 EVCap 的“真实文本信息量”完全不在同一量级；"
                "在没有句内过滤的情况下，VideoUFO k=7 近 78 词的长背景显著放大了模型被局部修饰语或模板牵引的风险。",
                font_size=9.7, color=ORANGE_DK, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20, margin=(0,0,0,0))

    set_notes(sl, """从这页开始，我们把视线从 8 个典型案例拉回到全部 2,690 条测试视频，检验是否存在系统性的统计差异。
最直观的第一个差异就是证据长度。左图可以看到，在 k=1、3、5、7 每一个预算下，VideoUFO 送入模型的总英文词数都比 MSR-VTT 多了 56% 到 63%。以 k=5 为例，MSR-VTT 平均是 33.84 个词（每句 6.77 词），而 VideoUFO 高达 53.38 个词（每句 10.68 词），多出整整 57.7%；到了 k=7，VideoUFO 更是膨胀到 77.94 词，比 MSR-VTT 多出 28 个词！
这里我按严谨口径特别区分：这张图报告的是英文词数，不直接混称为模型 Token 数；但在我们另一侧用真实 Vicuna 分词器测过的 dev300 k=7 数据里，裁剪 20% 后完整 Prompt 仍有约 105 个真实 Token（原长约 134 Token），同样印证了真实输入预算显著膨胀。名义上同是 k=5 或 k=7，实际上模型承受的文本负担差了一大截。""")

    # ==========================================================================
    # SLIDE 21: 全测试集统计（二）：证据冗余度与参考词面匹配
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "六 · 全集统计 2/4", "全测试集统计（二）：证据冗余度与参考字幕词面匹配（k=5）",
               "VideoUFO 并非“机械重复”，而是句间主题/背景词重叠更高，同时大量额外词汇落在 MSR-VTT 参考词表之外。",
               "Slide 21 / 26", section_color=ORANGE)

    # Left: Chart s21
    add_rect(sl, 0.45, 1.12, 7.65, 4.78, fill=WHITE, border=SLATE_300, border_pt=0.85, rounded=True, radius=0.04)
    sl.shapes.add_picture(str(chart_dir / "chart_s21_redundancy_gt_match.png"), Inches(0.54), Inches(1.22), width=Inches(7.48))

    # Right Top: Redundancy interpretation
    add_card(sl, 8.28, 1.12, 4.60, 2.38, title="① 高 Jaccard + 低近重复 = 模板/背景词重叠",
             header_fill=ORANGE, fill=WHITE, border=ORANGE_BD, title_size=10.5, header_h=0.33)
    add_bullets(sl, 8.40, 1.52, 4.36, 1.90, [
        ("句间内容词 Jaccard 更高：", "VideoUFO 为 0.291 vs MSR-VTT 0.222（相对高出 +31%）。"),
        ("但近重复句对率几乎一致：", "Jaccard ≥ 0.85 的近重复对仅 0.0211 vs 0.0220（完全重复率均为 0）。"),
        ("含义：", "并非简单复制同一句话，而是多条长句反复共现相似的场景/载体/模板词汇（如 video7711 的 tv screen / volleyball game）。"),
    ], font_size=9.5, bullet_color=ORANGE, space_after=5, line_spacing=1.16)

    # Right Bottom: GT alignment + Complementary unique GT terms
    add_card(sl, 8.28, 3.64, 4.60, 3.34, title="② 词面精度稀释，但两库互有独特知识！",
             header_fill=BLUE, fill=WHITE, border=BLUE_BD, title_size=10.5, header_h=0.33)
    add_bullets(sl, 8.40, 4.04, 4.36, 2.86, [
        ("GT 词精确率与 ROUGE-L 显著偏低：", "精确率 0.2775 vs 0.3674（-0.090）；最大 ROUGE-L 0.2004 vs 0.2777（-0.077）——长句中更高比例的词落在参考表达之外。"),
        ("GT 词召回率仅微弱偏低：", "0.0819 vs 0.0889，说明大库并没有丢失核心主题覆盖。"),
        ("重要正向统计（互有独特 GT 词）：", "在 2,227 / 2,690 条视频中，VideoUFO Top-5 提供了 MSR-VTT 缺失的官方参考词（均值 2.23 词/条），且 933 条最终字幕实际采用了至少 1 词（41.9%）！"),
        ("双向互补：", "反之 MSR-VTT 在 2,364 条视频中提供独特 GT 词（889 条被最终字幕采纳，37.6%）。"),
    ], font_size=9.3, bullet_color=BLUE, space_after=5, line_spacing=1.16)

    # Bottom left explanation
    add_rect(sl, 0.45, 6.04, 7.65, 0.94, fill=SLATE_100, border=SLATE_300, border_pt=0.8, rounded=True, radius=0.06)
    add_textbox(sl, 0.60, 6.10, 7.35, 0.82,
                "【指标口径说明】此处 GT 词召回、精确率与 ROUGE-L 衡量的是检索证据与 5 条参考字幕集合的“词面重合度”，"
                "主要反映语料域风格与表述贴合度，不能直接等同于检索内容的语义正确性；此外两库原始 X-CLIP 相似度量纲不同（~26 vs ~0.26），绝不做直接跨库数值对比。",
                font_size=9.1, color=SLATE_700, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20, margin=(0,0,0,0))

    set_notes(sl, """第二个全集统计维度是证据内部的冗余度和与参考字幕的词面匹配。
左图前半部分看冗余：VideoUFO 的句间内容词 Jaccard 重叠是 0.291，显著高于 MSR-VTT 的 0.222；但是两库的近重复句对率几乎一模一样（都是 2.1%–2.2% 左右），完全重复率均为 0。这说明 VideoUFO 并不是机械地把同一句话重复五遍，而是多条较长句子反复共现相同的背景模板词或载体词。
左图后半部分看参考词面匹配：VideoUFO 的 GT 词召回率只略低一点（0.0819 vs 0.0889），但 GT 词精确率从 0.3674 降到 0.2775，最大 ROUGE-L 从 0.2777 降到 0.2004——也就是说，多出来那近 60% 的词，大部分都落在 MSR-VTT 参考标注词表之外，稀释了有效线索密度。
与此同时，右下角有一个非常值得强调的平衡数据：在 2,690 条视频中，多达 2,227 条视频的 VideoUFO Top-5 提供了原库没检到的参考词，并且有 933 条最终字幕真正用上了这些词！这从全集层面再次证明：大库不是无用的垃圾库，而是“有效新线索与域外冗余词混杂在一起”。""")

    # ==========================================================================
    # SLIDE 22: 全测试集统计（三）：最终生成字幕的结构变化
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "六 · 全集统计 3/4", "全测试集统计（三）：更换数据库如何改变最终生成字幕？",
               "VideoUFO 使生成字幕持续变长、对参考词表的精确率下滑，并显著推高“仅源于检索证据的参考外新词”比例。",
               "Slide 22 / 26", section_color=ORANGE)

    # Top wide 3-panel chart
    add_rect(sl, 0.45, 1.10, 12.43, 3.86, fill=WHITE, border=SLATE_300, border_pt=0.85, rounded=True, radius=0.04)
    sl.shapes.add_picture(str(chart_dir / "chart_s22_generated_caption_shift.png"), Inches(0.72), Inches(1.16), width=Inches(11.88))

    # Bottom 3 cards matching the 3 panels
    b_cards = [
        ("① 生成字幕显著变长", ORANGE, [
            ("k=5：7.31 → 7.93 词：", "MSR-VTT 在 k=1..7 间稳定在 7.3 词左右，VideoUFO 则持续拉长至 8.34 词（k=7）。"),
            ("完全匹配参考句率下降：", "与某条官方参考逐字一致的比例在 k=5 从 8.66% 降至 7.51%（k=7 为 8.44% vs 7.25%）。"),
        ]),
        ("② 参考外新词注入翻倍", RED, [
            ("k=5 几乎翻倍（7.8% → 13.6%）：", "“仅源于证据的参考外新词率”在 k=5 几乎翻倍，并在 k=7 攀升至 17.5%（对比原库 10.3%）！"),
            ("精准对应 k=5→7 跌幅：", "随着 k 增大，更多 VideoUFO 域外词汇被实际写进最终字幕，直接呼应第 5 页 k=7 加速下滑。"),
        ]),
        ("③ 严守语言与事实边界", TEAL, [
            ("参考外新词 ≠ 事实错误：", "该指标统计的是“出现在检索证据但不在 5 条参考字幕中的内容词”——既可能包含误导词（如 robotic arm），也可能包含属实的细化词或风格词！"),
            ("无法仅靠词表断定幻觉比例：", "定量区分真实错误与合理改写，未来仍需语义/事实评估或人工抽检。"),
        ]),
    ]
    cw = 3.99; gap = 0.23
    for i, (tit, acc, blts) in enumerate(b_cards):
        cx = 0.45 + i * (cw + gap)
        add_card(sl, cx, 5.06, cw, 1.94, title=tit, header_fill=acc, fill=WHITE, border=SLATE_300,
                 title_size=10.6, accent_top=True)
        add_bullets(sl, cx + 0.10, 5.46, cw - 0.20, 1.48, blts, font_size=9.3, bullet_color=acc,
                    space_after=4, line_spacing=1.16)

    set_notes(sl, """刚刚看了输入证据的变化，这一页直接看最终生成出来的 2,690 条字幕发生了什么结构性变化。
上面三张小图按 k=1、3、5、7 画出三个关键指标：
第一张图看生成长度：MSR-VTT 的输出非常克制，无论 k 怎么变，始终稳定在 7.3 个词左右；而 VideoUFO 会把生成字幕持续拉长，k=5 时 7.93 词，到了 k=7 达到 8.34 词。
第二张图看生成内容词相对参考字幕的精确率：k=5 时从 82.7% 降到 81.4%，k=7 进一步跌至 80.2%。
最醒目的是第三张图——“仅源于检索证据的参考外新词率”：k=5 时从 7.8% 几乎翻倍到 13.6%，k=7 更是一路攀升到 17.5%！这与前面 VideoUFO 从 k=5 到 k=7 成绩骤降 1.20 分高度同步。
当然我们依然坚持右下角的科学边界：所谓“参考外新词”，只是不在人工参考词表里的词，里面既可能有像 robotic arm 这样的错误，也可能有像“穿着蓝衬衫”这样的属实细节，不能直接画等号成事实错误。""")

    # ==========================================================================
    # SLIDE 23: 哪些统计特征真正与样本分数变化相关？
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "六 · 全集统计 4/4", "哪些统计特征真正与样本级 ΔCIDEr 相关？（k=5, N=2,690）",
               "单一检索端特征与分数差的相关性全部极弱（|ρ|<0.1）；真正强相关的是模型最终是否采纳了参考外词汇。",
               "Slide 23 / 26", section_color=ORANGE)

    # Left: Chart s23
    add_rect(sl, 0.45, 1.12, 7.85, 4.98, fill=WHITE, border=SLATE_300, border_pt=0.85, rounded=True, radius=0.04)
    sl.shapes.add_picture(str(chart_dir / "chart_s23_spearman_correlations.png"), Inches(0.52), Inches(1.18), width=Inches(7.70))

    # Right Top: Key Finding 1
    add_card(sl, 8.48, 1.12, 4.40, 2.48, title="核心发现 ①：为何检索端单特征均弱相关？",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=10.5, header_h=0.33)
    add_bullets(sl, 8.60, 1.52, 4.16, 2.00, [
        ("所有检索差特征 |ρ| < 0.1：", "总词数差 -0.041、Jaccard 差 +0.039、GT 词精确率差 +0.081、ROUGE-L 差 +0.074、重排序分差 +0.047。"),
        ("原因一（52.6% 零变化缓冲）：", "超半数视频不管检索怎么变都输出相同字幕，天然压低了输入侧特征的边际相关。"),
        ("原因二（关键在“是否被采纳”）：", "单看检索长不长、重复多不多不足以预测输赢，真正起作用的是具体误导词/模板词在结合视觉后是否进入最终解码。"),
    ], font_size=9.3, bullet_color=NAVY, space_after=4.5, line_spacing=1.15)

    # Right Middle: Key Finding 2 + Non-causation warning
    add_card(sl, 8.48, 3.74, 4.40, 3.24, title="核心发现 ②：生成端强相关与严守非因果边界",
             header_fill=RED, fill=RED_BG, border=RED_BD, title_size=10.5, header_h=0.33)
    add_bullets(sl, 8.60, 4.14, 4.16, 2.76, [
        ("生成端呈现强相关：", "最终字幕 GT 精确率差 ρ = +0.441、参考外新词数差 ρ = -0.417、GT 召回差 ρ = +0.297、证据独有参考外新词率差 ρ = -0.139（k=7 进一步升至 -0.236）。"),
        ("⚠ 严格方法论警示（非独立因果）：", "上述生成端特征与样本 ΔCIDEr 共享同一条最终字幕和同一组官方参考字幕，存在统计定义上的内生耦合！"),
        ("准确解读：", "该结果属于描述性验证——它表明分数变化主要通过“生成字幕词汇偏离参考表达”体现，但不可表述为已经证明的独立因果机制。"),
    ], font_size=9.3, color=SLATE_900, bullet_color=RED, space_after=5, line_spacing=1.16)

    # Bottom left within-DB note
    add_rect(sl, 0.45, 6.22, 7.85, 0.76, fill=BLUE_BG, border=BLUE_BD, border_pt=0.9, rounded=True, radius=0.06)
    add_textbox(sl, 0.60, 6.28, 7.55, 0.64,
                "【对照补充：库内相关性并不弱】在单个数据库内部，检索证据 GT 词召回与样本 CIDEr 呈中等正相关（MSR-VTT ρ=+0.418；VideoUFO ρ=+0.371），"
                "说明检索质量本身在库内确实与生成高度关联，只是跨库差分后受 52.6% 无差异样本与非线性采纳机制影响而显著减弱。",
                font_size=9.1, color=BLUE_DARK, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18, margin=(0,0,0,0))

    set_notes(sl, """接下来我们做了一项非常关键的检验：把各种检索端和生成端特征的跨库差值，和 2,690 条视频的样本级 ΔCIDEr 算了一遍 Spearman 相关系数。
结果非常发人深省：上面灰色那 7 条，是所有单一检索端特征——总词数差、Jaccard 差、重排序分差、甚至证据本身的 GT 精确率与 ROUGE-L 差——它们与最终分数差的相关系数全部落在 ±0.1 以内！
为什么会这样？一方面因为有 52.6% 的视频输出完全不变，另一方面说明“长度变长”或“冗余变高”并不是机械地线性扣分，真正决定这一条视频会不会掉分，取决于模型在结合视频画面之后，有没有实际把那些域外词或错位词写进最终字幕里。
所以看下方绿色和红色柱子，生成端特征呈现出很强的相关（+0.441、-0.417、-0.139）。但这里我们必须主动向姜老师点明一个统计边界：因为生成端特征和 CIDEr 共享同一条最终字幕与同一套参考字幕，这种强相关在数学上存在内生耦合，它只是描述性的行为印证，绝对不能当成独立的因果证明。""")

    # ==========================================================================
    # SLIDE 24: 阶段性科学结论与证据边界（三栏布局）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "七 · 综合研判", "阶段性科学结论与证据边界：事实、解释与开放问题",
               "坚持客观、中立的科研口径：不将结果简化为“VideoUFO 质量差”，也不在缺乏因果消融前过度解读。",
               "Slide 24 / 26", section_color=NAVY)

    cols = [
        ("第一栏：已经确认的观察事实", BLUE, BLUE_BG, BLUE_BD, [
            ("跨库分数差距稳定存在：", "在独立 test2690 上，k=1,3,5,7 四档中 VideoUFO FULL 均低于 MSR-VTT（Δ=-0.40 至 -2.34），且 k=5→7 跌幅显著更大（-1.20 vs -0.07）。"),
            ("样本分布高度非均匀：", "k=5 时 52.6% 得分无差异，23.4% 变好、24.1% 变差；均分落后由负尾损失更大驱动。"),
            ("检索证据存在系统性形态差异：", "VideoUFO 证据长约 58%、句间 Jaccard 更高、参考词精确率更低，但同时在 2,227 条视频上提供了原库缺失的独特参考词。"),
            ("生成端同步偏移：", "VideoUFO 下最终字幕更长，证据独有参考外新词率由 7.8% 升至 13.6%（k=7 达 17.5%）。"),
        ]),
        ("第二栏：能够解释现象的候选机制", ORANGE, ORANGE_BG, ORANGE_BD, [
            ("部分相关但局部错位的语义误导：", "如 video9141（爬树机器人→实验室机械臂），大库召回主题贴近但具体装置错位的流畅长句，更易骗过视觉过滤。"),
            ("多实体竞争导致专名粒度退化：", "如 video9422（Obama 与 Putin/Zuckerberg 混杂），模型倾向回退为更笼统的头衔。"),
            ("域风格与载体修饰引发句式迁移：", "如 video7711（television screen / volleyball game），即便语义完全准确，被动/名词化风格也会压低参考 n-gram 匹配分。"),
            ("整句拼接下的信息预算膨胀：", "原论文仅在重排序阶段用短语打分，实际输入仍是整句，k=7 近 78 词大幅增加干扰暴露面。"),
        ]),
        ("第三栏：尚未被证明的开放问题", SLATE_700, SLATE_100, SLATE_300, [
            ("缺乏严格因果消融：", "当前属于观测与诊断证据，尚不能仅凭相关性证明“长度”或“某类修饰词”是造成降分的独立因果根因。"),
            ("语义错误 vs 风格差异的真实占比未知：", "CIDEr 无法自动区分幻觉与同义改写，尚未做大规模人工事实核查。"),
            ("跨系统外推边界：", "本结论针对当前冻结 EVCap Text-only + X-CLIP + 原论文重排序系统，不自动推广至所有多模态大模型或检索器。"),
            ("绝非“应放弃外部大库”：", "23.4% 样本变好及 933 条采纳大库独有参考词说明，大库知识有真实价值，核心是如何提纯利用。"),
        ]),
    ]

    cw = 3.98; gap = 0.245
    for idx, (tit, col, bg, bd, blts) in enumerate(cols):
        cx = 0.45 + idx * (cw + gap)
        add_card(sl, cx, 1.14, cw, 5.84, title=tit, header_fill=col, fill=bg, border=bd,
                 title_size=11.0, header_h=0.40)
        add_bullets(sl, cx + 0.12, 1.66, cw - 0.24, 5.20, blts, font_size=10.0,
                    color=SLATE_900, bullet_color=col, space_after=9, line_spacing=1.22)

    set_notes(sl, """在介绍下一步研究思路之前，我们用这三栏把今天的科学判断严格分层：
第一栏蓝色，是我们用 2,690 条数据和校验通过的真实产出已经确凿确认的观察事实——包括各 k 下的跨库差距、k=5 到 7 跌幅分化、半数无差异与负尾拉低、以及证据变长和生成端参考外新词率翻倍。
第二栏橙色，是由 8 个深度案例与全集分布共同指向的候选解释机制——部分相关误导、多主体竞争退化、域风格偏移以及整句输入下的长度膨胀。
第三栏灰色，是我们明确守住的科学边界——这些发现目前属于诊断性证据，尚未完成独立因果消融，也不能量化全测试集里语义错误与风格偏移的精确比例。更重要的是，我们绝不把结论写成“VideoUFO 质量差、应该退回 MSR-VTT”，因为大库确实带来了原库没有的长尾实体知识，真正的科研问题是：如何把整句里的有效线索留下来、把高风险修饰语滤出去？""")

    # ==========================================================================
    # SLIDE 25: 后续研究方向：从整句选择到细粒度证据筛选（QFES）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "八 · 后续方向", "后续研究方向：从整句重排序走向细粒度证据筛选（QFES）",
               "既然大库兼具“长尾实体价值”与“长句修饰干扰”，下一阶段尝试在句内层面筛选保留有效片段、控制真实 Token 预算。",
               "Slide 25 / 26", section_color=TEAL)

    # Top comparison diagram: Original Whole-Caption vs QFES Fine-Grained Selection
    # Row 1: Original Paper (y=1.12..2.22)
    add_rect(sl, 0.45, 1.12, 12.43, 1.06, fill=SLATE_100, border=SLATE_300, border_pt=0.9, rounded=True, radius=0.06)
    add_pill(sl, 0.58, 1.46, 1.85, 0.36, "原论文机制（现有）", fill=SLATE_600, text_color=WHITE, font_size=9.8)
    orig_nodes = [
        (2.58, "Top-20 候选字幕", 2.00, WHITE, SLATE_300, SLATE_800),
        (4.92, "短语级 ROUGE\n整句质量重排序", 2.15, WHITE, SLATE_300, SLATE_800),
        (7.42, "保留 Top-k 完整句子\n（载体/无关修饰全量进入）", 2.65, RED_BG, RED_BD, RED_DK),
        (10.42, "EVCap 生成", 2.28, WHITE, SLATE_300, SLATE_800),
    ]
    for nx, txt, nw, bg, bd, fg_c in orig_nodes:
        add_rect(sl, nx, 1.24, nw, 0.80, fill=bg, border=bd, border_pt=1.0, rounded=True, radius=0.08)
        add_textbox(sl, nx + 0.05, 1.27, nw - 0.10, 0.74, txt, font_size=9.5, color=fg_c, bold=True,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))
    for ax in (4.63, 7.12, 10.12):
        add_arrow(sl, ax, 1.53, 0.24, 0.22, "right", SLATE_500)

    # Row 2: QFES (y=2.30..3.64)
    add_rect(sl, 0.45, 2.30, 12.43, 1.32, fill=TEAL_BG, border=TEAL_BD, border_pt=1.2, rounded=True, radius=0.06)
    add_pill(sl, 0.58, 2.78, 1.85, 0.36, "QFES 研究思路", fill=TEAL, text_color=WHITE, font_size=9.8)
    qfes_nodes = [
        (2.58, "① 句内语法分解\n识别可删修饰片段\n保护主谓与否定词", 2.15, WHITE, TEAL_BD, NAVY),
        (5.04, "② 双信号联合打分\n查询视频视觉相关\n+ 候选文本共识支持", 2.32, WHITE, TEAL_BD, NAVY),
        (7.68, "③ 真实 Token 预算裁剪\n保留高相关核心实体\n删除高噪音载体修饰", 2.48, GREEN_BG, GREEN_BD, GREEN),
        (10.48, "④ 严格对照验证\n对比整句预算 F1\n与随机删除 F2", 2.22, WHITE, TEAL_BD, NAVY),
    ]
    for nx, txt, nw, bg, bd, fg_c in qfes_nodes:
        add_rect(sl, nx, 2.44, nw, 1.04, fill=bg, border=bd, border_pt=1.1, rounded=True, radius=0.08)
        add_textbox(sl, nx + 0.05, 2.48, nw - 0.10, 0.96, txt, font_size=9.2, color=fg_c, bold=True,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.16, margin=(0,0,0,0))
    for ax in (4.77, 7.40, 10.20):
        add_arrow(sl, ax, 2.84, 0.23, 0.22, "right", TEAL)

    # Middle-Left: Intuitive link back to video9141 & video7361
    add_card(sl, 0.45, 3.78, 6.00, 2.22, title="从本轮真实案例出发的直观动机（非测试结果承诺）",
             header_fill=NAVY_MID, fill=WHITE, border=SLATE_300, title_size=10.5, accent_top=True)
    add_bullets(sl, 0.60, 4.20, 5.70, 1.72, [
        ("针对 video7361（骆驼）类长尾收益：", "在 “A screen shot of a camel on a blue background” 中，希望保留与视频画面高相关的核心实体 “camel”，剔除 “screen shot / blue background / caption on it” 等载体噪声。"),
        ("针对 video9141（机器人）类局部误导：", "检验结合当前查询视频视觉相关性打分后，能否压低与画面不符的 “in a laboratory / medical images / music production software” 等局部错位片段权重。"),
    ], font_size=9.7, bullet_color=NAVY_MID, space_after=6, line_spacing=1.18)

    # Middle-Right: P2_GATE_RESULT.json factual status box
    gr = p2_gate["gate_report"]
    bc = p2_gate["interpretation"]["baseline_cross_check"]
    add_card(sl, 6.65, 3.78, 6.23, 2.22, title="当前真实工程进度：dev300 开发集门禁核查（P2_GATE_RESULT.json）",
             header_fill=TEAL, fill=WHITE, border=TEAL_BD, title_size=10.3, accent_top=True)
    add_bullets(sl, 6.80, 4.20, 5.93, 1.72, [
        ("门禁状态：", f"PASS_P2_FORMAL_AUTHORIZED（4 项工程与预算门禁均通过，真实 Vicuna 分词器误差 0.31%，零数据泄漏）。"),
        ("冻结超参（仅在 dev300 确定）：", f"视觉权重 α = {gr['frozen_hyperparams']['alpha']}，删减比例 = {int(gr['frozen_hyperparams']['deletion_ratio']*100)}%（渲染后均长 105.1 tokens）。"),
        ("dev300 门禁参考分（CIDEr×100）：", f"F5 联合筛选 {gr['dev300_cider_by_method_x100']['f5_qfes_joint']:.2f} vs 同轮 Original k=7 {gr['dev300_original_k7_cider_x100']:.2f}（+{gr['dev300_gain_vs_original_k7']:.2f}；vs P0 k=7 {bc['p0_full2990_run_restricted_to_dev300_cider_x100']:.2f} +{bc['qefs_gain_vs_p0_baseline']:.2f}；vs 随机删减均值 64.56 +{gr['dev300_gain_vs_random_mean']:.2f}）。"),
    ], font_size=9.4, bullet_color=TEAL, space_after=5, line_spacing=1.16)

    # Bottom STRICT scientific caution banner
    add_rect(sl, 0.45, 6.12, 12.43, 0.86, fill=RED_BG, border=RED_BD, border_pt=1.3, rounded=True, radius=0.06)
    add_textbox(sl, 0.62, 6.17, 12.10, 0.76,
                "【严格科学边界声明】P2_GATE_RESULT.json 中的通过状态与 dev300 数值，仅表示 QFES 工程实现与预算对齐达标、获准进入独立测试集正式实验，"
                "绝不等于已经证明 QFES 在 test2690 上有效！独立测试集正式结果尚未产出，我们不预设其必然获得正收益。",
                font_size=10.0, color=RED_DK, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20, margin=(0,0,0,0))

    set_notes(sl, """基于今天看到的证据，自然引出我们下一步正在推进的研究思路：细粒度证据选择（QFES）。
上方两条流程图把区别画得很清楚：原论文只在重排序时用短语算分，最终送给 EVCap 的还是完整句子，所以 VideoUFO 里那些很长的背景、屏幕、广告修饰语全都原封不动进了 Prompt；而 QFES 试图在句内做语法分解，结合当前查询视频的视觉相关性与候选共识支持度，在保护主谓核心和否定词的前提下，按真实 Vicuna Token 预算删去低相关修饰片段，并且严格设置整句长度对照 F1 和随机删除对照 F2。
直观上，比如骆驼那个案例，我们希望留下 "camel" 而去掉 "screen shot / blue background"；在机器人案例里，希望压低和画面不符的 "in a laboratory" 等错位片段。
右下角如实报告一下当前服务器进度：QFES 刚刚在 300 条 dev300 开发集上通过了 4 项工程与预算匹配门禁（状态为 PASS_P2_FORMAL_AUTHORIZED），锁定了超参。但必须用红框郑重说明：dev300 过门禁只代表获准启动正式评估，绝不证明 QFES 在独立测试集 test2690 上一定有效，我们后续会以独立测试集客观结果为准。""")

    # ==========================================================================
    # SLIDE 26: 核心结论与向姜老师请教的三个问题
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "九 · 总结与请教", "核心结论回顾与向姜老师请教的三个关键问题",
               "回答核心疑问之后，希望听取导师关于后续方法优先级、评估维度补充与实验资源分配的指导意见。",
               "Slide 26 / 26", section_color=NAVY)

    # Left Column: 3 Core Takeaways (x=0.45..6.40)
    add_textbox(sl, 0.45, 1.10, 5.95, 0.34, "一、对“为何换大库后效果不如原库”的三点核心回答",
                font_size=12.5, color=NAVY, bold=True, margin=(0,0,0,0))

    takeaways = [
        ("结论 1 · 不是新库全盘更差，而是负尾拉低均分", BLUE, BLUE_BG, BLUE_BD,
         "2,690 条独立测试视频中 52.6% 结果无差异，变好（23.4%）与变差（24.1%）数量几乎相当；VideoUFO 在 2,227 条视频上提供了原库缺失的参考词，但少数大幅失分案例（负尾更厚）与 k=7 扩张退化拉低了均值。"),
        ("结论 2 · 失分由语义误导、粒度退化与风格偏移共同构成", ORANGE, ORANGE_BG, ORANGE_BD,
         "案例剖析表明，除类似 video9141 的部分相关语义误导外，还有大量低分来自主体混杂导致描述变粗（video9422）或语义完全属实的语态/风格变化（video7711），不可笼统归咎于幻觉。"),
        ("结论 3 · 证据膨胀 + 参考外词采纳是可量化统计线索", TEAL, TEAL_BG, TEAL_BD,
         "相同 k 下 VideoUFO 词数多约 58%，生成字幕变长且仅源于证据的参考外新词率几乎翻倍（7.8%→13.6%，k=7 达 17.5%）；下一步价值在于提纯大库线索，而非简单退回小库。"),
    ]
    y_cur = 1.50
    for tit, col, bg, bd, txt in takeaways:
        add_card(sl, 0.45, y_cur, 5.95, 1.70, title=tit, header_fill=col, fill=bg, border=bd,
                 title_size=10.6, header_h=0.33)
        add_textbox(sl, 0.58, y_cur + 0.39, 5.68, 1.24, txt, font_size=9.9, color=SLATE_900,
                    line_spacing=1.22, margin=(0,0,0,0))
        y_cur += 1.84

    # Right Column: 3 Focused Questions for Professor Jiang (x=6.72..12.88)
    add_textbox(sl, 6.72, 1.10, 6.16, 0.34, "二、向姜老师请教的三个后续研究决策问题",
                font_size=12.5, color=ORANGE_DK, bold=True, margin=(0,0,0,0))

    questions = [
        ("问题 1 · 语义错误 vs 风格差异：是否需要小规模人工评估？", NAVY,
         "案例三（video7711）表明 CIDEr 无法区分“真正看错”与“表达风格偏离”。您建议我们从 2,690 条里做一轮固定抽样的人工盲评（或引入超越 n-gram 的语义/事实评价指标），来定量拆解大库降分的真实构成吗？"),
        ("问题 2 · 句内细粒度筛选（QFES）的推进节奏", BLUE,
         "当前 QFES 已完成 dev300 门禁准备进入正式测试。若在 test2690 上验证有效，您更希望优先探索跨数据库规模泛化（10K→FULL），还是优先验证其跨模型/跨数据集（如 MSVD、跨模态融合）的通用性？"),
        ("问题 3 · 如何定位大库价值与自适应预算（k=5→7 退化）？", ORANGE,
         "既然视频在大库下呈现 23.4% 变好 / 52.6% 不变 / 24.1% 变差的显著异质性，您认为将“细粒度内容筛选”与“按查询自适应决定预算/来源库路由”结合，是否是值得深挖的主线？"),
    ]
    y_cur = 1.50
    for qtit, qcol, qtxt in questions:
        add_card(sl, 6.72, y_cur, 6.16, 1.70, title=qtit, header_fill=qcol, fill=WHITE, border=SLATE_300,
                 title_size=10.6, accent_top=True)
        add_textbox(sl, 6.86, y_cur + 0.44, 5.88, 1.18, qtxt, font_size=9.9, color=SLATE_800,
                    line_spacing=1.24, margin=(0,0,0,0))
        y_cur += 1.84

    set_notes(sl, """最后用一页总结我们今天对您问题的三点核心回答，并向您请教三个方向性问题。
三点核心结论：第一，更换百万级 VideoUFO 并不是全面变差，一半以上视频完全不变，变好和变差数量基本相当，均分落后主要由负尾大幅失分和 k=7 退化驱动；第二，失分案例里混合了真正语义误导、实体粒度变粗和纯表达风格偏移三类不同现象，不能一概视为幻觉；第三，全集统计显示 VideoUFO 检索文本长了近六成，模型在 k 增大时吸收了更多参考外新词，因此真正的突破口在于学会提纯大库线索，而不是放弃大库。
右边是我们想请教姜老师的三个具体问题：一是要不要补充小规模人工盲评或非 n-gram 语义指标，把语义错误和风格偏移真正拆开；二是 QFES 进入正式测试后的泛化优先级；三是面对 23.4% 变好与 24.1% 变差的样本异质性，是否进一步把句内筛选和自适应预算/来源路由结合起来。
后面附录 A1 到 A9 还备有全部 40 条案例完整表、Raw Top-20 与重排序对比、k=7 补充案例、P0 七档扩库全指标及 SHA-256 数据溯源，姜老师随时需要查看哪一项我们都可以直接切过去。谢谢姜老师！""")
