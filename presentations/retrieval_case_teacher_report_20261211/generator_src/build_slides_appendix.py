from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from ppt_helpers import (
    NAVY, NAVY_MID, BLUE, BLUE_DARK, BLUE_BG, BLUE_BD,
    ORANGE, ORANGE_DK, ORANGE_BG, ORANGE_BD,
    GREEN, GREEN_BG, GREEN_BD, RED, RED_DK, RED_BG, RED_BD,
    AMBER_BG, AMBER_BD, AMBER_DK, TEAL, TEAL_BG, TEAL_BD,
    WHITE, SLATE_900, SLATE_800, SLATE_700, SLATE_600,
    SLATE_500, SLATE_300, SLATE_200, SLATE_100, FONT_CN, FONT_EN,
    set_notes, add_rect, add_pill, add_textbox, add_bullets,
    add_chrome, add_card, add_styled_table,
)


def _short(s: str, n=36):
    return s if len(s) <= n else s[:n - 1] + "…"


def build_appendix(prs, data):
    dist = data["dist"]
    all_cases = data["all_cases"]
    cases_by_id = data["cases_by_id"]
    cdata = data["chart_data"]
    ev_manifest = data["ev_manifest"]
    chart_dir = data["chart_dir"]

    by_grp = {
        "worse_than_msrvtt": [c for c in all_cases if c["group"] == "worse_than_msrvtt"],
        "better_than_msrvtt": [c for c in all_cases if c["group"] == "better_than_msrvtt"],
        "close": [c for c in all_cases if c["group"] == "close"],
        "random_seed_sample": [c for c in all_cases if c["group"] == "random_seed_sample"],
    }

    # ==========================================================================
    # APPENDIX A1 (Slide 27): 附录导航 + 40 例完整清单（上：负收益 10 + 正收益 10）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "附录 A1 / A9", "附录 A1：40 例结构化抽样完整清单（上：下降 10 例 & 提升 10 例）",
               "附录导航：A1–A2 全 40 例清单 · A3 Raw/Rerank 对比 · A4 k=7 案例 · A5 全指标与扩库曲线 · A6 分布明细 · A7 指标定义 · A8 溯源校验 · A9 局限与进度",
               "附录 A1 (Slide 27)", section_color=SLATE_700)

    # Left Table: Worse 10
    add_pill(sl, 0.45, 1.08, 3.60, 0.28, "组 ①：VideoUFO 下降最明显 10 例（k=5）", fill=RED, text_color=WHITE, font_size=9.2)
    w_rows = []
    w_hl = {}
    for idx, c in enumerate(by_grp["worse_than_msrvtt"]):
        sc = c["sample_cider"]
        fg = c["final_generated_captions"]
        mark = "★" if c["is_representative"] else ""
        w_rows.append([
            f"{mark}{c['video_id']}",
            f"{sc['msrvtt_k5']:.2f}/{sc['videoufo_k5']:.2f}",
            (f"{sc['delta_k5']:+.2f}", RED, True),
            f"{sc['delta_k7']:+.2f}",
            _short(fg["videoufo_k5"], 30),
        ])
        if c["is_representative"]:
            w_hl[idx] = RED_BG
    add_styled_table(sl, 0.45, 1.42, 6.10, 5.20,
                     ["视频ID", "M/V k5", "Δk5", "Δk7", "VideoUFO k=5 生成（截断）"],
                     w_rows, col_widths=[1.02, 0.92, 0.66, 0.64, 2.86],
                     header_fill=RED_DK, font_size=8.0, header_size=8.4,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT],
                     highlight_rows=w_hl)

    # Right Table: Better 10
    add_pill(sl, 6.78, 1.08, 3.60, 0.28, "组 ②：VideoUFO 提升最明显 10 例（k=5）", fill=GREEN, text_color=WHITE, font_size=9.2)
    b_rows = []
    b_hl = {}
    for idx, c in enumerate(reversed(by_grp["better_than_msrvtt"])):  # largest positive first
        sc = c["sample_cider"]
        fg = c["final_generated_captions"]
        mark = "★" if c["is_representative"] else ""
        b_rows.append([
            f"{mark}{c['video_id']}",
            f"{sc['msrvtt_k5']:.2f}/{sc['videoufo_k5']:.2f}",
            (f"{sc['delta_k5']:+.2f}", GREEN, True),
            f"{sc['delta_k7']:+.2f}",
            _short(fg["videoufo_k5"], 30),
        ])
        if c["is_representative"]:
            b_hl[idx] = GREEN_BG
    add_styled_table(sl, 6.78, 1.42, 6.10, 5.20,
                     ["视频ID", "M/V k5", "Δk5", "Δk7", "VideoUFO k=5 生成（截断）"],
                     b_rows, col_widths=[1.02, 0.92, 0.66, 0.64, 2.86],
                     header_fill=GREEN, font_size=8.0, header_size=8.4,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT],
                     highlight_rows=b_hl)

    add_textbox(sl, 0.45, 6.72, 12.43, 0.30,
                "注：标 ★ 为正文精讲代表案例（共 8 例，另 2 例见附录 A2）。所有分数均为官方样本级原始 CIDEr（×1），完整英文 Top-20 与关键帧详见 ALL_CASES.json。",
                font_size=8.8, color=SLATE_600, margin=(0,0,0,0))
    set_notes(sl, "附录 A1 给出 40 条抽样清单中的负收益 10 例与正收益 10 例，带星号的是正文详细汇报的 6 个极端代表案例。若导师对其他极端案例（如 video7794、video8982、video8414 等）感兴趣，可直接对照此表调取。")

    # ==========================================================================
    # APPENDIX A2 (Slide 28): 40 例完整清单（下：无差异 10 + 随机种子 10）
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "附录 A2 / A9", "附录 A2：40 例抽样完整清单（下：差异最小 10 例 & 随机 10 例）",
               "随机种子组（seed=20261211）直观展示非极端样本的真实常态：4 例完全一致，正负微幅波动对称分布。",
               "附录 A2 (Slide 28)", section_color=SLATE_700)

    # Left Table: Close 10
    add_pill(sl, 0.45, 1.08, 3.80, 0.28, "组 ③：差异最小 10 例（|Δk5| = 0）", fill=BLUE, text_color=WHITE, font_size=9.2)
    cl_rows = []
    cl_hl = {}
    for idx, c in enumerate(by_grp["close"]):
        sc = c["sample_cider"]
        fg = c["final_generated_captions"]
        mark = "★" if c["is_representative"] else ""
        d7_col = RED if sc["delta_k7"] < -0.1 else (GREEN if sc["delta_k7"] > 0.05 else SLATE_700)
        cl_rows.append([
            f"{mark}{c['video_id']}",
            f"{sc['msrvtt_k5']:.3f}",
            "0.000",
            (f"{sc['delta_k7']:+.3f}", d7_col, abs(sc["delta_k7"]) > 0.1),
            _short(fg["msrvtt_k5"], 32),
        ])
        if c["is_representative"]:
            cl_hl[idx] = BLUE_BG
    add_styled_table(sl, 0.45, 1.42, 6.10, 5.20,
                     ["视频ID", "k5 分", "Δk5", "Δk7", "两库共同 k=5 生成（截断）"],
                     cl_rows, col_widths=[1.02, 0.72, 0.62, 0.74, 3.00],
                     header_fill=BLUE_DARK, font_size=8.0, header_size=8.4,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT],
                     highlight_rows=cl_hl)

    # Right Table: Random 10
    add_pill(sl, 6.78, 1.08, 4.10, 0.28, "组 ④：固定随机种子 10 例（seed=20261211）", fill=NAVY_MID, text_color=WHITE, font_size=9.2)
    rd_rows = []
    for idx, c in enumerate(by_grp["random_seed_sample"]):
        sc = c["sample_cider"]
        fg = c["final_generated_captions"]
        d5_c = GREEN if sc["delta_k5"] > 1e-6 else (RED if sc["delta_k5"] < -1e-6 else SLATE_600)
        rd_rows.append([
            c["video_id"],
            f"{sc['msrvtt_k5']:.2f}/{sc['videoufo_k5']:.2f}",
            (f"{sc['delta_k5']:+.3f}", d5_c, abs(sc["delta_k5"]) > 0.1),
            f"{sc['delta_k7']:+.2f}",
            _short(fg["videoufo_k5"], 30),
        ])
    add_styled_table(sl, 6.78, 1.42, 6.10, 5.20,
                     ["视频ID", "M/V k5", "Δk5", "Δk7", "VideoUFO k=5 生成（截断）"],
                     rd_rows, col_widths=[0.96, 0.92, 0.72, 0.64, 2.86],
                     header_fill=NAVY_MID, font_size=8.0, header_size=8.4,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT])

    add_textbox(sl, 0.45, 6.72, 12.43, 0.30,
                "核查观察：随机抽样 10 条中，4 条输出一字不差（Δ=0），3 条轻度为负（-0.23 至 -0.003），3 条轻度为正（+0.03 至 +0.24），完全吻合全测试集 2,690 条分布形态。",
                font_size=8.8, color=SLATE_600, margin=(0,0,0,0))
    set_notes(sl, "附录 A2 补充了差异最小 10 例和随机种子 10 例。可以看到随机组里 10 条有 4 条完全无差异，其余 3 负 3 正且幅度均在 ±0.25 以内，与全测试集 2,690 条分布完全吻合。")

    # ==========================================================================
    # APPENDIX A3 (Slide 29): Raw Top-20 与重排序后 Top-k 差异核查
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "附录 A3 / A9", "附录 A3：原始 Top-20 粗排与原论文重排序后 Top-k 的显著差异",
               "两个数据库中原论文短语级 ROUGE 重排序都剧烈改变了排序（Top-5 与粗排重合仅 1.3 条）；正文案例展示的均为真实重排序输入。",
               "附录 A3 (Slide 29)", section_color=SLATE_700)

    # Top-left: Overlap stats table across k=1,3,5,7
    add_card(sl, 0.45, 1.12, 6.00, 2.55, title="Raw X-CLIP Top-k 与 Reranked Top-k 平均重合条数（N=2,690）",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=10.2, header_h=0.33)
    ov_rows = []
    for k in (1, 3, 5, 7):
        om = dist["msrvtt"][f"k{k}"]["retrieval_features"]["raw_rerank_overlap"]["mean"]
        ov = dist["videoufo"][f"k{k}"]["retrieval_features"]["raw_rerank_overlap"]["mean"]
        ov_rows.append([
            f"Top-{k}",
            (f"{om:.2f} / {k} ({om/k*100:.1f}%)", BLUE_DARK, True),
            (f"{ov:.2f} / {k} ({ov/k*100:.1f}%)", ORANGE_DK, True),
        ])
    add_styled_table(sl, 0.60, 1.54, 5.70, 2.00,
                     ["预算 k", "MSR-VTT 重合均值", "VideoUFO 重合均值"],
                     ov_rows, col_widths=[1.10, 2.30, 2.30], font_size=9.5, header_size=9.5)

    # Top-right: Similarity Scale Warning Card
    add_card(sl, 6.68, 1.12, 6.20, 2.55, title="严禁跨库直接比较原始相似度数值（量纲警示）",
             header_fill=RED, fill=RED_BG, border=RED_BD, title_size=10.5, header_h=0.33)
    add_bullets(sl, 6.82, 1.54, 5.92, 2.04, [
        ("MSR-VTT 原始作者文件：", "相似度保存于 ~×100 logit 尺度（Top-1 均值 26.04，范围 10.75–38.13）。"),
        ("VideoUFO 检索文件：", "相似度保存于 [0, 1] 余弦尺度（Top-1 均值 0.2635，范围 0.110–0.373）。"),
        ("科学纪律：", "两者的绝对数值与跨库差值均不可直接比较！跨库仅比较排名位置、重排序重合度与库内相对差异。"),
        ("重排序分数同为池内相对值：", "由于 ROUGE 质量打分依赖当前 20 条候选池的互比，不可将两库重排序分绝对值直接画等号。"),
    ], font_size=9.4, color=SLATE_900, bullet_color=RED, space_after=5, line_spacing=1.16)

    # Bottom: Concrete Examples of Raw vs Reranked flip
    add_card(sl, 0.45, 3.82, 12.43, 3.16, title="典型案例实证：原论文短语质量重排序如何改写最终送入模型的 Top-5？",
             header_fill=NAVY_MID, fill=WHITE, border=SLATE_300, title_size=10.8, header_h=0.35)
    add_bullets(sl, 0.62, 4.28, 12.10, 2.60, [
        ("video9422（奥巴马演讲 · VideoUFO）：", "原始 X-CLIP 粗排第 1 名其实是极其精准的 “The president of the united states, barack obama, is giving a speech at a military graduation ceremony.”（sim=0.2515）；但经过跨候选短语共识重排序后，该长句被挤出 Top-5，反而将较短但主体混杂的 Putin（Raw#15）与 Zuckerberg（Raw#11）推入 Top-5！"),
        ("video7361（抚摸骆驼 · MSR-VTT）：", "原始 X-CLIP 粗排第 1 名其实是 “the desert animal is a miniature of the camel very cute”（sim=27.54），粗排第 2、5 名也均含 camel；但经重排序后被推至 rank-7，反倒是 llama（Raw#4, #12）排进了 Top-5，直接引发 k=5 误生成 llama、k=7 才恢复 camel！"),
        ("核心启示：", "仅按候选池内部词面共识做整句重排序（不参考当前查询视频视觉权重），在面对开放域大库的长句或混杂候选池时，有时会把原本粗排靠前的精准线索挤掉——这也正是 QFES 引入“查询视频视觉引导”的另一重要背景。"),
    ], font_size=9.9, bullet_color=NAVY_MID, space_after=8, line_spacing=1.20)
    set_notes(sl, "附录 A3 回答一个非常深刻的技术追问：原始 X-CLIP 粗排 Top-20 和重排序后的 Top-k 差别有多大？全集统计显示，k=5 时两库重排序后和粗排 Top-5 平均只重合 1.3 条！比如 video9422 里 VideoUFO 粗排第一名原本就精准写着 Barack Obama，却被纯文本互比的重排序挤出了 Top-5；video7361 里 MSR-VTT 粗排第一名本来也有 camel，同样被挤到了第 7 位。这说明仅靠候选池内部共识重排序存在固有盲区。")

    # ==========================================================================
    # APPENDIX A4 (Slide 30): k=7 补充案例深入核查
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "附录 A4 / A9", "附录 A4：k=5 → k=7 跨预算变化的补充案例核查",
               "解释整体曲线中为何 VideoUFO 从 k=5 到 k=7 下滑 -1.20（MSR-VTT 仅 -0.07）：多加第 6–7 条外库长句更易触及漂移阈值。",
               "附录 A4 (Slide 30)", section_color=SLATE_700)

    k7_headers = ["视频 ID", "组别", "Δk5", "Δk7", "k=5 → k=7 的具体变化机制（全部源自 ALL_CASES.json）"]
    k7_rows = [
        ["video7361", "提升代表", "+1.889", ("+0.134", GREEN, True),
         "MSR-VTT R7 引入 camel，生成从 llama 修正为 “a girl is petting a camel”（0.384→2.139），大幅追平 VideoUFO（2.273）。"],
        ["video7011", "无差异代表", "0.000", ("-0.616", RED, True),
         "VideoUFO R6/R7 引入 “purple glasses / purple gloves”，使原本一致的颜料广告骤变为 “an advertisement for the word purple”。"],
        ["video7846", "提升代表", "+1.908", ("+2.610", GREEN, True),
         "MSR-VTT R6/R7 新增 “punching people / punching another man in the face”，输出退化为 “two men are boxing”（0.087）；VideoUFO 稳守 2.698。"],
        ["video9141", "下降代表", "-3.228", ("-3.228", RED, True),
         "VideoUFO 从 k=3 至 k=7 始终锁定 R3 的机械臂实验室句（CIDEr≈0），MSR-VTT 始终锁定 robot（3.228）。"],
        ["video9422", "下降代表", "-1.972", ("-1.972", RED, True),
         "VideoUFO R6 再增以色列总理 Netanyahu，仍维持笼统头衔 “the president of the united states”（0.662 vs 2.633）。"],
        ["video7711", "下降代表", "-1.903", ("-1.903", RED, True),
         "VideoUFO R6/R7 直接给出 “A volleyball game is being played on a court...”，被动句式进一步固化（1.173 vs 3.076）。"],
        ["video8982", "负收益组", "-1.586", ("0.000", BLUE_DARK, True),
         "k=5 时 VideoUFO 多加了 “down a snowy road” 导致偏离；到 k=7 后两库重新收敛为相同输出（Δ 归零）。"],
        ["video7567", "负收益组", "-1.535", ("-0.006", BLUE_DARK, True),
         "k=5 时 VideoUFO 偏离为 “sitting in front of a truck”；到 k=7 差距大幅收窄，展示预算变化的双向敏感性。"],
    ]
    add_styled_table(sl, 0.45, 1.12, 12.43, 5.10, k7_headers, k7_rows,
                     col_widths=[1.05, 1.05, 0.78, 0.80, 8.75],
                     font_size=8.8, header_size=9.2,
                     aligns=[PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT],
                     highlight_rows={0: GREEN_BG, 1: RED_BG, 2: GREEN_BG})

    add_rect(sl, 0.45, 6.34, 12.43, 0.64, fill=SLATE_100, border=SLATE_300, border_pt=0.8, rounded=True, radius=0.06)
    add_textbox(sl, 0.62, 6.39, 12.10, 0.54,
                "【全集 k=7 对应统计】在 test2690 上，k=7 时无差异样本从 1,414（52.6%）降至 1,260（46.8%），VideoUFO 变差样本由 647（24.1%）增至 779（29.0%），"
                "同时 VideoUFO 总证据词数达 77.94 词、仅源于证据的参考外新词率升至 17.5%，与上述案例机制高度一致。",
                font_size=9.2, color=SLATE_800, bold=True, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))
    set_notes(sl, "附录 A4 专门列出 k=5 到 k=7 的变化案例。可以看到预算增加具有双向效应：既可能帮原库找回被重排序压下去的实体（如 video7361），也可能把原本稳健的样本推过偏移临界点（如 video7011），而在全集上 VideoUFO 的 k=7 负向漂移净值明显更大。")

    # ==========================================================================
    # APPENDIX A5 (Slide 31): 全指标表 + P0 七档扩库曲线
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "附录 A5 / A9", "附录 A5：全部官方指标对比（k=1,3,5,7）与 P0 七档扩库曲线",
               "展示 BLEU-4、METEOR、ROUGE-L 与 CIDEr 全量对照，并放回 10K→1.09M 完整扩库背景中观察规律。",
               "附录 A5 (Slide 31)", section_color=SLATE_700)

    # Left: Chart app P0 scaling
    add_rect(sl, 0.45, 1.12, 7.15, 4.18, fill=WHITE, border=SLATE_300, border_pt=0.85, rounded=True, radius=0.04)
    sl.shapes.add_picture(str(chart_dir / "chart_app_p0_scaling.png"), Inches(0.54), Inches(1.22), width=Inches(6.98))

    # Right: Full Multi-metric table (test2690 & test2990)
    add_card(sl, 7.76, 1.12, 5.12, 4.18, title="MSR-VTT vs VideoUFO FULL 全指标（×100）",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=10.2, header_h=0.33)
    p0_map = {(r["database"], r["k"]): r for r in cdata["p0_table"]}
    m_rows = []
    for k in (1, 3, 5, 7):
        for db, lbl, col in [("msrvtt_orig", f"MSR k={k}", BLUE_DARK), ("videoufo_full", f"VUFO k={k}", ORANGE_DK)]:
            r26 = p0_map[(db, k)]["test2690"]
            r29 = p0_map[(db, k)]["test2990"]
            m_rows.append([
                (lbl, col, True),
                f"{r26['CIDEr']*100:.2f}",
                f"{r26['Bleu_4']*100:.2f}",
                f"{r26['METEOR']*100:.2f}",
                f"{r26['ROUGE_L']*100:.2f}",
                f"{r29['CIDEr']*100:.2f}",
            ])
    add_styled_table(sl, 7.86, 1.52, 4.92, 3.68,
                     ["配置", "2690\nCIDEr", "2690\nB-4", "2690\nMET", "2690\nR-L", "2990\nCIDEr"],
                     m_rows, col_widths=[1.02, 0.80, 0.76, 0.78, 0.78, 0.78],
                     font_size=8.4, header_size=8.2,
                     highlight_rows={4: BLUE_BG, 5: ORANGE_BG, 6: BLUE_BG, 7: ORANGE_BG})

    # Bottom Summary Strip
    add_card(sl, 0.45, 5.44, 12.43, 1.54, title="放回完整扩库背景下的两条重要发现",
             header_fill=BLUE, fill=WHITE, border=BLUE_BD, title_size=10.5, accent_top=True)
    add_bullets(sl, 0.60, 5.84, 12.12, 1.08, [
        ("库内扩规模确实有效（10K → FULL）：", "在 VideoUFO 体系内部，从 10K 扩大到 1.09M FULL，k=5 CIDEr 从 68.69 稳步上升至 70.57（+1.88），k=7 从 68.13 升至 69.36（+1.23），说明扩大规模本身确实提升了检索召回质量。"),
        ("但跨域差距始终未能抹平：", "即使扩到 109 万 FULL，由于域风格差异与长句冗余负担，在 CIDEr / BLEU-4 / ROUGE-L 上仍低于同域 MSR-VTT；值得注意的是 METEOR（考虑同义词与词干匹配）在 k=1,3,5,7 下 VideoUFO 反而略高或持平（32.57 vs 32.51 at k=5），侧面印证了部分差距来自字面风格而非纯语义错误！"),
    ], font_size=9.5, bullet_color=BLUE, space_after=4, line_spacing=1.18)
    set_notes(sl, "附录 A5 展示了更宏观的 P0 扩库背景和全部四项指标。两点很关键：一是在 VideoUFO 内部，从 1 万扩到 109 万确实带来了接近 1.9 分的提升，证明“更大库”本身是有价值的；二是注意 METEOR 指标——由于 METEOR 允许同义词和词干匹配，VideoUFO 在所有四个 k 下 METEOR 都略高于或持平 MSR-VTT（比如 k=5 是 32.57 vs 32.51），而对精确 n-gram 敏感的 CIDEr 和 BLEU-4 落后较多，这也与案例三看到的表达风格偏移高度呼应。")

    # ==========================================================================
    # APPENDIX A6 (Slide 32): 样本级 ΔCIDEr 分布明细 + 库内相关 + 独特 GT 词
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "附录 A6 / A9", "附录 A6：样本级 ΔCIDEr 完整分位数、库内相关与独特 GT 词覆盖统计",
               "提供 k=5 与 k=7 的完整分位数表、单库内部相关性对照，以及两库各自独有参考词的双向互补定量证明。",
               "附录 A6 (Slide 32)", section_color=SLATE_700)

    # Left: Quantiles table k=5 & k=7
    add_card(sl, 0.45, 1.12, 6.05, 3.30, title="样本级 ΔCIDEr 完整分位数表（N=2,690，原始量纲 ×1）",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=10.2, header_h=0.33)
    d5 = dist["delta_cider_k5"]
    d7 = dist["delta_cider_k7"]
    q_rows = [
        ["样本均值 / 标准差", f"{d5['mean']:+.4f} / {d5['std']:.4f}", f"{d7['mean']:+.4f} / {d7['std']:.4f}"],
        ["变好 / 无差异 / 变差", "629 / 1,414 / 647", "651 / 1,260 / 779"],
        ["逐字相同字幕比例", "52.53% (1,413)", "46.84% (1,260)"],
        ["min / p5", f"{d5['min']:+.4f} / {d5['p5']:+.4f}", f"{d7['min']:+.4f} / {d7['p5']:+.4f}"],
        ["p25 / p50 / p75", "0.000 / 0.000 / 0.000", f"{d7['p25']:+.4f} / 0.000 / 0.000"],
        ["p95 / max", f"{d5['p95']:+.4f} / {d5['max']:+.4f}", f"{d7['p95']:+.4f} / {d7['max']:+.4f}"],
        ["|Δ| > 0.1 / |Δ| > 0.5", f"{d5['n_abs_gt_0_1']} / {d5['n_abs_gt_0_5']}", "— (见全量明细)"],
    ]
    add_styled_table(sl, 0.58, 1.52, 5.79, 2.80,
                     ["统计量", "k = 5（核心口径）", "k = 7（扩展对比）"],
                     q_rows, col_widths=[1.85, 1.97, 1.97], font_size=8.8, header_size=9.0)

    # Right: Within-DB correlations (k=5)
    add_card(sl, 6.72, 1.12, 6.16, 3.30, title="单库内部特征与样本 CIDEr 的 Spearman ρ（k=5, N=2,690）",
             header_fill=BLUE, fill=WHITE, border=BLUE_BD, title_size=10.2, header_h=0.33)
    w_m = dist["extra_secondary_stats"]["within_database_feature_vs_sample_cider"]["msrvtt"]["k5"]
    w_v = dist["extra_secondary_stats"]["within_database_feature_vs_sample_cider"]["videoufo"]["k5"]
    wc_rows = [
        ["检索：证据 GT 词召回率", (f"{w_m['gt_word_recall']['spearman']['rho']:+.3f}", BLUE_DARK, True), (f"{w_v['gt_word_recall']['spearman']['rho']:+.3f}", ORANGE_DK, True)],
        ["检索：证据最大 ROUGE-L", f"{w_m['gt_rougeL_max']['spearman']['rho']:+.3f}", f"{w_v['gt_rougeL_max']['spearman']['rho']:+.3f}"],
        ["检索：Top-1 原始相似度", f"{w_m['top1_similarity_raw']['spearman']['rho']:+.3f}", f"{w_v['top1_similarity_raw']['spearman']['rho']:+.3f}"],
        ["检索：平均重排序分数", f"{w_m['mean_rerank_score']['spearman']['rho']:+.3f}", f"{w_v['mean_rerank_score']['spearman']['rho']:+.3f}"],
        ["检索：证据总词数", f"{w_m['total_words']['spearman']['rho']:+.3f}", f"{w_v['total_words']['spearman']['rho']:+.3f}"],
        ["生成：最终字幕 GT 召回", f"{w_m['final_gt_word_recall']['spearman']['rho']:+.3f}", f"{w_v['final_gt_word_recall']['spearman']['rho']:+.3f}"],
        ["生成：证据独有参考外新词率", f"{w_m['final_evidence_only_novel_rate']['spearman']['rho']:+.3f}", (f"{w_v['final_evidence_only_novel_rate']['spearman']['rho']:+.3f}", RED_DK, True)],
    ]
    add_styled_table(sl, 6.84, 1.52, 5.92, 2.80,
                     ["特征（库内与各自样本 CIDEr 相关）", "MSR-VTT ρ", "VideoUFO ρ"],
                     wc_rows, col_widths=[3.12, 1.40, 1.40], font_size=8.8, header_size=9.0,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT])

    # Bottom: Bidirectional unique GT terms card
    add_card(sl, 0.45, 4.58, 12.43, 2.40, title="双向知识互补性量化证据（k=5, N=2,690）",
             header_fill=GREEN, fill=GREEN_BG, border=GREEN_BD, title_size=10.6, header_h=0.34)
    u_v = dist["extra_secondary_stats"]["gt_terms_unique_to_videoufo"]
    u_m = dist["extra_secondary_stats"]["gt_terms_unique_to_msrvtt"]
    add_bullets(sl, 0.62, 5.02, 12.10, 1.86, [
        ("VideoUFO 独有参考词（MSR-VTT Top-5 未覆盖）：", f"出现在 {u_v['n_samples_with_any']:,} / 2,690 条视频中（82.8%），均值 {u_v['mean']:.2f} 词/条（最多 12 词）；其中 {u_v['n_where_videoufo_final_uses_at_least_one']:,} 条 VideoUFO 最终字幕实际采用了至少 1 个独有参考词（占具备独有词视频的 {u_v['n_where_videoufo_final_uses_at_least_one']/u_v['n_samples_with_any']*100:.1f}%）。"),
        ("MSR-VTT 独有参考词（VideoUFO 未覆盖）：", f"见于 {u_m['n_samples_with_any']:,} / 2,690 条视频（87.9%），均值 {u_m['mean']:.2f} 词/条；其中 {u_m['n_where_msrvtt_final_uses_at_least_one']:,} 条最终字幕采用了至少 1 词（占比 {u_m['n_where_msrvtt_final_uses_at_least_one']/u_m['n_samples_with_any']*100:.1f}%）。"),
        ("结论意义：", "两个检索库并非简单的优劣包含关系，而是高度互补；这也从定量上支撑了“提纯与选择性利用外部大库”的研究价值。"),
    ], font_size=9.8, color=SLATE_900, bullet_color=GREEN, space_after=6, line_spacing=1.20)
    set_notes(sl, "附录 A6 给出完整的分布分位数表、库内相关系数以及双向独特参考词统计。库内检索质量与 CIDEr 具有中等正相关（0.418 与 0.371），而两库分别在 82.8% 和 87.9% 的视频上拥有对方缺失的参考词，且最终字幕采纳率均接近 40%。")

    # ==========================================================================
    # APPENDIX A7 (Slide 33): 统计指标定义参考表
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "附录 A7 / A9", "附录 A7：本汇报全部统计指标的精确数学与代码定义",
               "直接摘录并翻译自 RETRIEVAL_DISTRIBUTION_STATS.json::definitions，确保每项指标口径透明、可复现、不产生歧义。",
               "附录 A7 (Slide 33)", section_color=SLATE_700)

    def_rows = [
        ["内容词\n(content_words)", "正则 [A-Za-z0-9']+ 小写分词后去除固定英文停用词表（uarcap_qfes.qfes_filter.STOPWORDS 叠加少量常见虚词）；明确声明仅为词面代理指标。"],
        ["证据总词数 /\n单句均长", "对实际输入模型的 Top-k 重排序英文句子按空白/分词统计词数之和及其均值（Word Count），严格区别于 Vicuna subword Token 计数。"],
        ["句间 Jaccard &\n近重复句对率", "计算 Top-k 内部两两句子内容词集合的 Jaccard 相似度均值；若某句对 Jaccard ≥ 0.85 则记为近重复句对，统计其在 C(k,2) 中的比例。"],
        ["证据 GT 词召回 &\nGT 词精确率", "召回率 = |内容词(Top-k并集) ∩ 内容词(5条GT并集)| / |内容词(GT并集)|；精确率 = 交集大小 / |内容词(Top-k并集)|。"],
        ["证据-GT 最大\nROUGE-L", "将 Top-k 拼接后，使用项目官方 pycocoevalcap 评估器（β=1.2）对 5 条 GT 参考字幕分别计算 ROUGE-L 并取最大值。"],
        ["仅源于证据的\n参考外新词率", "最终生成字幕中“既不在参考字幕 GT 并集中、但确实出现在输入 Top-k 证据中”的内容词占比（词面代理，绝不等同于事实错误或幻觉）。"],
        ["Raw vs Rerank\n重合度", "原始 X-CLIP 相似度 Top-k 集合与经原论文短语质量重排序后实际输入 Top-k 集合的交集大小（取值 0 至 k）。"],
        ["样本级 CIDEr &\n语料级 CIDEr×100", "全部直接取自已验证产出的 METRICS_SPLITS.json（官方 pycocoevalcap）；语料级按惯例 ×100 报告，单案例与 Δ直方图保持原始 ×1 标度。"],
    ]
    add_styled_table(sl, 0.45, 1.12, 12.43, 5.80,
                     ["统计指标名称", "精确定义与口径边界（源自 analysis_script.py / RETRIEVAL_DISTRIBUTION_STATS.json）"],
                     def_rows, col_widths=[2.25, 10.18], font_size=9.5, header_size=10.0,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])
    set_notes(sl, "附录 A7 列出本汇报所有统计指标的精确代码定义，方便姜老师随时核查任何一项指标的计算公式和适用边界。")

    # ==========================================================================
    # APPENDIX A8 (Slide 34): 数据来源、运行回执、SHA-256 校验与可复现性
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "附录 A8 / A9", "附录 A8：数据来源、P0 运行回执与 SHA-256 完整性核验",
               "全部数据直取自 GitHub 冻结交付提交 910de359，本地校验 SHA256SUMS.txt 全部 170 项 100% 通过。",
               "附录 A8 (Slide 34)", section_color=SLATE_700)

    rec_m5 = cdata["receipt_msr_k5"]
    rec_v5 = cdata["receipt_vufo_k5"]
    prov_rows = [
        ["GitHub 仓库与分支", "Aksnes5/UARCap  |  bn/uarcap-v3-stage1-preflight-20261206  |  Commit: 910de3592251571936f61dbb8fb69d5f6725a207"],
        ["案例分析资产目录", "research/uarcap_v3_live_status/retrieval_case_analysis/（含 ALL_CASES.json/csv, RETRIEVAL_DISTRIBUTION_STATS.json, 160 张真实关键帧）"],
        ["SHA256SUMS.txt 校验", "170 / 170 项全部通过（161 项二进制精确一致含全部 160 张 JPG 关键帧；9 项文本文件 LF 规范化精确一致，0 失败）"],
        ["统一冻结模型权重", f"train_evcap_top7_bs1_prompt.pt  |  checkpoint_sha256: {rec_m5['checkpoint_sha256'][:24]}…（两库完全一致）"],
        ["MSR-VTT k=5 回执", f"inference_config: {rec_m5['inference_config_id']} | ext_sha256: {rec_m5['ext_sha256'][:20]}… | pred_sha256: {rec_m5['prediction_sha256'][:20]}…"],
        ["VideoUFO k=5 回执", f"inference_config: {rec_v5['inference_config_id']} | ext_sha256: {rec_v5['ext_sha256'][:20]}… | pred_sha256: {rec_v5['prediction_sha256'][:20]}…"],
        ["零额外运行声明", f"gpu_work_performed={ev_manifest['gpu_work_performed']} | new_human_annotation={ev_manifest['new_human_annotation']} | frozen_protocol_modified={ev_manifest['frozen_protocol_modified']}"],
        ["本 PPT 溯源与审计文档", "随交付附带 SLIDE_DATA_PROVENANCE.md（逐页数据来源对照）、PPT_QUALITY_AUDIT.md（逐页视觉审核）及完整生成源码"],
    ]
    add_styled_table(sl, 0.45, 1.12, 12.43, 5.20,
                     ["核验项目", "精确记录与校验值"],
                     prov_rows, col_widths=[2.55, 9.88], font_size=9.2, header_size=9.8,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT],
                     highlight_rows={2: GREEN_BG, 6: BLUE_BG})

    add_rect(sl, 0.45, 6.44, 12.43, 0.54, fill=AMBER_BG, border=AMBER_BD, border_pt=0.9, rounded=True, radius=0.06)
    add_textbox(sl, 0.62, 6.48, 12.10, 0.46,
                "【细微口径核对备忘】k=5 无差异样本中，ΔCIDEr=0 为 1,414 条（52.57%→52.6%），其中逐字相同字幕为 1,413 条（52.53%→52.5%），"
                "另有 1 条 video7382 两库输出不同但 CIDEr 均为 0.0；已在 SLIDE_DATA_PROVENANCE.md 中完整记录。",
                font_size=8.9, color=AMBER_DK, bold=True, valign=MSO_ANCHOR.MIDDLE, margin=(0,0,0,0))
    set_notes(sl, "附录 A8 汇总了所有文件级与哈希级的数据溯源信息。170 项 SHA-256 校验全部通过，两库模型权重 SHA 完全一致，并且特意核对了 1,414 与 1,413 这 1 条样本的精确来源。")

    # ==========================================================================
    # APPENDIX A9 (Slide 35): 方法论局限性、边界声明与最新整体项目进度快照
    # ==========================================================================
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(sl, "附录 A9 / A9", "附录 A9：方法论局限性声明与服务器最新整体状态快照",
               "明确本专题分析的适用边界，并严格隔离汇报服务器其余任务的最新进展（尚无 QFES 独立测试集正式成绩）。",
               "附录 A9 (Slide 35)", section_color=SLATE_700)

    # Left Card: 5 Methodological Limitations
    add_card(sl, 0.45, 1.14, 6.15, 5.82, title="本专题分析的五项方法论局限与边界",
             header_fill=NAVY, fill=WHITE, border=SLATE_300, title_size=11.0, header_h=0.36)
    add_bullets(sl, 0.60, 1.64, 5.85, 5.20, [
        ("① 非因果诊断性质：", "本次对比更换了整个数据库（长度、域风格、实体分布同步改变），尚无法单独剥离每个因素的纯因果贡献。"),
        ("② 自动指标无法等同事实正确性：", "CIDEr / BLEU / METEOR / ROUGE-L 均为词面/参考匹配指标，不能直接判别幻觉率；案例三（video7711）即为明证。"),
        ("③ 未开展新增人工标注：", "8 个代表案例的现象归纳为解释性归类，不能据此推断全测试集语义错误 vs 风格差异的真实比例。"),
        ("④ 单一基准与模型配置范围：", "当前分析限定于 MSR-VTT 测试集（test2690）+ 冻结 EVCap Text-only + X-CLIP + 原论文重排序，不直接外推至其他 MLLM 或图文融合模型。"),
        ("⑤ test2690 的历史使用边界：", "test2690 排除了 dev300 以避免方法调参泄漏，但仍属项目历史上接触过的基准子集，不宣称为全新未知外部测试集。"),
    ], font_size=9.8, bullet_color=NAVY, space_after=8, line_spacing=1.20)

    # Right Card: Server Live Progress Snapshot (strictly separated)
    add_card(sl, 6.82, 1.14, 6.06, 5.82, title="服务器最新真实进度快照（截至 2026-12-11 UTC 11:31）",
             header_fill=TEAL, fill=WHITE, border=TEAL_BD, title_size=11.0, header_h=0.36)
    add_bullets(sl, 6.96, 1.64, 5.78, 3.60, [
        ("已完成验证评估组：", "共 63 组完整评估完成（含 P0 全部 28 组扩库矩阵、P1 CF/D/k=0 17 组、P4A 独立采样链 6 组、P5 自适应预算基线 12 组），累计有效 GPU 工时 88.82 h。"),
        ("P2（QFES）最新真实状态：", "dev300 门禁任务 p2__dev300_qfes_gate_and_freeze 已完成验证（PASS_P2_FORMAL_AUTHORIZED），冻结 α=0.65, r=0.20；当前正处于 prep__p2_formal_qfes_assets 资产准备阶段。"),
        ("严格隔离说明：", "独立测试集 test2690 上的 P2 QFES 正式推理尚未完成产出；本汇报不提前预测或宣称 QFES 在测试集上的表现。"),
    ], font_size=9.8, bullet_color=TEAL, space_after=9, line_spacing=1.22)

    add_rect(sl, 6.98, 5.42, 5.74, 1.38, fill=AMBER_BG, border=AMBER_BD, border_pt=1.0, rounded=True, radius=0.06)
    add_textbox(sl, 7.12, 5.50, 5.46, 1.22,
                "【给导师的透明提示】\n截至 2026-12-11T11:31Z 状态快照，服务器侧 worker 进程在 prep__p2_formal_qfes_assets 处出现心跳停滞提示（详见 CURRENT_STATUS_ZH.md）；"
                "本汇报所用 P0 与案例分析资产均已 100% 完结并校验通过，不受后续 P2 资产准备进程影响。",
                font_size=9.3, color=AMBER_DK, bold=True, line_spacing=1.22, margin=(0,0,0,0))
    set_notes(sl, "最后一页附录 A9 透明交代五项方法论局限以及服务器的最新整体快照：63 组 P0/P1/P4A/P5 已全部完结校验，P2 QFES 仅完成 dev300 门禁、尚未产出独立测试集正式结果。")
