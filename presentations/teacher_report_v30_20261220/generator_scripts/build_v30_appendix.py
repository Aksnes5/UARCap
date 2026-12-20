"""V3.0 Appendix Builder (A1-A17 = 17 Appendix Slides):
- Reuses V2.5's spotless A1-A12 (updating labels to A# / A17, updating A1 B6/B7 metadata to S18 & 27/50, 28/50)
- Adds 5 new/archived V3.0 Appendix slides:
    A13: Archived V2.5 QFES Complete Charts (Formal k=5/k=7 Dot Plot + Cross-k Absolute vs Relative Trajectory)
    A14: Archived V2.5 QFES Per-Sample F4/F5 Diagnostics + 4-Case Real Trajectory Verification Table
    A15: V3.0 Five Nested Scaling Chains Full Table (A-E, 10K/100K/500K/FULL, test2690 & test2990, k=5 & P4B k=7, Bootstrap 95% CIs)
    A16: V3.0 P8A Complete Table (VideoUFO FULL + MSR-VTT Small-DB Controls, test2690 & test2990, all 4 metrics) + P8B / P6 Summary
    A17: V3.0 GitHub Commit Provenance, Scale-QDPP Frozen Protocol Summary & Live Server Status (2026-12-20).
"""

from __future__ import annotations

from pptx.util import Inches
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

from ppt_helpers_v2 import (
    NAVY, NAVY_MID, BLUE, BLUE_DARK, BLUE_TINT,
    ORANGE, ORANGE_DK, ORANGE_TN,
    GREEN, GREEN_TN, RED, RED_DK, RED_TN,
    TEAL, TEAL_TN, AMBER_TN,
    WHITE, GRAY_BG, SLATE_900, SLATE_800, SLATE_700, SLATE_600,
    set_notes, add_accent_panel, add_top_accent_zone,
    add_textbox, add_chrome_v21 as add_chrome, add_clean_table,
)
from build_v25_appendix import build_v25_appendix

TOTAL_APP = 17


def build_v30_appendix(prs, data, backup_specs: list[dict], backup_phys_map: dict):
    """Build Appendix A1-A17 and return `(sl_a1, a1_jump_btns)` for hyperlink wiring."""
    start_idx = len(prs.slides)
    sl_a1, a1_jump_btns = build_v25_appendix(prs, data, backup_specs, backup_phys_map)
    end_v25_idx = len(prs.slides)  # should be start_idx + 12

    # Patch A1-A12 header labels from "/ A12" to "/ A17" and update A1's B6/B7 physical references cleanly
    for sl in list(prs.slides)[start_idx:end_v25_idx]:
        for sh in sl.shapes:
            if sh.has_text_frame:
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        if "/ A12" in r.text:
                            r.text = r.text.replace("/ A12", f"/ A{TOTAL_APP}")
                        if "/46 页 · 紧邻 S23" in r.text:
                            r.text = r.text.replace("/46 页 · 紧邻 S23", "/50 页 · 紧邻 S18")

    # ==========================================================================
    # A13: 归档 V2.5 QFES 完整正式点图与跨 k 绝对/相对走势图
    # ==========================================================================
    chart_v24_dir = data["chart_v24_dir"]
    chart_v25_dir = data["chart_v25_dir"]
    bundle = data["bundle"]
    v30 = data["v30_data"]

    sl_a13 = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        sl_a13, f"附录 A13 / A{TOTAL_APP} · QFES 正式图表归档",
        "附录 A13：QFES（VideoUFO FULL）正式对照全图与跨 k 绝对走势归档",
        "附录 A13", kicker_color=TEAL, is_appendix=True,
    )

    sl_a13.shapes.add_picture(str(chart_v24_dir / "v24_chart_s20_formal_k5_k7.png"),
                              Inches(0.42), Inches(1.04), width=Inches(7.92))
    sl_a13.shapes.add_picture(str(chart_v25_dir / "v25_chart_s21_cross_k_trajectory.png"),
                              Inches(0.42), Inches(4.02), width=Inches(8.16))

    add_accent_panel(sl_a13, 8.72, 1.08, 4.11, 2.82, accent_color=TEAL, tint=TEAL_TN, left_bar=0.07)
    add_textbox(sl_a13, 8.88, 1.16, 3.84, 0.30, "上图说明：VideoUFO FULL 正式对照", font_size=13.2, color=TEAL, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl_a13, 8.88, 1.50, 3.84, 2.32,
        "• 开发集定参（dev300, k=7）：QFES 65.54 vs Orig 64.17 / 随机均值 64.56；冻结 α=0.65 与约 20% 删减。\n"
        "• test2690 k=5：仅 F4 纯视觉（70.89, +0.32）超 Orig（70.57）；F5 为 70.39（F5−F4 = -0.50 [-0.81, -0.21]）。\n"
        "• test2690 k=7：六组全线高于 Orig（69.36），F5 最高 70.79（+1.43 [+0.61, +2.25]），F5−F4 为 +0.08 跨零。",
        font_size=10.6, color=SLATE_900, line_spacing=1.20, margin=(0, 0, 0, 0),
    )

    add_accent_panel(sl_a13, 8.72, 4.06, 4.11, 2.84, accent_color=NAVY, tint=GRAY_BG, left_bar=0.07)
    add_textbox(sl_a13, 8.88, 4.14, 3.84, 0.30, "下图说明：相对收益 vs 绝对走势", font_size=13.2, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl_a13, 8.88, 4.48, 3.84, 2.34,
        "• Original k=5→7 自身骤降 -1.2024（70.57→69.36）；F2 双随机均值自身微跌 -0.1539（70.52→70.36）。\n"
        "• F5 是少数自身绝对分上升的方案（70.39→70.79, +0.4053），叠加基线下降形成 +1.61 跨 k 相对落差。\n"
        "• 40 例回放提示：k=5→7 池内 Z 标准化使 173/174 共享段 Z(S) 变化（详图见备用页 B6 / B7）。",
        font_size=10.6, color=SLATE_900, line_spacing=1.20, margin=(0, 0, 0, 0),
    )
    set_notes(sl_a13, "附录 A13 完整归档原 V2.5 正文第 20–21 页的 QFES 正式点图与跨 k 绝对走势图，确保所有历史科研图表完整留存。")

    # ==========================================================================
    # A14: 归档 V2.5 QFES 逐样本诊断图与四大案例轨迹核查表
    # ==========================================================================
    traj = bundle["case_traj"]
    sl_a14 = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        sl_a14, f"附录 A14 / A{TOTAL_APP} · QFES 逐样本与案例归档",
        "附录 A14：F4 vs F5 逐样本输出诊断与四大真实案例 QFES 轨迹归档",
        "附录 A14", kicker_color=TEAL, is_appendix=True,
    )

    sl_a14.shapes.add_picture(str(chart_v25_dir / "v25_chart_s22_f4_f5_diagnostics.png"),
                              Inches(1.24), Inches(1.02), width=Inches(10.85))

    case_rows = [
        [("video7011\n颜料罐广告", GREEN, True), "k=5→7 漂移为 the word purple (-53.5)", f"F4/F5 k=5 & k=7 均稳保 “{traj[('video7011', 'F5')]['k7']}”", "可缓解 k=7 新增外围修饰干扰"],
        [("video9141\n爬杆机器人", RED_DK, True), "robotic arm ... in a laboratory (≈0)", f"F4/F5 均输出 “{traj[('video9141', 'F5')]['k7']}”", "删去 laboratory，但受保护错主语仍留"],
        [("video9422\n奥巴马演讲", ORANGE_DK, True), "k=5 & k=7 均泛化为 president of the US", "F4/F5 k=5 保住 president obama ｜ k=7 仍泛化", "中等 k 可保名，高 k 稀释再现"],
        [("video7361\n沙漠骆驼", TEAL, True), "VUFO 稳保 camel（MSR k=1 曾出 camel）", "F4/F5 k=5 & k=7 均稳保 “a woman is petting a camel”", "正确实体稳保留，未破坏正面收益"],
    ]
    add_clean_table(
        sl_a14, 0.50, 4.82, 12.33, 2.12,
        headers=["代表案例", "Original 真实输出特征", "QFES (F4 / F5) 真实输出轨迹", "归档结论（能力边界）"],
        rows=case_rows,
        col_widths=[1.48, 3.22, 4.53, 3.10],
        header_fill=NAVY, font_size=9.2, header_size=9.5,
        aligns=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
        highlight_rows={0: GREEN_TN, 1: RED_TN},
    )
    set_notes(sl_a14, "附录 A14 完整归档原 V2.5 第 22–23 页的 F4 vs F5 逐样本正负贡献分解（142/211 改写样本，负贡献 -0.87/-0.83 持平、正贡献 +0.37→+0.91）及四大代表案例真实轨迹。")

    # ==========================================================================
    # A15: 【V3.0 新增附录】五条嵌套扩库链完整实验表与来源聚类 Bootstrap 95% CI
    # ==========================================================================
    chains = v30["chains_k5_test2690"]
    abc = v30["chains_abc_mean_k5_test2690"]
    full_k5 = v30["videoufo_full_k5_test2690"]
    c29 = v30["chains_k5_test2990_abs"]
    p4b_k7 = v30["p4b_k7_test2690"]

    sl_a15 = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        sl_a15, f"附录 A15 / A{TOTAL_APP} · 五条扩库链全表与统计",
        "附录 A15：五条嵌套扩库链（A–E）完整 CIDEr 指标、k=7 对照与来源聚类置信区间",
        "附录 A15", kicker_color=GREEN, is_appendix=True,
    )

    ch_full_rows = []
    for ch, src_tag in [("A", "7e090be2 (P0)"), ("B", "7e090be2 (P4A)"), ("C", "7e090be2 (P4A)"), ("D", "abf19181 (P4B)"), ("E", "abf19181 (P4B)")]:
        c = chains[ch]
        ci_500 = f"[{c['ci95_500k'][0]:+.3f}, {c['ci95_500k'][1]:+.3f}]" if c["ci95_500k"] else "—（见注）"
        ci_full = f"[{c['ci95_full'][0]:+.3f}, {c['ci95_full'][1]:+.3f}]" if c["ci95_full"] else "—（见注）"
        ch_full_rows.append([
            (f"链 {ch}", NAVY, True),
            f"{c['abs_10k']:.4f}",
            f"{c['abs_100k']:.4f} (+{c['delta_100k']:.3f})",
            f"{c['abs_500k']:.4f} (+{c['delta_500k']:.3f})",
            (f"+{c['delta_full']:.3f}", GREEN, True),
            ci_500,
            ci_full,
            src_tag,
        ])
    ch_full_rows.append([
        ("A/B/C 均值", GREEN, True),
        "—",
        (f"+{abc['delta_100k_vs_10k']:.3f}", BLUE_DARK, True),
        (f"+{abc['delta_500k_vs_10k']:.3f}", GREEN, True),
        (f"+{abc['delta_full_vs_10k']:.3f}", GREEN, True),
        f"[{abc['ci95_500k_vs_10k'][0]:+.3f}, {abc['ci95_500k_vs_10k'][1]:+.3f}]",
        (f"[{abc['ci95_full_vs_10k'][0]:+.3f}, {abc['ci95_full_vs_10k'][1]:+.3f}]", GREEN, True),
        "SCALE_REPLAY",
    ])
    add_textbox(sl_a15, 0.50, 1.02, 12.33, 0.28,
                f"表 1：五条嵌套扩库链主对照（test2690 · k=5 · 冻结 EVCap · 共享 FULL 上限 = {full_k5:.4f} CIDEr×100）",
                font_size=11.4, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    add_clean_table(
        sl_a15, 0.50, 1.34, 12.33, 3.06,
        headers=["扩库链", "10K 绝对值", "100K (Δ vs 10K)", "500K (Δ vs 10K)", "Δ FULL−10K", "500K−10K 95%CI", "FULL−10K 95%CI", "数据溯源"],
        rows=ch_full_rows,
        col_widths=[1.05, 1.15, 1.85, 1.85, 1.15, 1.95, 1.95, 1.38],
        header_fill=NAVY, font_size=9.1, header_size=9.3,
        aligns=[PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        highlight_rows={5: GREEN_TN},
    )

    # Bottom: P4B k=7 & test2990 supplement table + Statistical definition box
    add_textbox(sl_a15, 0.50, 4.54, 6.20, 0.28, "表 2：P4B 新增链 D / E 的 test2990（k=5）与 k=7（test2690）补充实测",
                font_size=11.2, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    p4b_rows = [
        ["链 D · k=5 (test2990)", f"{c29['D']['10k']:.4f}", f"{c29['D']['100k']:.4f}", f"{c29['D']['500k']:.4f}", (f"+{c29['D']['500k']-c29['D']['10k']:.4f}", GREEN, True)],
        ["链 E · k=5 (test2990)", f"{c29['E']['10k']:.4f}", f"{c29['E']['100k']:.4f}", f"{c29['E']['500k']:.4f}", (f"+{c29['E']['500k']-c29['E']['10k']:.4f}", GREEN, True)],
        ["链 D · k=7 (test2690)", f"{p4b_k7['D']['10k']:.4f}", f"{p4b_k7['D']['100k']:.4f}", f"{p4b_k7['D']['500k']:.4f}", (f"+{p4b_k7['D']['500k']-p4b_k7['D']['10k']:.4f}", TEAL, True)],
        ["链 E · k=7 (test2690)", f"{p4b_k7['E']['10k']:.4f}", f"{p4b_k7['E']['100k']:.4f}", f"{p4b_k7['E']['500k']:.4f}", (f"+{p4b_k7['E']['500k']-p4b_k7['E']['10k']:.4f}", TEAL, True)],
    ]
    add_clean_table(
        sl_a15, 0.50, 4.86, 6.25, 2.04,
        headers=["配置与划分", "10K", "100K", "500K", "Δ 500K−10K"],
        rows=p4b_rows,
        col_widths=[1.85, 1.05, 1.05, 1.05, 1.25],
        header_fill=NAVY_MID, font_size=9.2, header_size=9.4,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
    )

    add_accent_panel(sl_a15, 6.95, 4.58, 5.88, 2.32, accent_color=BLUE, tint=BLUE_TINT, left_bar=0.08)
    add_textbox(sl_a15, 7.14, 4.66, 5.56, 0.30, "统计口径与共享供体说明（对应正文 S19）", font_size=12.6, color=BLUE_DARK, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl_a15, 7.14, 5.00, 5.56, 1.82,
        "• 来源聚类 Bootstrap：对 test2690 的 2,690 条查询按 2,004 个独立原始视频来源做聚类重抽样，避免同源多片段高估统计显著性（A/B/C 100K→500K 均值 +0.040 [-0.535, +0.590]，500K→FULL +0.278 [-0.378, +0.921]）。\n"
        "• 链 D、E 来自后续 P4B 储备任务（abf19181），独立验证 500K−10K 同为正收益（+1.651 / +1.171），暂未追加逐视频来源聚类 CI。\n"
        "• 重要约束：五条嵌套链共享查询集与百万级供体池，证明扩库趋势非单次抽样偶然，但不可表述为五个完全独立测试集。",
        font_size=10.2, color=SLATE_900, line_spacing=1.18, margin=(0, 0, 0, 0),
    )
    set_notes(sl_a15, "附录 A15 提供五条嵌套扩库链（A–E）在 test2690 与 test2990、k=5 与 k=7 下的完整绝对与差值指标，以及来源聚类 Bootstrap 95% 区间。")

    # ==========================================================================
    # A16: 【V3.0 新增附录】P8A 完整指标（含 MSR-VTT 小库对照 & test2990）+ P8B / P6
    # ==========================================================================
    p8a = v30["p8a"]
    p8b = v30["p8b"]
    p6 = v30["p6"]

    sl_a16 = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        sl_a16, f"附录 A16 / A{TOTAL_APP} · P8A 小库与 test2990 全表",
        "附录 A16：P8A 集合冗余全表（含小库对照与 test2990 全指标）及 P8B / P6 补充结果",
        "附录 A16", kicker_color=GREEN, is_appendix=True,
    )

    p8a_rows = []
    for db, db_lbl in [("videoufo_full", "VideoUFO FULL (109万)"), ("msrvtt_orig", "MSR-VTT Orig (6.5K 小库)")]:
        for k in (5, 7):
            d = p8a[db][f"k{k}"]
            hh = d["high_rel_high_red"]
            hl = d["high_rel_low_red"]
            qm = d["qfes_matched_low_red"]
            d26 = d["delta_low_minus_high_test2690"]
            d29 = d["delta_low_minus_high_test2990"]
            dc = GREEN if d26 > 0.5 else (RED_DK if d26 < 0 else SLATE_700)
            p8a_rows.append([
                (f"{db_lbl} · k={k}", NAVY if db == "videoufo_full" else BLUE_DARK, True),
                f"{hh['test2690']['CIDEr_x100']:.4f}",
                f"{hl['test2690']['CIDEr_x100']:.4f}",
                (f"{d26:+.4f}", dc, True),
                f"{qm['test2690']['CIDEr_x100']:.4f}",
                f"{hh['test2990']['CIDEr_x100']:.2f} → {hl['test2990']['CIDEr_x100']:.2f} ({d29:+.2f})",
                f"{hl['test2690']['Bleu_4']*100:.2f} / {hl['test2690']['METEOR']*100:.2f} / {hl['test2690']['ROUGE_L']*100:.2f}",
            ])
    add_textbox(sl_a16, 0.50, 1.02, 12.33, 0.28,
                "表 1：P8A 集合冗余受控对照全表（官方 pycocoevalcap，来源 abf19181 · 含 MSR-VTT 小库对照与 test2990 全指标）",
                font_size=11.0, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    add_clean_table(
        sl_a16, 0.50, 1.32, 12.33, 2.26,
        headers=["数据库与预算 k", "2690 高冗余", "2690 低冗余", "2690 Δ(低−高)", "2690 预算匹配低冗", "test2990 高→低 (Δ)", "2690 低冗余 B4/MET/RL"],
        rows=p8a_rows,
        col_widths=[2.40, 1.18, 1.18, 1.24, 1.48, 2.55, 2.30],
        header_fill=NAVY, font_size=9.1, header_size=9.0,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        highlight_rows={0: GREEN_TN, 1: GREEN_TN, 2: BLUE_TINT, 3: BLUE_TINT},
    )

    # Bottom left: P8B Support Reversal
    add_textbox(sl_a16, 0.50, 3.74, 5.95, 0.28, "表 2：P8B 文本支持度跨库反转（k=5，test2690 / test2990）",
                font_size=11.0, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    p8b_rows = [
        ["MSR-VTT (6.5K)", f"{p8b['msrvtt_orig']['high_rel_high_sup']['test2690']['CIDEr_x100']:.2f}", f"{p8b['msrvtt_orig']['high_rel_low_sup']['test2690']['CIDEr_x100']:.2f}", ("+1.45", GREEN, True), f"{p8b['msrvtt_orig']['high_rel_high_sup']['test2990']['CIDEr_x100']:.2f} vs {p8b['msrvtt_orig']['high_rel_low_sup']['test2990']['CIDEr_x100']:.2f}"],
        ["VideoUFO FULL", f"{p8b['videoufo_full']['high_rel_high_sup']['test2690']['CIDEr_x100']:.2f}", f"{p8b['videoufo_full']['high_rel_low_sup']['test2690']['CIDEr_x100']:.2f}", ("-0.23", RED_DK, True), f"{p8b['videoufo_full']['high_rel_high_sup']['test2990']['CIDEr_x100']:.2f} vs {p8b['videoufo_full']['high_rel_low_sup']['test2990']['CIDEr_x100']:.2f}"],
    ]
    add_clean_table(
        sl_a16, 0.50, 4.04, 5.95, 1.46,
        headers=["数据库", "高支持度", "低支持度", "Δ(高−低)", "test2990 (高 vs 低)"],
        rows=p8b_rows,
        col_widths=[1.42, 0.95, 0.95, 0.88, 1.75],
        header_fill=ORANGE_DK, font_size=9.2, header_size=9.1,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER],
    )

    # Bottom right: P6 Stronger Cross-Fusion Weight
    add_textbox(sl_a16, 6.72, 3.74, 6.11, 0.28, "表 3：P6 跨模态融合对照（test2690 CIDEr×100，来源 abf19181）",
                font_size=11.0, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    p6_rows = [
        ["VideoUFO FULL · k=5", f"{p6['videoufo_full']['original__k5']['test2690']['CIDEr_x100']:.2f}", f"{p6['videoufo_full']['f2a_random_span_seedA__k5']['test2690']['CIDEr_x100']:.2f}", f"{p6['videoufo_full']['f5_qfes_joint__k5']['test2690']['CIDEr_x100']:.2f}"],
        ["VideoUFO FULL · k=7", f"{p6['videoufo_full']['original__k7']['test2690']['CIDEr_x100']:.2f}", f"{p6['videoufo_full']['f2a_random_span_seedA__k7']['test2690']['CIDEr_x100']:.2f}", f"{p6['videoufo_full']['f5_qfes_joint__k7']['test2690']['CIDEr_x100']:.2f}"],
        ["MSR-VTT Orig · k=5 / k=7", f"{p6['msrvtt_orig']['original__k5']['test2690']['CIDEr_x100']:.2f} / {p6['msrvtt_orig']['original__k7']['test2690']['CIDEr_x100']:.2f}", f"{p6['msrvtt_orig']['f2a_random_span_seedA__k5']['test2690']['CIDEr_x100']:.2f} / {p6['msrvtt_orig']['f2a_random_span_seedA__k7']['test2690']['CIDEr_x100']:.2f}", f"{p6['msrvtt_orig']['f5_qfes_joint__k5']['test2690']['CIDEr_x100']:.2f} / {p6['msrvtt_orig']['f5_qfes_joint__k7']['test2690']['CIDEr_x100']:.2f}"],
    ]
    add_clean_table(
        sl_a16, 6.72, 4.04, 6.11, 1.78,
        headers=["数据库与预算", "Original", "F2A 随机", "F5 QFES"],
        rows=p6_rows,
        col_widths=[2.06, 1.35, 1.35, 1.35],
        header_fill=TEAL, font_size=9.1, header_size=9.1,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
    )

    add_accent_panel(sl_a16, 0.50, 5.96, 12.33, 0.96, accent_color=NAVY, tint=GRAY_BG, left_bar=0.07)
    add_textbox(
        sl_a16, 0.68, 6.02, 11.98, 0.84,
        "跨库对照洞察：低冗余收益具有鲜明的大库规模特征——在 6.5K 域内 MSR-VTT 小库上，低冗余相对高冗余几乎无增益甚至在 k=7 小幅回落（k=5 +0.15 / k=7 -0.31），且高文本支持度（P8B）在小库正向（+1.45）而在百万大库反转（-0.23）。这进一步支持“大库需要规模感知的集合选择”，而非照搬小库共识启发式。",
        font_size=10.6, color=SLATE_900, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18, margin=(0, 0, 0, 0),
    )
    set_notes(sl_a16, "附录 A16 完整列出 P8A 在百万级 VideoUFO FULL 与 6.5K MSR-VTT 小库上、test2690 与 test2990 的全指标对照，以及 P8B 支持度反转与 P6 跨模态融合补充结果。")

    # ==========================================================================
    # A17: 【V3.0 新增附录】GitHub 代码提交溯源、Scale-QDPP 冻结协议与服务器实时状态
    # ==========================================================================
    cm = v30["commits"]
    sq = v30["scale_qdpp_protocol_summary"]
    live = v30["server_live_20261220"]

    sl_a17 = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        sl_a17, f"附录 A17 / A{TOTAL_APP} · V3.0 代码溯源与实时进展",
        "附录 A17：V3.0 科研数据 GitHub 提交溯源、Scale-QDPP 验证协议与服务器状态",
        "附录 A17", kicker_color=NAVY, is_appendix=True,
    )

    prov_v30_rows = [
        ["V3 最终实验交付（P4B/P8A/P8B/P6）", f"{cm['v3_reserve'][:12]} ({cm['v3_reserve']})", "V3_RESERVE_RESULTS_SUMMARY.json（48/48 授权任务 COMPLETE_VERIFIED，累计 233.09 GPUh）"],
        ["扩库独立统计复核（A/B/C 三链）", f"{cm['scale_audit'][:12]} ({cm['scale_audit']})", "SCALE_REPLAY.csv（2,690 查询、2,004 来源聚类 Bootstrap 95% CI）"],
        ["V4.2 科研决策与执行规划", f"{cm['v42_decision'][:12]} ({cm['v42_decision']})", "NEXT_RESEARCH_DECISION_ZH.md（确立跨规模竞争配对与数据来源隔离路线）"],
        ["Scale-QDPP 方法与正式执行链", f"{cm['scale_qdpp'][:12]} ({cm['scale_qdpp']})", "GLOBAL_CRITICAL_AUDIT_AND_PAPER_REDESIGN_ZH.md & FROZEN_SCALE_QDPP_PROTOCOL.json"],
        ["服务器实时进度（2026-12-20）", f"CPU {cm['live_s4']} ｜ GPU {cm['live_gpu']} ｜ V3 {cm['live_v3']}", f"百万视频指纹提取已完成（S3a/S3b PASS）；当前正执行最终近重复隔离（{live['s4_status']}）；GPU 队列待隔离完成后自动启动 V4.2→SC-VRR→Scale-QDPP。"],
    ]
    add_textbox(sl_a17, 0.50, 1.02, 12.33, 0.28, "表 1：GitHub 仓库 Aksnes5/UARCap 权威交付提交与数据溯源",
                font_size=11.4, color=NAVY, bold=True, margin=(0, 0, 0, 0))
    add_clean_table(
        sl_a17, 0.50, 1.32, 12.33, 3.12,
        headers=["科研资产类别", "GitHub 精确 SHA 标识", "核心溯源文件与核验状态"],
        rows=prov_v30_rows,
        col_widths=[2.70, 3.65, 5.98],
        header_fill=NAVY, font_size=8.8, header_size=9.4,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
        highlight_rows={0: GREEN_TN, 3: BLUE_TINT, 4: TEAL_TN},
    )

    q1 = sq["stage_q1"]
    q2 = sq["stage_q2"]
    add_accent_panel(sl_a17, 0.50, 4.60, 6.02, 2.30, accent_color=BLUE, tint=BLUE_TINT, left_bar=0.08)
    add_textbox(sl_a17, 0.68, 4.68, 5.70, 0.30, "Scale-QDPP 冻结 GPU 验证协议（两阶段门禁）", font_size=12.6, color=BLUE_DARK, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl_a17, 0.68, 5.02, 5.70, 1.80,
        f"• Stage Q1（最小判别验证）：{q1['n_train_sources']} 训练来源 / {q1['n_dev_sources']} 开发来源，{q1['n_eval_arms']} 组公平对比臂，0 次 7B LLM 反向传播，预计 ~{q1['estimated_wall_minutes_expected']:.0f} 分钟（上限 {q1['authorized_max_wall_minutes']:.0f} 分钟 / {q1['authorized_max_vram_gib']:.0f} GiB 显存）。\n"
        f"• Stage Q2（条件多尺度验证，Q1 通过后触发）：{q2['n_train_sources']} 训练来源 / {q2['n_dev_sources']} 开发来源，覆盖 10K/100K/500K/FULL 四尺度，0 次 LLM 反向传播，单次封签测试。",
        font_size=10.3, color=SLATE_900, line_spacing=1.20, margin=(0, 0, 0, 0),
    )

    add_accent_panel(sl_a17, 6.81, 4.60, 6.02, 2.30, accent_color=TEAL, tint=TEAL_TN, left_bar=0.08)
    add_textbox(sl_a17, 6.99, 4.68, 5.70, 0.30, "服务器实时执行队列顺序（截至 2026-12-20）", font_size=12.6, color=TEAL, bold=True, margin=(0, 0, 0, 0))
    add_textbox(
        sl_a17, 6.99, 5.02, 5.70, 1.80,
        "1. 完成百万级媒体来源与近重复最终隔离（进行中，无异常，预计收尾后自动释放严格无泄漏资产链）。\n"
        "2. 执行 V4.2 跨规模竞争配对正式 GPU 实验。\n"
        "3. 执行 SC-VRR 统一对照实验。\n"
        "4. 执行 Scale-QDPP Stage Q1 最小判别及条件 Q2 多尺度验证。\n"
        "说明：所有新方法均在取得真实 GPU 成绩后再参与正式横向排名，绝不混用本地仿真分。",
        font_size=10.3, color=SLATE_900, line_spacing=1.20, margin=(0, 0, 0, 0),
    )
    set_notes(sl_a17, "附录 A17 完整记录 V3.0 新增数值的全部 GitHub 提交 SHA、Scale-QDPP 冻结两阶段验证协议以及 2026-12-20 服务器最新任务队列状态。")

    return sl_a1, a1_jump_btns
