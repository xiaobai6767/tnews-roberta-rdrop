"""Build the course-defense slide deck for the TNEWS classifier."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "答辩演示.pptx"
FIG = ROOT / "docs" / "figures"
SHOT = ROOT / "docs" / "screenshots"

PINE = RGBColor(0x17, 0x3F, 0x3A)
PINE2 = RGBColor(0x2B, 0x6A, 0x5F)
GOLD = RGBColor(0xC3, 0x94, 0x48)
GOLD_LIGHT = RGBColor(0xEA, 0xD3, 0xA8)
CREAM = RGBColor(0xF8, 0xF4, 0xEC)
PAPER = RGBColor(0xFF, 0xFD, 0xF8)
INK = RGBColor(0x1F, 0x2D, 0x2A)
MUTED = RGBColor(0x68, 0x78, 0x72)
WHITE = RGBColor(0xFF, 0xFB, 0xF2)
RED = RGBColor(0xA6, 0x54, 0x3F)
SAND = RGBColor(0xEE, 0xE4, 0xD3)
MINT = RGBColor(0xE7, 0xF0, 0xEB)
FONT = "Microsoft YaHei"


def set_east_asia(run, face=FONT):
    run.font.name = face
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", face)


def rect(slide, x, y, w, h, fill, line=None, radius=False, lw=1.0):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(lw)
    if radius:
        shape.adjustments[0] = 0.1
    return shape


def text(slide, x, y, w, h, content, size=18, color=INK, bold=False,
         align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, margin=0.02, spacing=1.1):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    lines = content.split("\n") if isinstance(content, str) else list(content)
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(3)
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        set_east_asia(r)
    return box


def new_slide(prs, bg=CREAM):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = bg
    return slide


def chrome(slide, section, number, dark=False):
    fg = GOLD_LIGHT if dark else PINE2
    text(slide, 0.65, 0.32, 5.0, 0.27, "头条智分类  /  TNEWS CLASSIFIER", 10.2, fg, True, spacing=1.0)
    text(slide, 0.65, 0.61, 8.5, 0.26, section, 9.8, GOLD if not dark else GOLD_LIGHT, True, spacing=1.0)
    text(slide, 12.3, 7.12, 0.55, 0.2, f"{number:02d}", 9, fg, spacing=1.0)
    ln = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(7.04), Inches(12.04), Inches(0.012))
    ln.fill.solid(); ln.fill.fore_color.rgb = GOLD if not dark else PINE2
    ln.line.fill.background()


def heading(slide, title, subtitle=None):
    text(slide, 0.65, 0.94, 12.0, 0.55, title, 26.5, PINE, True, spacing=1.04)
    if subtitle:
        text(slide, 0.67, 1.48, 11.9, 0.34, subtitle, 11.5, MUTED, spacing=1.0)


def bullets(slide, x, y, w, items, size=16, gap=0.54, color=INK):
    for i, item in enumerate(items):
        text(slide, x, y + gap * i, 0.22, gap, "•", size + 1, GOLD, True, spacing=1.0)
        text(slide, x + 0.27, y + gap * i, w, gap, item, size, color, spacing=1.12)


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. cover
    s = new_slide(prs, PINE)
    rect(s, 0, 0, 0.16, 7.5, GOLD)
    text(s, 0.95, 0.83, 8.4, 0.35, "N L P   C O U R S E   P R O J E C T   ·   T N E W S", 10.5, GOLD_LIGHT, True, spacing=1.0)
    text(s, 0.95, 1.55, 7.8, 0.9, "头条智分类", 58, WHITE, True, spacing=1.0)
    text(s, 0.98, 2.62, 8.3, 0.85, "基于预训练语言模型与 R-Drop 的\n中文新闻主题分类系统", 25, WHITE, spacing=1.12)
    text(s, 0.98, 3.87, 8.5, 0.4, "—— 让“新闻属于哪一类”变得可复现、可核验 ——", 15.5, GOLD_LIGHT, spacing=1.0)
    rect(s, 0.98, 5.32, 4.6, 0.025, GOLD)
    text(s, 0.98, 5.52, 8.7, 0.35, "长沙理工大学《人工智能高级》课程综合大作业", 15, WHITE, True, spacing=1.0)
    text(s, 0.98, 6.13, 8.5, 0.3, "组长：白书贤  ·  组员：徐永志  |  TNEWS · CLUE · 15 类", 11.6, RGBColor(0xC5,0xDA,0xD0))
    stats = [("15 类", "新闻主题"), ("43,508", "训练样本"), ("55.88%", "Test Macro-F1"), ("3", "随机种子")]
    for i, (num, lab) in enumerate(stats):
        y = 1.22 + i * 1.22
        rect(s, 9.15, y, 3.42, 0.90, RGBColor(0x22,0x59,0x50), GOLD if i == 2 else None, radius=True)
        text(s, 9.38, y + 0.10, 2.15, 0.56, num, 24 if len(num) < 7 else 21, GOLD_LIGHT if i == 2 else WHITE, True, spacing=1.0)
        text(s, 11.47, y + 0.25, 1.0, 0.35, lab, 9.4, RGBColor(0xC5,0xDA,0xD0), align=PP_ALIGN.RIGHT, spacing=1.0)
    text(s, 9.35, 6.52, 3.0, 0.28, "有据 · 可溯 · 可复核", 10.5, GOLD_LIGHT, align=PP_ALIGN.CENTER, spacing=1.0)

    # 2. problem
    s = new_slide(prs); chrome(s, "01 / 问题与数据", 2)
    heading(s, "20 字标题、15 个主题：短文本分类的三道难题", "问题定义：给定中文新闻标题 x，预测主题 ŷ ∈ {1,…,15}。")
    cards = [("01", "信息量少", "标题平均仅 22.2 字，95% 不超过 33 字；主题线索可能只在一两个词里。"),
             ("02", "类别长尾", "训练集科技 4,744 条、股票仅 212 条，比例约 22.4:1；只报 Accuracy 会掩盖少数类失败。"),
             ("03", "标注噪声", "训练集 548 个标题出现多个标签（1,717 行）；官方验证集也有 28 个同文冲突句。")]
    for i, (num, title, body) in enumerate(cards):
        x = 0.68 + i * 4.16
        rect(s, x, 2.18, 3.82, 2.3, PAPER, RGBColor(0xDA,0xCD,0xB7), radius=True)
        text(s, x + 0.24, 2.37, 0.45, 0.3, num, 10.5, GOLD, True, spacing=1.0)
        text(s, x + 0.24, 2.79, 3.25, 0.4, title, 20, PINE, True, spacing=1.0)
        text(s, x + 0.24, 3.34, 3.3, 0.85, body, 12.2, MUTED, spacing=1.26)
    rect(s, 0.68, 4.95, 12.0, 1.1, PINE, radius=True)
    text(s, 0.96, 5.16, 11.5, 0.46, "目标不是“让模型多写”，而是更均衡的 Macro-F1、可解释的 Top-3 与可复现的评测", 18.5, GOLD_LIGHT, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, spacing=1.0)
    text(s, 0.75, 6.4, 11.8, 0.3, "对比模型：字符 n-gram TF-IDF + LinearSVC → BERT-base-chinese → Chinese-RoBERTa-wwm-ext。", 11.2, MUTED)

    # 3. data cleaning
    s = new_slide(prs); chrome(s, "02 / 数据审查与防泄漏", 3)
    heading(s, "先修数据，再谈模型：把能造成“虚高”的部分拿掉", "训练集清洗 → 分层划分；官方有标签 validation 保留为 held-out test。")
    stages = [("53,360", "官方 train", "CLUE TNEWS parquet 快照"),
              ("-1,717", "剔除同文冲突", "548 个标题 → 多标签"),
              ("-2,466", "剔除同标签重复", "同一 (text,label) 留一条"),
              ("-834", "剔除跨集合重叠", "与验证/无标签 test 文本相同")]
    for i, (num, title, sub) in enumerate(stages):
        x = 0.68 + i * 3.05
        fill = PINE if i == 0 else SAND
        tc = WHITE if i == 0 else PINE
        rect(s, x, 2.0, 2.74, 1.15, fill, None if i == 0 else RGBColor(0xD4,0xC4,0xAB), radius=True)
        text(s, x + 0.16, 2.13, 2.4, 0.42, num, 22 if len(num) > 5 else 25, GOLD_LIGHT if i == 0 else PINE, True, spacing=1.0)
        text(s, x + 0.16, 2.59, 2.45, 0.26, title, 11.7, tc, True, spacing=1.0)
        text(s, x + 0.16, 2.86, 2.45, 0.25, sub, 8.7, RGBColor(0xC5,0xDA,0xD0) if i == 0 else MUTED, spacing=1.0)
    # arrow band + result
    text(s, 2.9, 3.38, 7.0, 0.24, "→  清洗后训练池 48,343 条  →  按 label 分层 90 / 10  →", 12, GOLD, True, PP_ALIGN.CENTER, spacing=1.0)
    for i, (num, lab, sub) in enumerate([("43,508", "train", "模型训练 · 类别权重"), ("4,835", "dev", "选 epoch / 阈值 / 模型"), ("10,000", "test", "官方有标签 validation")]):
        x = 0.68 + i * 4.15
        rect(s, x, 4.06, 3.82, 1.28, PAPER, RGBColor(0xC8,0xD9,0xC7) if i != 1 else GOLD, radius=True)
        text(s, x + 0.24, 4.22, 2.3, 0.55, num, 27, PINE, True, spacing=1.0)
        text(s, x + 3.02, 4.28, 0.56, 0.3, lab, 12, GOLD, True, align=PP_ALIGN.RIGHT, spacing=1.0)
        text(s, x + 0.24, 4.88, 3.2, 0.26, sub, 10.5, MUTED, spacing=1.0)
    rect(s, 0.68, 5.72, 12.0, 0.75, RGBColor(0xFA,0xE8,0xDC), RGBColor(0xDC,0xAD,0x97), radius=True)
    text(s, 0.93, 5.84, 11.55, 0.52, "官方 test 的 10,000 条标签全为 −1，不能拿来算准确率；未参与训练、选择或任何报告数值。\n所有指标来自官方有标签 validation 的 held-out test，不使用 test 调参。", 11.2, RED, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, spacing=1.15)

    # 4. architecture
    s = new_slide(prs); chrome(s, "03 / 系统总体方案", 4)
    heading(s, "一条链路：数据 → 编码器 → 训练目标 → 可核验的 Top-3", "所有组件可复现：固定划分、固定种子、配置化训练、JSON 结果与 Flask 演示。")
    s.shapes.add_picture(str(FIG / "fig_architecture.png"), Inches(1.75), Inches(1.82), width=Inches(9.82))

    # 5. model + improvements
    s = new_slide(prs); chrome(s, "04 / 模型与自主改进", 5)
    heading(s, "主模型 RoBERTa-wwm-ext：加两个“便宜”的改动", "参数量约 102M；分类头 Dropout(0.1) → Linear(768,15)；同预算对比 BERT-base-chinese。")
    rect(s, 0.68, 2.03, 5.65, 1.27, PAPER, RGBColor(0xD8,0xCC,0xB8), radius=True)
    text(s, 0.92, 2.18, 4.8, 0.34, "输入 → [CLS] → RoBERTa → Dropout → Linear(15)", 13.4, PINE, True, spacing=1.0)
    text(s, 0.92, 2.65, 4.9, 0.45, "max_length=64 · batch 64 · lr 2e-5 · 3 epochs · bf16 · AdamW", 10.6, MUTED, spacing=1.0)
    rect(s, 6.62, 2.03, 6.0, 1.27, MINT, RGBColor(0xB8,0xD0,0xC4), radius=True)
    text(s, 6.86, 2.18, 5.2, 0.34, "改动的目标：让“少数类”与“方差”都变好", 13.7, PINE2, True, spacing=1.0)
    text(s, 6.86, 2.65, 5.3, 0.45, "R-Drop 一致性正则 + sqrt 逆频率类别加权（可独立开关）", 10.8, PINE2, spacing=1.0)
    rect(s, 0.68, 3.58, 5.65, 1.78, RGBColor(0xFC,0xF3,0xDC), RGBColor(0xD2,0xB0,0x6F), radius=True)
    text(s, 0.92, 3.72, 4.8, 0.29, "① R-Drop 对称 KL", 13.2, GOLD, True, spacing=1.0)
    text(s, 0.92, 4.13, 5.12, 0.62, "同一 batch 两次 Dropout 前向\nL = ½(CE1+CE2) + α · ½[KL(p1||p2)+KL(p2||p1)]", 12.5, INK, spacing=1.22)
    text(s, 0.92, 4.85, 5.0, 0.28, "α = 1.0；不增加参数，推理时关闭 Dropout", 9.8, MUTED, spacing=1.0)
    rect(s, 6.62, 3.58, 6.0, 1.78, RGBColor(0xEC,0xF1,0xE6), RGBColor(0xB8,0xD0,0xC4), radius=True)
    text(s, 6.86, 3.72, 5.1, 0.29, "② 类别加权（sqrt 逆频率）", 13.2, PINE2, True, spacing=1.0)
    text(s, 6.86, 4.13, 5.25, 0.62, "w_c = (N / (K · n_c))^β，β = 0.5\n股票类权重约 3.08 倍；权重归一化到均值为 1", 12.5, INK, spacing=1.22)
    text(s, 6.86, 4.85, 5.2, 0.28, "只在训练集上估计；测试集不参与调参", 9.8, MUTED, spacing=1.0)
    rect(s, 0.68, 5.63, 12.0, 0.75, PINE, radius=True)
    text(s, 0.94, 5.77, 11.5, 0.46, "实验结论预先约定：无论涨跌，都按 3 个种子的均值±标准差和全部单次结果报告；不挑选有利 seed。", 13, GOLD_LIGHT, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, spacing=1.0)

    # 6. results
    s = new_slide(prs); chrome(s, "05 / 主结果", 6)
    heading(s, "预训练模型带来 2–3 个点，组合模型将 Macro-F1 推至最高", "测试集 = 官方有标签 validation 10,000 条；只有 3 个种子的模型展示误差棒。")
    s.shapes.add_picture(str(FIG / "fig_results_main.png"), Inches(0.57), Inches(1.82), width=Inches(9.4))
    text(s, 10.25, 2.03, 2.5, 0.32, "关键读数", 12, GOLD, True, spacing=1.0)
    bullets(s, 10.25, 2.45, 2.55, ["TF-IDF 53.77 / 52.64", "BERT 55.25 / 54.18", "RoBERTa 56.50 / 55.24", "组合 56.36 / 55.88"], size=12.5, gap=0.48)
    rect(s, 0.68, 6.15, 12.0, 0.66, MINT, RGBColor(0xB8,0xD0,0xC4), radius=True)
    text(s, 0.93, 6.25, 11.5, 0.43, "相对基线：Macro-F1 +0.64pp，Accuracy −0.14pp；差异小、3 seeds，只能作为初步证据。", 12.6, PINE2, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, spacing=1.0)

    # 7. ablation
    s = new_slide(prs); chrome(s, "06 / 消融：保住诚实的负结果", 7)
    heading(s, "组合有效 ≠ R-Drop 单独有效；小样本别做过度归因", "同 seed=42 基线 56.69 / 55.84；单因素消融只有 1 个 seed，组合有 3 个 seed。")
    rows = [
        ("方法", "n", "Accuracy (%)", "Macro-F1 (%)", "观察"),
        ("RoBERTa 基线", "3", "56.50 ± 0.32", "55.24 ± 0.55", "基准"),
        ("RoBERTa + R-Drop", "1", "56.50", "55.53", "同 seed 下 −0.31pp"),
        ("RoBERTa + 类别加权", "1", "56.27", "55.64", "股票 Recall 37.8→66.7%"),
        ("RoBERTa + 两者", "3", "56.36 ± 0.14", "55.88 ± 0.07", "ΔMacro +0.64pp"),
    ]
    x0, y0 = 0.68, 2.02
    widths = [3.5, 0.65, 2.08, 2.16, 3.6]
    for ri, row in enumerate(rows):
        xx = x0
        fill = PINE if ri == 0 else (RGBColor(0xF0,0xE7,0xD8) if ri % 2 == 1 else PAPER)
        for ci, val in enumerate(row):
            rect(s, xx, y0 + ri * 0.55, widths[ci], 0.55, fill, RGBColor(0xDA,0xCD,0xB7) if ri else None, lw=0.5)
            text(s, xx + 0.08, y0 + ri * 0.55 + 0.1, widths[ci] - 0.12, 0.36, val, 10.3, WHITE if ri == 0 else (PINE if ci == 0 else INK), ri == 0, PP_ALIGN.CENTER if ci != 0 else PP_ALIGN.LEFT, spacing=1.0)
            xx += widths[ci]
    bullets(s, 0.75, 4.94, 11.6, ["组合模型 3 个种子 Macro-F1 为 55.88 / 55.81 / 55.95，三个都高于基线均值 55.24，方差也更小；Accuracy 56.36 vs 56.50。", "单独使用 R-Drop 或类别加权时，只有 seed=42 一次运行，均低于同 seed 基线；不能据此断言 R-Drop 单独有效或无效。", "在 3-epoch 短预算下，R-Drop 的 KL 约束可能减慢拟合；组合收益可能来自“类别加权 + 一致性”的联合作用，仍需更多 seed 验证。"], size=11.8, gap=0.58)
    rect(s, 0.68, 6.55, 12.0, 0.32, SAND, radius=True)
    text(s, 0.9, 6.59, 11.5, 0.25, "诚实的结论：组合模型拿到最高 Macro-F1（+0.64pp），但不是“全面最好”，也不把组合收益单独归因于 R-Drop。", 9.8, PINE2, True, PP_ALIGN.CENTER, spacing=1.0)

    # 8. errors
    s = new_slide(prs); chrome(s, "07 / 错误分析：比 Accuracy 更有信息", 8)
    heading(s, "错误集中在语义相邻的类别，以及噪声标签里", "行归一化混淆矩阵 + 高置信度错误抽样；test 内 45 条股票样本，单条就会让 F1 跳动约 0.02。")
    s.shapes.add_picture(str(FIG / "fig_confusion_matrix.png"), Inches(0.68), Inches(1.9), width=Inches(5.45))
    bullets(s, 6.35, 2.03, 6.05, ["Top 混淆对（方向性）：科技↔财经 206/159；国际↔军事 192/144；旅游↔文化 84；娱乐↔文化 81。", "“高置信度错误”可能是标签噪声：篮球/电竞内容被标成“游戏”，明显房产题被标“农业”。", "官方 validation 有 28 个同文不同标签句；我们保留原样以维持可比性，未做测试清洗。", "错误类型包括短标题截断、领域漂移与标签边界模糊；高置信度并不等于事实正确。"], size=12.3, gap=0.89)
    rect(s, 6.35, 5.95, 6.05, 0.74, RGBColor(0xFA,0xE8,0xDC), RGBColor(0xDC,0xAD,0x97), radius=True)
    text(s, 6.55, 6.06, 5.65, 0.52, "结论：Top-3 给人工候选，低置信度提醒；不要把分类概率当成事实。", 11.5, RED, True, spacing=1.12)

    # 9. system
    s = new_slide(prs); chrome(s, "08 / 可运行系统", 9)
    heading(s, "本地 Flask 单页：输入标题，看 Top-3 和置信度", "不调用外部 API；模型与 tokenizer 全部本地加载；启动后 30–40ms 级单条推理（不含首次载入）。")
    s.shapes.add_picture(str(SHOT / "app_main.png"), Inches(6.32), Inches(1.69), width=Inches(6.22))
    bullets(s, 0.7, 2.1, 5.25, ["输入标题 → `/api/predict` → Top-1 与 Top-3 概率条", "低置信度提醒：dev 上阈值 0.35 的覆盖率为 92.8%、覆盖内准确率 57.9%", "一键示例、Ctrl+Enter、加载遮罩、错误提示；不依赖 CDN", "15 项 pytest 全部通过；最终模型、配置、逐条预测可追溯"], size=13.3, gap=0.82)
    rect(s, 0.7, 6.08, 5.2, 0.68, MINT, RGBColor(0xB8,0xD0,0xC4), radius=True)
    text(s, 0.9, 6.18, 4.85, 0.43, "默认示例：“国产航母海试成功…” → 军事 93.3%", 10.4, PINE2, True, spacing=1.0)

    # 10. limitations/repro
    s = new_slide(prs); chrome(s, "09 / 边界与复现", 10)
    heading(s, "我们知道它还不能做什么，也知道每个数字从哪来", "3 个种子、固定数据划分、公开 Release 与完整日志：结论有限，但可核验。")
    cards = [("数据边界", "仅 TNEWS 15 类短标题；快照较早，存在时效漂移。"),
             ("评价边界", "官方 validation 含噪声；3 seeds + 单 seed 消融不足以做强显著性断言。"),
             ("方法边界", "R-Drop 单独未超过基线；组合 +0.64pp Macro-F1 需更多重复与更长训练。"),
             ("系统边界", "单进程 Flask 演示；没有用户系统、并发压测与在线学习。")]
    for i, (a, b) in enumerate(cards):
        x = 0.68 + (i % 2) * 6.0
        y = 2.02 + (i // 2) * 1.62
        rect(s, x, y, 5.82, 1.38, PAPER, RGBColor(0xDA,0xCD,0xB7), radius=True)
        text(s, x + 0.25, y + 0.19, 2.3, 0.3, a, 14.5, PINE, True, spacing=1.0)
        text(s, x + 0.25, y + 0.58, 5.08, 0.58, b, 10.9, MUTED, spacing=1.15)
    rect(s, 0.68, 5.63, 12.0, 1.02, PINE, radius=True)
    text(s, 0.95, 5.76, 11.45, 0.45, "复现：GitHub 仓库 + Release v1.0.0（final_model.zip）+ README / requirements / 15 项测试", 14.5, GOLD_LIGHT, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, spacing=1.0)
    text(s, 0.95, 6.31, 11.5, 0.25, "下一步：更多种子 & 更长训练 · 模型校准与拒绝学习 · 跨领域测试 · 批处理与监控服务", 10.2, RGBColor(0xC5,0xDA,0xD0), align=PP_ALIGN.CENTER, spacing=1.0)

    # 11. closing
    s = new_slide(prs, PINE)
    rect(s, 0, 0, 0.16, 7.5, GOLD)
    text(s, 0.98, 1.22, 11.3, 0.5, "THANK YOU FOR YOUR TIME", 12, GOLD_LIGHT, True, spacing=1.2)
    text(s, 0.98, 2.02, 11.2, 1.0, "分类给候选，", 42, WHITE, True, spacing=1.08)
    text(s, 0.98, 2.93, 11.2, 1.0, "证据给判断。", 42, GOLD_LIGHT, True, spacing=1.08)
    text(s, 0.98, 4.62, 11.2, 0.4, "头条智分类 · TNEWS 中文新闻主题分类  |  欢迎老师和同学提问", 16.5, WHITE, spacing=1.0)
    text(s, 0.98, 5.55, 11.2, 0.7, "问题定义 → 数据审查 → 预训练模型 → 消融实验 → 系统展示", 16, RGBColor(0xC5,0xDA,0xD0), spacing=1.0)
    text(s, 0.98, 6.63, 11.2, 0.3, "github.com/xiaobai6767/tnews-roberta-rdrop", 12, GOLD_LIGHT, spacing=1.0)

    # speaker notes
    notes = [
        "开场：介绍选题与团队；一句话说明这是 NLP 文本分类项目，不是 RAG。",
        "说明任务与三个难点：短文本、长尾、标签噪声；引出 Macro-F1。",
        "强调官方 test 标签为 -1，所以用官方 validation 作为 test；数据清洗与防泄漏。",
        "按图走：离线训练与在线推理两阶段；所有数据/模型/结果都可追溯。",
        "说明 BERT 与 RoBERTa 对比，以及 R-Drop、类别加权的公式和设置。",
        "读图：TF-IDF → BERT → RoBERTa；组合模型 Macro-F1 最高但 Accuracy 略低。",
        "诚实：单因素消融只有 1 个 seed 且没有超过同 seed 基线；组合 3 seeds 的 +0.64pp 需谨慎。",
        "混淆对、标签噪声例子；股票 45 条样本；Top-3 与低置信度提醒。",
        "现场可运行演示：输入航母标题 → 军事 93.3%；阈值 0.35 的 dev 覆盖率 92.8%。",
        "复现、资源与局限；不要夸大；下一步。",
        "收尾：感谢，等待提问。",
    ]
    for slide, note in zip(prs.slides, notes):
        try:
            slide.notes_slide.notes_text_frame.text = note
        except Exception:
            pass
    prs.save(OUT)
    print("saved", OUT, "slides", len(prs.slides))


if __name__ == "__main__":
    build()
