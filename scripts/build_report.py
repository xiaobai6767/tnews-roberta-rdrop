"""Build the course report on top of the school Word template.

The script edits the provided template in place (cover, abstract, running
header) and replaces the sample body with content written in
``report/report_source.md``.  After saving, use Word to update the TOC and
fields, and export to PDF.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
TEMPLATE = REPORT / "人工智能课程报告模板.docx"
SOURCE = REPORT / "report_source.md"
OUT = REPORT / "基于预训练语言模型与R-Drop的中文新闻主题分类系统设计与实现.docx"

PINE_HEX = "173F3A"
CREAM_HEX = "F5F0E6"
GOLD_HEX = "F1E2C5"
BLACK = RGBColor(0x20, 0x27, 0x25)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PINE = RGBColor(0x17, 0x3F, 0x3A)

DISPLAY = {
    "tfidf_linear_svc": "TF-IDF + LinearSVC",
    "bert_base": "BERT-base-chinese",
    "roberta_base": "RoBERTa-wwm-ext（基线）",
    "roberta_rdrop": "RoBERTa + R-Drop",
    "roberta_classweight": "RoBERTa + 类别加权",
    "roberta_rdrop_classweight": "RoBERTa + R-Drop + 类别加权",
}
EXP_ORDER = ["tfidf_linear_svc", "bert_base", "roberta_base", "roberta_rdrop", "roberta_classweight", "roberta_rdrop_classweight"]


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fmt_pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}"


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)


def set_cell_border(cell, **kwargs):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge in kwargs:
            tag = f"w:{edge}"
            element = borders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                borders.append(element)
            for key in ("val", "sz", "space", "color"):
                if key in kwargs[edge]:
                    element.set(qn(f"w:{key}"), str(kwargs[edge][key]))


def set_east_asia(run, east: str = "宋体", latin: str = "Times New Roman"):
    run.font.name = latin
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    r_fonts.set(qn("w:ascii"), latin)
    r_fonts.set(qn("w:hAnsi"), latin)
    r_fonts.set(qn("w:eastAsia"), east)


def add_runs_with_emphasis(paragraph, text: str, size: float = 12, color=BLACK, east: str = "宋体"):
    """Support **bold**, `inline code` and plain text inside a paragraph."""
    tokens = re.split(r"(\*\*.*?\*\*|`[^`]+`)", text)
    for token in tokens:
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(size - 1.5)
            run.font.color.rgb = RGBColor(0x2B, 0x6A, 0x5F)
            r_pr = run._element.get_or_add_rPr()
            r_fonts = r_pr.find(qn("w:rFonts"))
            if r_fonts is None:
                r_fonts = OxmlElement("w:rFonts")
                r_pr.insert(0, r_fonts)
            r_fonts.set(qn("w:eastAsia"), east)
            continue
        else:
            run = paragraph.add_run(token)
        set_east_asia(run, east=east, latin="Times New Roman")
        run.font.size = Pt(size)
        run.font.color.rgb = color
    return paragraph


def replace_paragraph_runs(p, text: str, east: str = "宋体", size: float | None = None, bold: bool | None = None):
    """Replace paragraph text while retaining the paragraph style/properties."""
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    run = p.add_run(text)
    set_east_asia(run, east=east)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    return run


def add_caption(doc, text: str):
    p = doc.add_paragraph(text, style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    return p


def add_figure(doc, path: Path, caption: str, width_cm: float):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph(caption, style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_table(doc, data):
    headers = data["headers"]
    rows = data["rows"]
    widths = data["widths"]
    font_size = data.get("font_size", 8.8)
    cap = doc.add_paragraph(data["caption"], style="Caption")
    cap.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for j, text in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.width = Cm(widths[j])
        set_cell_shading(cell, PINE_HEX)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.05
        r = p.add_run(str(text))
        set_east_asia(r, "微软雅黑", "Arial")
        r.font.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = WHITE
    for i, row in enumerate(rows, start=1):
        for j, text in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if i % 2 == 0:
                set_cell_shading(cell, CREAM_HEX)
            p = cell.paragraphs[0]
            # left-align text-like cells; center numbers/short labels
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j > 0 and isinstance(text, str) and len(text) > 8) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.08
            add_runs_with_emphasis(p, str(text), size=font_size)
    if data.get("note"):
        note = doc.add_paragraph()
        note.paragraph_format.first_line_indent = Cm(0)
        note.paragraph_format.space_before = Pt(1)
        note.paragraph_format.space_after = Pt(8)
        r = note.add_run(data["note"])
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0x6B, 0x7B, 0x74)
        set_east_asia(r)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_code_block(doc, text: str):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    cell = table.cell(0, 0)
    cell.width = Cm(15.7)
    set_cell_shading(cell, "F3EFE5")
    for side in ("top", "bottom", "left", "right"):
        set_cell_border(cell, **{side: {"val": "single", "sz": 4, "color": "D9CFB9"}})
    lines = text.strip("\n").splitlines()
    cell.paragraphs[0].text = ""
    for i, line in enumerate(lines):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(line if line else " ")
        r.font.name = "Consolas"
        r.font.size = Pt(8.0)
        r.font.color.rgb = RGBColor(0x26, 0x35, 0x32)
        r._element.get_or_add_rPr().append(OxmlElement("w:rFonts"))
        r._element.get_or_add_rPr().find(qn("w:rFonts")).set(qn("w:eastAsia"), "宋体")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def update_cover(doc, meta):
    p = doc.paragraphs
    title = meta["title"]
    # cover top title: two balanced lines
    title_lines = title.replace("基于预训练语言模型与 R-Drop 的", "基于预训练语言模型与 R-Drop 的\n")
    replace_paragraph_runs(p[3], title_lines, east="黑体", size=18, bold=True)
    # class and teacher
    p[11].runs[1].text = "  大数据2502班"
    p[11].runs[2].text = ""
    p[11].runs[3].text = ""
    for i in range(7, len(p[11].runs)):
        p[11].runs[i].text = ""
    p[11].runs[7].text = "  刘文正  "
    # leader and member
    p[12].runs[5].text = "白书贤（队长）"
    p[12].runs[11].text = "    202508170232  "
    p[13].runs[7].text = "徐永志"
    p[13].runs[13].text = "    202508170236  "
    # remove third member row
    p[14]._element.getparent().remove(p[14]._element)
    # date (p15 is still the same object)
    p[15].runs[7].text = "12"
    p[15].runs[9].text = "29"
    # title on abstract page
    replace_paragraph_runs(p[20], title.replace("基于预训练语言模型与 R-Drop 的", "基于预训练语言模型与 R-Drop 的\n"), east="黑体", size=16)
    # running header text
    short = meta["short_title"]
    for section in doc.sections:
        for hp in section.header.paragraphs:
            for r in hp.runs:
                if "XXXX系统设计与实现" in r.text:
                    r.text = r.text.replace("XXXX系统设计与实现", short)
    # abstract and keywords
    abstract_path = REPORT / "abstract.txt"
    abstract = abstract_path.read_text(encoding="utf-8").strip() if abstract_path.exists() else ""
    replace_paragraph_runs(p[24], abstract, east="宋体", size=12)
    if len(p[26].runs) >= 2:
        p[26].runs[1].text = "预训练语言模型；中文文本分类；RoBERTa-wwm-ext；R-Drop；类别不平衡"
    return doc


def build_context():
    meta = load_json(REPORT / "metadata.json")
    stats = load_json(ROOT / "data/processed/data_stats.json")
    labels = load_json(ROOT / "data/label_map.json")
    aggregate = load_json(ROOT / "outputs/results/aggregate.json", [])
    agg_by = {r["experiment"]: r for r in aggregate}
    results = {}
    for path in (ROOT / "outputs/results").glob("*.json"):
        if path.name in {"aggregate.json", "final_summary.json", "summary.json"}:
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "test" in obj:
            results[obj["run_name"]] = obj
    fs = load_json(ROOT / "outputs/results/final_summary.json") or {}
    final_run = fs.get("run_name") or "roberta_rdrop_classweight_s42"
    final = results.get(final_run, {})
    return {"meta": meta, "stats": stats, "labels": labels, "aggregate": aggregate, "agg_by": agg_by,
            "results": results, "final_summary": fs, "final_run": final_run, "final": final}


def build_tables(ctx):
    meta, stats, labels = ctx["meta"], ctx["stats"], ctx["labels"]
    agg = ctx["agg_by"]
    final = ctx["final"]
    out = {}
    out["team"] = {
        "caption": "表 1-1  小组成员与任务分工",
        "headers": ["角色", "姓名 / 学号", "主要工作"],
        "widths": [2.3, 3.7, 9.4],
        "rows": [
            ["组长", "白书贤\n202508170232", "总体方案、数据清洗与划分、预训练模型与 R-Drop 实验、结果分析、报告统稿与答辩"],
            ["组员", "徐永志\n202508170236", "EDA 与可视化、TF-IDF 基线、Flask 演示系统、自动化测试、复现文档与附录整理"],
            ["共同", "—", "实验设置讨论、结果交叉复核、演示联调、报告审阅与最终提交检查"],
        ],
        "font_size": 8.8,
    }
    out["env"] = {
        "caption": "表 1-2  实验与演示平台",
        "headers": ["项目", "配置"],
        "widths": [3.0, 12.4],
        "rows": [
            ["主机", "Windows 11 家庭版（64 位）；第 13 代 Intel Core i7-13700HX；16 GB 内存"],
            ["GPU", "NVIDIA GeForce RTX 5060 Laptop GPU，8 GB 显存，驱动 591.86；CUDA 12.8"],
            ["Python / 深度学习", "Python 3.13.5；PyTorch 2.9.1+cu128；Transformers 5.27.1；bfloat16 混合精度"],
            ["数据处理 / 评测", "scikit-learn 1.10.0；pandas 3.1.2；NumPy 2.6.0；pyarrow 27.0.0；Matplotlib 3.11.2"],
            ["Web / 测试", "Flask 3.1.3；pytest 9.2.0；Playwright（仅用于截图）"],
            ["其他工具", "Visual Studio Code；Git（分支 main）；ModelScope 模型镜像；CLUE TNEWS parquet 快照"],
        ],
        "font_size": 8.8,
    }
    out["requirements"] = {
        "caption": "表 3-1  系统功能需求与验收方式",
        "headers": ["编号", "功能需求", "实现与验收方式"],
        "widths": [1.1, 4.3, 10.2],
        "rows": [
            ["F1", "数据获取、清洗与可复现划分", "读取 TNEWS parquet；处理冲突标签、重复与跨集合重叠；固定随机种子 42；校验 SHA-256"],
            ["F2", "传统基线对比", "TF-IDF（字符 1–4 gram）+ LinearSVC；在 dev 上网格选择 C 与 class_weight"],
            ["F3", "预训练模型微调", "BERT-base-chinese 与 RoBERTa-wwm-ext；按 dev Macro-F1 选最佳 epoch；测试集仅评估一次"],
            ["F4", "自主改进与消融", "R-Drop 对称 KL、sqrt 逆频率类别加权及二者组合；多种子重复并报告均值±标准差"],
            ["F5", "可解释评估", "Accuracy / Macro-F1 / Weighted-F1 / Top-3；各类别 F1、混淆矩阵、错误样例"],
            ["F6", "可视化演示", "Flask 单页界面；输入标题返回 Top-3 与置信度；低置信度提示；提供 JSON API"],
            ["F7", "可复现工程", "requirements.txt、README、配置 JSON、逐次实验日志、pytest 自动化测试"],
        ],
        "font_size": 8.6,
    }
    out["modules"] = {
        "caption": "表 4-1  项目核心模块与文件职责",
        "headers": ["模块", "关键文件", "职责"],
        "widths": [2.4, 4.1, 9.1],
        "rows": [
            ["数据", "src/data.py；scripts/prepare_data.py", "读取官方 parquet、清洗、去重/去冲突/防泄漏、分层 train/dev、统计与数据卡"],
            ["损失", "src/losses.py", "sqrt 逆频率类别权重、对称 KL、R-Drop 总损失"],
            ["训练", "src/train.py；configs/experiments.json", "预训练模型微调、混合精度、开发集早停式选择、测试评估与结果落盘"],
            ["指标", "src/metrics.py", "Accuracy、Macro/Weighted-F1、各类别 P/R/F1、混淆矩阵、Top-3 准确率"],
            ["基线", "scripts/train_tfidf.py", "字符 TF-IDF + LinearSVC 的 dev 网格与 test 评估"],
            ["推理", "src/predictor.py；scripts/predict_cli.py", "加载最终模型、单条/批量预测、Top-3 概率"],
            ["Web", "app.py；app/templates/index.html；app/static/", "Flask 单页系统、JSON 接口、概率条与置信度可视化"],
            ["图表", "scripts/run_eda.py；scripts/make_figures.py", "数据分布、文本长度、结果柱状图、混淆矩阵、类别 F1 与训练曲线"],
            ["质量保障", "tests/；scripts/run_suite.py；README.md", "15 项 pytest 自动测试、实验队列、复现命令与验收清单"],
        ],
        "font_size": 8.3,
        "note": "注：完整目录树见 README.md；实验产生的数据统计与结果位于 data/processed 与 outputs/results。",
    }
    out["api"] = {
        "caption": "表 5-1  Flask 预测服务接口",
        "headers": ["方法", "路径", "请求", "响应"],
        "widths": [1.3, 3.2, 4.8, 6.2],
        "rows": [
            ["GET", "/", "无", "返回单页 HTML（模板 + 静态 CSS/JS）"],
            ["GET", "/api/health", "无", "服务状态与当前模型目录"],
            ["GET", "/api/model-info", "无", "最终模型指标与 15 个中文标签"],
            ["POST", "/api/predict", '{"text": "标题"}', "Top-1 标签与置信度、Top-3 概率列表、low_confidence 布尔值"],
        ],
        "font_size": 8.5,
    }
    out["tests"] = {
        "caption": "表 5-2  pytest 自动化测试覆盖与结果",
        "headers": ["测试文件", "用例数", "覆盖内容"],
        "widths": [4.1, 1.4, 10.1],
        "rows": [
            ["tests/test_losses.py", "4", "类别权重、对称 KL、α=0 退化、R-Drop 梯度"],
            ["tests/test_metrics.py", "3", "完美预测、类别级指标、Top-3 准确率"],
            ["tests/test_data.py", "3", "标签映射、划分数量、三集合无文本重叠"],
            ["tests/test_app.py", "3", "首页渲染、/api/predict、空输入校验"],
            ["tests/test_predictor.py", "2", "最终模型加载与单条预测（若有模型权重）"],
            ["合计", "15", "实际运行结果：15 passed，0 failed，0 skipped（见 outputs/logs/pytest_final.log）"],
        ],
        "font_size": 8.7,
    }
    # label table
    label_rows = []
    for i in range(15):
        lm = labels[str(i)]
        label_rows.append([str(i), lm["code"], lm["desc"], lm["zh"], f'{stats["label_counts"]["train"][str(i)]:,}', f'{stats["label_counts"]["test"][str(i)]:,}'])
    out["labels"] = {
        "caption": "表 6-1  TNEWS 标签映射及训练/测试样本分布",
        "headers": ["id", "官方编码", "英文标签", "中文主题", "train", "test"],
        "widths": [1.0, 1.8, 4.1, 2.5, 2.2, 2.2],
        "rows": label_rows,
        "font_size": 8.4,
    }
    c = stats["cleaning"]
    out["split"] = {
        "caption": "表 6-2  数据清洗与划分过程",
        "headers": ["步骤", "样本数", "说明"],
        "widths": [5.0, 2.0, 8.6],
        "rows": [
            ["官方 train 原始样本", f'{stats["raw_counts"]["train"]:,}', "从 CLUE/clue 的 TNEWS 训练 parquet 读取"],
            ["剔除同文不同标签", f'-{c["train_conflict_rows"]:,}', f'{c["train_conflict_sentences"]} 个标题同时出现多个标签，避免矛盾监督'],
            ["剔除同标签精确重复", f'-{c["train_exact_duplicate_rows_removed"]:,}', "同一 (text, label) 只保留一条"],
            ["剔除与验证/测试文本重叠", f'-{c["train_eval_overlap_rows_removed"]:,}', "移除与官方 validation 或无标签 test 相同文本的训练行"],
            ["清洗后训练池", f'{c["train_clean_rows_before_split"]:,}', "按 label 分层 90% / 10% 划分（seed=42）"],
            ["训练集 train", f'{stats["final_counts"]["train"]:,}', "用于拟合模型与计算类别权重"],
            ["开发集 dev", f'{stats["final_counts"]["dev"]:,}', "仅用于选 epoch、超参数与模型；股票类 24 条"],
            ["测试集 test", f'{stats["final_counts"]["test"]:,}', "官方有标签 validation 原样保留（不参与调参）；股票类 45 条"],
            ["官方 test（无标签）", f'{stats["raw_counts"]["test"]:,}', "label 全为 -1，只保留文本，不用于任何评分"],
        ],
        "font_size": 8.4,
    }
    out["config"] = {
        "caption": "表 7-1  主要训练配置与超参数",
        "headers": ["项目", "设置", "项目", "设置"],
        "widths": [2.2, 5.6, 2.2, 5.4],
        "rows": [
            ["预训练模型", "bert-base-chinese / hfl/chinese-roberta-wwm-ext", "最大长度", "64 个 WordPiece token"],
            ["分类头", "Dropout(0.1) → Linear(768, 15)", "batch size", "训练 64；评估 128"],
            ["优化器", "AdamW，weight decay 0.01", "学习率", "2×10⁻⁵；warmup 10%；线性衰减"],
            ["训练轮数", "3 epochs（固定预算）", "梯度裁剪", "max_grad_norm = 1.0"],
            ["数值精度", "bfloat16 混合精度（GPU）", "随机种子", "42 / 2024 / 2025"],
            ["模型选择", "dev Macro-F1 最高 epoch", "R-Drop", "α=1.0；每 batch 两次 Dropout 前向"],
            ["类别权重", "sqrt 逆频率，β=0.5，均值为 1", "测试协议", "test 只在最终评估，不参与调参"],
        ],
        "font_size": 8.7,
    }
    # main results
    def ms(row, key):
        mean = row.get(f"{key}_mean")
        std = row.get(f"{key}_std")
        if mean is None:
            return "—"
        if row["n_seeds"] > 1 and std is not None:
            return f"{mean*100:.2f} ± {std*100:.2f}"
        return f"{mean*100:.2f}"
    main_rows = []
    for exp in EXP_ORDER:
        row = agg.get(exp)
        if not row:
            continue
        main_rows.append([row["display_name"], str(row["n_seeds"]), ms(row, "accuracy"), ms(row, "macro_f1"), ms(row, "weighted_f1"), ms(row, "top3_accuracy")])
    out["main_results"] = {
        "caption": "表 7-2  测试集主结果（%，均值±标准差；n 为随机种子数）",
        "headers": ["方法", "n", "Accuracy", "Macro-F1", "Weighted-F1", "Top-3"],
        "widths": [5.5, 0.9, 2.3, 2.5, 2.3, 2.1],
        "rows": main_rows,
        "font_size": 8.5,
        "note": "注：TF-IDF 行仅 1 次运行、无随机种子波动；其余为重复种子结果。Top-3 对 TF-IDF 由 decision_function 的前三名计算。",
    }
    # ablation deltas
    base = agg.get("roberta_base")
    abl_rows = []
    if base:
        for exp in ["roberta_rdrop", "roberta_classweight", "roberta_rdrop_classweight"]:
            row = agg.get(exp)
            if not row:
                continue
            da = (row["accuracy_mean"] - base["accuracy_mean"]) * 100
            df = (row["macro_f1_mean"] - base["macro_f1_mean"]) * 100
            abl_rows.append([row["display_name"] + f'（n={row["n_seeds"]}）', f"{da:+.2f}", f"{df:+.2f}"])
    out["ablation"] = {
        "caption": "表 7-3  消融实验：相对 RoBERTa 基线的变化（百分点）",
        "headers": ["相对基线的方法", "ΔAccuracy", "ΔMacro-F1"],
        "widths": [9.0, 3.2, 3.2],
        "rows": abl_rows,
        "font_size": 8.8,
        "note": "注：正值为提升、负值为下降；本表根据表 7-2 的均值计算。若两行种子数不同，差值包含抽样波动。",
    }
    # seed-level results
    seed_rows = []
    for exp in ["roberta_base", "roberta_rdrop", "roberta_classweight", "roberta_rdrop_classweight"]:
        runs = sorted([r for r in ctx["results"].values() if r["experiment"] == exp], key=lambda r: r["seed"])
        for r in runs:
            seed_rows.append([DISPLAY[exp], str(r["seed"]), fmt_pct(r["test"]["accuracy"]), fmt_pct(r["test"]["macro_f1"]), fmt_pct(r["test"]["weighted_f1"]), str(r["best_dev"]["epoch"])])
    out["seed_runs"] = {
        "caption": "表 7-4  各随机种子的单次测试结果（%）",
        "headers": ["方法", "seed", "Accuracy", "Macro-F1", "Weighted-F1", "最优 epoch"],
        "widths": [5.0, 1.1, 2.3, 2.5, 2.3, 2.3],
        "rows": seed_rows,
        "font_size": 8.4,
    }
    # per-class
    if final:
        base_final = ctx["results"].get("roberta_base_s42", {})
        base_pc = {x["label_id"]: x for x in base_final.get("test", {}).get("per_class", [])}
        pc_rows = []
        for x in final["test"]["per_class"]:
            b = base_pc.get(x["label_id"], {}).get("f1")
            pc_rows.append([
                x["label_name"], str(x["support"]), f'{x["precision"]*100:.1f}', f'{x["recall"]*100:.1f}',
                f'{b*100:.1f}' if b is not None else "—", f'{x["f1"]*100:.1f}',
            ])
        pc_rows.append(["宏平均", str(len(final["test"]["per_class"])), "—", "—",
                        f'{base_final["test"]["macro_f1"]*100:.1f}' if base_final else "—", f'{final["test"]["macro_f1"]*100:.1f}'])
        out["per_class"] = {
            "caption": "表 7-5  最终模型各类别测试指标（%）",
            "headers": ["类别", "支持数", "Precision", "Recall", "基线 F1", "最终 F1"],
            "widths": [3.0, 1.5, 2.7, 2.3, 2.9, 2.9],
            "rows": pc_rows,
            "font_size": 8.2,
            "note": "注：基线 F1 为 RoBERTa-wwm-ext（seed=42）的各类别 F1；宏平均行给出 Macro-F1。",
        }
    # errors table from curated JSON
    error_cases = load_json(REPORT / "error_cases.json", [])
    err_rows = []
    for case in error_cases[:5]:
        err_rows.append([case["text"], case["true"], case["pred"], f'{case["confidence"]*100:.1f}%', case["kind"]])
    out["errors"] = {
        "caption": "表 7-6  最终模型典型错误与低置信度样例（节选）",
        "headers": ["标题（节选）", "真实类别", "预测类别", "置信度", "错误类型"],
        "widths": [6.5, 1.8, 1.8, 1.5, 3.9],
        "rows": err_rows,
        "font_size": 8.0,
    }
    out["prompts"] = {
        "caption": "表 8-1  代表性提示词摘录（有删节）",
        "headers": ["环节", "提示词摘要", "用途与后续动作"],
        "widths": [1.8, 7.8, 5.6],
        "rows": [
            ["选题与方案", "“选题方向是【自然语言处理（NLP）】……请先推荐 1 个最适合学生小组的 NLP 选题，并说明选题理由、创新点、数据集来源；给出完整项目整体方案、目录结构、报告大纲。”", "比较多个 NLP 方向，最终确定 TNEWS 短文本分类；方案用于后续实现的设计依据，经小组确认。"],
            ["模板与交付", "“模板在这，队长是我，还有一个队员是徐永志，学号 202508170236，就按你的选题来做，并且保证项目能在 github 上下载并运行。”", "解析课程模板的章节与格式，补充团队成员信息，确认 GitHub 交付与可复现要求。"],
            ["实现与验证", "（后续分阶段任务要点）实现 TNEWS 数据清洗、BERT/RoBERTa 微调、R-Drop 与类别加权消融，跑出真实结果；报告和 README 的数字必须来自实际日志。", "生成代码/脚本初稿与报告初稿；实验在本机运行，组员核对训练日志、结果 JSON 与报告表格。"],
        ],
        "font_size": 8.4,
        "note": "注：提示词为真实对话节选，已删去口语与文件路径；完整会话保存在小组内部，供答辩核查。",
    }
    out["llm_usage"] = {
        "caption": "表 8-2  大模型辅助环节、粗略占比与组员核验",
        "headers": ["环节", "大模型的作用", "辅助占比（粗估）", "组员负责"],
        "widths": [2.2, 7.0, 2.9, 3.1],
        "rows": [
            ["选题与方案", "比较候选题目、给出 TNEWS 方案初稿与风险清单", "约 40%", "提供选题方向与模板；确认最终方案"],
            ["数据与 EDA", "生成清洗/统计脚本初稿与图表初稿", "约 60%", "确认清洗口径；运行脚本并核对数量"],
            ["模型与训练", "生成训练、R-Drop、类别加权代码初稿；协助排查报错", "约 65%", "本机运行训练、看日志、理解并核对实现"],
            ["实验分析", "汇总结果、计算均值方差、绘制结果图与混淆矩阵", "约 45%", "核对指标口径、抽样错误与解释结论"],
            ["报告与 README", "生成章节草稿、表格文案和答辩问题", "约 55%", "按课程模板审阅、改写、核对事实与引用"],
            ["实验数据与结论", "不生成任何训练/测试数值；只整理真实运行输出", "数据 0%", "运行、复现并对最终结果负责"],
        ],
        "font_size": 8.2,
        "note": "注：占比是对“最终纳入提交物的工作量”的主观粗估，无自动统计依据；整体估计大模型辅助约 50%–60%。大模型提供初稿与建议，组员负责选题确认、实验执行、核验和最终判断。",
    }
    return out


def unnumber_heading(p):
    pPr = p._p.get_or_add_pPr()
    numPr = pPr.find(qn("w:numPr"))
    if numPr is None:
        numPr = OxmlElement("w:numPr")
        pPr.append(numPr)
    for child in list(numPr):
        numPr.remove(child)
    ilvl = OxmlElement("w:ilvl"); ilvl.set(qn("w:val"), "0")
    numId = OxmlElement("w:numId"); numId.set(qn("w:val"), "0")
    numPr.append(ilvl); numPr.append(numId)


def add_rich_paragraph(doc, text, style="main"):
    p = doc.add_paragraph(style=style)
    add_runs_with_emphasis(p, text, size=12)
    return p


def add_header_paragraph(doc, text, style, page_break=False):
    p = doc.add_paragraph(text, style=style)
    if page_break:
        p.paragraph_format.page_break_before = True
    return p


def build(force: bool = False):
    meta = load_json(REPORT / "metadata.json")
    ctx = build_context()
    if not ctx["final"]:
        raise RuntimeError("final results missing: run summarize_results.py after final training")
    tables = build_tables(ctx)
    doc = Document(TEMPLATE)
    update_cover(doc, meta)
    # Remove template sample body, leaving cover, abstract, TOC and section breaks.
    old_paras = doc.paragraphs
    start_idx = None
    for i, p in enumerate(old_paras):
        if p.style.name == "Heading 1" and p.text.strip() == "绪论":
            start_idx = i
            break
    if start_idx is None:
        raise RuntimeError("template heading '绪论' not found")
    body = doc.element.body
    start_el = old_paras[start_idx]._p
    children = list(body)
    pos = children.index(start_el)
    for child in children[pos:]:
        if child.tag == qn("w:sectPr"):
            continue
        body.remove(child)
    # Core properties
    doc.core_properties.title = meta["title"]
    doc.core_properties.author = "白书贤、徐永志"
    doc.core_properties.subject = "长沙理工大学《人工智能高级》课程综合大作业"
    doc.core_properties.keywords = "TNEWS, 文本分类, RoBERTa, R-Drop, 类别不平衡"
    # Parse markdown source
    src = SOURCE.read_text(encoding="utf-8")
    lines = src.splitlines()
    i = 0
    first_h1 = True
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if not line:
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            add_code_block(doc, "\n".join(buf))
            i += 1
            continue
        if line.startswith("### "):
            doc.add_paragraph(line[4:].strip(), style="Heading 3")
            i += 1
            continue
        if line.startswith("## "):
            doc.add_paragraph(line[3:].strip(), style="Heading 2")
            i += 1
            continue
        if line.startswith("# "):
            htext = line[2:].strip()
            if htext == "参考文献" or htext.startswith("附录"):
                p = doc.add_paragraph(htext, style="附录标题")
                p.paragraph_format.page_break_before = True
            else:
                p = doc.add_paragraph(htext, style="Heading 1")
                if not first_h1:
                    p.paragraph_format.page_break_before = True
                first_h1 = False
            doc.add_paragraph("", style="main")
            i += 1
            continue
        if line.startswith("[FIG]"):
            payload = line[5:].strip()
            parts = [x.strip() for x in payload.split("|")]
            caption, path, width = parts[0], parts[1], float(parts[2])
            add_figure(doc, ROOT / path, caption, width)
            i += 1
            continue
        if line.startswith("{{TABLE:"):
            key = line[len("{{TABLE:"):].split("}}")[0].strip()
            if key not in tables:
                raise KeyError(f"table definition missing: {key}")
            add_table(doc, tables[key])
            i += 1
            continue
        # plain paragraph; support bold/code spans
        if line.startswith("- "):
            line = "• " + line[2:]
        p = doc.add_paragraph(style="main")
        add_runs_with_emphasis(p, line, size=12)
        i += 1
    # Replace repo link placeholder everywhere in text runs.
    repo_url = meta["repo_url"]
    for p in doc.paragraphs:
        for r in p.runs:
            if "{{repo_url}}" in r.text:
                r.text = r.text.replace("{{repo_url}}", repo_url)
    # page count placeholder is handled after Word repagination
    doc.save(OUT)
    print("saved", OUT)
    print("paragraphs", len(doc.paragraphs), "tables", len(doc.tables), "inline shapes", len(doc.inline_shapes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build(force=args.force)
