"""Generate README.md from the real result files so numbers stay consistent."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def fmt_ms(row, key):
    m, s = row.get(key + "_mean"), row.get(key + "_std")
    if m is None:
        return "—"
    if row["n_seeds"] > 1 and s is not None:
        return f"{m*100:.2f} ± {s*100:.2f}"
    return f"{m*100:.2f}"


def main():
    meta = load("report/metadata.json")
    agg = load("outputs/results/aggregate.json")
    final = load("outputs/results/final_summary.json")
    ds = load("data/processed/data_stats.json")
    by_exp = {r["experiment"]: r for r in agg}
    a = by_exp
    rows = ["| 方法 | 种子数 | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) | Top-3 (%) |",
            "|---|---:|---:|---:|---:|---:|"]
    order = ["tfidf_linear_svc", "bert_base", "roberta_base", "roberta_rdrop", "roberta_classweight", "roberta_rdrop_classweight"]
    for e in order:
        r = a.get(e)
        if not r:
            continue
        rows.append(f"| {r['display_name']} | {r['n_seeds']} | {fmt_ms(r,'accuracy')} | {fmt_ms(r,'macro_f1')} | {fmt_ms(r,'weighted_f1')} | {fmt_ms(r,'top3_accuracy')} |")
    table = "\n".join(rows)
    repo = meta["repo_url"]
    report_pdf = "report/基于预训练语言模型与R-Drop的中文新闻主题分类系统设计与实现.pdf"
    report_docx = "report/基于预训练语言模型与R-Drop的中文新闻主题分类系统设计与实现.docx"
    text = rf"""# 基于预训练语言模型与 R-Drop 的中文新闻主题分类系统

> 长沙理工大学《人工智能高级》课程综合大作业  
> **组长**：白书贤（202508170232）　**组员**：徐永志（202508170236）  
> **公开仓库**：{repo}  
> **实验报告**：[PDF]({report_pdf}) · [Word]({report_docx})
> **答辩材料**：[演示 PPT](report/答辩演示.pptx) · [演示 PDF](report/答辩演示.pdf) · [答辩速备手册](report/答辩速备手册.pdf)
> **第一次运行**：[运行教程（从 GitHub 到本地演示）](运行教程.md)

一个完整、可复现的中文新闻短文本主题分类项目：在 CLUE TNEWS 的 15 个主题上，比较 TF-IDF 基线、BERT-base-chinese、Chinese-RoBERTa-wwm-ext，并研究 R-Drop 一致性正则与 sqrt 逆频率类别加权的组合效果。项目包含真实训练日志、3 种子对比、混淆矩阵与错误分析，以及一个本地 Flask 演示界面。

![系统总体架构](docs/figures/fig_architecture.png)

## 1. 项目简介与功能说明

- **任务**：输入一条中文新闻标题（通常 20 字左右），输出 15 个主题中的 Top-1 与 Top-3 及概率。
- **数据审查**：识别并处理同文不同标签、重复文本和跨集合重叠；明确说明官方 TNEWS `test` 标签全为 -1，因此把有标签的官方 `validation` 作为最终测试集。
- **可复现基线**：字符 n-gram TF-IDF + LinearSVC，在开发集上选择 C 与 class_weight。
- **预训练模型**：BERT-base-chinese、Chinese-RoBERTa-wwm-ext；统一 3 epoch、batch 64、最大长度 64、学习率 2e-5、bfloat16。
- **自主改进与消融**：R-Drop 对称 KL 一致性损失、sqrt 逆频率类别加权及其组合；初始 `seed=42` 探索，并对基线/组合补齐 3 个种子。
- **可解释评估**：Accuracy、Macro-F1、Weighted-F1、Top-3、各类别 Precision/Recall/F1、行归一化混淆矩阵、错误样例与低置信度样本。
- **演示系统**：Flask 单页界面，Top-3 概率条、置信度环、低置信度人工复核提示，以及可调用的 JSON API。
- **可复现工程**：固定划分与配置、JSON/CSV 结果、SVG/PNG 图表、15 项 pytest 测试、下载与校验脚本。

> **数据说明（重要）**：CLUE TNEWS 官方 `test` 文件包含 10,000 条文本，但 label 全部为 -1；本项目没有把它当作有标签测试集。最终测试集是**官方有标签 validation 的 10,000 条**；训练集先清洗再分层 90/10 得到 train 43,508 / dev 4,835。详见 [`data/README.md`](data/README.md) 和 [`data/data_card.md`](data/data_card.md)。

## 2. 实验结果速览

{table}

> 表中为测试集均值 ± 标准差（n 为随机种子数）；n=1 的行为 seed=42 的探索性消融，不用于显著性结论。TF-IDF 的 Top-3 由 decision_function 前三名计算。

**怎么读**：

1. **预训练模型显著优于 TF-IDF**：字符 n-gram 基线 Accuracy 53.77%、Macro-F1 52.64%；RoBERTa 基线 3 种子均值 56.50%±0.32%、55.24%±0.55%。
2. **组合模型取得最高 Macro-F1**：RoBERTa + R-Drop + 类别加权为 56.36%±0.14% / **55.88%±0.07%**，相对 RoBERTa 基线的 Macro-F1 +0.64 个百分点；Accuracy 低 0.14 个百分点，属于均衡性与总体准确率的权衡。
3. **单因素消融并不更好**：seed=42 的单独 R-Drop（Macro-F1 55.53%）与单独类别加权（55.64%）均低于同 seed 基线（55.84%）；因只有单种子，不能断言它们本身无效。
4. **收益有限**：0.64 个百分点、3 个 seed，属于初步证据；最终报告第 7 章保留了全部测试集指标和错误样例，不夸大结论。

![Accuracy 与 Macro-F1 对比](docs/figures/fig_results_main.png)

![最终模型混淆矩阵](docs/figures/fig_confusion_matrix.png)

完整实验（含消融、逐步训练曲线、各类别 F1、错误样例、LLM 使用说明）见实验报告。

## 3. 环境依赖与安装

**已验证环境**：Windows 11（64 位）、Python 3.13.5、PyTorch 2.9.1+cu128、Transformers 5.27.1、scikit-learn 1.10.0、pandas 3.1.2、Flask 3.1.3、RTX 5060 Laptop 8 GB（CPU 推理也可运行）。

```powershell
cd tnews-roberta-rdrop
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Windows + NVIDIA GPU（cu128）请先安装本机可用的 PyTorch：
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

# 仅做测试或重新生成报告/截图时：
python -m pip install -r requirements-dev.txt
```

没有 GPU 时，`pip install -r requirements.txt` 可以安装 CPU 版 PyTorch，所有脚本仍可运行，但训练耗时明显增加。其他平台请按 PyTorch 官方说明先安装对应版本的 torch。

## 4. 快速开始

### 4.1 数据和模型

`data/raw` 中已包含本次使用的 CLUE TNEWS parquet 快照（约 4.7 MB），可直接使用；如需从公开镜像恢复并核对 SHA-256：

```powershell
python scripts/download_data.py
```

两个预训练编码器不随 Git 提交（约 800 MB），用以下脚本从 ModelScope 下载到 `.models/`（支持断点续传和大小校验）：

```powershell
python scripts/download_models.py
```

### 4.2 运行完整实验

数据已在 `data/processed/` 中；从原始 parquet 重建只需：

```powershell
python scripts/prepare_data.py
python scripts/run_eda.py
python scripts/train_tfidf.py
python scripts/run_suite.py --specs "bert_base:42,roberta_base:42,roberta_base:2024,roberta_base:2025,roberta_rdrop:42,roberta_classweight:42,roberta_rdrop_classweight:42,roberta_rdrop_classweight:2024,roberta_rdrop_classweight:2025"
python scripts/summarize_results.py --final-run roberta_rdrop_classweight_s2025
python scripts/make_figures.py
python -m pytest -q
```

在 RTX 5060 上，RoBERTa 单次 3 epoch 约 5–6 分钟，R-Drop 组合约 8 分钟。`scripts/run_suite.py` 会跳过已有结果；如要重跑全部，请先删除 `outputs/results/*.json` 或加 `--force`。

### 4.3 训练并导出最终模型（用于演示）

最终系统使用 `RoBERTa + R-Drop + 类别加权`（seed=2025，dev Macro-F1 最优的组合种子）：

```powershell
python -m src.train --exp roberta_rdrop_classweight --seed 2025 --run-name roberta_rdrop_classweight_s2025 --export-dir outputs/final_model --save-state
```

训练脚本会按 dev Macro-F1 保存最佳 epoch、在测试集评估一次，并把模型与 tokenizer 导出到 `outputs/final_model/`。模型权重约 400 MB，因 GitHub 单文件限制不提交进 Git；**已随仓库发布为 [Release v1.0.0](https://github.com/xiaobai6767/tnews-roberta-rdrop/releases/tag/v1.0.0)**，可以跳过训练直接下载：

```powershell
python scripts/download_final_model.py
# 若直连 GitHub 较慢：python scripts/download_final_model.py --mirror
# 也可以从 Release 页面手动下载 final_model.zip，解压到 outputs/ 后得到 outputs/final_model/
```

### 4.4 启动 Web 演示

```powershell
python app.py --port 7860
# 浏览器打开 http://127.0.0.1:7860
```

命令行也可用：

```powershell
python scripts/predict_cli.py --text "国产航母海试成功，舰载机起降训练画面首次公开"
```

![Web 演示界面](docs/screenshots/app_main.png)

### 4.5 重新生成报告和图表（可选）

报告由课程模板自动生成，需要 Word（Windows）与 `python-docx`、`pypdf`：

```powershell
python scripts/build_report.py
.\scripts\export_report.ps1
python scripts/set_total_pages.py report\基于预训练语言模型与R-Drop的中文新闻主题分类系统设计与实现.docx report\基于预训练语言模型与R-Drop的中文新闻主题分类系统设计与实现.pdf
.\scripts\export_report.ps1
```

## 5. 项目目录结构

```text
tnews-roberta-rdrop/
├─ README.md                 本文件
├─ requirements.txt          运行依赖
├─ requirements-dev.txt      测试/报告/截图额外依赖
├─ app.py                    Flask 演示入口
├─ configs/experiments.json  训练配置（模型、R-Drop α、类别权重 β）
├─ src/
│  ├─ data.py                数据清洗、分层划分、统计
│  ├─ losses.py              类别权重、对称 KL、R-Drop 损失
│  ├─ metrics.py             Accuracy/Macro-F1/Top-3/混淆矩阵
│  ├─ train.py               训练、混合精度、dev 选优、test 评估与导出
│  └─ predictor.py           可复用推理封装
├─ scripts/
│  ├─ download_data.py       TNEWS 快照下载与 SHA-256 校验
│  ├─ download_models.py     BERT/RoBERTa 下载（ModelScope，断点续传）
│  ├─ download_final_model.py 从 Release 下载最终模型
│  ├─ prepare_data.py        执行清洗/划分并生成 data_stats.json
│  ├─ run_eda.py             EDA 图与数据卡
│  ├─ train_tfidf.py         TF-IDF + LinearSVC 基线
│  ├─ run_suite.py           顺序运行多个实验
│  ├─ summarize_results.py   汇总均值±标准差、final_summary
│  ├─ make_figures.py        架构图、R-Drop 图、结果图、混淆矩阵
│  ├─ confidence_analysis.py 开发集阈值/先验校正分析
│  ├─ predict_cli.py         命令行推理
│  ├─ build_report.py        按课程模板生成 Word 报告
│  ├─ build_readme.py        由结果 JSON 生成本 README
│  ├─ export_report.ps1      Word 更新目录/域并导出 PDF
│  ├─ set_total_pages.py     填入页脚“共 X 页”
│  └─ capture_screenshots.py Playwright 截图
├─ data/
│  ├─ raw/                   TNEWS 官方 parquet 快照
│  ├─ processed/             train/dev/test parquet、data_stats.json
│  ├─ label_map.json         0–14 → 官方编码 → 中英文主题
│  └─ dataset_manifest.json  来源、revision、SHA-256
├─ docs/
│  ├─ figures/               报告/README 使用图
│  └─ screenshots/           Web 界面截图
├─ report/                   课程模板、报告 Word/PDF、答辩 PPT/PDF、速备手册、报告源与 metadata
├─ outputs/
│  ├─ results/               每次运行 JSON、逐条预测、概率矩阵、汇总
│  ├─ logs/                  训练与导出日志
│  └─ checkpoints/           best_state.pt（被 .gitignore 忽略）
└─ tests/                    pytest 测试
```

## 6. 数据与标签

15 个主题按官方编码为：故事(100)、文化(101)、娱乐(102)、体育(103)、财经(104)、房产(106)、汽车(107)、教育(108)、科技(109)、军事(110)、旅游(112)、国际(113)、股票(114)、农业(115)、游戏(116)。完整标签映射与训练/测试计数见 [`data/label_map.json`](data/label_map.json) 和报告表 6-1。

训练集清洗：剔除 548 个同文不同标签标题（1,717 行）、同标签重复 2,466 行、与验证/无标签测试重叠 834 行后，余 48,343 条；分层 90/10 得到 train 43,508 / dev 4,835。官方有标签 validation 保留为 10,000 条 test。**官方 test 的 label=-1 未用于任何评分**。

重要限制：训练集最长 98 字，测试集最长 129 字，`max_length=64` 会截断极少数长标题；官方 validation 自身包含 235 行重复文本与 28 个同文不同标签标题，我们未对测试标签做清洗，以保持与官方划分可比。

更多见 [`data/README.md`](data/README.md) 与 [`data/data_card.md`](data/data_card.md)。

## 7. 方法要点与可复现约定

- **TF-IDF 基线**：字符 1–4 gram、min_df=2、max_features=300,000、sublinear_tf；LinearSVC 在 dev 上网格搜索 C∈{{0.1,0.25,0.5,1,2}} 与 class_weight∈{{None, balanced}}。
- **预训练模型**：`bert-base-chinese` 与 `hfl/chinese-roberta-wwm-ext`；分类头 `[CLS] → Dropout(0.1) → Linear(768,15)`；AdamW，lr=2e-5，weight decay=0.01，linear warmup 10%，3 epochs，bf16。每个 epoch 在 dev 上算 Macro-F1，只保存最佳 epoch。
- **R-Drop**：同一 batch 做两次 Dropout 前向，`L=½(CE1+CE2)+α·½[KL(p1||p2)+KL(p2||p1)]`，α=1.0。
- **类别加权**：`w_c=(N/(K·n_c))^0.5` 并归一化均值为 1；只拟合训练集。
- **测试纪律**：test 只在最终报告中被评估；模型、超参数与阈值只看 dev。单次 TF-IDF 的随机网格、BERT/R-Drop/类别加权的 n=1 探索均在结果表中明示。
- **可复现种子**：42、2024、2025；`data.py` 固定划分 seed=42；训练中固定随机种子、DataLoader generator、cuDNN deterministic。
- **禁止泄漏**：训练集中与验证/无标签 test 文本完全相同的 834 行已从训练集删除；训练/开发/测试集合无文本重叠（见 `tests/test_data.py`）。

## 8. 使用大模型的情况

本项目在选题方案、代码与文档初稿、调试排错中使用了 **DeepSeek（DeepSeek Harness，deepseek-flash）** 作为辅助工具；训练与测试在本机真实运行，所有数值来自日志/JSON，不使用模型编造。详细使用环节、提示词、估算占比与解决措施见**报告第 8 章**（也见 [`report/report_source.md`](report/report_source.md) 的“大模型使用情况说明”）。

**说明**：AI 辅助初稿不替代组员的理解与验证。答辩前请能独立解释数据划分、R-Drop、类别加权、Macro-F1 与每个表格数字。

## 9. 已知局限

1. 只覆盖 TNEWS 15 类短标题，不能直接外推到长文本、其他领域或语言；数据快照较早，存在时效漂移。
2. 官方 validation 存在标签噪声；我们保留原样以维持可比性，导致部分高置信度“错误”实际可能是标签问题。
3. 训练预算有限（3 epoch、单组超参数），R-Drop/类别加权的单因素消融只有 1 个 seed；组合模型只做了 3 个 seed，Macro-F1 +0.64pp 的幅度有限，不宜夸大。
4. 股票类测试样本仅 45 条，单条样本即可让 F1 明显跳动。
5. Flask 是单进程本地演示，未做并发压测、用户系统或在线学习；模型权重约 400 MB，不在 Git 中。

## 10. 小组分工

| 成员 | 主要工作 |
|---|---|
| 白书贤（组长，202508170232） | 总体方案、数据清洗与划分、BERT/RoBERTa 训练、R-Drop 与类别加权实验、结果分析、报告统稿与答辩 |
| 徐永志（202508170236） | EDA 与可视化、TF-IDF 基线、Flask 演示系统、自动化测试、复现文档与附录整理 |
| 共同 | 实验设置讨论、结果交叉复核、演示联调、报告审阅与最终提交检查 |

## 11. 数据与代码许可

- 代码采用 [MIT License](LICENSE)。
- TNEWS/CLUE 数据版权属于原发布方，仅用于课程学习与研究；如用于其他用途，请遵循 CLUE 与原数据发布方许可。仓库包含快照用于复现，原始 URL、revision 与 SHA-256 记录在 [`data/dataset_manifest.json`](data/dataset_manifest.json)。
- BERT-base-chinese、Chinese-RoBERTa-wwm-ext 为公开预训练模型；微调权重由本项目训练产生。

## 12. 引用

如果这个项目的结构或实验设置对你有帮助，可参考报告中的核心文献：Vaswani et al. (2017); Devlin et al. (2019); Cui et al. (2021); Liang et al. (2021); Xu et al. (2020). 正式引用条目见[实验报告]({report_pdf})。
"""
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    print("README written", len(text), "chars")


if __name__ == "__main__":
    main()
