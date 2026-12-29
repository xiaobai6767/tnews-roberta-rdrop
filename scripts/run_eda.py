"""Generate dataset EDA figures and a compact Markdown data card."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_label_map, load_split


OUT = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

PINE = "#173F3A"
PINE2 = "#2B6A5F"
GOLD = "#C39448"
CREAM = "#F8F4EC"
INK = "#1F2D2A"
MUTED = "#687872"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": CREAM,
    "axes.facecolor": CREAM,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def class_chart(stats):
    lm = load_label_map()
    names = [lm[str(i)]["zh"] for i in range(len(lm))]
    counts = [stats["label_counts"]["train"][str(i)] for i in range(len(lm))]
    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(9.4, 4.8), dpi=180)
    vals = [counts[i] for i in order]
    labels = [names[i] for i in order]
    colors = [GOLD if names[i] == "股票" else (PINE2 if names[i] in ("科技", "娱乐", "财经") else "#6FA294") for i in order]
    bars = ax.barh(range(len(vals)), vals, color=colors, height=0.68)
    for i, v in enumerate(vals):
        ax.text(v + 40, i, f"{v:,}（{v / stats['final_counts']['train'] * 100:.1f}%）", va="center", fontsize=8.4, color=MUTED)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(0, max(vals) * 1.24)
    ax.set_xlabel("训练集样本数（条）", fontsize=10)
    ax.set_title("TNEWS 训练集类别分布：科技类约为股票类的 22 倍", fontsize=13, color=PINE, loc="left", pad=15, fontweight="bold")
    ax.grid(axis="x", color="#D9D1C2", linewidth=0.7, alpha=0.65)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "eda_class_distribution.png", facecolor=CREAM)
    plt.close(fig)


def length_chart():
    frames = {s: load_split(s) for s in ("train", "dev", "test")}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9), dpi=180, gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    for k, df in frames.items():
        ax.hist(df["text"].str.len(), bins=range(0, 80, 2), density=True, histtype="step", linewidth=1.8,
                label={"train": "训练集", "dev": "验证集", "test": "测试集"}[k],
                color={"train": PINE, "dev": GOLD, "test": PINE2}[k])
    ax.set_xlim(0, 72)
    ax.set_xlabel("字符长度（去空白规范化后）", fontsize=10)
    ax.set_ylabel("密度", fontsize=10)
    ax.set_title("文本长度分布：以约 20–25 字短标题为主", fontsize=12, loc="left", color=PINE, pad=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", color="#D9D1C2", linewidth=0.6, alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    sizes = [stats["final_counts"][s] for s in ("train", "dev", "test")]
    bars = ax.bar(["训练集", "验证集", "测试集"], sizes, color=[PINE, GOLD, PINE2], width=0.58)
    for b, v in zip(bars, sizes):
        ax.text(b.get_x() + b.get_width() / 2, v + 600, f"{v:,}", ha="center", fontsize=9.5, color=INK)
    ax.set_ylim(0, max(sizes) * 1.18)
    ax.set_title("清洗后的数据划分", fontsize=12, loc="left", color=PINE, pad=10, fontweight="bold")
    ax.grid(axis="y", color="#D9D1C2", linewidth=0.6, alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "eda_length_and_splits.png", facecolor=CREAM)
    plt.close(fig)


def data_card(stats):
    lm = load_label_map()
    rows = []
    for i in range(len(lm)):
        rows.append(f"| {i} | {lm[str(i)]['code']} | {lm[str(i)]['desc']} | {lm[str(i)]['zh']} | {stats['label_counts']['train'][str(i)]} | {stats['label_counts']['test'][str(i)]} |")
    card = f"""# TNEWS 数据卡

- 来源：CLUE `clue/clue` 的 `tnews` 配置（今日头条新闻短文本分类）
- 上游：CLUE benchmark；公开镜像：Hugging Face `clue/clue`
- 快照 revision：`{json.loads((ROOT/'data/dataset_manifest.json').read_text(encoding='utf-8'))['hf_revision']}`
- 原始规模：train 53,360；validation 10,000；test 10,000（官方 test 的标签被遮蔽为 -1）
- 类别数：15；文本平均长度约 22 字。
- 本项目的使用方式：官方 train 经“冲突标签清洗→去重→去除与验证/测试文本重叠→分层 90/10”得到 train/dev；**官方有标签 validation 作为最终测试集 test**。官方 test（无标签）不参与评分。
- 原始训练集存在重复文本与同文不同标签：矛盾句 {stats['cleaning']['train_conflict_sentences']} 条句、{stats['cleaning']['train_conflict_rows']} 行；同标签重复移除 {stats['cleaning']['train_exact_duplicate_rows_removed']} 行；与验证/测试文本重叠移除 {stats['cleaning']['train_eval_overlap_rows_removed']} 行。
- 清洗后：train {stats['final_counts']['train']:,}；dev {stats['final_counts']['dev']:,}；test {stats['final_counts']['test']:,}。
- 许可：以 CLUE / 原数据发布方说明为准，仅用于课程研究；不将数据用于商业用途。

| label_id | 原始编码 | 英文标签 | 中文主题 | train | test |
|---:|---:|---|---|---:|---:|
{chr(10).join(rows)}
"""
    (ROOT / "data" / "data_card.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    stats = json.loads((ROOT / "data/processed/data_stats.json").read_text(encoding="utf-8"))
    class_chart(stats)
    length_chart()
    data_card(stats)
    print("EDA figures and data_card.md written")
