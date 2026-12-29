"""Create report figures from real result JSON files."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

PINE = "#173F3A"
PINE2 = "#2B6A5F"
MOSS = "#79A696"
GOLD = "#C39448"
GOLD_LIGHT = "#EBD5A8"
CREAM = "#F8F4EC"
PAPER = "#FFFDF7"
INK = "#1F2D2A"
MUTED = "#6B7B74"
RED = "#A45743"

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


def rounded(ax, x, y, w, h, text, sub="", fc=PAPER, ec="#D8CCB8", tc=PINE, fs=13, subfs=9.5, lw=1.2, bold=True):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.3",
                           linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(patch)
    if sub:
        ax.text(x + w / 2, y + h * 0.62, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal", zorder=3)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=subfs, color=MUTED if fc == PAPER else "#C8DCD4", zorder=3, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal", zorder=3)
    return patch


def arrow(ax, x1, y1, x2, y2, color=GOLD, lw=1.8, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                                 linewidth=lw, color=color, connectionstyle=f"arc3,rad={rad}", zorder=1))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(13.0, 6.8), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis("off")
    # two lanes
    ax.add_patch(FancyBboxPatch((0.8, 28.3), 98.4, 27.0, boxstyle="round,pad=0.4,rounding_size=1.4", facecolor="#F2ECDF", edgecolor="none", zorder=0))
    ax.add_patch(FancyBboxPatch((0.8, 1.3), 98.4, 24.8, boxstyle="round,pad=0.4,rounding_size=1.4", facecolor="#EAF2ED", edgecolor="none", zorder=0))
    ax.text(3.0, 52.9, "训练阶段", fontsize=12, color=GOLD, weight="bold")
    ax.text(3.0, 22.8, "推理与展示阶段", fontsize=12, color=PINE2, weight="bold")

    y = 35.0; h = 11.0
    boxes = [
        (3.2, 15.0, "TNEWS 原始数据", "53,360 条新闻标题\n15 个主题类别", "#FFFDF7"),
        (21.0, 17.3, "清洗与防泄漏划分", "去冲突标签 · 去重\ntrain 43,508 · dev 4,835\ntest 10,000", "#FFFDF7"),
        (41.5, 14.0, "Tokenizer", "WordPiece\nmax_length = 64", "#FFFDF7"),
        (58.3, 18.0, "预训练编码器", "BERT-base-chinese  /  RoBERTa-wwm-ext\n[CLS] 句向量", PINE),
        (79.5, 16.0, "分类头", "Dropout → Linear(15)\n输出 15 类 logits", "#FFFDF7"),
    ]
    xs = []
    for x, w, title, sub, fc in boxes:
        tc = GOLD_LIGHT if fc == PINE else PINE
        rounded(ax, x, y, w, h, title, sub, fc=fc, tc=tc, fs=12.7, subfs=8.7)
        xs.append((x, w))
    arrow(ax, 18.3, 40.5, 20.9, 40.5)
    arrow(ax, 38.4, 40.5, 41.4, 40.5)
    arrow(ax, 55.6, 40.5, 58.2, 40.5)
    arrow(ax, 76.4, 40.5, 79.4, 40.5)
    # Training loss bar
    rounded(ax, 33.5, 31.2, 59.0, 5.0, "训练目标：加权交叉熵 CE  +  R-Drop 对称 KL 一致性正则（同一输入两次 Dropout）", "", fc="#EADDC5", ec="#D3B987", tc=PINE, fs=10.3)

    # bottom flow
    y2 = 6.0; h2 = 10.5
    inline = [
        (2.0, 13.0, "用户输入标题", "自动示例 / 自由文本", PAPER),
        (18.0, 12.8, "本地 Tokenizer", "与训练一致\nmax_length=64", PAPER),
        (33.8, 22.0, "最佳模型 final_model", "按 dev Macro-F1 选择\n保存权重与 tokenizer", PINE),
        (59.2, 16.0, "Softmax → Top-3", "主题 + 置信度\n低置信度提示人工复核", PAPER),
        (79.0, 18.5, "Flask Web 界面", "概率条 · 指标卡片\n/ API 可调用", PAPER),
    ]
    for x, w, title, sub, fc in inline:
        tc = GOLD_LIGHT if fc == PINE else PINE
        rounded(ax, x, y2, w, h2, title, sub, fc=fc, tc=tc, fs=12.5, subfs=8.7)
    arrow(ax, 15.4, 11.3, 17.8, 11.3, color=PINE2)
    arrow(ax, 31.1, 11.3, 33.6, 11.3, color=PINE2)
    arrow(ax, 56.1, 11.3, 59.0, 11.3, color=PINE2)
    arrow(ax, 75.5, 11.3, 78.8, 11.3, color=PINE2)
    # training -> inference arrow (dashed)
    arrow(ax, 67.3, 34.9, 46.0, 16.9, color=PINE2, lw=1.4, rad=0.08)
    ax.text(55.0, 25.1, "导出最佳权重", fontsize=8.8, color=PINE2, rotation=-32, ha="center",
            bbox=dict(facecolor=CREAM, edgecolor="none", pad=1.0))
    ax.text(50.0, 0.2, "所有组件本地运行；推理阶段不上传用户文本，不调用外部 API", fontsize=8.5, color=MUTED, ha="center")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / "fig_architecture.png", facecolor=CREAM)
    plt.close(fig)


def fig_rdrop():
    fig, ax = plt.subplots(figsize=(11.0, 5.5), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 51); ax.axis("off")
    rounded(ax, 2.0, 16.0, 14.0, 13.0, "输入 x", "同一批次标题", fc=PAPER, fs=13)
    rounded(ax, 21.0, 15.0, 20.0, 15.0, "RoBERTa 编码器", "共享权重", fc=PINE, tc=GOLD_LIGHT, fs=13)
    arrow(ax, 16.4, 22.5, 20.8, 22.5)

    # two dropout branches
    rounded(ax, 47.0, 30.5, 15.0, 9.5, "Dropout 掩码 r1", "前向 1", fc="#FBF1DD", ec="#D2B06F", fs=11)
    rounded(ax, 47.0, 6.0, 15.0, 9.5, "Dropout 掩码 r2", "前向 2", fc="#E8F1EB", ec="#A9C7B8", fs=11)
    arrow(ax, 41.3, 27.0, 46.8, 34.0, rad=0.0)
    arrow(ax, 41.3, 18.0, 46.8, 11.0, rad=0.0)
    rounded(ax, 65.0, 30.5, 15.0, 9.5, "logits p1", "softmax 分布", fc=PAPER, fs=11)
    rounded(ax, 65.0, 6.0, 15.0, 9.5, "logits p2", "softmax 分布", fc=PAPER, fs=11)
    arrow(ax, 62.4, 35.2, 64.8, 35.2)
    arrow(ax, 62.4, 10.8, 64.8, 10.8)
    # losses
    rounded(ax, 84.0, 30.5, 13.5, 9.5, "CE1 + CE2", "均有标签 y", fc=PAPER, fs=11)
    rounded(ax, 84.0, 6.0, 13.5, 9.5, "D_sym(p1, p2)", "对称 KL", fc="#FBF1DD", ec="#D2B06F", fs=11)
    arrow(ax, 80.4, 35.2, 83.8, 35.2)
    arrow(ax, 80.4, 10.8, 83.8, 10.8)
    rounded(ax, 27.5, 44.0, 54.0, 6.2,
            "L = ½(CE1 + CE2) + α · D_sym(p1, p2)\nD_sym = ½[KL(p1‖p2) + KL(p2‖p1)]", "",
            fc="#EADDC5", ec="#D3B987", fs=11.3)
    ax.text(50.0, 1.5, "同一模型、同一批数据只做两次带 Dropout 的前向计算；推理阶段关闭 Dropout，不增加参数", fontsize=8.7, color=MUTED, ha="center")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / "fig_rdrop.png", facecolor=CREAM)
    plt.close(fig)


def fig_results(aggregate, meta):
    names = [r["display_name"] for r in aggregate]
    x = np.arange(len(names))
    accs = [r["accuracy_mean"] * 100 for r in aggregate]
    acc_std = [r["accuracy_std"] * 100 for r in aggregate]
    f1s = [r["macro_f1_mean"] * 100 for r in aggregate]
    f1_std = [r["macro_f1_std"] * 100 for r in aggregate]
    fig, ax = plt.subplots(figsize=(11.0, 4.6), dpi=180)
    w = 0.34
    b1 = ax.bar(x - w / 2, accs, w, yerr=acc_std, capsize=4, color=PINE, label="Accuracy", error_kw={"elinewidth": 1, "ecolor": "#475955"})
    b2 = ax.bar(x + w / 2, f1s, w, yerr=f1_std, capsize=4, color=GOLD, label="Macro-F1", error_kw={"elinewidth": 1, "ecolor": "#80662D"})
    for bars, vals in [(b1, accs), (b2, f1s)]:
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", fontsize=8.2, color=INK)
    label_map = {
        "tfidf_linear_svc": "TF-IDF\nLinearSVC", "bert_base": "BERT\nbase",
        "roberta_base": "RoBERTa\nbase", "roberta_rdrop": "RoBERTa\n+R-Drop",
        "roberta_classweight": "RoBERTa\n+类别加权", "roberta_rdrop_classweight": "RoBERTa\n+R-Drop+加权",
    }
    ax.set_xticks(x); ax.set_xticklabels([label_map.get(r["experiment"], r["display_name"]) for r in aggregate], fontsize=9.0)
    ax.set_ylim(40, 68)
    ax.set_ylabel("测试集表现（%）", fontsize=10)
    ax.set_title("TNEWS 留出测试集：预训练模型显著优于 TF-IDF，改进项增益有限", fontsize=12.5, loc="left", color=PINE, pad=13, fontweight="bold")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
    ax.grid(axis="y", color="#DDD4C4", linewidth=0.7, alpha=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_results_main.png", facecolor=CREAM)
    plt.close(fig)


def fig_confusion(final_run):
    r = json.loads((ROOT / "outputs" / "results" / f"{final_run}.json").read_text(encoding="utf-8"))
    names = [x["label_name"] for x in r["test"]["per_class"]]
    cm = np.array(r["test"]["confusion_matrix"], dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm), where=row != 0)
    fig, ax = plt.subplots(figsize=(8.4, 7.3), dpi=190)
    im = ax.imshow(norm, cmap="YlGnBu", vmin=0, vmax=0.8)
    ax.set_xticks(range(15)); ax.set_yticks(range(15))
    ax.set_xticklabels(names, fontsize=8.3, rotation=45, ha="right")
    ax.set_yticklabels(names, fontsize=8.3)
    ax.set_xlabel("预测类别", fontsize=10)
    ax.set_ylabel("真实类别", fontsize=10)
    for i in range(15):
        for j in range(15):
            v = norm[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.8,
                        color="white" if v > 0.46 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025)
    cbar.ax.set_ylabel("行归一化比例", rotation=270, labelpad=14, fontsize=9)
    ax.set_title("最终模型在 10,000 条测试集上的行归一化混淆矩阵", fontsize=11.5, color=PINE, pad=12, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig_confusion_matrix.png", facecolor=CREAM)
    plt.close(fig)


def fig_per_class(final_run, base_run="roberta_base_s42"):
    f = json.loads((ROOT / "outputs" / "results" / f"{final_run}.json").read_text(encoding="utf-8"))
    b = json.loads((ROOT / "outputs" / "results" / f"{base_run}.json").read_text(encoding="utf-8"))
    names = [x["label_name"] for x in f["test"]["per_class"]]
    fy = [x["f1"] * 100 for x in f["test"]["per_class"]]
    by = [x["f1"] * 100 for x in b["test"]["per_class"]]
    idx = np.argsort(by)
    fig, ax = plt.subplots(figsize=(9.6, 5.3), dpi=180)
    y = np.arange(15)
    ax.barh(y - 0.18, [by[i] for i in idx], height=0.35, color="#B8C5BE", label="RoBERTa 基线")
    ax.barh(y + 0.18, [fy[i] for i in idx], height=0.35, color=GOLD, label="RoBERTa + R-Drop + 类别加权")
    ax.set_yticks(y); ax.set_yticklabels([names[i] for i in idx], fontsize=9.2)
    ax.set_xlim(0, 100); ax.set_xlabel("测试集类别 F1（%）", fontsize=10)
    ax.set_title("各类别 F1：少量类别的类别加权增益明显，其余有升有降", fontsize=12, color=PINE, loc="left", pad=12, fontweight="bold")
    ax.grid(axis="x", color="#DDD4C4", linewidth=0.65, alpha=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=8.7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_per_class_f1.png", facecolor=CREAM)
    plt.close(fig)


def fig_training():
    runs = [("roberta_base_s42", "RoBERTa 基线", PINE), ("roberta_rdrop_s42", "RoBERTa + R-Drop", GOLD), ("roberta_classweight_s42", "RoBERTa + 类别加权", PINE2), ("roberta_rdrop_classweight_s42", "RoBERTa + R-Drop + 加权", RED)]
    fig, ax = plt.subplots(figsize=(8.7, 4.4), dpi=180)
    for run, label, color in runs:
        path = ROOT / "outputs" / "results" / f"{run}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        epochs = [h["epoch"] for h in r["history"]]
        f1 = [h["dev_macro_f1"] * 100 for h in r["history"]]
        ax.plot(epochs, f1, marker="o", markersize=4, linewidth=1.8, label=label, color=color)
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("训练轮次", fontsize=10)
    ax.set_ylabel("开发集 Macro-F1（%）", fontsize=10)
    ax.set_title("开发集 Macro-F1 随训练轮次的变化", fontsize=12, loc="left", color=PINE, pad=10, fontweight="bold")
    ax.grid(color="#DDD4C4", linewidth=0.65, alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.3, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_training_curves.png", facecolor=CREAM)
    plt.close(fig)


def main():
    fig_architecture()
    fig_rdrop()
    aggregate_path = ROOT / "outputs" / "results" / "aggregate.json"
    final_summary_path = ROOT / "outputs" / "results" / "final_summary.json"
    if aggregate_path.exists():
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
        fig_results(aggregate, {})
    if final_summary_path.exists():
        final_run = json.loads(final_summary_path.read_text(encoding="utf-8"))["run_name"]
        if (ROOT / "outputs" / "results" / f"{final_run}.json").exists():
            fig_confusion(final_run)
            fig_per_class(final_run)
    if (ROOT / "outputs/results/roberta_rdrop_s42.json").exists():
        fig_training()
    for src_name in ("eda_class_distribution.png", "eda_length_and_splits.png"):
        src = ROOT / "outputs" / "figures" / src_name
        if src.exists():
            shutil.copy2(src, OUT / src_name)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
