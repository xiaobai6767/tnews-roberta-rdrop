# 数据说明

本目录包含 CLUE benchmark 的 **TNEWS** 中文新闻短文本分类数据。

## 来源

- 数据集：`clue/clue` 的 `tnews` 配置（今日头条新闻标题，15 类）
- 上游：CLUE benchmark，https://github.com/CLUEbenchmark/CLUE
- 公开镜像：https://huggingface.co/datasets/clue/clue
- 快照 revision：`28178267a609dd08bdc703dd6c931dfc2c2f4431`
- 快照日期：2026-12-29

原始文件保存在 `data/raw/`，其 SHA-256 与下载 URL 记录在 `data/dataset_manifest.json`。可用
`python scripts/download_data.py` 重新下载并校验。

## 字段

- `sentence` / `text`：新闻标题文本
- `label`：0–14，对应 `data/label_map.json` 的 15 个主题
- `idx`：原数据序号

## 关于官方 test

官方 `test` 文件共 10,000 条，但其 `label` 全部为 **-1**（无公开标签）。因此本项目**不把官方 test 用于计算任何指标**：

- `data/processed/train.parquet`：官方 train 清洗后分层 90% 训练集（43,508 条）
- `data/processed/dev.parquet`：分层 10% 开发集（4,835 条，用于选模型/阈值）
- `data/processed/test.parquet`：**官方有标签 validation**（10,000 条，作为最终测试集）
- `data/processed/official_test_unlabeled.parquet`：官方 test 的文本与 idx（仅留作未来预测）

## 清洗说明

训练集剔除：548 个同文不同标签标题（1,717 行）、同标签重复 2,466 行、与验证/测试文本重叠 834 行。
官方验证集保留原样，以维持与 CLUE 原始划分的可比性；它自身包含 235 行重复文本与 28 个同文不同标签标题，
这是本项目已知的标签噪声局限。

## 许可

数据版权归原发布方所有，仅用于课程学习与研究；如用于其他目的，请遵循 CLUE 与原数据发布方的许可说明。
