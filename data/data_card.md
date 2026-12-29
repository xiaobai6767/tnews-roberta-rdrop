# TNEWS 数据卡

- 来源：CLUE `clue/clue` 的 `tnews` 配置（今日头条新闻短文本分类）
- 上游：CLUE benchmark；公开镜像：Hugging Face `clue/clue`
- 快照 revision：`28178267a609dd08bdc703dd6c931dfc2c2f4431`
- 原始规模：train 53,360；validation 10,000；test 10,000（官方 test 的标签被遮蔽为 -1）
- 类别数：15；文本平均长度约 22 字。
- 本项目的使用方式：官方 train 经“冲突标签清洗→去重→去除与验证/测试文本重叠→分层 90/10”得到 train/dev；**官方有标签 validation 作为最终测试集 test**。官方 test（无标签）不参与评分。
- 原始训练集存在重复文本与同文不同标签：矛盾句 548 条句、1717 行；同标签重复移除 2466 行；与验证/测试文本重叠移除 834 行。
- 清洗后：train 43,508；dev 4,835；test 10,000。
- 许可：以 CLUE / 原数据发布方说明为准，仅用于课程研究；不将数据用于商业用途。

| label_id | 原始编码 | 英文标签 | 中文主题 | train | test |
|---:|---:|---|---|---:|---:|
| 0 | 100 | news_story | 故事 | 996 | 215 |
| 1 | 101 | news_culture | 文化 | 2893 | 736 |
| 2 | 102 | news_entertainment | 娱乐 | 4317 | 910 |
| 3 | 103 | news_sports | 体育 | 3323 | 767 |
| 4 | 104 | news_finance | 财经 | 4370 | 956 |
| 5 | 106 | news_house | 房产 | 1670 | 378 |
| 6 | 107 | news_car | 汽车 | 3532 | 791 |
| 7 | 108 | news_edu | 教育 | 2858 | 646 |
| 8 | 109 | news_tech | 科技 | 4744 | 1089 |
| 9 | 110 | news_military | 军事 | 2808 | 716 |
| 10 | 112 | news_travel | 旅游 | 2775 | 693 |
| 11 | 113 | news_world | 国际 | 3727 | 905 |
| 12 | 114 | news_stock | 股票 | 212 | 45 |
| 13 | 115 | news_agriculture | 农业 | 2458 | 494 |
| 14 | 116 | news_game | 游戏 | 2825 | 659 |
