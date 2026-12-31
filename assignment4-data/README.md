# Assignment 4: Data

## 任务概述

实现大模型预训练数据的处理与过滤流水线：

1. **文本抽取**：从 WARC / WET 格式的 Common Crawl 原始网页中抽取纯文本。
2. **语言识别**：识别文本语言并过滤非目标语言内容。
3. **质量过滤**：实现 Gopher 质量规则过滤低质量文本。
4. **有害内容过滤**：识别并过滤 NSFW、仇恨言论等内容。
5. **PII 脱敏**：识别并遮蔽邮箱、电话、IP 等个人信息。
6. **去重**：实现精确行级去重与基于 MinHash 的模糊去重。
7. **质量分类器**：用高质量参考数据与普通网页数据训练 fastText 质量分类器，并应用到数据过滤。
8. 使用处理后的数据与配置训练小模型，评估数据处理流程的效果。

## 完成的内容

- `cs336_data/` 中的文本抽取、语言识别、Gopher 过滤、有害内容过滤、PII 脱敏、精确行去重与 MinHash 去重均已实现，并通过原仓库测试（见 `../res/` 截图）。
- 实现了质量分类器训练数据的构造与训练脚本，训练得到质量分类器模型 `model/quality_classifier/quality_classifier.bin`。
- 保留了训练脚本，以及全部测试代码与 fixtures。

## 代码结构

```
cs336_data/
├── common.py                    # 公共工具
├── wet_files.py                 # WET 文件读取与处理
├── extract_text.py              # 从 WARC/WET 抽取文本
├── language_identification.py   # 语言识别
├── gopher_quality.py            # Gopher 质量过滤规则
├── harmful_content.py           # NSFW / 仇恨言论等有害内容过滤
├── mask_pii.py                  # PII 识别与脱敏
├── exact_line_deduplication.py  # 精确行级去重
├── minhash_deduplication.py     # MinHash 模糊去重
├── quality_classifier.py        # 质量分类器推理
├── quality_classifier_data.py   # 构造正/负样本训练数据
├── quality_classifier_train.py  # 训练 fastText 质量分类器
└── modal_utils.py               # Modal 运行工具
cs336_basics/                    # 作业依赖的基础模型/训练代码
scripts/
├── download_data.py             # 数据下载
├── generate_with_gpt2_tok.py    # 用 GPT-2 分词器生成 tokenized 数据
└── train.py                     # 模型训练脚本
model/
└── quality_classifier/
    └── quality_classifier.bin   # 训练得到的质量分类器（fastText）
tests/                           # 原仓库测试代码与 fixtures
```

## 简要总结

本作业是一个完整的数据工程流水线：网页抽取 → 语言/质量/有害内容过滤 → PII 脱敏 → 去重 → 质量分类，最后用处理后的数据训练模型。各环节的过滤规则与阈值会直接影响最终训练数据的规模与质量，需要在过滤比例和保留质量之间做权衡。

也是洗到数据了，有空闲的话可以了解下，花的时间不多，没空的话就算了