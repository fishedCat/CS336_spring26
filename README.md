# CS336 (Spring 2026) 作业实现

本仓库是 Stanford **CS336** 2026 年春季学期 5 个作业的代码与实验整理。内容只包含本人手写的实现代码、实验脚本和实验结果，以及原仓库中用于测试的测试代码与 fixtures；环境配置（`.venv`、`uv.lock`、`pyproject.toml`）、文档、课程 PDF、训练数据与运行时缓存均未纳入。

## 目录结构

| 目录 | 作业主题 | 状态 |
| --- | --- | --- |
| [assignment1-basics](assignment1-basics/README.md) | 分词器、Transformer、训练循环与实验 | 全部完成，测试通过 |
| [assignment2-systems](assignment2-systems/README.md) | 系统优化：性能分析、FlashAttention、DDP、FSDP | 全部完成，测试通过 |
| [assignment3-scaling](assignment3-scaling/README.md) | 缩放定律（Chinchilla / IsoFLOPs） | 仅完成基础拟合部分 |
| [assignment4-data](assignment4-data/README.md) | 预训练数据处理流水线 | 全部完成，测试通过 |
| [assignment5-alignment](assignment5-alignment/README.md) | 对齐：SFT、DPO、GRPO 与安全 | 主体完成，部分安全实验未做 |
| [res](res/) | 各作业测试全部通过时的截图 | — |

每个作业目录下的 `README.md` 有每个实验的具体说明。

## 关于部分作业的说明

- **assignment3（缩放定律）**：作业文档中依赖的在线 API、算力资源和部分实验环境并未开放，无法按文档完成全部实验。本仓库只保留了基础部分：读取 IsoFLOPs 曲线数据、拟合幂律、预测最优参数量/数据量并绘图，代码与结果见 `assignment3-scaling/`。
- **assignment5（对齐）**：SFT、DPO、GRPO 等核心模块的实现以及 GSM8K 上的 prompting baseline 实验已完成并整理成报告；但安全补充部分（Safety RLHF supplement）的实验未完整开展。

## 关于 AI 辅助的说明

作业中的代码使用了 AI 工具进行辅助：AI 主要用于在已有实现的基础上修改、优化部分代码，以及在实验分析阶段帮助整理文字；整体设计、实现思路和实验结果均由本人完成，**并非由 AI 自动生成整个作业**。

## 给后续同学的建议

如果你打算尝试 CS336，建议完成 **assignment1、assignment2 和 assignment5** 即可：

- **assignment1**：从零实现 BPE、Transformer 和训练循环，是整门课最有价值、最核心的部分。
- **assignment2**：FlashAttention（Triton）、DDP、FSDP 等系统优化，能真正理解大模型训练的底层机制。
- **assignment5**：SFT / DPO / GRPO 与 prompt baseline，贴合当前大模型对齐的实际做法。

**assignment3 和 assignment4 的投入产出比不高**：assignment3 依赖的 API 不开放；assignment4 主要是数据处理工程，对理解模型训练本身帮助有限。因此除非时间充裕或对数据/缩放定律方向特别感兴趣，可以只完成 1、2、5。

## 与25年的区别

- assignment2：集中在DDP部分，调整了ddp和优化器的并行
- assignment5：基本大改，和25年除了主题没什么相似的了

## 参考
- CSDN：爱听歌的周童鞋  https://blog.csdn.net/qq_40672115/category_13052386.html （博客中有详细的回答与实验，所有问题与实验结果可查看专栏，注意是25年的课程）
