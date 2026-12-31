# Assignment 5: Alignment

## 任务概述

实现大模型对齐的核心算法并在小模型上做实验：

1. **Prompting Baselines**：在 GSM8K 上比较不同提示词（question only、R1-Zero 模板、R1-Zero 三样本）的推理表现。
2. **SFT**：实现监督微调的数据处理（prompt/response 拼接、response mask、loss 计算）与训练步骤。
3. **DPO**：实现直接偏好优化损失与训练。
4. **GRPO / R1-Zero 方法**：实现奖励计算、组内优势归一化、策略梯度损失（含 on-policy / off-policy、GRPO / GSPO / MaxRL / Dr.GRPO 等变体）、梯度累积与训练步骤。
5. **Online GRPO**：结合 vLLM 的在线采样训练与 benchmark。
6. **Safety 补充部分**：安全评测与安全 RLHF 相关实验。

## 完成的内容

- `cs336_alignment/` 中的 SFT、DPO、GRPO、online GRPO 等核心模块均已实现，并通过原仓库测试（见 `../res/` 截图）。
- 完成了 GSM8K 上的 prompting baseline 实验并整理为报告：
  - `res/prompting_baselines_report.md`：实验设置与 `question_only` / `r1_zero` / `r1_zero_three_shot` 三种提示词的详细对比分析；
  - `res/summary.json` 及 `res/*.json`：1319 题的原始生成结果与指标汇总（三种提示词的准确率、格式正确率、截断数量等）；其中三样本 R1-Zero 提示词准确率约 19.6%，明显优于零样本；
  - `res/figures/`：结果统计图。
  - `res/online_grpo.md`：GRPO 中 loss 归一化、优势归一化与零优势剪枝的数学推导笔记。
  - `res/simple_answer.md`：作业理论题（策略梯度估计量方差等）的推导解答。
- **未完成/缺失内容**：
  - Safety 补充部分的实验未完整开展，缺少安全评测相关结果；
  - SFT 的评测结果缺失。

## 代码结构

```
cs336_alignment/
├── prompting_baselines.py       # GSM8K prompting 实验
├── drgrpo_grader.py             # 答案抽取与奖励函数（数学答案判分）
├── sft_data.py                  # SFT 数据处理
├── dpo.py                       # DPO 损失与训练
├── online_grpo.py               # GRPO 相关基础函数（奖励归一化、策略梯度损失等）
├── grpo_train.py                # GRPO 训练步骤与梯度累积
├── grpo_benchmark.py            # GRPO 训练变体 benchmark
├── metrics.py                   # 评测指标
├── checkpoint.py                # checkpoint 工具
├── vllm_utils.py                # vLLM 推理工具
├── modal_utils.py / modal_utils_safety.py  # Modal 运行工具
├── prompts/                     # question_only / r1_zero / r1_zero_three_shot 提示词模板
└── prompts_safety/              # 安全评测与 SFT 相关提示词模板
res/
├── prompting_baselines_report.md  # Prompting baseline 实验报告
├── summary.json                   # 三种提示词的指标汇总
├── question_only.json / r1_zero.json / r1_zero_three_shot.json  # 原始生成结果
├── online_grpo.md                 # GRPO 数学笔记
├── simple_answer.md               # 理论题解答
└── figures/                       # 实验统计图
tests/                             # 原仓库测试代码、fixtures 与 snapshots
```

## 简要总结

本作业覆盖了从 prompting 到 SFT、DPO、GRPO 的完整对齐流程。实现 GRPO 时最容易出错的是 loss 归一化（sequence 与 constant 对应不同的梯度权重）、优势归一化（MaxRL 需要除以均值避免全错组出现 NaN）以及零优势序列剪枝后归一化分母仍需按原 batch 处理，相关推导整理在 `res/online_grpo.md`。

alignment部分很推荐，能了解grpo方向的实现，做下来很有收获，sft方向的dpo实现也推荐，算是强化学习的新进展，以上是强化学习的内容，推荐学习。sft的其余部分看看算了，用处不大

sft未完成的主要原因是需要使用meta的llama模型，但是不对中国地区开放，你申请了会拒绝你