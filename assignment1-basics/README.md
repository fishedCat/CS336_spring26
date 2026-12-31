# Assignment 1: Basics

## 任务概述

从零实现一个语言模型的基础组件，并完成训练与实验：

1. **分词器**：实现 BPE 训练算法与基于 BPE 的分词/解码（支持特殊 token、预分词）。
2. **模型架构**：实现 Transformer LM 所需的模块（Embedding、RMSNorm、RoPE、SwiGLU、线性层、因果多头注意力、Transformer Block 与整体 LM）。
3. **训练与工具**：实现交叉熵、AdamW 优化器、余弦学习率调度、梯度裁剪、数据加载与 checkpoint 序列化。
4. **实验**：在 TinyStories / OWT 上训练小模型，完成学习率扫描、batch size 对比和故事生成实验，并撰写实验记录。

## 完成的内容

- `cs336_basics/` 下所有组件均从零实现，通过原仓库全部测试（见 `../res/` 中的截图）。
- 完成了 BPE 分词器的训练与编解码，并在 TinyStories / OWT 上分别训练了分词器。
- 完成了模型在 TinyStories / OWT 上的训练，支持 checkpoint 保存与恢复。
- 实验：
  - 学习率扫描：共 11 组（`experiments/log/lr/lr_sweep_*.md`）；
  - batch size 对比（128 / 256）与 bfloat16 / float32 精度对比；
  - 训练后的小故事生成。
- 实验总结见 `experiments/log/experiments_log.md`（含 BPE 效率、softmax 数值稳定、原地操作、预测/目标形状、学习率与 batch 的耦合、精度对生成质量的影响等结论）。

## 代码结构

```
cs336_basics/
├── bpe_train.py               # BPE 训练算法
├── tokenizer.py               # BPE 分词器（编码/解码）
├── tokenizer_experiment.py    # 分词器相关实验
├── decode.py                  # 生成/解码
├── pretokenization_example.py # 原仓库提供的预分词示例
├── embedding.py               # 词嵌入
├── linear.py                  # 线性层
├── rms_norm.py                # RMSNorm
├── RoPE.py                    # 旋转位置编码
├── swi_glu.py                 # SwiGLU 前馈层
├── causal_mha.py              # 因果多头自注意力
├── transformer.py             # Transformer Block 与 Transformer LM
├── cross_entropy.py           # 交叉熵损失
├── optim.py                   # AdamW 优化器
├── module.py                  # 梯度裁剪、余弦学习率调度等
├── dataset.py                 # 数据加载与 batch 采样
└── train/
    ├── config.py              # 训练配置
    └── train.py               # 训练循环（含验证、日志、checkpoint）
experiments/
├── experiment_log.py          # 实验记录/可视化工具
├── lr_experiment.py           # 学习率扫描实验
└── batch_experiment.py        # batch size / 精度对比实验
tests/                         # 原仓库测试代码、fixtures 与 snapshots
checkpoints/                   # 训练得到的模型 checkpoint（体积较大，不一定随仓库上传）
```

## 简要总结

本作业是整门课的基础：所有模块都要求从零手写并严格对齐课程测试的权重命名与数值精度。实现中需要注意 softmax/ce 等数值稳定性问题、预测与目标张量的形状（否则不会报错但训练极慢），以及尽量使用原地操作以提高效率。

实验方面，学习率与 batch size 存在耦合，在 1e-3 量级多个学习率差别不大；显存限制下 batch 最大只测到 256；在总 token 量相近时，float32 的生成效果优于 bfloat16（虽然 bf16 训练更快）。

没有像assignment2那样规划代码和文件，都是相应代码放在相同命名文件中。本次实验推荐完成，但截至通过测试，最后的实验不建议，太浪费时间而且算力不充足，结果可以直接查看已有博客https://blog.csdn.net/qq_40672115/category_13052386.html。