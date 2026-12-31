# Assignment 2: Systems

## 任务概述

围绕大模型训练系统的性能分析与并行优化：

1. **性能分析**：理解单机训练的计算/内存瓶颈，使用 profiler（Nsight Systems 等）分析模型运行。
2. **注意力优化**：使用 Triton 实现 FlashAttention（前向与反向），并与普通注意力做基准对比。
3. **分布式数据并行**：实现朴素 DDP（all-reduce 梯度）、通信与计算重叠的 DDP 等。
4. **优化器状态分片**：实现 Optimizer State Sharding。
5. **FSDP**：实现参数分片、all-gather 与 reduce-scatter 的完全分片数据并行。

## 完成的内容

- `cs336_systems/` 下的 FlashAttention（Triton）、朴素 DDP、重叠 DDP、优化器分片、FSDP 等实现均已完成，并通过原仓库测试（见 `../res/` 截图）。
- 编写了完整的 benchmark 脚本，覆盖单节点、模型、注意力/FlashAttention、DDP、优化器分片等场景。
- 保留了一次性能分析的结果：`result.nsys-rep`、`result.sqlite`（Nsight Systems 报告）与 `memory_profile.pickle`（内存分析结果）。

## 代码结构

```
cs336-basics/
└── cs336_basics/              # 作业2依赖的 Assignment 1 模型/优化器等基础代码
cs336_systems/
├── config.py                  # 模型与实验配置
├── flash_attn.py              # Triton FlashAttention 实现
├── benchmark_single_node.py   # 单节点训练基准
├── benchmark_model.py         # 模型前向/反向性能基准
├── benchmark_attn.py          # 注意力实现对比基准
├── benchmark_flash.py         # FlashAttention 性能基准
├── naive_ddp.py               # 朴素 DDP（all-reduce）
├── minimal_ddp_flat.py        # 扁平参数的最小 DDP 实现
├── ddp_overlap_individual.py  # 通信与计算重叠的 DDP
├── benchmark_ddp.py           # DDP 性能基准
├── optimizer_sharding.py      # 优化器状态分片
├── benchmark_optimizer_sharding.py # 分片优化器基准
└── fsdp.py                    # 完全分片数据并行（FSDP）
tests/                         # 原仓库测试代码与 fixtures
result.nsys-rep                # Nsight Systems 性能分析报告
result.sqlite                  # 性能分析数据库
memory_profile.pickle          # 内存分析结果
```

## 简要总结

本作业的核心是理解训练系统的时间花在哪里、显存被谁占用，以及如何通过算子实现（FlashAttention）和并行策略（DDP / FSDP）降低开销。通过基准测试可以直观看到通信与计算重叠、参数/优化器状态分片带来的收益与额外通信开销之间的权衡。

本次实验是infra方向的入门实验，如果要从事或了解这方向的话，推荐学习，否则不推荐完成。我完成的时候倍感痛苦，偏底层的内容还是很难理解的