# 实验记录: lr_sweep_0.0003

> 生成时间: 2026-06-25 18:44:15
> 模型规模估算: 22.70M

---

## 实验概览

| 字段 | 值 |
|------|-----|
| **实验名称** | lr_sweep_0.0003 |
| **时间戳** | 2026-06-25 18:44:15 |
| **设备** | cuda:0 |
| **数据类型** | bfloat16 |
| **备注** | 运行完成 |

---
## 数据配置 (DataConfig)
| 参数 | 值 |
|------|-----|
| `train_path` | `model/tinystories_train.uint16.bin` |
| `valid_path` | `model/tinystories_valid.uint16.bin` |
| `batch_size` | 128 |
| `context_length` | 256 |
## 模型配置 (ModelConfig)
| 参数 | 值 |
|------|-----|
| `vocab_size` | 10,000 |
| `context_length` | 256 |
| `num_layers` | 4 |
| `d_model` | 512 |
| `num_heads` | 16 |
| `d_ff` | 1,344 |
| `theta` | 10000.0 |
## 优化器配置 (OptimConfig)
| 参数 | 值 |
|------|-----|
| `weight_decay` | 0.1 |
| `beta1` | 0.9 |
| `beta2` | 0.999 |
| `eps` | 1.00e-08 |
| `max_learning_rate` | 3.00e-04 |
| `min_learning_rate` | 3.00e-05 |
| `warmup_iters` | 60 |
| `cosine_cycle_iters` | 3,000 |
## 训练配置 (TrainConfig)
| 参数 | 值 |
|------|-----|
| `output_dir` | `checkpoints` |
| `max_iteration` | 3,000 |
| `valid_iteration` | 20 |
| `max_l2_norm` | 1.0 |
| `log_interval` | 100 |
| `train_interval` | 100 |
| `valid_interval` | 50 |
| `torch_dtype` | `bfloat16` |
## Wandb 配置 (WandbConfig)
| 参数 | 值 |
|------|-----|
| `project` | `cs336_assignment1_lr2` |
| `name` | `lr=3e-04` |
## 实验结果
| 指标 | 值 |
|------|-----|
| best_valid_loss | 2.0469 |
| 最终训练损失 | 2.1094 |
| 总 Wall Time (s) | 800.0989 |

---

*本日志由 experiment_logger.py 自动生成*
