# Assignment 3: Scaling

## 任务概述

作业围绕缩放定律（Scaling Laws）展开：通过给定算力预算下不同模型规模/数据量的训练结果，拟合 IsoFLOPs 曲线，求出计算最优的模型参数量 $N_{opt}$ 与训练 token 数 $D_{opt}$，并预测更大算力预算（如 $10^{23}$、$10^{24}$ FLOPs）下的最优规模，与 Chinchilla 结论进行对比。

## 完成的内容

> 说明：作业文档中涉及的部分 API、实验环境和算力资源未开放，因此本作业**只完成了基础部分**——基于已有 IsoFLOPs 曲线数据的拟合与预测，没有完成全部扩展实验。

- 实现了 `chinchilla_isoflops.py`：
  - 读取 `data/isoflops_curves.json`，对每个 compute budget 选出损失最小的 run；
  - 计算对应的最优参数量 $N_{opt}$ 与数据量 $D_{opt} = C / (6N)$；
  - 在双对数坐标下对 $N_{opt}(C)$、$D_{opt}(C)$ 做幂律拟合；
  - 预测 $C=10^{23}$ 与 $C=10^{24}$ 时计算最优的参数量与 token 数；
  - 绘制并保存 $N_{opt}$ 与 $D_{opt}$ 随算力变化的曲线。
- 结果保存在 `data/` 下：
  - `n_opt_vs_compute.png`：计算最优模型规模随算力变化及幂律拟合；
  - `d_opt_vs_compute.png`：计算最优数据量随算力变化及幂律拟合；
  - `isoflops_curves.json`：原始 IsoFLOPs 实验数据。

## 代码结构

```
cs336_scaling/
└── MyCode/
    └── chinchilla_isoflops.py   # IsoFLOPs 曲线拟合与算力最优规模预测
data/
├── isoflops_curves.json         # 实验数据（各算力预算下不同规模的 loss）
├── n_opt_vs_compute.png         # N_opt(C) 拟合图
└── d_opt_vs_compute.png         # D_opt(C) 拟合图
```

## 简要总结

本作业偏理论与拟合：用有限预算下的 IsoFLOPs 结果外推更大算力的最优配置，核心是选出每个算力点的最优 run 并对幂律关系做线性回归。由于环境与 API 限制，只完成了这部分基础内容；其余依赖大规模实验的部分未开展。

没什么好推荐的，别写，浪费时间