# online_grpo / grpo_train 数学笔记：归一化、梯度累积与零优势剪枝

本文档解释 `cs336_alignment/online_grpo.py` 与 `cs336_alignment/grpo_train.py` 中几个容易出错的地方，所有符号都在此重新定义，读者不需要对照作业文档。核心结论：

1. `loss_normalization="sequence"` 与 `"constant"` 对应两个不同的数学目标，拆 microbatch 时的权重 $w_m$ 不同（分别是 $n_m/N$ 与 $1$）；
2. `advantage_normalizer="mean"`（MaxRL）必须写成 $(r-\mu)/(\mu+\varepsilon)$，否则全错组会出现 $0/0=\mathrm{NaN}$；
3. 优势为 $0$ 的序列可以安全剪掉，数学上梯度逐项相同，但归一化的分母必须按原 batch 处理。

---

## 1. 记号与问题设定

- $x$：一个 prompt，来自 prompt 分布 $\rho$，即 $x\sim\rho$。
- $\pi_\theta(\cdot\mid x)$：当前策略（自回归语言模型），参数为 $\theta$。一条完整回答记为 $y=(y_1,\dots,y_T)$，其中 $y_t\in\mathcal V$ 是第 $t$ 个 token，$\mathcal V$ 是词表，其概率分解为
  $$
  \pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t}),\qquad y_{<t}=(y_1,\dots,y_{t-1}).
  $$
- $G$：group size，即每个 prompt 采样的回答条数，$j\in\{1,\dots,G\}$ 是组内编号。
- $B$：每个训练 batch 的 prompt 数，$i\in\{1,\dots,B\}$ 是 prompt 编号；$N=B\cdot G$ 是整个 batch 的序列总数（rollout batch size）。
- $y^{(i,j)}$：第 $i$ 个 prompt $x^{(i)}$ 的第 $j$ 条采样回答，$\mathrm{len}_{ij}=\mathrm{len}(y^{(i,j)})$ 是它的回答 token 数。
- $r(y\mid x)\in\{0,1\}$（也可为稠密实数）：奖励函数；本作业是二值奖励（回答正确为 1，否则 0）。
- $\mu_i=\frac{1}{G}\sum_{j=1}^{G}r(y^{(i,j)}\mid x^{(i)})$：第 $i$ 组的平均奖励（对 $\eta(x^{(i)})$ 的 $G$ 样本估计，见下）。
- $\mathrm{std}_i=\sqrt{\frac{1}{G-1}\sum_{j=1}^{G}\big(r(y^{(i,j)}\mid x^{(i)})-\mu_i\big)^2}$：第 $i$ 组的样本标准差。
- $\eta(x)=\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(y\mid x)]$：当前策略在 prompt $x$ 上的期望奖励（期望正确率，也称难度函数）；$\mu_i\approx\eta(x^{(i)})$。
- $s_t^{(i,j)}=\nabla_\theta\log\pi_\theta\big(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)}\big)$：第 $t$ 个 token 的对数概率梯度（score），与 $\theta$ 同维的向量；一条序列的 score 为 $S^{(i,j)}=\sum_{t=1}^{\mathrm{len}_{ij}} s_t^{(i,j)}$。
- $A^{(i,j)}$：第 $(i,j)$ 条序列的**优势**（advantage），由 `compute_group_normalized_rewards` 计算：
  - `baseline="mean"`：$A^{(i,j)}=r(y^{(i,j)}\mid x^{(i)})-\mu_i$；
  - `baseline="none"`：$A^{(i,j)}=r(y^{(i,j)}\mid x^{(i)})$；
  - 再做 `advantage_normalizer`：`"none"` 不变；`"std"` 除以 $\mathrm{std}_i+\varepsilon$；`"mean"` 除以 $\mu_i+\varepsilon$。
  - $\varepsilon=\text{advantage\_eps}$（默认 $10^{-6}$）防止除零。
- $l_t^{(i,j)}=-A^{(i,j)}\log\pi_\theta\big(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)}\big)$：`compute_policy_gradient_loss` 返回的**逐 token 损失**（带负号，故最小化 $l$ 等价于最大化策略梯度目标）；对 mask 之外（padding、prompt 部分）的位置 $l_t=0$。记一条序列的 loss 为 $l^{(i,j)}=\sum_{t} l_t^{(i,j)}$。
- $L$：最大生成长度（本作业 512）。
- $Z$：常数归一化器（**与样本无关**的常数），本作业取 $Z=B\cdot G\cdot L=N\cdot L$。它在整个训练过程中固定。

---

## 2. 两种 loss 归一化对应的数学目标

### 2.1 策略梯度与逐 token 形式

策略梯度的 score-function 形式为（$b(x)$ 是任意不依赖 $y$ 的 baseline，因为 $\mathbb{E}_{y\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(y\mid x)]=0$）

$$
\nabla_\theta J(\theta)=\nabla_\theta\mathbb{E}_{x\sim\rho}\mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]
=\mathbb{E}_{x\sim\rho}\mathbb{E}_{y\sim\pi_\theta}\Big[\big(r(y\mid x)-b(x)\big)\sum_{t=1}^{\mathrm{len}(y)}\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})\Big].
$$

用 $B$ 个 prompt、每个 $G$ 条 rollout 做采样估计，并用常数 $Z$ 归一化，就得到梯度估计量

$$
\hat g=\frac{1}{Z}\sum_{i=1}^{B}\sum_{j=1}^{G}\sum_{t=1}^{\mathrm{len}_{ij}}A^{(i,j)}\,s_t^{(i,j)}.
\tag{G}
$$

在代码中最小化的对象是 $-\hat g$ 方向上的 loss（$A^{(i,j)}$ 对每个 token 系数相同）：

$$
\mathcal L=\frac{1}{Z}\sum_{i=1}^{B}\sum_{j=1}^{G}\sum_{t=1}^{\mathrm{len}_{ij}} l_t^{(i,j)},\qquad
l_t^{(i,j)}=-A^{(i,j)}\log\pi_\theta(y_t^{(i,j)}\mid x^{(i)},y_{<t}^{(i,j)}).
\tag{C}
$$

**这就是 `loss_normalization="constant"`（式 (C)）**：每个有效 token 的权重都是 $\frac{1}{Z}$，一条长度为 $\mathrm{len}_{ij}$ 的序列总权重是 $\frac{\mathrm{len}_{ij}}{Z}$——**长度越长，总权重越大**；$Z$ 是固定常数，不随实际采样长度变化。

另一种做法是 **`loss_normalization="sequence"`**：先在每条序列内部按它的有效 token 数取平均，再在 $N$ 条序列上取平均：

$$
\mathcal L_{\text{seq}}=\frac{1}{N}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{1}{\mathrm{len}_{ij}}\sum_{t=1}^{\mathrm{len}_{ij}} l_t^{(i,j)},\qquad N=B G.
\tag{S}
$$

在式 (S) 中，每个 token 的权重是 $\frac{1}{N\cdot \mathrm{len}_{ij}}$（短序列的 token 权重大，长序列被压小），而每条序列的总权重都是 $\frac{1}{N}$（与长度无关）。

### 2.2 二者的数学差别

- 式 (C) 与式 (G) 只差整体常数 $Z$：$\nabla_\theta\mathcal L= -\hat g$，所以常数归一化是（固定 $Z$ 下）期望策略梯度 $\nabla_\theta J$ 的**无偏**估计（若 baseline 里包含样本自身，会有 $O(1/G)$ 小偏差，随 $G\to\infty$ 消失）。$Z$ 只影响学习率尺度，不影响梯度方向/相对权重。
- 式 (S) 不是 $\nabla_\theta J$ 的无偏估计：它在每条序列上多除了 $\mathrm{len}_{ij}$，等价于在期望奖励目标里给序列权重乘了 $1/\mathrm{len}$，会系统性压低长序列（即使它答对了）的每 token 梯度、偏好短回答；好处是每条序列的总贡献被归一化，损失/梯度尺度不随实际生成长度漂移，训练更稳定，也能抑制长度膨胀和冗长重复的 rollout 主导梯度。这一取舍在 `res/simple_answer.md` 的 `think_about_length_normalization` 中有更详细讨论。
- 当所有序列长度都等于 $L$ 时，$\mathcal L_{\text{seq}} = \frac{1}{N\cdot L}\sum l = \mathcal L$（取 $Z=N L$），两者完全一致；差异只在长度不一致时出现。

---

## 3. 梯度累积：每个 microbatch 应该乘什么权重？

### 3.1 需要满足的等式

设把整个 batch 的 $N$ 条序列切成 $k$ 个 microbatch（$k=\text{gradient\_accumulation\_steps}$），第 $m$ 个 microbatch 含 $n_m$ 条序列，$\sum_{m=1}^{k} n_m = N$（例如测试中 $N=4$，$k=2$，每个 $n_m=2$）。

`aggregate_loss_across_microbatch(loss_mb, mask_mb, ...)` 在**单个 microbatch** 上返回的是：

- `loss_normalization="sequence"`：
  $$
  L_m^{\text{seq}}=\frac{1}{n_m}\sum_{(i,j)\in m}\frac{1}{\mathrm{len}_{ij}}\sum_t l_t^{(i,j)}
  $$
  注意分母是 $n_m$，不是 $N$——因为函数看不到其他 microbatch。
- `loss_normalization="constant"`：
  $$
  L_m^{\text{const}}=\frac{1}{Z}\sum_{(i,j)\in m}\sum_t l_t^{(i,j)}
  $$
  注意 $Z$ 是调用方传入的固定常数，分母与当前 microbatch 无关。

为了让 $k$ 次 `loss.backward()` 累积出来的总梯度等价于整个 batch 一次算出的梯度，必须让每块的 loss 乘以权重 $w_m$ 后求和恰好等于整 batch 的目标：

$$
\mathcal L_{\text{total}}=\sum_{m=1}^{k} w_m\,L_m ,\qquad
\nabla_\theta\mathcal L_{\text{total}}=\sum_{m=1}^{k} w_m\nabla_\theta L_m .
$$

分别解出 $w_m$：

- **sequence**：目标是 $\frac{1}{N}\sum_{all}(\cdots)$，而 $L_m^{\text{seq}}$ 自带 $\frac{1}{n_m}$，因此
  $$
  w_m^{\text{seq}}=\frac{n_m}{N},
  $$
  检查：$\sum_m \frac{n_m}{N}\cdot \frac{1}{n_m}\sum_{\in m}(\cdots)=\frac{1}{N}\sum_{all}(\cdots)$。
- **constant**：目标是 $\frac{1}{Z}\sum_{all}l$，而 $L_m^{\text{const}}$ 已经是 $\frac{1}{Z}\sum_{\in m}l$，因此
  $$
  w_m^{\text{const}}=1 .
  $$
  检查：$\sum_m 1\cdot \frac{1}{Z}\sum_{\in m}l=\frac{1}{Z}\sum_{all}l$。

即：

| `loss_normalization` | aggregate 返回 | 正确的 microbatch 权重 $w_m$ |
|---|---|---|
| `"sequence"` | 微批内序列平均（分母 $n_m$） | $\dfrac{n_m}{N}$ |
| `"constant"` | 微批内 token 求和除以固定 $Z$ | $1$（直接相加） |

### 3.2 原代码的 bug：对 `constant` 也乘了 $n_m/N$

原代码在循环里无条件写：

```python
loss = aggregate_loss_across_microbatch(..., loss_normalization, normalization_constant)
loss = loss * (len(input_ids_microbatch) / batch_size)   # 问题在这里
```

这一行只有 `sequence` 分支需要。在 `constant` 分支下它让总 loss 变成

$$
\mathcal L_{\text{bug}}=\sum_{m=1}^{k}\frac{n_m}{N}L_m^{\text{const}}
=\frac{1}{Z}\sum_{(i,j)}\frac{n_{m(i,j)}}{N}\sum_t l_t^{(i,j)},
$$

其中 $m(i,j)$ 表示序列 $(i,j)$ 所在的 microbatch。等分时 $n_m/N=1/k$，于是

$$
\mathcal L_{\text{bug}}=\frac{1}{k}\mathcal L,\qquad
\nabla_\theta\mathcal L_{\text{bug}}=\frac{1}{k}\nabla_\theta\mathcal L .
$$

在测试里 $N=4$、$k=2$、$Z=32$，所以：

- 返回的 `loss` 恰好是正确值的 $\tfrac12$；
- 参数梯度也是正确值的 $\tfrac12$，`SGD(lr=1e-3)` 走一步后每个参数与参考快照（`tests/_snapshots/*.npz` 里存了正确 `loss` 与 `param.*`，容差 rtol=1e-4、atol=1e-6）都差一半的更新量 → 所有 `constant` 变体快照不匹配；
- 若微批不等分，不同 microbatch 里的序列会得到不同的 $n_m/N$ 权重，梯度还会额外被扭曲；
- 这个 bug **只在 $k>1$ 时出现**：$k=1$ 时 $n_1=N$、$n_1/N=1$，恰好正确，所以很容易被“单步测试”掩盖；实际上它等价于把学习率悄悄除以 $k$，$k$ 越大越严重。

正确写法是分支处理：

```python
if loss_normalization == "sequence":
    loss = loss * (len(input_ids_microbatch) / orig_batch_size)
# constant：不再乘任何权重，直接累加
```

注意：不要再额外除以 $k$。$w_m$ 已经把“整个 batch 目标”与“单块目标”的比例吸收掉了；如果框架里习惯对累积 loss 再除以 `gradient_accumulation_steps`，那对 `constant` 和 `sequence`（其中 $w_m^{seq}=n_m/N\approx 1/k$）都会造成重复缩放。

---

## 4. `advantage_normalizer="mean"`（MaxRL）为什么必须加 $\varepsilon$

MaxRL 的优势定义为

$$
A^{(i,j)}=\frac{r(y^{(i,j)}\mid x^{(i)})-\mu_i}{\mu_i+\varepsilon},
$$

其中 $\mu_i=\frac{1}{G}\sum_{j}r(y^{(i,j)}\mid x^{(i)})$ 是第 $i$ 组的平均奖励（对期望正确率 $\eta(x^{(i)})$ 的估计），$\varepsilon=\text{advantage\_eps}$。

### 4.1 数学意义

从期望上（$G\to\infty$，$\mu_i\to\eta(x^{(i)})$），有

$$
\mathbb{E}_{y\sim\pi_\theta}\Big[\frac{r(y\mid x)-\eta(x)}{\eta(x)}\,\nabla_\theta\log\pi_\theta(y\mid x)\Big]
=\frac{1}{\eta(x)}\nabla_\theta\mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]
=\frac{1}{\eta(x)}\nabla_\theta\eta(x),
$$

即等价于对 prompt 按 $w(x)=\frac{1}{\eta(x)}$ 重加权：期望正确率越低（越难）的 prompt 权重越高；相对地，`none`（Dr. GRPO）对应 $w=1$，`std`（GRPO）对应 $w(x)=\frac{1}{\sqrt{\eta(x)(1-\eta(x))}}$。

### 4.2 不加 $\varepsilon$ 会发生什么

二值奖励下，一个组可能**全部答错**：此时所有 $r=0$，于是 $\mu_i=0$。

- `baseline="mean"` 时分子 $r-\mu_i=0-0=0$；如果写 `rewards / miu`，就是 $0/0$，在 PyTorch 里等于 `NaN`；
- `NaN` 会写进逐 token loss，经过 `loss.backward()` 进入所有参数梯度，再经 `optimizer.step()` 把模型权重污染成 `NaN`，整步训练报废；
- 训练初期 GSM8K 奖励接近 0 时“全错组”非常常见，所以这不是极端边角情况，而是必然会遇到的情况。

加上 $\varepsilon$ 后：
- 全错组：$\frac{0-0}{0+\varepsilon}=0$，优势为 0，不会产生 NaN，也不会产生梯度（全错时本来就没有可用信号），与“该组所有序列被剪枝”的结果一致；
- 全对组（$r\equiv 1,\mu_i=1$）：分子 $r-\mu=0$，结果也是 0；
- 混合组（部分对部分错）：$\mu_i>0$，$(r-\mu_i)/(\mu_i+\varepsilon)$ 有界，正确样本为正、错误样本为负。

这与 `std` 分支的 $A=(r-\mu_i)/(\mathrm{std}_i+\varepsilon)$ 形式上完全对称：那里 $\mathrm{std}_i=0$（组内奖励全相同）时也靠 $\varepsilon$ 让 $0/\varepsilon=0$ 而不出现 $0/0$。因此题目要求“与 `std` 一样，给归一化器加上 `advantage_eps`”。

> 备注：数值上若 $\mu_i$ 非零，加与不加 $\varepsilon$ 只差 $O(10^{-6})$，在小容差快照里可能“侥幸”通过；但一旦遇到 $\mu_i=0$ 就会直接 NaN，属于必须修的边界错误。

---

## 5. 零优势序列剪枝的数学等价性

### 5.1 哪些序列优势为 0

- `baseline="mean"`：$A^{(i,j)}=r^{(i,j)}-\mu_i$。若第 $i$ 组内所有回答奖励相同（全对：$r\equiv 1,\mu_i=1$；或全错：$r\equiv 0,\mu_i=0$），则该组所有 $G$ 条序列 $A^{(i,j)}=0$。
- `baseline="none"`（RFT）：$A^{(i,j)}=r^{(i,j)}$；所有答错的回答 $A=0$。
- 更一般地，某些归一化后恰好为 0 的优势也同理。

### 5.2 为什么可以直接剪掉

参数梯度（式 (G)）是每条序列贡献的累加：

$$
\nabla_\theta\Big(\frac{1}{Z}\sum_{(i,j)}\sum_t l_t^{(i,j)}\Big)
=-\frac{1}{Z}\sum_{(i,j)}A^{(i,j)}\sum_t s_t^{(i,j)} .
$$

若某条序列 $(i,j)$ 满足 $A^{(i,j)}=0$，则
$$
A^{(i,j)}\sum_t s_t^{(i,j)}=0,\qquad l_t^{(i,j)}=-A^{(i,j)}\log\pi_\theta(\cdot)=0\ \ \forall t .
$$
它对 loss 和梯度中每一项的贡献**恒等于 0**，与模型参数、序列长度都无关。因此从 batch 里移除这些序列，总 loss 与总梯度**逐位不变**——不是近似，而是精确相等（即使它们被送进模型，前向算出的 logprob 也不会影响结果）。

### 5.3 剪枝后必须注意的两件事

**(1) 归一化的分母不能跟着变**

- `constant`：分母是固定常数 $Z$，剪枝不改变 $Z$，把为 0 的 token 项从求和里去掉，结果精确不变，所以直接 `sum / Z`，不需要任何补偿。
- `sequence`：`aggregate` 的分母是“当前 microbatch 的序列数”，剪枝后若不补偿，会把平均值错误地除以保留的序列数 $M<N$，等价于放大梯度。正确做法是：**用剪枝前的原始序列数 $N_{\text{orig}}$ 做权重**，
  $$
  \mathcal L_{\text{seq}}
  =\frac{1}{N_{\text{orig}}}\sum_{(i,j)\text{ kept}}\frac{1}{\mathrm{len}_{ij}}\sum_t l_t^{(i,j)}
  =\frac{1}{N_{\text{orig}}}\sum_{(i,j)\text{ all}}\frac{1}{\mathrm{len}_{ij}}\sum_t l_t^{(i,j)},
  $$
  第二步成立是因为被剪掉的序列每项 $l_t=0$。实现上即保存 `orig_batch_size = len(input_ids)`（剪枝前），每个 microbatch 仍乘 `len(mb)/orig_batch_size`：`aggregate` 除以 $n_m$ 后乘 $n_m/N_{\text{orig}}$ 得 $\frac{1}{N_{\text{orig}}}$，正好还原。

**(2) 梯度累积步数与 microbatch 大小**

- 保持 `microbatch_size = orig_batch_size // gradient_accumulation_steps` 不变；
- 剪掉 $N-M$ 条序列后，循环切出来的 microbatch 个数自动变少（相当于文档说的“把累积步数按比例减小”）；
- 不要因为步数变少就再乘/除任何比例：`constant` 下每块贡献 $\frac{1}{Z}\sum_{\in m}l$，`sequence` 下每块贡献 $\frac{n_m}{N_{\text{orig}}}$ 倍的块内序列平均，二者累加都精确等于整 batch 目标；
- `old_log_probs`（若使用）也要用同一个 `keep_mask` 按行裁剪，保持与 `input_ids` 对齐。

**(3) 极端情况**：如果所有序列优势都为 0（例如整批全错），剪枝后剩 0 条序列，循环不执行，不产生任何 backward；返回 `loss=0`（tensor 标量），`optimizer.step()` 时参数梯度为 `None`，不会更新参数，也不会报错。

### 5.4 为什么要剪（效率而非数值）

被剪序列的梯度为 0，却仍然要过一遍前向/反向计算。RFT（`baseline="none", advantage_normalizer="none"`）会剪掉约全部错误回答，题面数据中 4 条里有 2 条优势为 0（`responses = ["world", "test", "a test", "another test"]`，奖励 `[1, 0, 0.5, 0]`，剪掉第 2、4 条），相当于前向计算量直接减半；早期训练绝大多数回答都错时收益更大。数值上，剪枝后的 `loss` 和参数快照必须与非剪枝版本完全相同，这也是检验剪枝是否写对（分母、缩放、`old_log_probs` 对齐）的最直接标准。

---

## 6. 对照检查清单

`tests/test_grpo.py` 的 `_train_step_snapshot` 只比较两样东西：返回的 `loss` 与 `optimizer.step()` 后所有 `param`（rtol=1e-4，atol=1e-6）。据此可以快速定位问题：

1. 若只有 `constant` 变体（`grpo_constant`/`dr_grpo`/`rft`/`maxrl`）的 loss 恰为参考值的 $1/k$、参数更新量也是 $1/k$：错误地在 `constant` 分支乘了 `len(mb)/batch_size`。
2. 若 `maxrl` 出现 `NaN`：`mean` 归一化少了 `advantage_eps`。
3. 若剪枝后 `rft` 的 loss/梯度相对未剪枝偏大 $N/M$ 倍：`sequence` 归一化用了保留序列数而不是 $N_{\text{orig}}$ 做分母（正确实现下应与未剪枝完全一致）。
4. 若 `rft` 的 loss 与未剪枝一致但参数不一致：检查是否把 `old_log_probs`、`labels`、`response_mask` 与 `rewards` 用同一个 `keep_mask` 裁剪，或 microbatch 大小被重新计算。
5. `standard_on_policy`（`sequence`、`mean`+`std`）在原代码下就能通过，因为那条路径的 $w_m=n_m/N$ 本来就是对的；这也说明 bug 只在常数归一化 + 梯度累积时暴露。
