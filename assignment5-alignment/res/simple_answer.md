# 4.1 baseline_calcs：计算策略梯度估计量的方差（5 分）

设 $\pi_\theta$ 定义了二值动作空间 $\mathcal{A} = \{0, 1\}$ 上的策略，且 $\pi_\theta(A=1) = p = \sigma(\theta)$，其中 $\sigma$ 表示 sigmoid 函数 $\sigma(\theta) = \frac{1}{1+e^{-\theta}}$。我们的二值奖励函数对动作 $A = 1$ 给予奖励 1，否则给予 0，即 $r(A) = \mathbf{1}\{A = 1\}$。


记 $p=\sigma(\theta)$，则 $\nabla_\theta p=p(1-p)$，且

- $A=1$：$\nabla_\theta\log\pi_\theta(1)=\dfrac{p(1-p)}{p}=1-p$
- $A=0$：$\nabla_\theta\log\pi_\theta(0)=\dfrac{-p(1-p)}{1-p}=-p$

## (a) 无基线
设策略梯度估计量由下式给出：

$$
\frac{1}{n}\sum_{i=1}^{n} r(A_i)\nabla_\theta \log \pi_\theta(A_i) \tag{18}
$$

其中 $A_i \overset{\text{iid}}{\sim} \pi_\theta$，共 $n$ 个样本。该估计量的方差是多少？

$Z=r(A)\nabla_\theta\log\pi_\theta(A)$。$A=1$ 时 $Z=1-p$，$A=0$ 时 $Z=0$。

$$\mathbb{E}[Z]=p(1-p),\qquad \mathbb{E}[Z^2]=p(1-p)^2$$

$$\operatorname{Var}(Z)=p(1-p)^2-p^2(1-p)^2=p(1-p)^3$$

样本均值的方差：

$$\boxed{\operatorname{Var}(\hat g)=\frac{p(1-p)^3}{n}}$$

## (b) 带基线 $b$
设经过基线调整的策略梯度估计量由下式给出：

$$
\frac{1}{n}\sum_{i=1}^{n}(r(A_i) - b)\nabla_\theta \log \pi_\theta(A_i) \tag{19}
$$

其中 $A_i \overset{\text{iid}}{\sim} \pi_\theta$，共 $n$ 个样本。该估计量的方差是多少？

$Z_b=(r(A)-b)\nabla_\theta\log\pi_\theta(A)$。$A=1$ 时 $Z_b=(1-b)(1-p)$，$A=0$ 时 $Z_b=bp$。

$$\mathbb{E}[Z_b]=p(1-b)(1-p)+(1-p)bp=p(1-p)$$

$$\mathbb{E}[Z_b^2]=p(1-b)^2(1-p)^2+(1-p)b^2p^2$$

$$\operatorname{Var}(Z_b)=\mathbb{E}[Z_b^2]-\mathbb{E}[Z_b]^2=p(1-p)\big((1-p)-b\big)^2$$

$$\boxed{\operatorname{Var}(\hat g_b)=\frac{p(1-p)\big((1-p)-b\big)^2}{n}}$$

讨论：期望不变（与 (a) 相同），方差随 $b$ 变化，在 $b=1-p$ 时取最小值 0（此时单样本估计量恒等于真实梯度）。

## (c) 总体均值基线 $b=p$
如果我们代入“总体均值”基线 $b = p$，得到的方差是多少？把这个方差与未调整的策略梯度估计量的方差作比较：它总是更低、总是更高，还是依 $p$ 而定？

代入得

$$\boxed{\operatorname{Var}(\hat g_{b=p})=\frac{p(1-p)(1-2p)^2}{n}}$$

与 (a) 比较，比值

$$\frac{\operatorname{Var}(\hat g_{b=p})}{\operatorname{Var}(\hat g)}=\left(\frac{1-2p}{1-p}\right)^2$$

**依 $p$ 而定**：当 $p<2/3$ 时更低，$p=2/3$ 时相等，$p>2/3$ 时更高。原因是方差关于 $b$ 是二次型，最小值在 $b=1-p$ 而非 $b=p$；$p$ 越大，二者偏离越远。

# 5.1 Dr. GRPO — think_about_length_normalization：思考长度归一化（1 分）

两种做法的区别可以写成同一估计量的两种加权方式（$A_{ij}=r(y^{(i,j)})-b_i$ 为优势）：

- **按序列长度归一化（GRPO）**：$\hat g_L=\frac{1}{B}\sum_i\frac{1}{G}\sum_j\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_t A_{ij}\nabla_\theta\log\pi_\theta(y_t^{(i,j)})$，即每条序列内部对 token 取平均，序列中每个 token 的梯度权重是 $\frac{1}{\mathrm{len}}$。
- **常数归一化（Dr. GRPO）**：$\hat g_C=\frac{1}{Z}\sum_i\sum_j\sum_t A_{ij}\nabla_\theta\log\pi_\theta(y_t^{(i,j)})$，$Z=BGL$，即每个 token 的权重都相同，一条序列的总权重随其长度线性增长。

当所有生成长度都等于 $L$ 时两者只差尺度、完全等价；差异只在长度不一致时出现。

**按长度归一化**：它把每条序列的“总贡献”归一化到与长度无关，因此短序列的每个 token 获得更大权重（长度为 50 的序列每 token 的权重是长度为 500 的 10 倍）。优点是：
- 损失/梯度尺度不随 batch 内实际生成长度剧烈变化，训练更稳定，不同步之间可比；
- 长序列不再因为 token 多而主导梯度，能缓解“长而重复/错误的 rollout 占满梯度”的问题，减少长度导致的方差，也抑制长度膨胀（长度爆炸）。

缺点是它**有偏**：真实策略梯度中每条序列的贡献是 $A_{ij}\sum_t\nabla\log\pi$（随长度累加），除以 $\mathrm{len}$ 相当于在目标中给长序列乘了一个 $1/\mathrm{len}$ 的权重，不再是 $\nabla_\theta J_\theta$ 的无偏估计。于是它会隐含地偏好短回答——长的、正确的推理反而每个 token 被压低权重，可能导致模型倾向输出更短更浅的答案（长度坍缩），在必须靠长链推理才能做对的困难数学题上尤其不利。

**常数归一化**：每个 token 权重相同，对 $\nabla J_\theta$ 只差一个常数因子（$Z$ 固定为 $BGL$），无长度相关的偏差，不会惩罚长回答，适合需要长推理的任务。缺点是：
- 每步的实际梯度尺度依赖 batch 的实际长度（序列越短、实际 token 数越少，总梯度越小），长度分布变化会带来额外的方差；
- 长序列天然贡献更多梯度，容易导致长度膨胀（模型发现“写更长”就能获得更大/更易优化的梯度），也容易被冗长重复的 rollout 支配。

**哪种更合适**：长度差异大且存在大量长而无效的 rollout（如训练初期模型输出循环、啰嗦）时，长度归一化更稳、能控长度；任务中正确率与长度强相关（难题需要长 CoT）或希望无偏地最大化期望奖励时，常数归一化更好。原 GRPO 论文的 length bias 和 Dr. GRPO 的消融正是围绕这一权衡展开的。

# 5.2 拒绝微调 — think_about_rft：思考 RFT（2 分）

记 $s(y\mid x)=\nabla_\theta\log\pi_\theta(y\mid x)$ 为整条回答的对数概率梯度（即各 token 的梯度之和），$\eta(x)=\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(y\mid x)]$ 为策略在 $x$ 上的（期望）正确率，$r_j=r(y^{(j)}\mid x)$，$\mu=\frac{1}{G}\sum_j r_j$。由 score function 恒等式 $\mathbb{E}_\pi[s]=0$ 与 $\nabla_\theta\eta(x)=\mathbb{E}_\pi[r\,s]$，并且对任意独立于 $y$ 的 $b(x)$ 有 $\mathbb{E}_\pi[(r-b(x))s]=\nabla_\theta\eta(x)$。以下按 prompt $x$ 条件求期望。

## 期望：不相同，相差 $(G-1)/G$

**RFT**（式 35）：指示函数与采样分布不参与求导，
$$\mathbb{E}[\hat g_{\mathrm{RFT}}\mid x]=\frac{1}{Z}\sum_{j=1}^G\mathbb{E}_\pi[r_j s_j]=\frac{G}{Z}\nabla_\theta\eta(x),$$
即对每个 prompt 是 $\frac{G}{Z}\nabla_\theta\eta(x)$，整体是 $\frac{G}{Z}\nabla_\theta J_\theta$，**无偏**（$Z=G$ 时精确等于 $\nabla J_\theta$）。

**Dr. GRPO**（式 36，注意 $\mu$ 包含 $s_j$ 对应的 $r_j$ 自身）：
$$\mathbb{E}[(r_j-\mu)s_j]=\mathbb{E}[r_js_j]-\frac{1}{G}\mathbb{E}[r_js_j]-\frac{1}{G}\sum_{k\neq j}\mathbb{E}[r_k]\underbrace{\mathbb{E}[s_j]}_{=0}=\left(1-\frac{1}{G}\right)\nabla_\theta\eta(x).$$
对 $j$ 求和再除以 $Z$，得 $\mathbb{E}[\hat g_{\mathrm{Dr}}\mid x]=\frac{G-1}{Z}\nabla_\theta\eta(x)$。

因此两者期望**不等**：RFT 是 $\frac{G}{Z}\nabla\eta$，Dr. GRPO 是 $\frac{G-1}{G}$ 倍的 RFT，即 Dr. GRPO 在有限 $G$ 下有一个 $O(1/G)$ 的向下偏差，$G\to\infty$ 时趋于一致。偏差来源正是 baseline $\mu$ 用了与样本自身相关的组均值；若改用 leave-one-out 基线 $\mu_{-j}$，该项期望就精确等于 $\nabla\eta$。

## 方差：Dr. GRPO 通常更低

- **RFT** 的梯度项是 $r_js_j$。组内全对时它仍产生 $\sum_j s_j$ 这样的非零随机梯度（虽然此时"全是正确样本"已无区分度），因此在容易 prompt（$\eta$ 接近 1）上持续带来较大方差；而且它只对正确样本做"正强化"，完全忽略错误样本，只利用了正例信号。
- **Dr. GRPO** 减去了组均值，相当于引入了一个几乎无偏的控制变量。特别地，当一组内奖励全相同（全对或全错）时优势恒为 $0$，整组不产生任何梯度（全错时 RFT 也为 0，但全对时 RFT 不为 0）；在混合组里它既推高正确回答又压低错误回答，即把失败样本也当作负信号利用。因此通常期望更低方差、更高样本效率。$G=1$ 时 Dr. GRPO 恒为 0，方差最小但期望也是 0（是纯偏差，退化）。

## 直观上何时更偏好谁

- **偏好 RFT**：奖励非常稀疏、模型几乎不会成功的早期阶段——此时错误样本的组均值 $\mu\approx 0$，其优势 $r_j-\mu\approx 0$，Dr. GRPO 与 RFT 的实际信号几乎相同；此外当验证器可能有假阴性（把正确解判错）时，RFT 不会因"负优势"把可能正确的回答压下去，更新全是非负的模仿学习，更简单、更稳；也可视为"筛掉错误样本后的 SFT"。
- **偏好 Dr. GRPO**：奖励可靠、组内出现混合结果（有对有错）时，它利用对比信号、方差更低、收敛更快，且会自动跳过全对（已学会）和全错（无信号）的 prompt，把梯度用在有提升空间的样本上，是数学 RLVR 中更强的基线。
- 注意 RFT 在同策略条件下确实（差一个常数因子）是真实期望奖励的策略梯度，因此并非"不是策略梯度"；一旦复用旧 rollout（离策略）或错误样本仍被更新，这一等价性才被破坏。

# 5.3 MaxRL — derive_difficulty_reweightings：推导不同优势归一化器诱导的难度重加权（6 分）

先做统一推导。因为 $w(x,\mathrm{stopgrad}(\pi_\theta))$ 不通过 $\theta$ 求导，
$$\nabla_\theta J_{\theta,w}=\mathbb{E}_{x\sim\rho}\big[w(x)\,\nabla_\theta\eta(x)\big],\qquad \nabla_\theta\eta(x)=\mathbb{E}_{y\sim\pi_\theta}[(r(y\mid x)-\eta(x))\,\nabla_\theta\log\pi_\theta(y\mid x)].$$
另一方面，估计量在 $Z=G$ 时形如 $\frac{1}{G}\sum_{j=1}^G A_j s_j$，对 $x$ 条件求期望。令 $G\to\infty$ 时，组内统计量 $\mu,\mathrm{std}$ 分别依概率收敛到总体量 $\eta(x)$、$\sigma(x)=\sqrt{\eta(x)(1-\eta(x))}$（二元奖励的 Bernoulli 标准差；样本/总体标准差的差别只是 $O(1/G)$），且 $\frac{1}{G}\sum_j \to \mathbb{E}_\pi$，于是只需比较极限估计量与 $\mathbb{E}_\rho[w\nabla\eta]$。

## (a) Dr. GRPO：$w(x)=1$

$\mu\to\eta(x)$，故
$$\frac{1}{G}\sum_j(r_j-\mu)s_j\ \longrightarrow\ \mathbb{E}_\pi[(r-\eta(x))s]=\mathbb{E}_\pi[rs]-\eta(x)\underbrace{\mathbb{E}_\pi[s]}_{=0}=\nabla_\theta\eta(x).$$
于是极限梯度为 $\mathbb{E}_\rho[\nabla\eta]=\nabla J_\theta$，对应
$$\boxed{w(x)=1\qquad(\text{常数，即不重加权})}$$
即 Dr. GRPO 渐近地就是在优化标准的期望奖励 $\mathbb{E}_\rho[\eta(x)]$（有限 $G$ 误差 $O(1/G)$，见上题）。

## (b) GRPO（std 归一化）：$w(x)=\dfrac{1}{\sqrt{\eta(x)(1-\eta(x))}}$

$\mu\to\eta(x)$，$\mathrm{std}\to\sigma(x)=\sqrt{\eta(x)(1-\eta(x))}$，故极限梯度为
$$\mathbb{E}_\rho\left[\frac{1}{\sigma(x)}\mathbb{E}_\pi[(r-\eta(x))s]\right]=\mathbb{E}_\rho\left[\frac{1}{\sqrt{\eta(x)(1-\eta(x))}}\nabla_\theta\eta(x)\right],$$
对应
$$\boxed{w(x)=\frac{1}{\mathrm{std}_\pi(r\mid x)}=\frac{1}{\sqrt{\eta(x)(1-\eta(x))}}}$$
因为 $\sigma$ 在 $\eta=0.5$ 处最大，$1/\sigma$ 在 $\eta=0.5$ 处最小、在 $\eta\to0$ 或 $1$ 时变大，所以它**非单调地**偏向奖励方差小的极端难度 prompt（很容易或很难），相对压低中等难度 prompt 的权重。

## (c) MaxRL：$w(x)=\dfrac{1}{\eta(x)}$

$\mu\to\eta(x)$，故极限梯度为
$$\mathbb{E}_\rho\left[\frac{1}{\eta(x)}\mathbb{E}_\pi[(r-\eta(x))s]\right]=\mathbb{E}_\rho\left[\frac{1}{\eta(x)}\nabla_\theta\eta(x)\right],$$
对应
$$\boxed{w(x)=\frac{1}{\eta(x)}=\frac{1}{\mathbb{E}_{y\sim\pi_\theta}r(y\mid x)}}$$
$1/\eta$ 关于 $\eta$ 单调递减，所以它**对所有 prompt 按 1/期望正确率加权**：越难的 prompt（$\eta$ 越小）权重越大，越容易的 prompt 权重越小，正是"偏向难题"的难度重加权。注意 $\eta\to0$ 时 $1/\eta$ 发散，需要 $\mathrm{advantage\_eps}$ 之类的数值保护；当 $\eta$ 为 0（一组全错）时分子也为 0，实际贡献为 0。

# 5.3 MaxRL — think_about_advantage_normalization：思考优势归一化（2 分）

把上面的推导合起来看：三种做法本质上是在 $J_{\theta,w}=\mathbb{E}_\rho[w(x)\eta(x)]$ 中选了不同的 prompt 权重（$w$ 不参与求导），区别在于"把学习信号分配给哪类 prompt"以及有限样本下的方差/数值稳定性。

- **不归一化（Dr. GRPO，`none`）**：$w(x)=1$，目标就是标准的 $\mathbb{E}_\rho[\eta(x)]$，无偏、无难度扭曲；二元奖励下优势被限制在 $[-1,1]$，幅度有界、简单稳定；组内全对/全错时优势为 0、自动不更新。缺点：不同 prompt 的梯度尺度天然不同（奖励尺度不一，或 $\eta$ 接近 0/1 时有效信号天然变小），若奖励是稠密/尺度差异大的，有效学习率会不均匀；也没有刻意偏重难题或中等难度题。
- **按组标准差归一化（GRPO，`std`）**：$w=1/\sqrt{\eta(1-\eta)}$。它让各组的优势尺度大致归一（方差稳定、对奖励尺度不敏感、通常训练更稳）；但诱导的难度重加权**非单调**，偏向低方差（$\eta$ 很接近 0 或 1）的 prompt、压低 $\eta\approx0.5$ 的 prompt——即把中等难度、最"可改进"的问题边缘化，这是 Dr. GRPO 论文批评的 difficulty bias。有限 $G$ 下还有放大异常组的问题：例如 $G$ 条里只有 1 条正确，$\mathrm{std}\approx\sqrt{1/G}$，该正确样本的优势 $\approx\sqrt{G}$，比一般样本大得多，容易放大稀有成功的噪声；$\mathrm{std}\approx0$ 时靠 `advantage_eps` 避免除零（分子为 0 时为 0）。
- **按组均值归一化（MaxRL，`mean`）**：$w=1/\eta$。它把权重单调地压向难题，使"当前还做不对的 prompt"获得更大更新，与"提高成功率/最大化成功似然、接近 pass@k 式目标"的直觉一致，适合难题多、模型成功率低的数据分布。代价是 $\eta$ 很小时 $1/\eta$ 发散：极难 prompt 偶尔蒙对一条会得到约 $G$ 倍的优势，方差极大、可能不稳定；也几乎不再关注简单 prompt。$\mu\approx0$ 时实际优势仍为 0（全错组），数值上需加 `advantage_eps`。
- **特定情形下的优劣**：
  - 奖励是可靠二值、数据集难度分布正常时，`none`（Dr. GRPO）去掉 std bias 往往更稳且不慢，尤其配合常数归一化；
  - 奖励尺度在不同 prompt 间差异大（稠密奖励、噪声大、连续打分）时，`std` 的尺度归一化几乎是必需的；
  - 希望把有限梯度集中到"模型目前失败、但有可能学会"的难题上时，`mean`（MaxRL）立意最好，但要接受高方差与对 $\eta\to0$ 的敏感性；
  - 由于二元奖励下全对或全错组的优势在任何归一化器下都为 0，三者的实际差异主要体现在**混合结果组**里优势的幅度与方向：`std`、`mean` 都会放大稀有成功组的优势（分别是 $\sqrt{G}$ 与 $G$ 量级），`none` 始终有界。

# 6.2.1 重要性重加权 — derive_surrogate_objectives：推导成对重要性重加权的替代目标（2 分）

**记号**：$x\sim\rho$ 是 prompt；$y=(y_1,\dots,y_L)\sim\pi_0(\cdot\mid x)$ 是由旧（行为）策略 $\pi_0$ 采样的一条长度为 $L$ 的回答（题设假设所有回答等长且 $L$ 为偶数），$y_{<s}=(y_1,\dots,y_{s-1})$ 为前缀；$\pi_\theta$ 是当前待优化策略；$r(y\mid x)$ 是奖励；$L/2$ 是相邻 token 对的个数，$t=1,\dots,L/2$ 对应位置 $2t-1$ 与 $2t$。式 (55) 的估计量为

$$
\sum_{t=1}^{L/2}\underbrace{\frac{\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\,\pi_\theta(y_{2t}\mid x,y_{<2t})}{\pi_0(y_{2t-1}\mid x,y_{<2t-1})\,\pi_0(y_{2t}\mid x,y_{<2t})}}_{U_t(y)}r(y\mid x)\,\nabla_\theta\Big[\log\big(\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\,\pi_\theta(y_{2t}\mid x,y_{<2t})\big)\Big].
$$

**做法**：对每一对位置 $t$ 定义一个"成对替代策略" $\tilde\pi_t^{\text{pair}}$：**除第 $2t-1$、$2t$ 两个位置从当前策略 $\pi_\theta$ 采样外，其余所有位置都从旧策略 $\pi_0$ 采样**，即

$$
\tilde\pi_t^{\text{pair}}(y\mid x)=
\left(\prod_{s\notin\{2t-1,\,2t\}}\pi_0(y_s\mid x,y_{<s})\right)
\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\,\pi_\theta(y_{2t}\mid x,y_{<2t}).
$$

把 $y\sim\tilde\pi_t^{\text{pair}}(\cdot\mid x)$ 下的期望奖励用零样本重要性采样改写成 $y\sim\pi_0$ 下的期望：

$$
\mathbb{E}_{y\sim\tilde\pi_t^{\text{pair}}(\cdot\mid x)}[r(y\mid x)]
=\mathbb{E}_{y\sim\pi_0(\cdot\mid x)}\big[U_t(y)\,r(y\mid x)\big],
$$

因为 $\tilde\pi_t^{\text{pair}}/\pi_0$ 逐 token 展开后，除第 $2t-1,2t$ 位外所有因子都约掉，剩下的正是 $U_t(y)$。对其求梯度并用 $\nabla_\theta U_t=U_t\,\nabla_\theta\log(\pi_\theta(y_{2t-1})\pi_\theta(y_{2t}))$（$\pi_0$ 与 $\theta$ 无关）：

$$
\nabla_\theta\mathbb{E}_{y\sim\tilde\pi_t^{\text{pair}}}[r]
=\mathbb{E}_{y\sim\pi_0}\big[U_t(y)\,r(y\mid x)\,\nabla_\theta\log\big(\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\pi_\theta(y_{2t}\mid x,y_{<2t})\big)\big],
$$

对 $t$ 求和再对 $x\sim\rho$ 取期望，正好就是式 (55) 的期望。因此该估计量优化的是

$$
\boxed{\;
J_\theta^{\text{pair}}
=\mathbb{E}_{x\sim\rho}\left[\sum_{t=1}^{L/2}\mathbb{E}_{y\sim\tilde\pi_t^{\text{pair}}(\cdot\mid x)}\big[r(y\mid x)\big]\right],
\qquad
\tilde\pi_t^{\text{pair}}(y\mid x)=\left(\prod_{s\notin\{2t-1,2t\}}\pi_0(y_s\mid x,y_{<s})\right)\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})\,\pi_\theta(y_{2t}\mid x,y_{<2t})\;.
}
$$

**几点说明**：
- 它是 token 级替代目标（式 51：每次只替换 1 个位置）的自然推广——把"一次只把 1 个位置换成 $\pi_\theta$"改成"一次把相邻 2 个位置换成 $\pi_\theta$"；若推广为一次替换 $k$ 个连续位置，就得到 $\sum_m\mathbb{E}_{\tilde\pi_m^{(k)}}[r]$，$k=L$（不除任何东西）时就是精确的序列级重要性重加权。
- 由于假设所有回答长度相同为 $L$，才可以直接按固定位置 $1,\dots,L$ 求和；变长时需要改成按 token 数求和并处理边界（如奇数 $L$ 时最后一个位置单独成组）。
- 它仍然**有偏**：第 $2t-1$ 位之前的前缀 $y_{<2t-1}$ 和第 $2t$ 位之后的后缀 $y_{>2t}$ 仍是从 $\pi_0$ 采样的，而不是从 $\pi_\theta$ 采样；$r(y\mid x)$ 依赖整条链，因此"评估这两个位置如何影响后续"时用的还是陈旧策略的行为。$\pi_\theta$ 离 $\pi_0$ 越远偏差越大。成对重加权只用 2 个 token 的比值乘积 $U_t$，比精确序列级重加权（$L$ 项乘积，方差指数增长）方差小得多，但比 token 级（单 token 比值）方差略大。

# 6.3 GSPO — think_about_importance_reweighting：思考重要性重加权（2 分）

三种策略本质是在**偏差（离策略修正得准不准）** 与 **方差（重要性权重会不会爆炸）** 之间做不同取舍。记 $\pi_0$ 为产生 rollout 的旧策略，$\pi_\theta$ 为当前策略，$s_t=\log\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_0(y_t\mid x,y_{<t})}$ 为逐 token 对数比：

- **精确序列级重加权**（参照物，未列出但用于定位）：权重 $\prod_t e^{s_t}=e^{\sum_t s_t}$，对前缀和后缀的分布漂移做了完整修正，无偏；但权重是 $L$ 个比值的乘积，方差随长度指数增长，语言模型上基本不可用。
- **(a) 不重加权（naive）**：权重为 $1$，估计量是 $\mathbb{E}_{x\sim\rho}\mathbb{E}_{y\sim\pi_0}[r(y\mid x)\sum_t\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})]$。它等于在最大化 $\mathbb{E}_{\pi_0}[r(y\mid x)\log\pi_\theta(y\mid x)]$，即"用旧策略采样、按旧奖励给旧样本加权做交叉熵"，而不是当前策略的期望奖励；只有当 $\pi_\theta=\pi_0$ 时才等于 $\nabla J_\theta$。**偏差最高、方差最低**：没有比值乘积，梯度幅度有界（由 $A$ 与 $\log\pi_\theta$ 决定），非常稳定；但离策略步数一多（$\pi_\theta$ 偏离 $\pi_0$），样本分布与当前策略不匹配，更新方向会系统性偏离，甚至退化为"拒绝采样 SFT"、无法正确利用错误样本的负信号。
- **(b) PPO/GRPO 风格裁剪式 token 级重加权**：权重 $w_t=e^{s_t}$ 只含**单个 token** 的比值，梯度中每个 token 独立带自己的 $w_t$；裁剪把 $w_t$ 限在 $[1-\varepsilon,1+\varepsilon]$，超出且方向一致（$A>0$ 时 $w_t>1+\varepsilon$，$A<0$ 时 $w_t<1-\varepsilon$）的 token 梯度被置零。**偏差中等、方差中等偏低**：单 token 比值不会随长度指数增长，裁剪又砍掉了尾部大方差项，因此数值稳定；代价是双重的偏差——(i) 它优化的是式 (51) 的替代目标，每个 token 只修正了自己那一个位置的分布，前缀和后缀都按 $\pi_0$ 计，回答越长、$\pi_\theta$ 漂移越大，这一偏差越严重，同一序列里不同 token 的权重也彼此不一致；(ii) 裁剪本身引入偏差，使超过 $1\pm\varepsilon$ 后不再有梯度（相当于局部提前停止更新）。
- **(c) GSPO 风格裁剪式序列级重加权**：$s=\big(\prod_t e^{s_t}\big)^{1/L}=\exp\big(\frac{1}{L}\sum_t s_t\big)$，整个序列共享同一个权重 $s$，再裁剪到 $[1-\varepsilon,1+\varepsilon]$；梯度中自然带出 $\frac{1}{L}\sum_t\nabla\log\pi_\theta(y_t)$（式 65）。它在谱系上更靠"序列级修正"一侧：权重用到了整条序列所有 token 的对数比，反映的是**序列整体**的似然漂移，避免了 token 级"每个 token 只看自己、互相不一致"的问题；同时几何平均把对数比先对 $L$ 个 token 取平均再取指数，$\mathrm{Var}(\frac1L\sum s_t)$ 随长度缩小，所以权重幅度只有 $e^{O(1)}$（相当于单个 token 比值的量级），不会像精确序列乘积那样爆炸。**方差显著低于精确序列乘积，偏差低于 token 级重加权**。但它仍是有偏的（几何平均不是 $e^{\sum_t s_t}$，只是对它的"阻尼/长度归一化"版本；例如每 token 比值都是 2、$L=10$ 时精确权重是 $2^{10}$，GSPO 权重是 $2$），且裁剪同样带来偏差。另外由于它把同一个因子乘在整条序列所有 token 的梯度上，token 间的梯度被同一个权重相关性绑定，而不像 token 级各 token 独立修正。实践中 GSPO 使用的裁剪范围要小得多（如 $3\times10^{-4}$ 对比 GRPO 的 $0.2$），因为 $s$ 是长度平均后的量，变化尺度不同；同时 $\frac1L$ 平均使它的梯度天然带序列长度归一化。

**谱系总结**（从偏差低/方差高 → 偏差高/方差低）：

$$
\text{精确序列级 IS} \;\longrightarrow\; \text{GSPO（几何平均+裁剪）} \;\longrightarrow\; \text{token 级裁剪（GRPO/PPO）} \;\longrightarrow\; \text{不重加权（naive）}
$$

**各自可能更优的情形**：
- **(a) naive**：离策略程度很轻时——每个推理批次只走 1 步、或内层步数很少/学习率很小使得 $\pi_\theta\approx\pi_0$，此时偏差本就很小，又不付任何方差代价；也适合作为"只做一步"的同策略极限，以及用来验证"偏差到底带来多大损失"的基线。大规模离策略（如 32×，每批 32 个训练步）下则不推荐。
- **(b) token 级裁剪（PPO/GRPO）**：回答长度中等/较短、离策略比例中等，或希望沿用成熟稳定的标准 GRPO 配置时；短序列下 token 级偏差本来就小，单 token 权重方差低、裁剪稳定；实现简单、经验最充分，是通用默认选择。
- **(c) GSPO**：长链推理（长 CoT、数百 token）且离策略程度较大时最有价值——此时 token 级重加权的前缀/后缀偏差累积严重、GRPO 可能不稳定，而精确序列级乘积的方差不可接受；GSPO 用几何平均把两者折中，且序列级共享权重在长序列上抑制了逐 token 权重抖动，文献中报告在长序列 reasoning 上更稳定；代价是裁剪阈值需重新调（不同尺度）、共享权重使信用分配较粗。若回答很短（$L$ 很小），几何平均与单 token 比值的差别很小，GSPO 相对 token 级方法优势不明显。
- 当 $\pi_\theta$ 与 $\pi_0$ 漂移极大时，上述三种方法都会失效（naive 偏差不可控，IS 类方差不可控），根本上仍需限制内层步数/学习率或用裁剪范围控制漂移。
