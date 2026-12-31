# CS336 作业 5（对齐）中文翻译

> 本文件为 `cs336_spring2026_assignment5_alignment.pdf` 从第 8 页 **4.1.1 Language models as policies** 开始的简体中文翻译。代码与公式保持原样。

## 4.1.1 语言模型作为策略

传统上，在强化学习中，我们考虑的策略（policy）接收一个状态 $s_t$，并输出一个动作 $a_t$。该动作随后带来某个奖励 $r_t = r(s_t, a_t)$，以及从某个下一状态分布中采样得到的下一状态 $s_{t+1} \sim \mathrm{next\_state}(s_t, a_t)$。强化学习接下来便是优化策略以取得高奖励。

一个具有参数 $\theta$ 的因果语言模型（LM）$\pi_\theta$ 定义了在给定当前文本前缀 $y_{<t} = (y_1, \ldots, y_{t-1})$ 时下一个 token $y_t$ 的概率分布。因此，在 RL 的语境下，我们可以把下一个 token $y_t$ 视为我们的动作 $a_t$，把当前文本前缀 $y_{<t}$ 视为状态 $s_t$。于是，LM 就是一个类别型随机策略：

$$
a_t \sim \pi_\theta(\cdot \mid s_t), \quad \pi_\theta(a_t \mid s_t) = [\mathrm{softmax}(f_\theta(s_t))]_{a_t}. \tag{2}
$$

在用策略梯度优化策略时，我们需要两个基本操作：

1. 从策略中采样：从上述类别分布中抽取一个动作 $a_t$；
2. 给动作的对数似然打分：计算 $\log \pi_\theta(a_t \mid s_t)$。

一般而言，在用 LLM 做 RL 时，$s_t$ 是到目前为止生成的局部完成结果/解答，而每个 $a_t$ 是解答的下一个 token；当模型输出文本结束 token（如 `<|end_of_text|>`，或者在我们的 `r1_zero` prompt 情形下的 `</answer>`）时，回合（episode）结束。

## 4.1.2 轨迹

在强化学习中，我们从某个起始分布中抽取初始状态 $s_0 \sim \rho$，然后从策略 $\pi_\theta$ 中采样动作 $a_t$，按照某个下一状态分布 $s_{t+1} \sim \mathrm{next\_state}(s_t, a_t)$ 转移到下一状态，并不断重复。这一系列状态和动作便构成一条（有限时域的）轨迹：

$$
\tau = (s_0, a_0, s_1, a_1, \ldots, s_T, a_T), \tag{3}
$$

其中 $T$ 是轨迹长度，也就是说 $a_T$ 是一个文本结束 token，或者我们已经达到了最大生成长度预算（以 token 计）。

在我们的情形中，$s_0 \sim \rho$ 就是我们的 prompt $x$，其中包含我们想要解决的数学问题（可能还附加了 CoT prompting 或 few-shot 示例）。从这个前缀开始，我们逐个采样 token，而下一个状态就是旧前缀与已生成的 token 拼接起来，即 $s_{t+1} = (s_t, a_t)$。轨迹（trajectory）也被称为回合（episode）或 rollout；我们在文中会交替使用这些术语。

## 4.1.3 奖励与回报

在 RL 中，标量奖励 $r_t = r(s_t, a_t)$ 用于评判在状态 $s_t$ 处所采取动作的即时质量。对于可验证领域（verified domains）的 RL，例如我们的数学应用题任务，在中间推理步骤上我们观察到的奖励为零，直到我们输出答案。随后，我们会在终止动作上得到经过验证的奖励：

$$
r_T = r(s_T, a_T) \coloneqq
\begin{cases}
1 & \text{若轨迹 } \tau \text{ 按我们的奖励函数与标准答案匹配}\\
0 & \text{否则}
\end{cases}. \tag{4}
$$

在我们的情形中，如果最终答案正确，$r_T$ 为 1，否则为 0。回报（return）$R(\tau)$ 沿轨迹汇总奖励；在我们的情形下，它就等于 $r_T$。

智能体的目标是最大化期望回报：

$$
J_\theta = \mathbb{E}_{\tau \sim \pi_\theta}[r(\tau)], \tag{5}
$$

其中 $\tau \sim \pi_\theta$ 是轨迹上的分布：我们先采样 $s_0 \sim \rho$，然后从策略中采样动作、从下一状态分布中采样下一状态。在我们的情形中，这意味着先从数据集中采样数学问题 $x \sim \rho$，然后采样 token 直到遇到回答的结尾，这一过程可以记为 $y \sim \pi_\theta(y \mid x)$。该目标引出了如下优化问题：

$$
\theta^* = \arg\max_\theta J_\theta. \tag{6}
$$

## 4.1.4 策略梯度

现在我们已具备学习一种称为策略梯度（policy gradients）的 RL 算法所需的记号与定义。在作业的剩余部分，我们将沿用语言模型的记号 $(x, y)$ 来表示 prompt 与回答，而不再使用 RL 中状态 $s_t$ 与动作 $a_t$ 的记号。

回顾一下，我们希望优化模型的期望奖励（即准确率），其定义为

$$
J_\theta = \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)], \tag{7}
$$

其中 $r(y \mid x)$ 表示回答 $y$ 对于 prompt $x$ 是否正确。我们的做法是对该目标做梯度上升，即

$$
\theta_{k+1} = \theta_k + \alpha \nabla_\theta J_{\theta_k}, \tag{8}
$$

但要做到这一点，我们需要能够从样本中估计梯度 $\nabla_\theta J_{\theta_k}$。把该梯度改写为对样本的期望，会得到一个被称为“REINFORCE 策略梯度”的表达式，其名称来自 REINFORCE 论文 [R. J. Williams, 1992]。具体来说，我们将看到该梯度可以改写为：

$$
\nabla_\theta \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)] = \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)]. \tag{9}
$$

在推导之前，先注意这个表达式蕴含了一个直观的算法（REINFORCE）：我们可以从数据集中采样问题 $x$，从模型中采样回答 $y$，在这些样本上计算 $r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)$ 的平均值，然后走一步梯度。表达式 $r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)$ 表明，我们应当提高高奖励 $r(y \mid x)$ 的回答 $y$ 的对数概率的权重。如果我们重复这一过程并走多步梯度，就得到了一个基础的强化学习训练循环。

为了推导 REINFORCE 策略梯度，我们可以使用对数导数技巧（回忆一下，$\log f(x)$ 的导数是 $\frac{f'(x)}{f(x)}$）：

$$
\nabla_\theta \pi_\theta(y \mid x) = \pi_\theta(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x). \tag{10}
$$

直接套用这一恒等式即可得到所需结果：

$$
\nabla_\theta \mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)] = \sum_y \nabla_\theta \pi_\theta(y \mid x) r(y \mid x) \tag{11}
$$

$$
= \sum_y \pi_\theta(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x) r(y \mid x) \tag{12}
$$

$$
= \mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)]. \tag{13}
$$

注意，在这些公式中我们省略了对 prompt 的期望 $\mathbb{E}_{x \sim \rho}$，因为 $\nabla_\theta$ 与 $\mathbb{E}_{x \sim \rho}$ 可以交换。

因此，给定一批 prompt $x^{(1)}, \ldots, x^{(B)} \overset{\text{iid}}{\sim} \rho$，以及每个 prompt 对应的 $G$ 条回答 $y^{(i,j)} \overset{\text{iid}}{\sim} \pi_\theta(y \mid x^{(i)})$，我们得到如下策略梯度的样本估计：

$$
\hat{g} \leftarrow \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G} r(y^{(i,j)} \mid x^{(i)})\nabla_\theta \log \pi_\theta(y^{(i,j)} \mid x^{(i)}), \tag{14}
$$

它会给高奖励的回答更高的权重。为了推导 GRPO，我们将从这个基础的策略梯度估计量出发，然后逐项施加修改。

## 4.1.5 基线

虽然基础的 REINFORCE 策略梯度估计量的期望 $\nabla_\theta J_\theta$ 是正确的，但它方差很高，使得 RL 不稳定。为了稳定训练、降低方差，人们使用的一个工具就是基线（baselines）。基线可以变得相当复杂，但最简单的基线就是从奖励中减去一个常数 $b$：

$$
\mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[(r(y \mid x) - b)\nabla_\theta \log \pi_\theta(y \mid x)]. \tag{15}
$$

例如，如果我们减去 $b = 0.5$，而奖励 $r$ 是二值的（正确为 1，错误为 0），那么使用这个估计量意味着：我们从模型中采样回答，提高正确回答的权重（权重为 0.5），降低错误回答的权重（权重为 $-0.5$）。这与我们最初的梯度估计量形成对比——后者把正确回答的权重提高 1，而对错误回答不做任何事（权重为 0）。

本节的关键数学事实告诉我们：只要基线 $b$ 不依赖于动作/回答 $y$（例如它可以是一个常数，或者是 $x$ 的函数，或者是策略的函数），减去基线 $b$ 就能保持估计量的期望不变。只要 $b$ 不依赖于 $y$，在我们的估计量中减去它就不会改变期望：

$$
\mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[(r(y \mid x) - b)\nabla_\theta \log \pi_\theta(y \mid x)] = \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)]. \tag{16}
$$

这一事实直接来自如下恒等式：

$$
\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[\nabla_\theta \log \pi_\theta(y \mid x)] = \nabla_\theta \mathbb{E}_{y \sim \pi_\theta(y \mid x)}[1] = 0, \tag{17}
$$

其中第一步来自反向使用我们此前的对数导数技巧。

虽然基线能保持估计量的期望，但它们可能增大也可能减小方差。按记号来说，“方差”指的是：把我们的策略梯度估计量写成一个样本均值 $\frac{1}{n}\sum_{i=1}^{n} Z_i$，其中每个 $Z_i$ 是某个样本 $(x, y)$ 上的表达式 $(r(y \mid x) - b)\nabla_\theta \log \pi_\theta(y \mid x)$，那么估计量的方差为 $\frac{\mathbb{E}[Z_i^2] - \mathbb{E}[Z_i]^2}{n}$。我们将在下面的习题中探讨基线何时增大、何时减小方差。

**习题（baseline_calcs）：计算策略梯度估计量的方差（5 分）**

设 $\pi_\theta$ 定义了二值动作空间 $\mathcal{A} = \{0, 1\}$ 上的策略，且 $\pi_\theta(A=1) = p = \sigma(\theta)$，其中 $\sigma$ 表示 sigmoid 函数 $\sigma(\theta) = \frac{1}{1+e^{-\theta}}$。我们的二值奖励函数对动作 $A = 1$ 给予奖励 1，否则给予 0，即 $r(A) = \mathbf{1}\{A = 1\}$。

(a) 设策略梯度估计量由下式给出：

$$
\frac{1}{n}\sum_{i=1}^{n} r(A_i)\nabla_\theta \log \pi_\theta(A_i) \tag{18}
$$

其中 $A_i \overset{\text{iid}}{\sim} \pi_\theta$，共 $n$ 个样本。该估计量的方差是多少？

**交付物：** 一个关于 $n$ 和 $p$ 的表达式，并附推导。

(b) 设经过基线调整的策略梯度估计量由下式给出：

$$
\frac{1}{n}\sum_{i=1}^{n}(r(A_i) - b)\nabla_\theta \log \pi_\theta(A_i) \tag{19}
$$

其中 $A_i \overset{\text{iid}}{\sim} \pi_\theta$，共 $n$ 个样本。该估计量的方差是多少？

**交付物：** 一个关于 $n$、$b$ 和 $p$ 的表达式，并附推导和少量讨论。

(c) 如果我们代入“总体均值”基线 $b = p$，得到的方差是多少？把这个方差与未调整的策略梯度估计量的方差作比较：它总是更低、总是更高，还是依 $p$ 而定？

**GRPO 中的基线**

GRPO 的第一个组成部分是使用“组均值”（group mean）基线：

$$
\hat{g} \leftarrow \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}(r(y^{(i,j)} \mid x^{(i)}) - \mu_i)\nabla_\theta \log \pi_\theta(y^{(i,j)} \mid x^{(i)}) \tag{20}
$$

其中 $\mu_i = \frac{1}{G}\sum_{j=1}^{G} r(y^{(i,j)} \mid x^{(i)})$，即模型在 prompt $x^{(i)}$ 上的平均奖励。注意，尽管 $\mu_i$ 依赖于回答 $y$，它仍然在相差一个缩放因子的意义下保持期望不变：

$$
\mathbb{E}_{y^{(1)},\ldots,y^{(G)} \sim \pi_\theta(y \mid x)}\left[\frac{1}{G}\sum_{j=1}^{G}(r(y^{(j)} \mid x) - \mu_i)\nabla_\theta \log \pi_\theta(y^{(j)} \mid x)\right] \tag{21}
$$

$$
= \frac{1}{G}\sum_{j=1}^{G}\mathbb{E}_{y^{(2)},\ldots,y^{(G)} \sim \pi_\theta(y \mid x)}\left[\mathbb{E}_{y^{(1)} \sim \pi_\theta(y \mid x)}[(r(y^{(1)} \mid x) - \mu_i)\nabla_\theta \log \pi_\theta(y^{(1)} \mid x)]\right] \tag{22}
$$

$$
= \frac{1}{G}\sum_{j=1}^{G}\mathbb{E}_{y^{(1)} \sim \pi_\theta(y \mid x)}\left[\left(r(y^{(1)} \mid x) - \frac{1}{G}r(y^{(1)} \mid x)\right)\nabla_\theta \log \pi_\theta(y^{(1)} \mid x)\right] \tag{23}
$$

$$
= \frac{G-1}{G}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)]. \tag{24}
$$

这些经组均值调整后的奖励通常被称为优势（advantages）：与绝对奖励不同，这一项表示该 rollout 相对于平均奖励的“优势”。

## 4.1.6 优势归一化

GRPO 中的下一个修改，是在减去组均值之后，再除以组标准差：

$$
\hat{g} \leftarrow \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mathrm{std}_i}\nabla_\theta \log \pi_\theta(y^{(i,j)} \mid x^{(i)}), \tag{25}
$$

其中 $\mathrm{std}_i = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r(y^{(i,j)} \mid x^{(i)}) - \mu_i)^2}$（注意默认的 `torch.std` 函数为了做偏差校正，使用了略有不同的样本标准差表达式；在你的实现中应当使用默认的 `torch.std`）。除以标准差不再保持估计量的期望，因此我们不再是在原始目标 $J_\theta$（期望奖励）上做梯度上升。理解这一修改的一种方式是把它看作一种稳定性技巧：如果我们假设每个梯度向量都是 iid 高斯的，那么除以组标准差可以确保每个组的梯度更新在范数上大致相等。我们将在下一节更深入地讨论优势归一化。

## 4.1.7 序列归一化

GRPO 中还有另一个细节，似乎是继承自早期 LLM-PPO 实现的，叫做序列归一化（sequence normalization）。回顾一下，我们的策略梯度估计量（到目前为止）如下（其中我们把 $\log \pi_\theta(y^{(i,j)} \mid x^{(i)})$ 展开成对时间步的求和）：

$$
\hat{g} \leftarrow \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mathrm{std}_i}\nabla_\theta \sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}). \tag{26}
$$

GRPO 额外加入了一个序列长度归一化项：

$$
\hat{g} \leftarrow \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mathrm{std}_i}\nabla_\theta\left(\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})\right). \tag{27}
$$

注意，这一修改会进一步改变期望：不再是所有序列中的 token 被同等加权，较长序列中的 token 相对于较短序列中的 token 会被降权。在下一节中，我们将讨论这一选择，并通过消融实验来看它是否是一个好的修改。但目前，我们只实现原始论文中提出的标准 GRPO 算法，因此会包含序列归一化。

## 4.1.8 把所有内容放在一起

GRPO 中还有一个组成部分我们尚未讨论，即带裁剪的重要性重加权（clipped importance reweighting）。我们将在作业后面讨论离策略 RL 时再讨论这一部分。简而言之，离策略（off-policy）RL 指的是这样一种加速 RL 的方法：对每个推理批次做多次梯度步，与之相对的是同策略（on-policy）RL，即每个推理批次只做一次梯度步。“离策略”这一术语指的是：从第二步梯度开始，推理批次中的样本已经变得陈旧（stale），因为它们来自旧版本的模型。重要性重加权是对梯度估计量的一种修改，使之能够使用陈旧样本。目前我们只做同策略 RL，所以还不需要重要性重加权。

现在我们已经拥有实现同策略 GRPO 所需的全部组成部分。算法见 Algorithm 1。

**Algorithm 1：同策略组相对策略优化（GRPO）**

- **输入**：初始策略模型 $\pi_{\theta_0}$；奖励函数 $r$；任务分布（或数据集）$\rho$；学习率 $\alpha$
- **输出**：$\pi_\theta$
- 1　策略模型 $\pi \leftarrow \pi_{\theta_0}$
- 2　**For** step = 1, …, n_grpo_steps
- 3　　采样一批问题 $x^{(1)}, \ldots, x^{(B)} \overset{\text{iid}}{\sim} \rho$
- 4　　为每个问题采样 $G$ 个输出：$y^{(i,1)}, \ldots, y^{(i,G)} \overset{\text{iid}}{\sim} \pi_\theta(y \mid x^{(i)})$
- 5　　计算同策略 GRPO 策略梯度估计量

$$
\hat{g} \leftarrow \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mathrm{std}_i}\nabla_\theta \log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}), \tag{28}
$$

其中

$$
\mu_i = \frac{1}{G}\sum_{j=1}^{G} r(y^{(i,j)} \mid x^{(i)}) \tag{29}
$$

表示组均值，并且

$$
\mathrm{std}_i = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r(y^{(i,j)} \mid x^{(i)}) - \mu_i)^2} \tag{30}
$$

表示组标准差。

- 6　　用你喜欢的优化器更新 $\theta$（我们在下面给出了随机梯度上升的更新式）：

$$
\theta \leftarrow \theta + \alpha \hat{g}. \tag{31}
$$

## 4.2 实现同策略 GRPO

### 4.2.1 使用 Hugging Face 模型

此前的作业使用的是我们自己实现的、位于 `cs336_basics` 中的语言模型，而本次作业我们将直接使用 Hugging Face 的 `transformers` 库来加载预训练的基础模型。如果你愿意，也欢迎实现你自己的 transformer 和预训练权重加载器；只需确保架构与 OLMo-2-0425-1B 一致即可。

要加载一个 Hugging Face 模型和分词器（以 bfloat16 精度并启用 FlashAttention-2 以节省显存），你可以使用下面的起始代码，它位于 `cs336_alignment/checkpoint.py` 中：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_model_and_tokenizer(model_id_or_dir: str, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        device_map=device,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager" if device=='cpu' else "flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    return model, tokenizer
```

`model_id_or_directory` 可以是一个模型名（如 `allenai/OLMo-2-0425-1B`），也可以是一个目录路径。该目录通常是调用 `save_pretrained` 的结果，你可以调用它来保存训练好的模型：

```python
# Save the model weights
model.save_pretrained(save_directory=output_dir)
tokenizer.save_pretrained(save_directory=output_dir)
```

首先，让我们实现一个辅助函数，用预训练分词器对输入 prompt 和回答进行分词。分别对 prompt 和回答进行分词、不要添加特殊 token，然后直接把它们拼接为 `prompt_ids + response_ids`，中间不插入 EOS、BOS 或分隔 token。我们还需要构造一个 `response_mask`：一个与平移后的 label 对齐的布尔掩码，当 label token 恰好来自回答时为 True，而 prompt 位置和 padding 位置为 False。我们将在训练循环中使用这个掩码，以确保只在回答 token 上计算损失。

**习题（tokenize_prompt_and_output）：prompt 与输出的分词（1 分）**

**交付物：** 实现方法 `tokenize_prompt_and_output`，它分别对 prompt 和输出进行分词，在拼接时不插入特殊 token，并构造 `response_mask`。建议使用如下接口：

```python
def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
```

对 prompt 和输出字符串进行分词，并构造一个与 label 对齐的掩码：回答 token 处为 1，其他 token（prompt 或 padding）处为 0。

Args:
- `prompt_strs: list[str]` prompt 字符串列表。
- `output_strs: list[str]` 输出字符串列表。
- `tokenizer: PreTrainedTokenizer` 用于分词的分词器。

Returns:
- `dict[str, torch.Tensor]`。设 `prompt_and_output_lens` 是一个列表，包含拼接后 prompt 与输出字符串分词结果的长度。那么返回的字典应包含以下键：
  - `input_ids`：形状为 `(batch_size, max(prompt_and_output_lens) - 1)` 的 `torch.Tensor`，即分词后的 prompt 与输出字符串，并切掉最后一个 token。
  - `labels`：形状为 `(batch_size, max(prompt_and_output_lens) - 1)` 的 `torch.Tensor`，即平移后的 input ids，也就是去掉第一个 token 后的 input ids。
  - `response_mask`：形状为 `(batch_size, max(prompt_and_output_lens) - 1)` 的 `torch.Tensor`，一个与 label 对齐的掩码，当对应的 label token 属于回答时值为 1，否则为 0。

要测试你的代码，请实现 `[adapters.run_tokenize_prompt_and_output]`。然后运行 `uv run pytest -k test_tokenize_prompt_and_output` 并确保你的实现通过测试。

一旦我们有了分词后的输入，就可以如下将其传入模型：

```python
input_ids = train_batch["input_ids"].to(device)
labels = train_batch["labels"].to(device)
logits = model(input_ids).logits
```

掌握了这一语法后，请实现下面的方法，它计算一个回答在模型下逐 token 的对数概率——这是计算策略梯度所需的基本操作。在 RL 中，记录逐 token 的熵往往也很有用，因此该函数还会包含一个需要你实现的 `return_token_entropy` 选项。

**习题（get_response_log_probs）：回答的对数概率（与熵）（1 分）**

**交付物：** 实现方法 `get_response_log_probs`，它从因果语言模型中得到逐 token 的条件对数概率（给定之前的 token），并可选地返回模型下一 token 分布的熵。

建议使用如下接口：

```python
def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
```

Args:
- `model: PreTrainedModel` 用于打分的 HuggingFace 模型（放在正确的设备上；如果不需要计算梯度，则置于推理模式）。
- `input_ids: torch.Tensor` 形状 `(batch_size, sequence_length)`，即你的分词方法产生的拼接后的 prompt + 回答 token。
- `labels: torch.Tensor` 形状 `(batch_size, sequence_length)`，即你的分词方法产生的 label。
- `return_token_entropy: bool` 若为 True，则同时返回逐 token 的熵。

Returns:
- `dict[str, torch.Tensor]`。
  - `"log_probs"`：形状 `(batch_size, sequence_length)`，条件对数概率 $\log p_\theta(x_t \mid x_{<t})$。
  - `"token_entropy"`：可选，形状 `(batch_size, sequence_length)`，每个位置的逐 token 熵（仅当 `return_token_entropy=True` 时存在）。

要测试你的代码，请实现 `[adapters.run_get_response_log_probs]`。然后运行 `uv run pytest -k test_get_response_log_probs` 并确保测试通过。

### 4.2.2 在强化学习循环中使用 vLLM

在我们的 RL 循环中，还需要生成 rollout。我们将采用的具体配置是：把一个 GPU 用于训练 Hugging Face 模型与优化器，另一个 GPU 用于 vLLM（其中包含模型和 kv cache）。因此，除了上一节描述的 vLLM 初始化与生成函数之外，我们还需要在每次推理步骤之前在两个设备之间同步权重。下面描述权重同步代码，它位于 `cs336_alignment/vllm_utils.py` 中。

```python
@dataclass
class VLLMServer:
    gpu: int = 1 # Run training on gpu 0 and inference on gpu 1

    # Create the NCCL weight-transfer group between the training GPU and vLLM.
    def init_weight_sync(self, policy_device: str): ...

    # Copy the current Hugging Face policy weights into the vLLM server and
    # reset vLLM caches that depended on the old weights.
    def sync_policy_weights(self, policy: torch.nn.Module) -> None: ...

    # Generate rollouts from the current vLLM weights.
    def generate_completions(
        self,
        prompts: list[str],
        sampling_params: dict,
        batch_size: int | None = None,
    ) -> list[VLLMCompletion]: ...
```

与我们的 prompting 实验一样，我们将以 temperature 1.0、top-p 1.0、最大生成长度 512 进行采样。prompt 会要求模型以字符串 `</answer>` 结束其回答，因此我们可以让 vLLM 在模型输出该字符串时停止：

```python
# Based on Dr. GRPO: stop when the model completes its answer
# https://github.com/sail-sg/understand-r1-zero/blob/
# c18804602b85da9e88b4aeeb6c43e2f08c594fbc/train_zero_math.py#L167
sampling_params['stop'] = ["</answer>"]
sampling_params['include_stop_str_in_output'] = True
```

### 4.2.3 GRPO 组件

接下来，让我们实现计算 GRPO 损失各部分的组件。注意，在作业稍后部分，我们还会实现各种变体，例如不同的优势归一化器或重要性重加权方法。下面的组件经过精心设计，使得我们可以在变体之间切换而只需最少的代码重叠，因此我们提供了带有参数、用于指定采用哪个变体的接口。对于作业的这一部分，你只需实现标准的 GRPO 变体。

我们的第一步是实现一个计算回答奖励的辅助函数。

**习题（compute_rollout_rewards）：计算 rollout 的奖励（1 分）**

**交付物：** 实现方法 `compute_rollout_rewards`，为每个 rollout 回答计算原始奖励。

建议使用如下接口：

```python
def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
```

为一个 rollout 回答列表计算奖励，并给出奖励各部分对应的元数据。

Args:
- `reward_fn: Callable[[str, str], dict[str, float]]` 针对标准答案对 rollout 回答打分，产生一个包含键 `"reward"`、`"format_reward"` 和 `"answer_reward"` 的字典。
- `rollout_responses: list[str]` 来自策略的 rollout。该列表长度为 `rollout_batch_size = n_prompts_per_rollout_batch * group_size`。
- `repeated_ground_truths: list[str]` 各示例的标准答案。该列表长度为 `rollout_batch_size`，因为每个示例的标准答案被重复了 `group_size` 次。

Returns:
- `tuple[torch.Tensor, dict[str, float]]`。
  - `raw_rewards`：形状 `(rollout_batch_size,)`。每个 rollout 回答的未归一化奖励。
  - `metadata`：用于记录的奖励统计量。至少应包含 rollout 批次上总奖励与格式奖励的均值。

要测试你的代码，请实现 `[adapters.run_compute_rollout_rewards]`。然后运行 `uv run pytest -k compute_rollout_rewards` 并确保你的实现通过测试。

接下来，让我们实现 GRPO 的核心数学部分，它把这些奖励归一化，转化为优势。注意，上面函数输出的奖励是展平（flattened）的，因此我们需要接收组大小，把它重新 reshape 成组以进行归一化。为了通过测试，你需要支持 `baseline = "mean"` 与 `advantage_normalizer = "std"`。为避免除以零，你还应在除以之前给每组标准差加上 `advantage_eps`。

**习题（compute_group_normalized_rewards_grpo）：组归一化（1 分）**

**交付物：** 实现方法 `compute_group_normalized_rewards`，在各组内部对原始奖励进行归一化，返回归一化后的奖励，以及你认为有用的任何元数据。

目前你只需支持 `baseline = "mean"` 与 `advantage_normalizer = "std"`。对于不支持的输入，可以随意抛出 `NotImplementedError`。在作业稍后部分，我们将实现其他选项并做消融实验。记得给归一化器加上 `advantage_eps` 以避免除以零。

建议使用如下接口：

```python
def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
):
```

在每个组内应用所请求的基线与归一化来计算优势。

Args:
- `raw_rewards: torch.Tensor` 形状 `(rollout_batch_size,)`。每个 rollout 回答的未归一化奖励，其中 `rollout_batch_size = n_prompts_per_rollout_batch * group_size`。
- `group_size: int` 每个问题（组）的回答数量。
- `baseline: Literal["mean", "none"]` 对于本题，支持 `mean`，即减去每组平均奖励。稍后，`none` 表示不做基线减法。
- `advantage_eps: float` 用于避免归一化中除以零的小常数。
- `advantage_normalizer: Literal["std", "none", "mean"]` 对于本题，支持 `std`，即除以每组标准差。稍后，`none` 表示不做归一化，而 `mean` 表示除以每组平均奖励。

Returns:
- `tuple[torch.Tensor, dict[str, float]]`。
  - `advantages`：形状 `(rollout_batch_size,)`。每个 rollout 回答的组归一化奖励。
  - `metadata`：你自己选择记录的其他统计量（例如奖励的 mean、std、max/min）。

要测试你的代码，请实现 `[adapters.run_compute_group_normalized_rewards]`。然后运行 `uv run pytest -k compute_group_normalized_rewards_grpo` 并确保你的实现通过测试。

下一步是实现一个计算逐 token 策略梯度损失的函数。注意：Algorithm 1 中的公式写的是梯度估计量，而本题要求你写出一个逐 token 的损失，使得对它求梯度能产生 GRPO 梯度估计量的每一项（然后我们再在 token 上汇总）。这个表达式并不是传统意义上的损失——在传统损失中我们期望它在训练过程中下降。它只是一个表达式，使得当我们求梯度时能得到策略梯度。

你应当实现的具体损失为

$$
J_\theta^{\text{GRPO-on-policy}} = \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mathrm{std}_i}\log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}), \tag{32}
$$

你可以验证：对其求导即可得到 Algorithm 1 中的梯度项。由于 PyTorch 优化器执行的是梯度下降，你的实现应返回该目标的相反数作为损失。`compute_policy_gradient_loss` 会计算逐 token、逐序列的损失项，而 `aggregate_loss_across_microbatch_sequence` 会在 token 和序列上对逐 token 损失求平均。

**习题（compute_policy_gradient_loss_on_policy）：同策略策略梯度（1 分）**

**交付物：** 实现方法 `compute_policy_gradient_loss`，在给定原始奖励或预先计算好的优势时，计算逐 token 的策略梯度损失。

目前我们假设所有 rollout 都是同策略的，所以你只需支持 `importance_reweighting_method = "none"`，并且可以忽略 old-log-prob 与裁剪参数。对于不支持的输入，可以随意抛出 `NotImplementedError`。我们会在作业稍后部分实现裁剪。

建议使用如下接口：

```python
def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
```

在每个 token 上计算策略梯度损失，其中 `raw_rewards_or_advantages` 可以是原始奖励，也可以是已经归一化好的优势。

Args:
- `raw_rewards_or_advantages: torch.Tensor` 形状 `(batch_size,)` 或 `(batch_size, 1)`，每个 rollout 回答的标量奖励/优势。
- `policy_log_probs: torch.Tensor` 形状 `(batch_size, sequence_length)`，每个 token 的对数概率。
- `importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]`：`"none"` 表示不做重要性重加权；`"noclip"` 表示应用重要性重加权但不裁剪；`"grpo"` 表示做 PPO/GRPO 风格的 token 级重加权与裁剪；`"gspo"` 表示做 GSPO 风格的序列级重加权与裁剪。
- `old_log_probs: torch.Tensor | None` 除非 `importance_reweighting_method = "none"`，否则为必需；形状 `(batch_size, sequence_length)`。
- `cliprange: float | None = None` 裁剪参数 $\varepsilon$，当 `importance_reweighting_method` 为 `"grpo"` 或 `"gspo"` 时必需。
- `response_mask: torch.Tensor | None = None` 可选，形状 `(batch_size, sequence_length)`，是回答 token 上的掩码。对于只在回答 token 上对序列级对数比取平均的 GSPO 实现而言是必需的。

Returns:
- `tuple[torch.Tensor, dict[str, torch.Tensor]]`。
  - `per_token_policy_gradient_loss`：形状 `(batch_size, sequence_length)`，逐 token 的策略梯度损失（将在训练循环中沿 batch 和序列维度汇总）。
  - `metadata`：来自底层损失调用的统计量，例如裁剪比例（clip-fraction）的各分量。

要测试你的代码，请实现 `[adapters.run_compute_policy_gradient_loss]`。然后运行 `uv run pytest -k test_compute_policy_gradient_loss_on_policy` 并确保测试通过。

最后，让我们实现跨 token 与序列的汇总函数。在标准 GRPO 中，这包括先在每个序列内对 token 求平均，再在序列上求平均。稍后，我们还会实现另一种做法——直接除以一个常数，我们在此前的推导中已经看到，这种做法更忠实于我们试图估计的原始策略梯度。

**习题（aggregate_loss_across_microbatch_sequence）：跨 token 与序列汇总损失（0.5 分）**

**交付物：** 实现方法 `aggregate_loss_across_microbatch`，它接收逐 token 策略梯度损失与回答掩码，输出平均损失。目前我们使用标准 GRPO 的汇总方式，即先在各序列内部求平均，再在序列上求平均，因此你可以假定 `loss_normalization = "sequence"`。对于不支持的输入，可以随意抛出 `NotImplementedError`。

建议使用如下接口：

```python
def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
```

根据回答掩码和损失归一化策略汇总逐 token 策略梯度损失。

Args:
- `per_token_policy_gradient_loss: torch.Tensor` 形状 `(batch_size, sequence_length)`，逐 token 的策略梯度损失（将在训练循环中沿 batch 和序列维度汇总）。
- `mask`：形状为 `(batch_size, sequence_length)` 的 `torch.Tensor`，指示哪些位置应计入损失。
- `loss_normalization: Literal["sequence", "constant"] = "sequence"`：`"sequence"` 表示先对每个序列求平均损失，再在序列上求平均；`"constant"` 表示用常数对总损失做归一化。
- `normalization_constant: int | None = None` 用于除总损失的常数；若 `loss_normalization = "constant"` 则为必需。

Returns:
- `loss: torch.Tensor` 一个包含平均损失的标量。确保你之后能对该损失调用 `backward`。

要测试你的代码，请实现 `[adapters.run_aggregate_loss_across_microbatch]`。然后运行 `uv run pytest -k test_aggregate_loss_across_microbatch_sequence` 并确保测试通过。

### 4.2.4 GRPO 训练步骤

现在我们可以把这些组件组装成一个完整的训练步骤了。

**梯度累积**

为了在推理时获得良好的利用率，我们需要较大的 batch size。结果就是，在同策略 RL 中（我们把训练 batch size 设为与推理 batch size 相等），GPU 没有足够的显存一次性在整个 batch 上计算梯度。因此，我们需要把 batch 拆成一系列微批次（microbatch），并在这些微批次上累积梯度。最棘手的地方在于正确处理归一化，以确保微批次累积得到的梯度等价于在整个 batch 上计算出的梯度。

在 PyTorch 中实现梯度累积很直接。回顾一下，每个权重张量都有一个 `.grad` 属性用于存储其梯度。在我们调用 `loss.backward()` 之前，`.grad` 属性为 `None`。调用 `loss.backward()` 之后，`.grad` 属性就包含梯度。通常我们会走一步优化器，然后用 `optimizer.zero_grad()` 清零梯度，它会重置权重张量的 `.grad` 字段：

```python
# Forward pass.
logits = model(inputs)
loss = loss_fn(logits, labels)

# Backward pass.
loss.backward()

# Update weights.
optimizer.step()
# Zero gradients in preparation for next iteration.
optimizer.zero_grad()
```

为了实现梯度累积，我们把 batch 拆成 $k$ 个微批次，并且只调用一次 `optimizer.step()` 和 `optimizer.zero_grad()`。假设使用序列归一化（即先在每个序列上对损失求平均，再在序列之间求平均），在计算完微批次的平均损失之后，我们还需要按序列数量重新加权。

```python
gradient_accumulation_steps = 4
microbatch_size = len(inputs) // gradient_accumulation_steps
for i in range(0, len(inputs), microbatch_size):
    inputs_microbatch = inputs[i:i+microbatch_size]
    labels_microbatch = labels[i:i+microbatch_size]

    # Forward pass.
    logits = model(inputs_microbatch)
    loss = loss_fn(logits, labels_microbatch) * (len(inputs_microbatch) / len(inputs))

    # Backward pass.
    loss.backward()
# Update weights once across entire batch.
optimizer.step()
# Zero gradients once across entire batch.
optimizer.zero_grad()
```

注意，稍后当我们使用常数归一化而不是序列归一化时，微批次代码会略有变化，以适应不同的归一化方式。

**实现训练步骤**

在下面的函数中，我们将最终实现一个 GRPO 训练步骤，给定某一批 rollout。该函数将接收模型、分词器、优化器、奖励函数、prompt 与 rollout，以及各种超参数，并累积梯度、走一步优化器。你需要实现上文所述的梯度累积，以免显存耗尽。在优化器步之前，函数还应把梯度范数裁剪到 `max_grad_norm`。之后，函数应返回该 batch 上的训练损失及元数据，二者都用于记录日志。请至少在训练步骤中记录以下指标：

- 损失。
- 梯度范数。
- Token 熵。
- 训练奖励（总奖励、格式奖励）。

也欢迎你记录其他指标：例如，记录 $k$ 在 1 到 `group_size` 之间的 pass@k 可能很有用（即在前 $k$ 个 rollout 中至少有一个正确答案的 prompt 所占比例）。

**习题（grpo_train_step_standard_on_policy）：GRPO 训练步骤（5 分）**

**交付物：** 实现一次策略梯度 batch 更新，给定模型、分词器与 rollout。对于作业的这一部分，你只需在同策略设定下、针对标准 GRPO 实现该函数，即 `baseline = "mean"`、`advantage_normalizer = "std"`、`importance_reweighting_method = "none"`、`loss_normalization = "sequence"`。对于不支持的输入，可以随意抛出 `NotImplementedError`。

建议使用如下接口：

```python
def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    optimizer: Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
```

使用 `gradient_accumulation_steps` 个微批次执行前向与反向传播。

Args:
- `model: PreTrainedModel` 要训练的 HuggingFace 模型。
- `tokenizer: PreTrainedTokenizer` 用于分词的分词器。
- `optimizer: Optimizer` 模型的优化器。
- `gradient_accumulation_steps: int` 每次优化器步使用的微批次数量。
- `max_grad_norm: float | None` 若非 None，则在调用 `optimizer.step()` 之前把梯度范数裁剪到该值。
- `reward_fn: Callable[[str, str], dict[str, float]]` 针对标准答案对 rollout 回答打分，产生一个包含键 `"reward"`、`"format_reward"` 和 `"answer_reward"` 的字典。
- `repeated_prompts: list[str]` 各示例的 prompt。该列表长度为 `rollout_batch_size`，因为每个示例的 prompt 被重复了 `group_size` 次。
- `rollout_responses: list[str]` 来自策略的 rollout。该列表长度为 `rollout_batch_size = n_prompts_per_rollout_batch * group_size`。
- `repeated_ground_truths: list[str]` 各示例的标准答案。该列表长度为 `rollout_batch_size`，因为每个示例的标准答案被重复了 `group_size` 次。
- `group_size: int` 每个问题（组）的回答数量。
- `baseline: Literal["mean", "none"]` 若为 `mean`，减去每组平均奖励；若为 `none`，不做任何处理。
- `advantage_eps: float` 用于避免归一化中除以零的小常数。
- `advantage_normalizer: Literal["std", "none", "mean"]` 若为 `std`，除以每组标准差；若为 `none`，不做任何处理；若为 `mean`，除以每组平均奖励。
- `importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]`：`"none"` 表示不做重要性重加权；`"noclip"` 表示应用重要性重加权但不裁剪；`"grpo"` 表示做 PPO/GRPO 风格的 token 级重加权与裁剪；`"gspo"` 表示做 GSPO 风格的序列级重加权与裁剪。
- `old_log_probs: torch.Tensor | None` 除非 `importance_reweighting_method = "none"`，否则为必需；形状 `(batch_size, sequence_length)`。
- `cliprange: float | None = None` 裁剪参数 $\varepsilon$，当 `importance_reweighting_method` 为 `"grpo"` 或 `"gspo"` 时必需。
- `loss_normalization: Literal["sequence", "constant"] = "sequence"`：`"sequence"` 表示先对每个序列求平均损失，再在序列上求平均；`"constant"` 表示用常数（在整个训练过程中固定）对总损失做归一化。
- `normalization_constant: int | None = None` 用于除总损失的常数；若 `loss_normalization = "constant"` 则为必需。

Returns:
- `tuple[torch.Tensor, dict[str, torch.Tensor]]`。
  - `loss`：标量张量。batch 损失，已按梯度累积做了调整。我们返回它以便记录日志。
  - `metadata`：包含来自底层损失调用的元数据、裁剪前的梯度范数，以及你可能想记录的其他统计量的字典。

要测试你的代码，请实现 `[adapters.run_grpo_train_step]`。然后运行 `uv run pytest -k test_grpo_train_step_standard_on_policy` 并确认其通过。

## 4.3 实验

现在我们可以构造完整的 GRPO 训练循环了，它应当：

- 加载模型和数据集
- 初始化日志（例如 Wandb）、vLLM 服务器、优化器
- 执行 RL 训练循环

下面我们给出了一些建议的超参数。如果你的训练脚本是正确的，那么在使用这些超参数训练时，对大多数随机种子，你应当看到验证奖励随时间上升。

```python
n_train_examples = 6400
n_val_examples = 1024
num_rollout_steps = 200
learning_rate = 1e-5
rollout_batch_size = train_batch_size = 256
group_size = 8
gradient_accumulation_steps = 32
sampling_temperature = 1.0
sampling_max_tokens = 512
max_grad_norm = 1.0
optimizer = torch.optim.AdamW(
    policy.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.0
)
```

注意，`rollout_batch_size` 与 `train_batch_size` 统计的是回答数而不是 prompt 数。因此 `rollout_batch_size = train_batch_size = 256` 意味着 32 个 prompt、每个 prompt 8 条 rollout。

作为一个合理的默认设置，你可以每 10 个 rollout 批次在验证集上评估一次。由于 CoT/RL 评估可能噪声较大，你应确保在至少 1024 个验证样本上评估。除了记录上一小节描述的指标之外，记录 rollout 以从定性上了解模型在做什么也很有用。一个合理的默认设置是每 40 个 rollout 批次记录一次当前批次的训练 rollout。你可以自由使用 `data/gsm8k/train.jsonl` 作为训练样本、使用 `data/gsm8k/test.jsonl` 作为验证样本。

由于策略梯度估计量的方差可能很高，而 RL 又具有自我强化（self-reinforcing）的特性，RL 训练运行的轨迹往往有很大的方差。因此，一旦你对脚本的正确性有了信心，我们会要求你用 4 个随机种子运行你的 RL 循环。即使你的脚本在固定种子下不完全可复现也没关系；你也可以直接把实验跑 4 次。在你的图中，请绘出能体现多次运行间方差的指标（也就是说，不要只画均值）。一些合理的选项包括：

- 绘制 4 次运行的均值，同时也直接绘制各次实际运行（为了可读性，把实际运行放在单独的图中，或使用更低的透明度、更细的线、虚线，可能会有帮助）
- 绘制均值与阴影置信区间：具体来说，对每一步计算样本均值和样本标准差。一个合理的区间是 $\mu \pm 1.96 * \frac{\sigma}{\sqrt{n}}$，其中 $n$ 是随机种子数。
- 绘制均值以及在每一步的最小值和最大值。

**习题（grpo_experiments_standard_on_policy）：用 GRPO 提升 OLMo-2-0425-1B 在 GSM8K 上的表现（2 B200 小时）（10 分）**

(a) 编写一个脚本，在给定模型名、prompt、训练集文件路径、验证集文件路径、采样超参数和训练超参数的情况下运行 GRPO 训练循环。从高层来看，脚本首先会初始化 vLLM 服务器、wandb 日志、数据集、模型和优化器。然后，训练循环会重复以下过程：与 vLLM 服务器同步权重，产生训练 rollout，在训练 batch 上做策略梯度，并定期检查验证集上的性能（同时记录生成结果）。

**交付物：** 一个在 GSM8K 任务与 OLMo-2-0425-1B 模型上运行 GRPO（标准、同策略）的脚本。

(b) 运行该脚本大约 50 步，确认你看到验证奖励在提升，并且随时间出现了合理的 rollout。注意：奖励一开始接近零是正常的；取决于随机种子，可能需要若干步我们才能采样到非零奖励的 rollout，模型才开始改进。

**交付物：** 能让你相信脚本正确的证据（例如验证奖励每一步在提升、rollout 看起来合理）。

(c) 一旦你对脚本的正确性有了信心，就用上面给出的超参数、4 个随机种子，对 OLMo-2-0425-1B 在 GSM8K 上运行它。你应当使用零样本 `r1_zero` prompt。如果代码正确，你应当看到验证奖励随模型训练而提升。

记录以下指标，并生成它们随时间变化的图，同时注明各次运行之间的方差（例如画出多次运行的均值/标准差或最小值/最大值）。

- 损失。
- 梯度范数。
- Token 熵。
- 训练奖励（总奖励、格式奖励）。
- 验证奖励（总奖励、格式奖励）。
- 验证平均回答长度。
- 你认为对调试有用的其他任何东西。

还请定期记录 rollout 并观察它们。训练之后回答是否有所改进？

**交付物：** 对每个指标给出几句评论和一张图，描述它随训练如何变化，以及各次运行之间的方差有多大。

**交付物：** 训练前后模型 rollout 的几个示例。

**交付物：** 一个能在随机种子上平均达到至少 25% 最终验证准确率的流程。

现在我们已经有了可用的脚本，可以开始调超参数并做消融实验了。我们先从调学习率开始，因为它通常是影响训练最大的超参数。

**习题（grpo_learning_rate）：调学习率（4 B200 小时）（3 分）**

从建议的超参数出发，在学习率上做一次扫描（至少一个低于推荐默认值的学习率，以及一个高于它的学习率），并报告最终验证奖励（如果优化器发散，则注明发散）。基于你在上一部分观察到的方差大小，你应当决定每次训练使用多少个随机种子。在作业剩余部分，如果你愿意，可以随意使用你调好的学习率替代建议的默认值。

**交付物：** 一张最终验证奖励随学习率变化的图，并附几句评论。

另一个影响 RL 动态的选择是 prompt：由于 RL 会对模型的 rollout 提高权重，prompt 会影响模型在训练中探索哪些 rollout。下面我们将探讨 prompt 选择的影响。

**习题（grpo_prompt_ablation）：Prompt 消融（4 B200 小时）（3 分）**

用 `question_only` prompt 与 `r1_zero_three_shot` prompt 分别运行 GRPO 脚本，各用几个随机种子。与上面零样本 `r1_zero` prompt 的结果相比，这些 prompt 表现如何？哪些 prompt 的平均奖励最好、方差最低？其他记录指标上是否还有系统性的差异？基于各次运行之间的方差，你对结论有多大的信心？

**交付物：** 评论，并用相关指标的图作为支撑。

## 5 RL 算法变体

GRPO 是语言模型 RL 中的流行选择，但它的各种算法选择在多篇论文中都存在争议。在本次作业中，我们将学习这些选择背后的一些理论论证，并做受控实验，亲自看看哪些算法最好（至少对我们的模型与数据集组合而言）。本节将涵盖同策略设定，下一节将涵盖离策略算法。

### 5.1 Dr. GRPO

在推导 GRPO 的过程中，你可能已经注意到一系列选择，它们使得 GRPO 的策略梯度估计量不再具有“正确”的期望 $\nabla_\theta J_\theta$，其中 $J_\theta$ 是模型的期望奖励。这两个选择是：标准差优势归一化与序列长度归一化。我们要考虑的第一个消融实验由 Dr. GRPO 论文 [Z. Liu et al., 2025] 提出，其主张是撤销这些选择：去掉 std 归一化，并且用一个常数来除总损失，而不是先按序列长度对每个序列做归一化。记这个常数归一化器为 $Z$，则 Dr. GRPO 的梯度估计量为

$$
\hat{g} \leftarrow \frac{1}{Z}\sum_{i=1}^{B}\sum_{j=1}^{G}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}(r(y^{(i,j)} \mid x^{(i)}) - \mu_i)\nabla_\theta \log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}), \tag{33}
$$

其中 $Z$ 通常设为训练 batch size 乘以最大生成长度（即 $Z = BGL$，这里 $L$ 为最大生成长度，在我们的情形下是 512）。

**习题（think_about_length_normalization）：思考长度归一化（1 分）**

在跑任何实验之前，先想一想：按序列长度对每个序列做归一化，与用同一个常数对所有序列做归一化，二者有什么区别？每种做法各有何优缺点？是否存在某些特定设置或示例，其中一种做法看起来更好？

**交付物：** 几句话的讨论。

**习题（compute_group_normalized_rewards_drgrpo）：Dr. GRPO 组归一化（0.5 分）**

**交付物：** 更新你的方法 `compute_group_normalized_rewards` 以支持 `advantage_normalizer = "none"`。虽然 Dr. GRPO 使用 `baseline = "mean"`，但对于本题，请同时加入对 `baseline = "none"` 的支持。

要测试你的代码，请实现 `[adapters.run_compute_group_normalized_rewards]`。然后运行 `uv run pytest -k compute_group_normalized_rewards_drgrpo` 并确保你的实现通过测试。

**习题（aggregate_loss_across_microbatch_constant）：Dr. GRPO 损失汇总（0.5 分）**

**交付物：** 更新你的方法 `aggregate_loss_across_microbatch` 以支持 `loss_normalization = "constant"`。

要测试你的代码，请实现 `[adapters.run_aggregate_loss_across_microbatch]`。然后运行 `uv run pytest -k test_aggregate_loss_across_microbatch_constant` 并确保测试通过。

### 5.2 拒绝微调

我们要看的下一个消融实验是一个简单得多的算法，通常称为“拒绝微调”（rejection fine tuning，RFT）或“专家迭代”（expert iteration，EI）。顾名思义，该算法会采样一批 rollout，保留其中正确的那些，然后在这些正确 rollout 上做监督微调（即最小化下一词预测的对数损失）。具体来说，我们的 RFT 梯度为

$$
\hat{g} \leftarrow \nabla_\theta\left[\frac{1}{Z}\sum_{i=1}^{B}\sum_{j=1}^{G}\mathbf{1}\{r(y^{(i,j)} \mid x^{(i)}) = 1\}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})\right], \tag{34}
$$

其中 $Z$ 是一个常数归一化器（与 Dr. GRPO 中相同），而 $\mathbf{1}\{r(y^{(i,j)} \mid x^{(i)}) = 1\}$ 是一个指示函数，只保留正确的回答。在下面的习题中，我们将思考 RFT 梯度是否真的是策略梯度（即它是否真的在优化期望奖励 $J_\theta$），以及它与 GRPO 的关系。和之前一样，在把它实现为 PyTorch 损失时，请返回目标的相反数，使得最小化损失等价于在该估计量上做梯度上升。

**习题（think_about_rft）：思考 RFT（2 分）**

回顾一下，RFT 的目标（使用常数归一化）为

$$
J_\theta = \frac{1}{Z}\sum_{x}\sum_{j=1}^{G}\mathbf{1}\{r(y^{(j)} \mid x) = 1\}\log \pi_\theta(y^{(j)} \mid x), \tag{35}
$$

其中 $x$ 是 prompt，每个 $y^{(j)}$ 表示一条回答 $y^{(j)} \overset{\text{iid}}{\sim} \pi_\theta(\cdot \mid x)$，$G$ 是我们从策略中采样的生成数量，$Z$ 是我们的常数归一化器，$r$ 是奖励函数。RFT 梯度即为 $\nabla_\theta J_\theta$。

相比之下，同策略的 Dr. GRPO 策略梯度估计量（即使用常数归一化、不做 std 归一化的 GRPO）为

$$
\frac{1}{Z}\sum_{x}\sum_{j=1}^{G}(r(y^{(j)} \mid x) - \mu)\nabla_\theta \log \pi_\theta(y^{(j)} \mid x), \tag{36}
$$

其中 $\mu$ 表示组均值 $\mu = \frac{1}{G}\sum_{j=1}^{G} r(y^{(j)} \mid x)$。假设我们的奖励函数 $r$ 是二值的，比较并对比这两个目标。它们的期望相同吗？你预期哪个方差更低？直观上，是否存在你更偏好其中一个的情形？

**交付物：** 几句话的讨论。

### 5.3 MaxRL

最后，我们将探讨一种近期方法，称为最大似然强化学习（Maximum Likelihood Reinforcement Learning），也称为 MaxRL [F. Tajwar et al., 2026]。与 GRPO 中按组标准差归一化优势、或 Dr. GRPO 中不做任何归一化不同，MaxRL 提出除以组均值。这一选择得到如下梯度估计量：

$$
\hat{g} \leftarrow \frac{1}{Z}\sum_{i=1}^{B}\sum_{j=1}^{G}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mu_i}\nabla_\theta \log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}). \tag{37}
$$

注意，在原始的 MaxRL 论文中，他们没有使用常数归一化器 $Z$，而是除以 batch 中的总 token 数 $\sum_{i=1}^{B}\sum_{j=1}^{G}\mathrm{len}(y^{(i,j)})$（此时该量依赖于 batch，而非常数）。在本次作业中，我们将改用常数归一化器，以便相对于其他基线减少变动的部分，从而更容易分离出“用 $\mu_i$ 而不是 $\mathrm{std}_i$ 做归一化”这一效应。

在下面的习题中，我们将做一些基础数学推导，以探讨不同优势归一化器的影响。直观上，除以平均奖励 $\mu_i$ 会使更困难的问题平均获得更高的权重，因为与较容易的 prompt 相比，它们更可能具有较低的 $\mu_i$。我们可以通过定义一个重加权后的期望奖励来把这一直觉形式化：

$$
J_{\theta,w} = \mathbb{E}_{x \sim \rho}[w(x, \mathrm{stopgrad}(\pi_\theta))\mathbb{E}_{y \sim \pi_\theta} r(y \mid x)], \tag{38}
$$

其中 $w(x, \mathrm{stopgrad}(\pi_\theta))$ 对 prompt $x$ 进行重加权，例如基于其难度 $\eta(x) = \mathbb{E}_{y \sim \pi_\theta} r(y \mid x)$——该难度由当前策略在 $x$ 上的期望奖励刻画；而 $\mathrm{stopgrad}$ 表示我们不会通过重加权函数求梯度。在下面的习题中，我们将为目前见过的每一种优势归一化器推导其诱导的难度重加权（difficulty reweighting）。

**习题（derive_difficulty_reweightings）：推导不同优势归一化器诱导的难度重加权（6 分）**

回顾一下，在 prompt 上汇总之后，标准策略梯度为

$$
\nabla_\theta J_\theta = \nabla_\theta \mathbb{E}_{x \sim \rho}[\mathbb{E}_{y \sim \pi_\theta} r(y \mid x)], \tag{39}
$$

其中 $\rho$ 是我们在 prompt $x$ 上的 prompt 分布，$\pi_\theta$ 表示我们的策略，$r(y \mid x)$ 表示 $y$ 是否为 $x$ 的正确回答。在本题中，我们将推导我们的 GRPO 变体所优化的替代目标（surrogate objectives），这些替代目标的形式为

$$
\nabla_\theta J_{\theta,w} = \nabla_\theta \mathbb{E}_{x \sim \rho}[w(x, \mathrm{stopgrad}(\pi_\theta))\mathbb{E}_{y \sim \pi_\theta} r(y \mid x)] \tag{40}
$$

其中 $w$ 是某种在 prompt 上的重加权（我们不会通过 $w$ 求导）。

(a) 回顾一下，Dr. GRPO 的策略梯度估计量为

$$
\mathbb{E}_{x \sim \rho}\left[\frac{1}{Z}\sum_{j=1}^{G}(r(y^{(j)} \mid x) - \mu)\nabla_\theta \log \pi_\theta(y^{(j)} \mid x)\right] \tag{41}
$$

其中 $\mu$ 表示组均值 $\mu = \frac{1}{G}\sum_{j=1}^{G} r(y^{(j)} \mid x)$。设常数归一化器 $Z = G$，并令组大小 $G \to \infty$，该估计量等价于在优化哪个重加权函数 $w$ 下的替代目标 $J_{\theta,w}$？

**交付物：** 一个以问题参数中某子集表示的表达式，并附几句话的论证。

(b) 假设使用常数归一化，GRPO 估计量与 Dr. GRPO 的不同之处在于它除以标准差：

$$
\mathbb{E}_{x \sim \rho}\left[\frac{1}{Z}\sum_{j=1}^{G}\frac{r(y^{(j)} \mid x) - \mu}{\mathrm{std}}\nabla_\theta \log \pi_\theta(y^{(j)} \mid x)\right], \tag{42}
$$

其中 $\mathrm{std}$ 表示组标准差。设常数归一化器 $Z = G$，并令组大小 $G \to \infty$，该估计量等价于在优化哪个重加权函数 $w$ 下的替代目标 $J_{\theta,w}$？

**交付物：** 一个以问题参数中某子集表示的表达式，并附几句话的论证。

(c) 而 MaxRL 除以组均值，即

$$
\mathbb{E}_{x \sim \rho}\left[\frac{1}{Z}\sum_{j=1}^{G}\frac{r(y^{(j)} \mid x) - \mu}{\mu}\nabla_\theta \log \pi_\theta(y^{(j)} \mid x)\right]. \tag{43}
$$

设常数归一化器 $Z = G$，并令组大小 $G \to \infty$，该估计量等价于在优化哪个重加权函数 $w$ 下的替代目标 $J_{\theta,w}$？

**交付物：** 一个以问题参数中某子集表示的表达式，并附几句话的论证。

**习题（think_about_advantage_normalization）：思考优势归一化（2 分）**

在跑任何实验之前，先想一想：按组标准差对组内优势做归一化、按组均值归一化，或者不做任何优势归一化，三者之间有什么区别？每种做法各有何优缺点？是否存在某些特定设置或示例，其中一种做法看起来更好？

**交付物：** 几句话的讨论。

**习题（compute_group_normalized_rewards_maxrl）：MaxRL 组归一化（0.5 分）**

**交付物：** 更新你的方法 `compute_group_normalized_rewards` 以支持 `advantage_normalizer = "mean"`。与 `advantage_normalizer = "std"` 一样，你应当给归一化器加上 `advantage_eps` 以避免除以零。

要测试你的代码，请实现 `[adapters.run_compute_group_normalized_rewards]`。然后运行 `uv run pytest -k compute_group_normalized_rewards_maxrl` 并确保你的实现通过测试。

### 5.4 实验

现在我们可以运行实验来探索这些不同的策略梯度估计量了。首先，我们需要更新 `grpo_train_step` 方法以支持这些变体——它们的组件我们已经在上文实现了。具体设置如下：

- `GRPO_constant`：`baseline = "mean"`、`advantage_normalizer = "std"`、`loss_normalization = "constant"`
- `Dr_GRPO`：`baseline = "mean"`、`advantage_normalizer = "none"`、`loss_normalization = "constant"`
- `RFT`：`baseline = "none"`、`advantage_normalizer = "none"`、`loss_normalization = "constant"`
- `MaxRL`（使用常数归一化）：`baseline = "mean"`、`advantage_normalizer = "mean"`、`loss_normalization = "constant"`

为了加速训练，请注意：一旦我们算出了各序列归一化后的优势，优势为零的序列就不需要再传入模型，因为它们对梯度的贡献为零。由于我们的奖励是二值的，序列在两种情况下优势为零：

- 若 `baseline = "mean"`，则当一组内所有序列的奖励都相同时，该组内所有序列的优势为零。
- 若 `baseline = "none"`，则任何奖励为零的序列优势都为零。

一旦我们剪掉（prune）优势为零的序列，我们还可以把 `gradient_accumulation_steps` 按相同比例减小（即保持 `microbatch_size` 不变）：例如，如果一半序列的优势为零，我们可以只走 $\frac{k}{2}$ 步梯度累积，而不是 $k$ 步。这一优化对 RFT 尤其有帮助，因为 RFT 会有相当多零奖励序列。但你要小心数学推导与实现，确保剪枝后的版本计算出的梯度与非剪枝版本相同。

**习题（grpo_train_step_variants_on_policy）：GRPO 训练步骤变体（2.5 分）**

**交付物：** 更新你的 `grpo_train_step` 方法以支持全部同策略变体（仍然是 `importance_reweighting_method = "none"`）。这些选项包括 `baseline: Literal["mean", "none"]`、`advantage_normalizer: Literal["std", "none", "mean"]` 以及 `loss_normalization: Literal["sequence", "constant"]`。此外，为了加速训练，你的方法应避免把优势为零的序列传入模型。

注意，当 `baseline = "none"` 时，错误样本得到零奖励，因而在损失中权重为零，所以没必要把它们过一遍模型。你可以利用这一事实调整实现并加速训练。

要测试你的代码，请实现 `[adapters.run_grpo_train_step]`。然后运行 `uv run pytest -k test_grpo_train_step_variants_on_policy` 并确认其通过。

现在训练步骤已经实现，我们可以运行实验来观察各方法的表现，并判断它们是否优于标准 GRPO。你应当使用与之前运行相同的超参数，以保证可比性。

**关于调超参数的说明：** 如果我们的目标是判断一种方法是否优于另一种，最符合实验规范的做法是对每种方法分别调超参数。然而调超参数很昂贵，本次作业没有那么多算力。另一种更便宜的做法是：先在基线上调好超参数，然后把它们用于新方法（例如在我们的情形中，我们在标准 GRPO 上调学习率，再把该学习率用于后续实验）。在这种情况下，如果新方法优于基线，我们仍可以声称它更好，因为次优的学习率给出了新方法在充分调参后性能的下界。但反过来，如果新方法表现更差，我们就不能声称它比基线差，因为我们没有正确地调它的超参数。

**习题（grpo_experiments_variants_on_policy）：比较不同 RL 算法的性能（8 B200 小时）（10 分）**

保持超参数与你标准 GRPO 训练运行一致（就你选择的学习率而言），以每个变体 4 个随机种子运行以下变体。你应当使用零样本 `r1_zero` prompt。

- `GRPO_constant`：标准 GRPO，但在损失汇总时使用常数归一化，而不是序列归一化。
- `Dr_GRPO`：`GRPO_constant`，但 `advantage_normalizer = "none"`。
- `RFT`：`GRPO_constant`，但 `advantage_normalizer = "none"` 且 `baseline = "none"`。注意，对于该方法，不需要把错误样本传入正在训练的模型，这应当能加速训练。
- `MaxRL`：`GRPO_constant`，但 `advantage_normalizer = "mean"`。注意，原始 MaxRL 实现按每个微批次的 token 数对损失做归一化，而我们将改用常数归一化。

与你此前运行的标准 GRPO 相比，这些方法表现如何？哪些方法的平均性能最好，哪些方法的方差最低？是否有你认为能从更多超参数调优中受益的方法？基于各次运行之间的方差，你对结论有多大的信心？

**交付物：** 评论，并用相关指标的图作为支撑。

## 6 离策略 RL

到目前为止，我们的实验和算法都是完全同策略的，也就是说，每个梯度估计量使用的样本都直接来自正在更新的模型（即每个推理批次只做 1 个训练步，且训练 batch size 等于推理 batch size）。本节我们将探讨离策略 RL：它对每个推理批次做多个训练步，有可能加速训练，但代价是潜在的不稳定性和更高的算法复杂度。

### 6.1 重要性重加权

在策略梯度的原始版本中，我们采样一批回答，然后在这些回答上走一大步 batch 梯度。但如果我们把 batch 拆成一系列小批次，然后每个小批次走一个训练步，或许能训练得更快。这种做法称为“离策略 RL”，与我们最初的“同策略 RL”（每个推理批次走一个训练步）相对。

这种做法之所以称为离策略 RL，是因为在第一个小批次步之后，当前策略已经不同于我们在推理时使用的策略。此时样本是“离策略”的或“陈旧的”：它们并非来自我们想要计算策略梯度的当前策略。按记号来说，若记推理策略为 $\pi_0$、当前策略为 $\pi_\theta$，则我们有：

$$
\mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_0(y \mid x)}[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)] \neq \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)]. \tag{44}
$$

左边是我们的“朴素”（naive）离策略估计量：我们假装回答 $y$ 来自当前策略，机械地套用相同的步骤来计算策略梯度。该式说明这个朴素估计量的期望是不正确的。

纠正这一偏差的一种方法是使用重要性重加权，它产生如下估计量：

$$
\mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_0(y \mid x)}\left[\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)}r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\right], \tag{45}
$$

其中我们应用了重要性权重 $\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)}$。这些权重的作用是提高那些对当前策略 $\pi_\theta$ 仍然相关的 $y$ 的权重，同时降低 $\pi_\theta(y \mid x)$ 较低的“陈旧”样本的权重。不难看出，这个修改后的表达式具有正确的期望：

$$
\mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_0(y \mid x)}\left[\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)}r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\right] = \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)]. \tag{46}
$$

缺点是重要性重加权会增大估计量的方差：如果重要性权重 $\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)}$ 可以大到 $C$，我们的方差也可能随之膨胀到 $C$ 倍。这个问题使得朴素的重要性重加权不适用于语言模型——其重要性权重是 $\mathrm{len}(y)$ 项的乘积，从而随回答长度呈指数增长：

$$
\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)} = \prod_{t=1}^{\mathrm{len}(y)}\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}. \tag{47}
$$

因此，与“朴素”的未加权离策略估计量（高偏差，但重加权不会引入额外方差）相比，这个重加权估计量零偏差但方差很高。下面的方法将位于二者之间，提出各种启发式方法来权衡偏差与方差。

### 6.2 PPO/GRPO 风格的重要性重加权与裁剪

#### 6.2.1 Token 级重加权

标准做法最早由 PPO [J. Schulman et al., 2017] 提出，并被 GRPO [Z. Shao et al., 2024] 采纳：做 token 级的重要性重加权，而不是序列级重加权。这一选择得到如下“未裁剪的 token 级重加权”估计量：

$$
\mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_0(y \mid x)}\left[r(y \mid x)\sum_{t=1}^{\mathrm{len}(y)}\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right]. \tag{48}
$$

注意，这个表达式与我们上面看到的“有理论依据的”序列级估计量并不相同；后者可以改写为如下形式（按时间步展开）：

$$
\mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_0(y \mid x)}\left[r(y \mid x)\left(\prod_{t=1}^{\mathrm{len}(y)}\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}\right)\sum_{t=1}^{\mathrm{len}(y)}\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right]. \tag{49}
$$

在深入分析这个修改后的表达式在做什么之前，先注意：重加权项不再随 $\mathrm{len}(y)$ 呈指数增长，从而大幅降低了方差。

与作业此前的章节一样，为了更好理解这个估计量，我们将推导它正在优化的替代目标 [T. Degris et al., 2013]。具体来说，令 $\tilde{\pi}_t$ 表示这样一个替代策略：除第 $t$ 步从 $\pi_\theta$ 采样外，其余所有时间步都从我们的旧策略 $\pi_0$ 采样：

$$
\tilde{\pi}_t(y \mid x) = \left(\prod_{s=1}^{t-1}\pi_0(y_s \mid x, y_{<s})\right)\pi_\theta(y_t \mid x, y_{<t})\left(\prod_{s=t+1}^{\mathrm{len}(y)}\pi_0(y_s \mid x, y_{<s})\right). \tag{50}
$$

那么，如果我们假设所有回答长度相同、均为 $L$，则 token 级重加权优化的正是每个 $\tilde{\pi}_t$ 下的期望奖励，即

$$
J_\theta^{\mathrm{token}} = \mathbb{E}_x\left[\sum_{t=1}^{L}\mathbb{E}_{y \sim \tilde{\pi}_t(y \mid x)}[r(y \mid x)]\right]. \tag{51}
$$

这一事实直接来自用重要性重加权项改写该替代目标：

$$
\nabla_\theta J_\theta^{\mathrm{token}} = \nabla_\theta \mathbb{E}_x\left[\sum_{t=1}^{L}\mathbb{E}_{y \sim \tilde{\pi}_t(y \mid x)}[r(y \mid x)]\right] \tag{52}
$$

$$
= \nabla_\theta \mathbb{E}_x\left[\sum_{t=1}^{L}\mathbb{E}_{y \sim \pi_0(y \mid x)}\left[\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}r(y \mid x)\right]\right] \tag{53}
$$

$$
= \mathbb{E}_x\left[\mathbb{E}_{y \sim \pi_0(y \mid x)}\left[\sum_{t=1}^{L}\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}r(y \mid x)\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right]\right], \tag{54}
$$

其中最后一步来自我们在本作业中一直使用的对数导数技巧。

这个替代目标让我们直观地看到了 token 级重加权引入的偏差。首先，对于第 $t$ 项，前缀 $y_{<t}$ 是从 $\pi_0$ 而不是从 $\pi_\theta$ 中采样的，因此它可能不能代表当前模型产生的前缀。其次，在我们从当前策略 $\pi_\theta$ 采样出 token $y_t$ 之后，后缀 $y_{>t}$ 是从 $\pi_0$ 而不是从 $\pi_\theta$ 中采样的。换句话说，当目标评估动作 $y_t$ 如何影响后续步骤时，它是基于陈旧策略 $\pi_0$ 而非当前策略 $\pi_\theta$ 的行为来评估的。这两处偏差都会被序列级重加权纠正——它正确地重加权了前缀和后缀（代价是方差增大）。直观上，$\pi_\theta$ 偏离 $\pi_0$ 越远，这些偏差就越严重。

**习题（derive_surrogate_objectives）：推导重要性重加权方法的替代目标（2 分）**

上面我们看到，token 级重要性重加权优化的是这样一类替代策略下的期望奖励：除一个位置外，其余位置都从旧策略采样。现在假设我们改为考虑一种“成对”（pairwise）的重要性重加权方法，其策略梯度估计量如下：

$$
\sum_{t=1}^{L/2}\frac{\pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t})}{\pi_0(y_{2t-1} \mid x, y_{<2t-1})\pi_0(y_{2t} \mid x, y_{<2t})}r(y \mid x)\nabla_\theta\left[\log\left(\pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t})\right)\right] \tag{55}
$$

其中 $\pi_\theta$ 是我们的当前策略，$\pi_0$ 是我们的陈旧采样策略，且 $y \sim \pi_0(y \mid x)$。该估计量优化的是什么替代目标？

**交付物：** 一个以问题参数中某子集表示的表达式，并附推导。

#### 6.2.2 裁剪

除了 token 级重加权之外，PPO 和 GRPO 引入的另一个启发式方法是对重要性权重做裁剪。正如我们上面所见，当 $\pi_\theta$ 偏离 $\pi_0$ 越远，重要性重加权的方差就越严重。我们的替代目标也告诉我们，token 级重加权的偏差同样会变得更严重。因此，为了让离策略 RL 保持稳定，我们需要确保 $\pi_\theta$ 与 $\pi_0$ 保持接近。

确保 $\pi_\theta$ 接近 $\pi_0$ 的最简单方法是减少每个推理批次的训练步数，但某些推理批次也许允许走更多步。为了从算法中榨取更多性能，我们希望在推理批次允许的范围内尽量多走步。为此，有一类方法是对重要性权重过大或过小的项做裁剪。

近期论文对于裁剪应当如何实现意见不一，但在本次作业中，我们将实现 PPO 的裁剪方法——它一直延续到 GRPO，似乎也是主流做法。首先，把 token 级重加权与标准 GRPO 目标结合起来，得到如下损失函数：

$$
J_\theta^{\text{GRPO-off-policy-noclip}} = \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mathrm{std}_i}\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}, \tag{56}
$$

其中样本来自我们的陈旧推理策略 $\pi_0$。你可以验证：对该目标求导即可得到我们上面推导出的 token 重加权策略梯度估计量，只不过带上了 GRPO 的优势与序列归一化。

现在可以给这个目标加上裁剪了。令 $A^{(i,j)} = \frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mathrm{std}_i}$ 表示 prompt $i$ 上回答 $j$ 的优势，令 $w_t^{(i,j)} = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}$ 表示第 $t$ 个重要性重加权项，则该目标裁剪后的版本如下：

$$
J_\theta^{\text{GRPO-off-policy-clip}} = \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\min\left(A^{(i,j)}w_t^{(i,j)}, A^{(i,j)}\mathrm{clip}(w_t^{(i,j)}, [1-\varepsilon, 1+\varepsilon])\right), \tag{57}
$$

其中 $\mathrm{clip}(w, [1-\varepsilon, 1+\varepsilon]) = \min(\max(w, 1-\varepsilon), 1+\varepsilon)$ 把重要性权重裁剪到区间 $[1-\varepsilon, 1+\varepsilon]$。把该目标写成如下形式会更直观一些 [J. Achiam, 2018]：

$$
J_\theta^{\text{GRPO-off-policy-clip}} = \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}
\begin{cases}
\min(w_t^{(i,j)}, 1+\varepsilon)A^{(i,j)} & \text{若 } A^{(i,j)} \geq 0\\
\max(w_t^{(i,j)}, 1-\varepsilon)A^{(i,j)} & \text{若 } A^{(i,j)} < 0
\end{cases}. \tag{58}
$$

在这个目标下，模型有动力提高高优势动作的权重，直到它把该动作的权重比旧策略高 $1+\varepsilon$。此时，$\min$ 走 $1+\varepsilon$ 这一分支，对它求导会产生零梯度。优势为负的动作类似：模型有动力降低该动作的权重，直到它把该动作的权重比旧策略低 $1-\varepsilon$，此时该动作的梯度变为零。因此，求梯度后我们得到如下策略梯度估计量：

$$
\nabla_\theta J_\theta^{\text{GRPO-off-policy-clip}} = \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\mathrm{mask}_t^{(i,j)}w_t^{(i,j)}A^{(i,j)}\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}), \tag{59}
$$

其中掩码函数为

$$
\mathrm{mask}_t^{(i,j)} =
\begin{cases}
\mathbf{1}\{w_t^{(i,j)} < 1+\varepsilon\} & \text{若 } A^{(i,j)} \geq 0\\
\mathbf{1}\{w_t^{(i,j)} > 1-\varepsilon\} & \text{若 } A^{(i,j)} < 0
\end{cases}, \tag{60}
$$

它对正优势情况下过大的重要性权重做屏蔽，对负优势情况下过小的重要性权重做屏蔽。

现在我们已经具备所需的数学，可以在损失函数中实现 `importance_reweighting_method = "noclip"` 和 `importance_reweighting_method = "grpo"`，它们应分别对应 $J_\theta^{\text{GRPO-off-policy-noclip}}$ 与 $J_\theta^{\text{GRPO-off-policy-clip}}$。与同策略情形一样，在你的损失实现中返回目标的相反数，使得梯度下降执行预期的梯度上升更新。

**习题（compute_policy_gradient_loss_off_policy）：带 token 级重加权的离策略策略梯度（1 分）**

**交付物：** 更新你的方法 `compute_policy_gradient_loss` 以支持 `importance_reweighting_method = "noclip"` 或 `"grpo"`，它们会使用 `old_log_probs` 和 `cliprange` 参数。`old_log_probs` 表示用于生成 rollout 的模型下的逐 token 对数概率，你需要往训练脚本里加几行来计算它。`cliprange` 表示裁剪强度参数 $\varepsilon$。

要测试你的代码，请实现 `[adapters.run_compute_policy_gradient_loss]`。然后运行 `uv run pytest -k test_compute_policy_gradient_loss_off_policy` 并确保测试通过。

注意：虽然裁剪在 PPO 中的动机是防止当前策略偏离旧策略太远，但它也可以被看作降低重要性重加权估计量方差的一种方式，因为我们把过大的重要性权重项压扁了。如果我们不太在意偏离旧策略，而希望在更新上更激进，那么一种更简单、更直接的控制方差的方法，是直接在梯度估计量中对重要性权重做上界裁剪：

$$
\hat{g} \leftarrow \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\min(w_t^{(i,j)}, 1+\varepsilon)A^{(i,j)}\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}), \tag{61}
$$

这里与 PPO/GRPO 不同，对于那些被提高到超过 $1+\varepsilon$ 的动作，我们仍然会取到非零梯度。这一更简单的裁剪流程由 CISPO [MiniMax et al., 2025] 提出（注：他们也按每组 token 数而非每序列长度做归一化，但为简单起见我们写出了序列归一化的目标）。你也可以选择实现 CISPO 并与其他裁剪方法做比较。

### 6.3 GSPO

如我们上面所见，token 级重加权是有偏的，因为它忽略了前缀和后缀的重加权。在 GSPO 论文 [C. Zheng et al., 2025] 中，作者发现 GRPO 不稳定，并主张我们应当改用序列级重加权。为了绕开序列级重要性权重是 $L$ 项乘积这一事实，他们直接对该表达式取 $\frac{1}{L}$ 次幂。换句话说，他们用序列上重要性权重的几何平均来重加权，而不是用乘积。结果得到如下损失函数：

$$
J_\theta^{\text{GRPO-off-policy-gspo}} = \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}\min\left(A^{(i,j)}s^{(i,j)}, A^{(i,j)}\mathrm{clip}(s^{(i,j)}, [1-\varepsilon, 1+\varepsilon])\right), \tag{62}
$$

其中我们有一个跨时间步共享的序列级重要性权重 $s^{(i,j)}$：

$$
s^{(i,j)} = \left(\prod_{t=1}^{\mathrm{len}(y^{(i,j)})}\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}\right)^{\frac{1}{\mathrm{len}(y^{(i,j)})}}. \tag{63}
$$

注意，如果不取 $\frac{1}{\mathrm{len}(y^{(i,j)})}$ 次幂、也不裁剪，这个目标就变成序列级重要性重加权的策略梯度损失。取几何平均并裁剪以引入偏差为代价降低方差。另外值得注意的是，在求梯度时，由于几何平均的幂次，我们会自然地得到序列长度归一化（为简洁起见，下式中忽略了裁剪）：

$$
\nabla_\theta J_\theta^{\text{GRPO-off-policy-gspo}} = \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}A^{(i,j)}\nabla_\theta s^{(i,j)} \tag{64}
$$

$$
= \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G}A^{(i,j)}s^{(i,j)}\frac{1}{\mathrm{len}(y^{(i,j)})}\sum_{t=1}^{\mathrm{len}(y^{(i,j)})}\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}). \tag{65}
$$

因此，如果你想把你最喜欢的常数归一化 RL 算法与 GSPO 结合（可选），你需要修改序列级重要性权重的指数。

**习题（think_about_importance_reweighting）：思考重要性重加权（2 分）**

考虑离策略 RL 的三种可能的重要性重加权策略：(a) 不做重要性重加权；(b) PPO/GRPO 风格的裁剪式 token 级重要性重加权；(c) GSPO 风格的、使用几何平均的裁剪式序列级重要性重加权。在偏差与方差的权衡上，每种方法位于谱系的什么位置？你能想到某些情形，其中一种方法直观上可能优于其他方法吗？

**交付物：** 几句话的评论。

在下面的习题中，我们将实现 GSPO 损失。记得以数值稳定的方式计算几何平均。

**习题（compute_policy_gradient_loss_off_policy_gspo）：带序列级重加权的离策略策略梯度（1 分）**

**交付物：** 更新你的方法 `compute_policy_gradient_loss` 以支持 `importance_reweighting_method = "gspo"`，它会使用 `old_log_probs` 和 `cliprange` 参数。`old_log_probs` 表示用于生成 rollout 的模型下的逐 token 对数概率，你需要往训练脚本里加几行来计算它。`cliprange` 表示裁剪强度参数 $\varepsilon$。与上面一样，返回目标的相反数，使得最小化损失等价于梯度上升。

要测试你的代码，请实现 `[adapters.run_compute_policy_gradient_loss]`。然后运行 `uv run pytest -k test_compute_policy_gradient_loss_off_policy_gspo` 并确保测试通过。

### 6.4 实验

现在我们已经具备必要的组件，可以更新 `grpo_train_step` 方法以支持离策略训练。

**习题（grpo_train_step_off_policy）：离策略 GRPO 训练步骤（2.5 分）**

**交付物：** 更新你的 `grpo_train_step` 方法以支持离策略参数（`importance_reweighting_method`、`old_log_probs`、`cliprange`）。函数现在应支持全部参数范围。

要测试你的代码，请实现 `[adapters.run_grpo_train_step]`。然后运行 `uv run pytest -k test_grpo_train_step_off_policy` 并确认其通过。

把训练变成离策略是否真的更快？我们在多大程度上损失了稳定性？哪种重加权/裁剪方法最好？我们将在下面的实验中探讨这些问题。请让超参数与之前的 RL 运行保持一致，只是现在改为 32 倍离策略（也就是对每个推理批次走 32 个训练步）：

```python
rollout_batch_size = 256
train_batch_size = 8
gradient_accumulation_steps = 1
```

此外，作为默认值，你可以使用下列裁剪范围取值（即上面推导中的 $\varepsilon$），它们取自原始论文。你也可以自行调整这些值。

- `offpolicy_clip`：`cliprange = 0.2`
- `offpolicy_gspo`：`cliprange = 3e-4`

注意，你还需要往训练脚本里加几行来计算 `old_log_probs`，以便传入你的重加权损失。

**习题（grpo_experiments_off_policy）：比较不同离策略算法的性能（8 B200 小时）（10 分）**

保持超参数与你标准 GRPO 训练运行一致（就你选择的学习率而言），以每个变体 4 个随机种子运行以下变体。你应当使用零样本 `r1_zero` prompt。如果你愿意，也可以选择你在上一节中最喜欢的 RL 算法变体，而不必坚持标准版本。

- `offpolicy_naive`：不把推理与训练 batch size 设为相等（都为 256），而是把训练 batch size 降到推理 batch size 的 1/32（$\frac{256}{32} = 8$）。记得把梯度累积步数按相同比例减小，以便继续充分利用 GPU。保持 `importance_reweighting_method = "none"`。
- `offpolicy_noclip`：`offpolicy_naive`，但 `importance_reweighting_method = "noclip"`。
- `offpolicy_clip`：`offpolicy_naive`，但 `importance_reweighting_method = "grpo"`。
- `offpolicy_gspo`：`offpolicy_naive`，但 `importance_reweighting_method = "gspo"`。

除了你已经在记录的指标之外，请务必也记录裁剪比例（clip fraction）。与你此前运行的全同策略 GRPO 相比，这些方法表现如何？转为离策略如何影响训练稳定性与各次运行间的方差？两种裁剪方法在裁剪比例上有何差异，哪一种看起来更稳定？是否有你认为能从更多超参数调优中受益的方法？基于各次运行之间的方差，你对结论有多大的信心？

**交付物：** 评论，并用相关指标的图作为支撑。

## 7 尝试你自己的策略梯度估计器

**习题（try_your_own）：尝试你自己的策略梯度估计器（10 分）**

现在你已经见识了文献中提出的各种策略梯度估计器，以及它们背后的一些理论，是时候提出你自己的了！以下是一些建议：

- 你可以尝试不同的优势估计器，从而诱导出不同的 prompt 重加权。
- 你可以尝试不同的重要性重加权策略。
- 你可以尝试在优势估计器中使用不同的奖励基线。

提出你自己的策略梯度估计器。然后，在与前面相同的 RL 设定（OLMo-2-0425-1B、GSM8K）上运行它，并使用多个随机种子、保持问题参数固定，把它与我们已经尝试过的方法（作为基线）做比较，使结果可比。请相对于目前尝试过的方法只改动一处（也就是说，应至少存在一个本作业中已覆盖的先前方法，使得你的方法只在与它相比的一处上不同）。

你所提出改动的理论依据或直觉是什么？你的改动是否优于基线？

**交付物：** 评论，并用相关指标的图作为支撑；如果有用，也可以附上数学推导来论证你的方法。

## 参考文献

[1] J. Li et al., “DataComp-LM: In search of the next generation of training sets for language models.” [Online]. Available: https://arxiv.org/abs/2406.11794

[2] T. OLMo et al., “2 OLMo 2 Furious.” [Online]. Available: https://arxiv.org/abs/2501.00656

[3] K. Cobbe et al., “Training Verifiers to Solve Math Word Problems.” [Online]. Available: https://arxiv.org/abs/2110.14168

[4] DeepSeek-AI et al., “DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.” [Online]. Available: https://arxiv.org/abs/2501.12948

[5] W. Kwon et al., “Efficient Memory Management for Large Language Model Serving with PagedAttention.” 2023.

[6] Z. Liu et al., “Understanding R1-Zero-Like Training: A Critical Perspective.” [Online]. Available: https://arxiv.org/abs/2503.20783

[7] OpenAI et al., “OpenAI o1 System Card.” [Online]. Available: https://arxiv.org/abs/2412.16720

[8] Z. Shao et al., “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.” [Online]. Available: https://arxiv.org/abs/2402.03300

[9] J. Achiam, “Spinning Up in Deep Reinforcement Learning,” 2018.

[10] N. Lambert, “Reinforcement Learning from Human Feedback.” [Online]. Available: https://rlhfbook.com/

[11] R. J. Williams, “Simple statistical gradient-following algorithms for connectionist reinforcement learning,” Machine Learning, vol. 8, no. 3–4, pp. 229–256, 1992, doi: 10.1007/BF00992696.

[12] F. Tajwar et al., “Maximum Likelihood Reinforcement Learning.” [Online]. Available: https://arxiv.org/abs/2602.02710

[13] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal Policy Optimization Algorithms.” [Online]. Available: https://arxiv.org/abs/1707.06347

[14] T. Degris, M. White, and R. S. Sutton, “Off-Policy Actor-Critic.” [Online]. Available: https://arxiv.org/abs/1205.4839

[15] J. Achiam, “Simplified PPO-Clip Objective.” [Online]. Available: https://drive.google.com/file/d/1PDzn9RPvaXjJFZkGeapMHbHGiWWW20Ey/view

[16] MiniMax et al., “MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention.” [Online]. Available: https://arxiv.org/abs/2506.13585

[17] C. Zheng et al., “Group Sequence Policy Optimization.” [Online]. Available: https://arxiv.org/abs/2507.18071
