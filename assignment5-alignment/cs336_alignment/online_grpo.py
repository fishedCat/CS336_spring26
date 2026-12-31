import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizer, PreTrainedModel
from typing import Callable, Literal

def tokenize_prompt_and_output(
        prompt_strs: list[str],
        output_strs: list[str],
        tokenizer: PreTrainedTokenizer,
    ) -> dict[str, torch.Tensor]:
    '''
    tokenizer默认返回一个类字典对象，最常见的键包括：
    input_ids：将token映射为词汇表索引后的整数列表/张量。
    attention_mask：由 0 和 1 组成的列表/张量，指示模型哪些是真实token（1），哪些是填充token（0）。
    token_type_ids：在某些模型（如BERT）中用于区分句子对的第一个句子和第二个句子
    '''
    # 可能自动加入 BOS/EOS/CLS/SEP 等特殊 token
    prompt_enc = tokenizer(prompt_strs, add_special_tokens=False,)
    output_enc = tokenizer(output_strs, add_special_tokens=False,)

    prompt_ids = prompt_enc["input_ids"]
    output_ids = output_enc["input_ids"]
    prompt_masks = prompt_enc["attention_mask"]
    output_masks = output_enc["attention_mask"]
    # print(len(prompt_masks))
    # print(len(output_masks))

    inputs = []
    response_masks = []

    for prompt, output in zip(prompt_ids, output_ids):
        seq = prompt + output
        # print(f"seq : {seq}")
        inputs.append(seq)
        
    for prompt, output in zip(prompt_masks, output_masks):
        seq = [False] * len(prompt) + [bool(x) for x in output]
        # print(f"mask : {seq}")
        response_masks.append(seq)

    batch_size = len(inputs)
    max_seq_len = max((len(seq) for seq in inputs))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
        
    # 只有矩阵形式的列表才能直接转为tensor
    padded_ids = torch.full((batch_size, max_seq_len), pad_id, dtype=torch.long)
    padded_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.bool)

    for i, (seq, mask) in enumerate(zip(inputs, response_masks)):
        L = len(seq)
        # print(input_ids[i,:].shape)
        # print(len(seq))
        padded_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        padded_mask[i, :L] = torch.tensor(mask, dtype=torch.bool)


    return {
        "input_ids":  padded_ids[:,:-1],
        "labels":  padded_ids[:, 1:],
        "response_mask":  padded_mask[:, 1:],
    }

def get_response_log_probs(
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        return_token_entropy: bool = False,
    ) -> dict[str, torch.Tensor]:
    """
    返回因果语言模型逐 token 的条件对数概率，可选返回逐 token 熵。

    注意： model 若无需梯度应置于 eval + no_grad 的说明：
        这个函数的语义是“算 log_probs”，不是“做推理”。函数在训练时也可能被调用，那时恰恰需要梯度。
        如果在函数里写死 no_grad，训练路径就废了；写死 eval()，又会悄悄改掉调用者的模型状态且不恢复，是更隐蔽的 bug。
        所以常见做法是：函数保持“纯粹”，由调用方根据用途决定。即本函数不实现这个
    """
    input_ids = input_ids.to(model.device)

    # .logits 是 lm_head 线性层的原始输出，未经过 softmax / 归一化
    # 形状 (B, L, V)，V是词表的所有词的概率
    logits = model(input_ids=input_ids).logits
    # print(logits.shape)

    # 对最后一维（词表维 V）做 log_softmax，得到每个位置对全词表的对数概率
    # 用 log_softmax 而非 log(softmax(...))：数值稳定，避免 exp 下溢后 log(0) = -inf
    log_probs_all = F.log_softmax(logits, dim=-1)  # (B, L, V)
    # print(log_probs_all.shape)

    # gather：按 index 在 dim=-1 上逐位置取数,
    #   out[b, l, 0] = log_probs_all[b, l, labels[b, l]]
    # 即"取出每个位置真实 token 的对数概率"。
    # 与索引的区别：索引是 逐个地拿 idx 的值当下标去 x 里取，最后按 idx 的形状拼起来
    # 约束：index 必须与 input 维数相同，所以 labels 要 unsqueeze(-1) 由 (B,L) 变 (B,L,1)
    # gather 是分类任务取目标类别概率的惯用写法
    selected_log_probs = log_probs_all.gather(
        dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)  # (B, L)
    result = {"log_probs": selected_log_probs}

    if return_token_entropy:
        # 逐 token 熵：H[p] = -sum_v p_v · log p_v = sum_v entr(p_v)
        # 1) log_softmax 的输出 exp 后即 softmax 概率 p
        # 2) torch.special.entr(x) = -x·log(x)，逐元素算，再沿词表维求和得到熵
        # 注意：熵度量的是模型"下一 token 分布"的不确定性，
        #       不是所选 token 的 -log_prob（后者只是负对数似然，不含分布信息）。
        probs = log_probs_all.exp()                            # (B, L, V)
        token_entropy = torch.special.entr(probs).sum(dim=-1)  # (B, L)
        result["token_entropy"] = token_entropy

    return result

def compute_rollout_rewards(
        reward_fn: Callable[[str, str], dict[str, float]],  # Callable[ [参数1类型, 参数2类型],  返回类型 ]
        rollout_responses: list[str],
        repeated_ground_truths: list[str],
    ) -> tuple[torch.Tensor, dict[str, float]]:
    raw_rewards = []
    reward = 0
    format_reward = 0
    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        reward_dict = reward_fn(response, ground_truth)
        raw_rewards.append(reward_dict["answer_reward"])

        reward += reward_dict["reward"]
        format_reward += reward_dict["format_reward"]

    raw_rewards = torch.tensor(raw_rewards)
    metadata = {"reward": reward / len(raw_rewards), "format_reward": format_reward / len(raw_rewards)}
    return raw_rewards, metadata

def compute_group_normalized_rewards(
        raw_rewards: torch.Tensor,
        group_size: int,
        baseline: Literal["mean", "none"] = "mean",
        advantage_eps: float = 1e-6,
        advantage_normalizer: Literal["std", "none", "mean"] = "std",
    ) -> tuple[torch.Tensor, dict[str, float]]:

    # n_prompts_per_rollout_batch * group_size。
    rewards = raw_rewards.view(-1, group_size)
    # print(rewards)
    miu = rewards.mean(dim=-1, keepdim=True)
    
    if baseline == "mean":
        rewards -= miu
    elif baseline == "none":
        pass
    # print(rewards)
    if advantage_normalizer == "std":
        std = rewards.std(dim=-1, keepdim=True)
        rewards = rewards / (std + advantage_eps)
    elif advantage_normalizer == "none":
        pass
    elif advantage_normalizer == "mean":
        rewards = rewards / (miu + advantage_eps)
    else:
        raise NotImplementedError

    print(f"group_normalized_rewards:{rewards.flatten()}")
    return rewards.flatten(), {}

def compute_policy_gradient_loss(
        raw_rewards_or_advantages: torch.Tensor,
        policy_log_probs: torch.Tensor,
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
        old_log_probs: torch.Tensor | None = None,
        cliprange: float | None = None,
        response_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    if raw_rewards_or_advantages.dim() == 1:
        # (B,) -> (B, 1)，便于与逐 token 的 (B, L) 广播
        raw_rewards_or_advantages = raw_rewards_or_advantages.unsqueeze(-1)
    # 只是简写
    advantages = raw_rewards_or_advantages  # (B, 1)

    # 同策略（不做重要性重加权）：loss = -A * log pi_theta(y_t)
    if importance_reweighting_method == "none":
        per_token_policy_gradient_loss = advantages * policy_log_probs
        if response_mask is not None:
            # print(response_mask.shape)
            # print(response_mask)
            per_token_policy_gradient_loss = per_token_policy_gradient_loss.masked_fill(
                ~response_mask.bool(), 0.0)
        return -per_token_policy_gradient_loss, {}

    # log(pi_theta(y_t) / pi_0(y_t))，逐 token
    log_ratio = policy_log_probs - old_log_probs  # (B, L)

    if importance_reweighting_method in ("noclip", "grpo"):
        ratio = torch.exp(log_ratio)  # w_t

        if importance_reweighting_method == "noclip":
            # J = sum_t A * w_t，返回 -J 的逐 token 形式
            return -(advantages * ratio), {}

        # PPO/GRPO 裁剪：J_t = min(A * w_t, A * clip(w_t, 1-eps, 1+eps))
        eps = cliprange
        clipped_ratio = torch.clamp(ratio, min=1.0 - eps, max=1.0 + eps)
        per_token_loss = -torch.minimum(advantages * ratio, advantages * clipped_ratio)

        # clipped：逐 token 标记重要性权重 w_t 是否落在裁剪区间 [1-eps, 1+eps] 之外。
        # 对 w_t > 1+eps（或 < 1-eps）的 token，会在上面的 torch.minimum 中走裁剪分支，
        # 一旦优势方向与之相符（A>0 且 w 过大，或 A<0 且 w 过小），其梯度会被置零。
        clipped = (ratio < 1.0 - eps) | (ratio > 1.0 + eps)
        # clip_fraction：被裁剪的 token 占比，是监控离策略训练稳定性的指标。
        # 它越大说明当前策略 π_θ 偏离采样策略 π_0 越远（重要性权重越极端），
        # 大量 token 的梯度被截断，更新信号变少。
        if response_mask is not None:
            # 只在有效的回答 token 上统计，忽略 prompt 和 padding 位置：
            # 分子是被裁剪且有效的位置数，分母是有效 token 总数（clamp(min=1) 防止除零）。
            mask_b = response_mask.bool()
            clip_fraction = (clipped & mask_b).sum().float() / mask_b.sum().clamp(min=1)
        else:
            # 没有 mask 时退化为所有位置上的比例。
            clip_fraction = clipped.float().mean()

        return per_token_loss, {"clip_fraction": clip_fraction}

    if importance_reweighting_method == "gspo":
        # 序列级几何平均重要性权重：
        # s = (prod_t pi_theta(y_t)/pi_0(y_t))^(1/L) = exp(mean_t (log pi_theta - log pi_0))
        # 若给了 response_mask，只在回答 token 上取平均（数值上在对数域求和再取平均）
        if response_mask is not None:
            mask_b = response_mask.bool()
            token_counts = mask_b.sum(dim=-1, keepdim=True).clamp(min=1)
            mean_log_ratio = (log_ratio * mask_b).sum(dim=-1, keepdim=True) / token_counts
        else:
            mean_log_ratio = log_ratio.mean(dim=-1, keepdim=True)
        seq_ratio = torch.exp(mean_log_ratio)  # (B, 1)

        eps = cliprange
        clipped_seq_ratio = torch.clamp(seq_ratio, min=1.0 - eps, max=1.0 + eps)
        per_seq_loss = -torch.minimum(
            advantages * seq_ratio, advantages * clipped_seq_ratio)  # (B, 1)
        # 序列级损失在序列内所有 token 上共享同一数值，后续 aggregate 再按 mask/序列汇总
        # expand_as(other) 是广播（broadcast）操作，把当前张量广播扩展成与 other 相同的形状，返回一个视图（view），不复制数据
        per_token_loss = per_seq_loss.expand_as(policy_log_probs).clone()

        clipped = (seq_ratio < 1.0 - eps) | (seq_ratio > 1.0 + eps)
        return per_token_loss, {"clip_fraction": clipped.float().mean()}

    raise NotImplementedError

def aggregate_loss_across_microbatch(
        per_token_policy_gradient_loss: torch.Tensor,
        mask: torch.Tensor,
        loss_normalization: Literal["sequence", "constant"] = "sequence",
        normalization_constant: int | None = None,
    ) -> torch.Tensor:
    mask_b = mask.bool()
    policy_gradient_loss = per_token_policy_gradient_loss.masked_fill(~mask_b, 0.0)

    if loss_normalization == "sequence":
        # 这里不对，没有按有效 token 数归一化，mask掉的也被计数了
        # seq_loss = policy_gradient_loss.mean(dim=-1)
        # 完全被 mask 空的序列 .clamp(min=1) 可以让它不 NaN
        token_counts = mask_b.sum(dim=-1).clamp(min=1)
        seq_loss = policy_gradient_loss.sum(dim=-1) / token_counts
        loss = seq_loss.mean()
    elif loss_normalization == "constant":
        # print(f"policy_gradient_loss.shape: {policy_gradient_loss.shape}")
        loss = policy_gradient_loss.sum() / normalization_constant
    else:
        raise NotImplementedError
    
    return loss