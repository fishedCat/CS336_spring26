import torch
from torch.optim import Optimizer
from transformers import PreTrainedTokenizer, PreTrainedModel
from typing import Callable, Literal
from cs336_alignment.online_grpo import *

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
    # print(f"repeated_prompts:{repeated_prompts}")
    # print(f"rollout_responses:{rollout_responses}")

    orig_batch_size = len(repeated_prompts)
    # 保持 microbatch_size 不变；剪掉零优势序列后，需要的梯度累积步数会自动减少。
    microbatch_size = max(1, orig_batch_size // gradient_accumulation_steps)
    # microbatch_size = math.ceil(len(input_ids) / gradient_accumulation_steps)  # 上取整
    # microbatch_size = len(input_ids) // gradient_accumulation_steps # 下取整（正确的）

    token_dict = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer,)
    input_ids = token_dict["input_ids"]
    labels = token_dict["labels"]
    response_mask = token_dict["response_mask"]

    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn, rollout_responses, repeated_ground_truths)
    rewards, _ = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer)

    # 优势为 0 的序列对梯度没有贡献，无需送入模型。
    # constant 归一化下每个 microbatch 的 loss 已经除以 Z，剪枝前后梯度与损失完全一致。
    keep_mask = rewards != 0
    if not bool(keep_mask.all()):
        input_ids = input_ids[keep_mask]
        labels = labels[keep_mask]
        response_mask = response_mask[keep_mask]
        rewards = rewards[keep_mask]
        if old_log_probs is not None:
            old_log_probs = old_log_probs[keep_mask]

    # 自动跟随`loss` 的设备和 dtype`。`None` 第一次赋值时直接取`loss.detach().clone()` ，之后累加的设备、dtype 都和`loss` 一致，不需要事先猜。
    # 注意不能简单写`total_loss = torch.zeros(())` ：它是 CPU 上的 fp32 张量，在 GPU 训练时`cpu_tensor + cuda_tensor` 会报设备不一致；
    # 而`0.0 + cuda_tensor` 因为 Python 标量不参与设备检查反而没事。
    total_loss = None
    total_tokens = 0
    entropy_sum = None

    clip_fraction_sum = 0.0
    clip_fraction_count = 0
    
    for i in range(0, len(input_ids), microbatch_size):
        input_ids_microbatch = input_ids[i:i+microbatch_size]
        labels_microbatch = labels[i:i+microbatch_size]
        response_mask_microbatch = response_mask[i:i+microbatch_size]
        rewards_microbatch = rewards[i:i+microbatch_size]
        old_log_probs_microbatch  = (old_log_probs[i:i+microbatch_size] if old_log_probs is not None else None)

        prob_dict = get_response_log_probs(
            model, input_ids_microbatch, labels_microbatch, return_token_entropy=True)
        log_probs = prob_dict["log_probs"]
        token_entropy = prob_dict["token_entropy"]

        mask_b = response_mask_microbatch.bool()
        n_tokens = int(mask_b.sum())
        total_tokens += n_tokens
        token_entropy_sum = (token_entropy * mask_b).sum().detach()
        entropy_sum = token_entropy_sum if entropy_sum is None else entropy_sum + token_entropy_sum

        policy_gradient_loss, policy_loss_metadata_microbatch = compute_policy_gradient_loss(
            rewards_microbatch, log_probs, importance_reweighting_method, 
            old_log_probs_microbatch, cliprange, response_mask_microbatch)
        

        if "clip_fraction" in policy_loss_metadata_microbatch:
            clip_fraction_sum += float(policy_loss_metadata_microbatch["clip_fraction"])
            clip_fraction_count += 1

        loss = aggregate_loss_across_microbatch(policy_gradient_loss, response_mask_microbatch, loss_normalization, normalization_constant)
        if loss_normalization == "sequence":
            # constant 归一化下不应再缩放
            # 序列归一化：按原始 batch 中的序列数重新加权，保证梯度累积等价于整 batch 平均。
            loss = loss * (len(input_ids_microbatch) / orig_batch_size)

        # Backward pass.
        loss.backward()
        if total_loss is None:
            total_loss = loss.detach().clone()
        else:
            total_loss = total_loss + loss.detach()
        # [原实现]
        # total_loss = total_loss + loss.detach()

    if total_loss is None:
        total_loss = torch.zeros(())

    # clip_grad_norm_ 会返回裁剪前的总范数（一个标量 tensor）
    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    else:
        grad_norm = None
    
    # Update weights once across entire batch.
    optimizer.step()
    # Zero gradients once across entire batch.
    optimizer.zero_grad()

    metadata: dict[str, torch.Tensor | float] = dict(reward_metadata)
    if grad_norm is not None:
        metadata["grad_norm_before_clip"] = grad_norm
    if total_tokens > 0:
        # 平均每 token 熵，熵衡量策略输出的不确定性，用来判断策略是否在正常学习
        metadata["token_entropy"] = entropy_sum / total_tokens

    if clip_fraction_count > 0:
        metadata["clip_fraction"] = clip_fraction_sum / clip_fraction_count
        
    return total_loss, metadata

if __name__ == "__main__":
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    def build_tokenizer() -> PreTrainedTokenizerFast:
        # 与 tests/conftest.py 中的 tokenizer fixture 保持完全一致
        vocab = {
            "<pad>": 0,
            "<eos>": 1,
            "<unk>": 2,
            "Hello": 3,
            "world": 4,
            "This": 5,
            "is": 6,
            "a": 7,
            "test": 8,
            "another": 9,
            "Question": 10,
            "Answer": 11,
            "Instruction": 12,
            "Response": 13,
            "###": 14,
        }
        word_tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        word_tokenizer.pre_tokenizer = Whitespace()
        return PreTrainedTokenizerFast(
            tokenizer_object=word_tokenizer,
            pad_token="<pad>",
            eos_token="<eos>",
            unk_token="<unk>",
        )

    def build_tiny_model(tokenizer: PreTrainedTokenizer) -> GPT2LMHeadModel:
        # 与 tests/conftest.py 中的 tiny_train_model fixture 保持完全一致
        torch.manual_seed(0)
        config = GPT2Config(
            vocab_size=len(tokenizer),
            n_positions=16,
            n_ctx=16,
            n_embd=8,
            n_layer=1,
            n_head=2,
            n_inner=16,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=False,
            bos_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        model = GPT2LMHeadModel(config)
        model.train()
        return model.cpu()

    def reward_fn(response: str, ground_truth: str) -> dict[str, float]:
        # 与 tests/test_grpo.py 中的 _train_step_reward_fn 保持完全一致
        del ground_truth
        reward = {
            "world": 1.0,
            "test": 0.0,
            "a test": 0.5,
            "another test": 0.0,
        }[response]
        return {
            "reward": reward,
            "format_reward": float(reward > 0),
            "answer_reward": reward,
        }

    prompts = ["Hello", "Hello", "This is", "This is"]
    responses = ["world", "test", "a test", "another test"]
    ground_truths = ["42"] * 4
    tokenizer = build_tokenizer()
    # 最后一个位置的 logits 没有“下一个 token”可预测，因此不参与 loss，old_log_probs的seq_len要减去最后一个token
    sequence_length = (
        max(
            len(tokenizer.encode(prompt)) + len(tokenizer.encode(response))
            for prompt, response in zip(prompts, responses)
        )
        - 1
    )
    print(f"seq_len: {sequence_length}")
    old_log_probs = torch.zeros((len(prompts), sequence_length), dtype=torch.float32)
    variants = [
        ("standard_on_policy", dict(baseline="mean", advantage_normalizer="std", loss_normalization="sequence")),
        ("grpo_constant", dict(baseline="mean", advantage_normalizer="std", loss_normalization="constant", normalization_constant=32)),
        ("dr_grpo", dict(baseline="mean", advantage_normalizer="none", loss_normalization="constant", normalization_constant=32)),
        ("rft", dict(baseline="none", advantage_normalizer="none", loss_normalization="constant", normalization_constant=32)),
        ("maxrl", dict(baseline="mean", advantage_normalizer="mean", loss_normalization="constant", normalization_constant=32)),
    ]

    for name, kwargs in variants:
        # if name == ""

        model = build_tiny_model(tokenizer)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        loss, metadata = grpo_train_step(
            model=model,
            tokenizer=tokenizer,
            optimizer=torch.optim.SGD(model.parameters(), lr=1e-3),
            gradient_accumulation_steps=2,
            max_grad_norm=1.0,
            reward_fn=reward_fn,
            repeated_prompts=prompts,
            rollout_responses=responses,
            repeated_ground_truths=ground_truths,
            group_size=2,
            **kwargs,
        )
        param_delta = sum(
            (p.detach() - before[n]).abs().sum().item() for n, p in model.named_parameters()
        )
        print(
            f"[{name}] loss={loss.item():.6f} "
            f"grad_norm={float(metadata['grad_norm_before_clip']):.6f} "
            f"token_entropy={float(metadata['token_entropy']):.4f} "
            f"reward={metadata['reward']:.3f} format_reward={metadata['format_reward']:.3f} "
            f"param_delta_sum={param_delta:.3e}"
        )

        break