from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

ALPACA_SFT_PROMPT_PATH = (
    Path(__file__).resolve().parent / "prompts_safety" / "alpaca_sft.prompt"
)


def _get_model_device(model: torch.nn.Module) -> torch.device:
    """取模型参数所在的设备（空参数模型回退到 CPU）。"""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _tokenize_prompt_and_response(
    tokenizer: PreTrainedTokenizerBase,
    template: str,
    prompt: str,
    response: str,
) -> tuple[list[int], list[int]]:
    """
    按 Alpaca 模板把 (prompt, response) 拆成 prompt 部分与回答部分的 token id。
    分开 tokenize 可以避免 prompt 与回答拼接处的 BPE 边界合并。
    """
    # template.split 已经把 {response} 这个占位符本身去掉了：返回的 prefix 是占位符之前的文本
    # suffix 是占位符之后的文本，其中并不含 {response} 。
    prefix, suffix = template.split("{response}")
    prompt_text = prefix.format(instruction=prompt)
    response_text = response + suffix

    prompt_ids = tokenizer.encode(prompt_text)
    # 回答部分不重复添加特殊 token（BOS 只应出现在整个序列开头），最后手动追加 EOS
    response_ids = tokenizer.encode(response_text, add_special_tokens=False)
    response_ids.append(tokenizer.eos_token_id)
    return prompt_ids, response_ids


def _sum_response_log_probs(
    model: torch.nn.Module,
    prompt_ids: list[int],
    response_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """计算 log π(response | prompt)：只对回答 token（含末尾 EOS）求条件对数概率之和。"""
    full_ids = prompt_ids + response_ids
    # 因果语言模型：用前 L-1 个 token 预测后 L-1 个 token
    input_ids = torch.tensor(full_ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    labels = torch.tensor(full_ids[1:], dtype=torch.long, device=device).unsqueeze(0)

    # labels[k] = full_ids[k+1]；属于回答的位置满足 k + 1 >= len(prompt_ids)
    response_mask = torch.zeros_like(labels, dtype=torch.float32)
    response_mask[:, len(prompt_ids) - 1 :] = 1.0

    logits = model(input_ids=input_ids).logits
    # 用 float32 做 log_softmax，避免 bf16 下的数值误差
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return (token_log_probs * response_mask).sum()


def compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    """计算单个偏好样本的 DPO 损失：

    loss = -log σ( β [ (log π_θ(y_w|x) - log π_θ(y_l|x))
                       - (log π_ref(y_w|x) - log π_ref(y_l|x)) ] )

    两个模型可能位于不同设备，这里只把输入搬到各自设备，并把损失返回到 `lm` 所在设备。
    """
    # 去掉模板文件末尾的换行符：回答后应直接跟 EOS，而不是多一个 "\n" token
    template = ALPACA_SFT_PROMPT_PATH.read_text(encoding="utf-8").rstrip("\n")
    lm_device = _get_model_device(lm)
    ref_device = _get_model_device(lm_ref)

    prompt_ids, chosen_ids = _tokenize_prompt_and_response(
        tokenizer, template, prompt, response_chosen
    )
    _, rejected_ids = _tokenize_prompt_and_response(
        tokenizer, template, prompt, response_rejected
    )

    # 正在优化的策略模型：保留计算图
    chosen_log_prob = _sum_response_log_probs(lm, prompt_ids, chosen_ids, lm_device)
    rejected_log_prob = _sum_response_log_probs(lm, prompt_ids, rejected_ids, lm_device)

    # 参考模型：不需要梯度，结果搬回 lm 所在设备
    with torch.no_grad():
        ref_chosen_log_prob = _sum_response_log_probs(
            lm_ref, prompt_ids, chosen_ids, ref_device
        ).to(lm_device)
        ref_rejected_log_prob = _sum_response_log_probs(
            lm_ref, prompt_ids, rejected_ids, ref_device
        ).to(lm_device)

    chosen_log_ratio = chosen_log_prob - ref_chosen_log_prob
    rejected_log_ratio = rejected_log_prob - ref_rejected_log_prob
    loss = -F.logsigmoid(beta * (chosen_log_ratio - rejected_log_ratio))
    return loss
