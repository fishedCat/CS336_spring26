"""
脚本流程：初始化 vLLM 服务器、wandb、数据集、模型与优化器，然后重复：
同步权重到 vLLM -> 采样训练 rollout -> 在训练 batch 上做策略梯度 -> 定期验证。

运行（2 张 GPU：训练用 cuda:0，vLLM 用 cuda:1）：
    uv run python -m cs336_alignment.grpo
"""
# 让所有类型注解在运行时不再立即求值，而是以字符串形式保存
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable

import torch
from torch.optim import AdamW

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from cs336_alignment.grpo_train import grpo_train_step
from cs336_alignment.vllm_utils import VLLMServer

PROMPTS_DIR = Path("cs336_alignment") / "prompts"
PROMPT_CONFIGS: dict[str, dict] = {
    "question_only": {
        "prompt_file": PROMPTS_DIR / "question_only.prompt",
        "reward_fn": question_only_reward_fn,
    },
    "r1_zero": {
        "prompt_file": PROMPTS_DIR / "r1_zero.prompt",
        "reward_fn": r1_zero_reward_fn,
    },
    "r1_zero_three_shot": {
        "prompt_file": PROMPTS_DIR / "r1_zero_three_shot_gsm8k.prompt",
        "reward_fn": r1_zero_reward_fn,
    },
}
STOP = ["</answer>"]

# 训练 rollout 时每个请求只放一个 prompt（n=group_size），以保证返回顺序为
# [prompt_0 的 group_size 条, prompt_1 的 group_size 条, ...]，与
# compute_group_normalized_rewards 中 view(-1, group_size) 的分组一致。
ROLLOUT_GENERATE_BATCH_SIZE = 1

def load_examples(path: str, limit: int) -> tuple[list[str], list[str]]:
    """读取 GSM8K jsonl，返回 (questions, ground_truths)。"""
    questions: list[str] = []
    ground_truths: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            example = json.loads(line)
            questions.append(example["question"])
            ground_truths.append(example["answer"].split("####")[-1].strip())
            if 0 < limit <= len(questions):
                break
    if not questions:
        raise ValueError(f"从 {path} 没有读到任何样本。")
    return questions, ground_truths


def resolve_prompt(prompt_arg: str) -> tuple[str, str, Callable[[str, str], dict[str, float]]]:
    """把 prompt 名称解析为 (名称, 模板字符串, 奖励函数)。"""
    if prompt_arg in PROMPT_CONFIGS:
        config = PROMPT_CONFIGS[prompt_arg]
        template = Path(config["prompt_file"]).read_text(encoding="utf-8")
        return prompt_arg, template, config["reward_fn"]

    path = Path(prompt_arg)
    if not path.is_file():
        raise FileNotFoundError(
            f"未知 prompt {prompt_arg!r}；可选名称 {list(PROMPT_CONFIGS)}，或传入 .prompt 文件路径。"
        )
    template = path.read_text(encoding="utf-8")
    reward_fn = r1_zero_reward_fn if "r1" in path.stem else question_only_reward_fn
    return path.stem, template, reward_fn


def make_sampling_params(temperature: float, max_tokens: int, n: int, seed: int) -> dict:
    return {
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "n": n,
        "seed": seed,
        "stop": STOP,
        "include_stop_str_in_output": True,
    }


class ShuffledBatchSampler:
    """按 epoch 打乱后不重复地取样本下标，用完后重新洗牌。"""

    def __init__(self, num_examples: int, rng: random.Random):
        self.num_examples = num_examples
        self.rng = rng
        self._queue: list[int] = []

    def next_batch(self, batch_size: int) -> list[int]:
        while len(self._queue) < batch_size:
            epoch = list(range(self.num_examples))
            self.rng.shuffle(epoch)
            self._queue.extend(epoch)
        batch, self._queue = self._queue[:batch_size], self._queue[batch_size:]
        return batch


def pass_at_k(raw_rewards: torch.Tensor, group_size: int, ks: tuple[int, ...]) -> dict[str, float]:
    """组内前 k 条 rollout 中至少有一条正确的 prompt 比例。"""
    grouped = raw_rewards.view(-1, group_size)
    metrics: dict[str, float] = {}
    for k in ks:
        if k <= group_size:
            success = grouped[:, :k].max(dim=-1).values > 0
            metrics[f"pass@{k}"] = success.float().mean().item()
    return metrics


def evaluate(
    vllm: VLLMServer,
    template: str,
    questions: list[str],
    ground_truths: list[str],
    reward_fn: Callable[[str, str], dict[str, float]],
    sampling_params: dict,
    batch_size: int,
) -> tuple[dict[str, float], list[dict]]:
    """在验证集上生成一条回答并计算奖励 / 格式 / 回答长度等指标。"""
    prompts = [template.format(question=question) for question in questions]
    completions = vllm.generate_completions(prompts, sampling_params, batch_size=batch_size)
    if len(completions) != len(prompts):
        raise RuntimeError(
            f"vLLM 返回了 {len(completions)} 条结果，但期望 {len(prompts)} 条（验证集 n 应为 1）。"
        )

    records: list[dict] = []
    total_reward = 0.0
    total_format = 0.0
    total_answer = 0.0
    total_tokens = 0
    num_truncated = 0

    for question, prompt, completion, ground_truth in zip(questions, prompts, completions, ground_truths):
        rewards = reward_fn(completion.text, ground_truth)
        num_tokens = len(completion.token_ids)
        if num_tokens == 0:
            num_tokens = len(completion.text.split())

        total_reward += rewards["reward"]
        total_format += rewards["format_reward"]
        total_answer += rewards["answer_reward"]
        total_tokens += num_tokens
        num_truncated += int(completion.finish_reason == "length")

        records.append(
            {
                "question": question,
                "prompt": prompt,
                "ground_truth": ground_truth,
                "response": completion.text,
                "reward": rewards["reward"],
                "format_reward": rewards["format_reward"],
                "answer_reward": rewards["answer_reward"],
                "num_response_tokens": num_tokens,
                "finish_reason": completion.finish_reason,
            }
        )

    n = len(records)
    metrics = {
        "reward": total_reward / n,
        "format_reward": total_format / n,
        "accuracy": total_answer / n,
        "response_length": total_tokens / n,
        "truncated_fraction": num_truncated / n,
    }
    return metrics, records


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def init_wandb(use_wandb: bool, project: str, name: str | None, config: dict):
    if not use_wandb:
        return None
    try:
        import wandb
    except ImportError:
        print("[warn] wandb 未安装，指标只打印到标准输出。")
        return None
    return wandb.init(project=project, name=name, config=config)


def log_metrics(wandb_run, metrics: dict[str, float], step: int) -> None:
    formatted = " ".join(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
                         for key, value in metrics.items())
    print(f"[step {step}] {formatted}", flush=True)
    if wandb_run is not None:
        wandb_run.log(metrics, step=step)


if __name__ == "__main__":
    # ================== 模型与数据 ==================
    # [原实现] model_id = "allenai/OLMo-2-0425-1B"
    # 改为指向本地已下载的权重目录，避免联网下载
    model_id = "model/olmo"
    prompt_name = "r1_zero"  # 可选 question_only / r1_zero / r1_zero_three_shot，或 .prompt 文件路径
    train_file = "data/gsm8k/train.jsonl"
    val_file = "data/gsm8k/test.jsonl"
    n_train_examples = 6400
    n_val_examples = 1024
    output_dir = None  # None 表示 experiments/grpo_<prompt>_seed<seed>

    # ================== 训练超参数（作业建议值） ==================
    num_rollout_steps = 200
    learning_rate = 1e-5
    rollout_batch_size = 256  # rollout 数量（回答数），不是 prompt 数
    group_size = 8  # 每个 prompt 采样的回答数 G
    gradient_accumulation_steps = 32
    sampling_temperature = 1.0
    sampling_max_tokens = 512
    max_grad_norm = 1.0
    seed = 0

    # ================== 验证 ==================
    eval_every = 10  # 每多少个 rollout step 验证一次（step 1 也会验证作为基线）
    val_temperature = 1.0
    val_generate_batch_size = 32
    save_val_generations = True

    # ================== 日志与保存 ==================
    log_rollouts_every = 40  # 每多少个 step 保存一次训练 rollout
    use_wandb = True
    wandb_project = "cs336-a5-grpo"
    wandb_run_name = None
    save_final_model = True

    # ================== 设备 ==================
    policy_device = "cuda:0"  # HF 模型 + 优化器所在 GPU（训练）
    vllm_gpu = 1  # vLLM 服务器所在 GPU（推理）

    # ================== 以下为训练循环，一般不需要修改 ==================
    if rollout_batch_size % group_size != 0:
        raise ValueError("rollout_batch_size 必须能被 group_size 整除。")
    if rollout_batch_size % gradient_accumulation_steps != 0:
        raise ValueError("rollout_batch_size 必须能被 gradient_accumulation_steps 整除。")

    torch.manual_seed(seed)
    random.seed(seed)

    prompt_name, template, reward_fn = resolve_prompt(prompt_name)
    train_questions, train_ground_truths = load_examples(train_file, n_train_examples)
    val_questions, val_ground_truths = load_examples(val_file, n_val_examples)

    output_dir = Path(output_dir) if output_dir else Path("experiments") / f"grpo_{prompt_name}_seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    n_prompts_per_batch = rollout_batch_size // group_size

    print(f"模型: {model_id}")
    print(f"prompt: {prompt_name}（{len(template)} 字符）")
    print(f"训练样本: {len(train_questions)}，验证样本: {len(val_questions)}")
    print(f"每个 rollout batch: {n_prompts_per_batch} 个 prompt x {group_size} 条回答 = {rollout_batch_size}")
    print(f"输出目录: {output_dir}")

    model, tokenizer = get_model_and_tokenizer(model_id, policy_device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.0)

    vllm = VLLMServer(model_id=model_id, gpu=vllm_gpu, seed=seed)
    vllm.start()
    vllm.init_weight_sync(policy_device)

    wandb_config = {
        "model": model_id,
        "prompt": prompt_name,
        "n_train_examples": n_train_examples,
        "n_val_examples": n_val_examples,
        "num_rollout_steps": num_rollout_steps,
        "learning_rate": learning_rate,
        "rollout_batch_size": rollout_batch_size,
        "group_size": group_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "sampling_temperature": sampling_temperature,
        "sampling_max_tokens": sampling_max_tokens,
        "max_grad_norm": max_grad_norm,
        "seed": seed,
    }
    wandb_run = init_wandb(use_wandb, wandb_project, wandb_run_name, wandb_config)
    rng = random.Random(seed)
    sampler = ShuffledBatchSampler(len(train_questions), rng)

    train_sampling_params = make_sampling_params(
        temperature=sampling_temperature,
        max_tokens=sampling_max_tokens,
        n=group_size,
        seed=seed,
    )
    val_sampling_params = make_sampling_params(
        temperature=val_temperature,
        max_tokens=sampling_max_tokens,
        n=1,
        seed=seed,
    )

    try:
        for step in range(1, num_rollout_steps + 1):
            step_start = time.time()

            # 1) 把当前策略权重同步到 vLLM。
            vllm.sync_policy_weights(model)

            # 2) 定期验证（step 1 先测基线）。
            should_eval = (step - 1) % eval_every == 0 or step == num_rollout_steps
            if should_eval:
                val_metrics, val_records = evaluate(
                    vllm=vllm,
                    template=template,
                    questions=val_questions,
                    ground_truths=val_ground_truths,
                    reward_fn=reward_fn,
                    sampling_params=val_sampling_params,
                    batch_size=val_generate_batch_size,
                )
                log_metrics(wandb_run, {f"val/{key}": value for key, value in val_metrics.items()}, step)
                payload = {"step": step, "prompt_name": prompt_name, "metrics": val_metrics}
                if save_val_generations:
                    payload["generations"] = val_records
                save_json(output_dir / "eval" / f"step_{step:04d}.json", payload)

            # 3) 采样一个 rollout batch 的训练 prompt。
            indices = sampler.next_batch(n_prompts_per_batch)
            questions = [train_questions[i] for i in indices]
            ground_truths = [train_ground_truths[i] for i in indices]
            prompts = [template.format(question=question) for question in questions]

            train_sampling_params["seed"] = seed + step
            completions = vllm.generate_completions(
                prompts,
                train_sampling_params,
                batch_size=ROLLOUT_GENERATE_BATCH_SIZE,
            )
            if len(completions) != rollout_batch_size:
                raise RuntimeError(
                    f"vLLM 返回了 {len(completions)} 条 rollout，但期望 {rollout_batch_size} 条。"
                )

            rollout_responses = [completion.text for completion in completions]
            repeated_prompts = [prompt for prompt in prompts for _ in range(group_size)]
            repeated_ground_truths = [gt for gt in ground_truths for _ in range(group_size)]

            # 4) 记录训练奖励（训练步内部会再算一次奖励用于优势）。
            reward_dicts = [
                reward_fn(response, ground_truth)
                for response, ground_truth in zip(rollout_responses, repeated_ground_truths)
            ]
            raw_rewards = torch.tensor([d["answer_reward"] for d in reward_dicts], dtype=torch.float32)
            response_lengths = torch.tensor(
                [len(completion.token_ids) if completion.token_ids else len(completion.text.split())
                 for completion in completions],
                dtype=torch.float32,
            )
            num_truncated = sum(1 for completion in completions if completion.finish_reason == "length")

            # 5) 在训练 batch 上做一次策略梯度更新。
            loss, train_metadata = grpo_train_step(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                gradient_accumulation_steps=gradient_accumulation_steps,
                max_grad_norm=max_grad_norm,
                reward_fn=reward_fn,
                repeated_prompts=repeated_prompts,
                rollout_responses=rollout_responses,
                repeated_ground_truths=repeated_ground_truths,
                group_size=group_size,
            )

            train_metrics = {
                "train/loss": float(loss.detach()),
                "train/reward": sum(d["reward"] for d in reward_dicts) / len(reward_dicts),
                "train/format_reward": sum(d["format_reward"] for d in reward_dicts) / len(reward_dicts),
                "train/answer_reward": raw_rewards.mean().item(),
                "train/response_length": response_lengths.mean().item(),
                "train/truncated_fraction": num_truncated / len(completions),
                "train/step_time": time.time() - step_start,
            }
            for name, value in pass_at_k(raw_rewards, group_size, ks=(1, 2, 4, 8)).items():
                train_metrics[f"train/{name}"] = value
            for name, value in train_metadata.items():
                if torch.is_tensor(value):
                    value = value.item()
                train_metrics[f"train/{name}"] = value
            log_metrics(wandb_run, train_metrics, step)

            # 6) 定期保存训练 rollout，便于定性检查模型行为。
            if log_rollouts_every > 0 and step % log_rollouts_every == 0:
                rollout_payload = {
                    "step": step,
                    "prompt_name": prompt_name,
                    "metrics": train_metrics,
                    "rollouts": [
                        {
                            "question": questions[i // group_size],
                            "prompt": repeated_prompts[i],
                            "ground_truth": repeated_ground_truths[i],
                            "response": rollout_responses[i],
                            "reward": reward_dicts[i]["reward"],
                            "format_reward": reward_dicts[i]["format_reward"],
                            "answer_reward": reward_dicts[i]["answer_reward"],
                            "num_response_tokens": response_lengths[i].item(),
                            "finish_reason": completions[i].finish_reason,
                        }
                        for i in range(len(rollout_responses))
                    ],
                }
                save_json(output_dir / "rollouts" / f"step_{step:04d}.json", rollout_payload)
                print(f"[step {step}] 已保存 {len(rollout_responses)} 条训练 rollout 到 {output_dir / 'rollouts'}", flush=True)

        if save_final_model:
            save_dir = output_dir / "final"
            model.save_pretrained(save_directory=save_dir)
            tokenizer.save_pretrained(save_directory=save_dir)
            print(f"最终模型已保存到 {save_dir}")

    finally:
        vllm.stop()
        if wandb_run is not None:
            wandb_run.finish()
