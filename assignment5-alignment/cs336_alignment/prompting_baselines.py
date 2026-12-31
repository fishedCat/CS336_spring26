import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from cs336_alignment.vllm_utils import VLLMServer

# [原实现] MODEL_ID = "model/"
# 模型权重已迁移到 model/olmo/（OLMo-2-0425-1B）
MODEL_ID = "model/olmo"

ROOT_DIR = Path(__file__).resolve().parents[1]
PROMPTS_PATH = Path("cs336_alignment/prompts")
RESULTS_DIR = ROOT_DIR / "res"

# The r1_zero prompts ask the model to close its answer with </answer>.
STOP = ["</answer>"]

PROMPT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "question_only": {
        "prompt_file": PROMPTS_PATH / "question_only.prompt",
        "reward_fn": question_only_reward_fn,
    },
    "r1_zero": {
        "prompt_file": PROMPTS_PATH / "r1_zero.prompt",
        "reward_fn": r1_zero_reward_fn,
    },
    "r1_zero_three_shot": {
        "prompt_file": PROMPTS_PATH / "r1_zero_three_shot_gsm8k.prompt",
        "reward_fn": r1_zero_reward_fn,
    },
}

def prompting(
    vllm: VLLMServer,
    sampling_params: dict,
    batch_size: int,

    prompts: List[str],
    prompt_name: str = "",
    questions: Optional[List[str]] = None,
    ground_truths: Optional[List[str]] = None,

    reward_fn: Optional[Callable[[str, str], Dict[str, float]]] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:

    completions = vllm.generate_completions(
        prompts=prompts,
        sampling_params=sampling_params,
        batch_size=batch_size,
    )

    metrics: Dict[str, Any] = {
        "num_examples": len(prompts),
        "accuracy": None,
        "format_rate": None,
        "num_truncated": sum(1 for c in completions if c.finish_reason == "length"),
    }
    category_counts = {
        "correct (format=1, answer=1)": 0,
        "formatted but incorrect (format=1, answer=0)": 0,
        "unformatted (format=0, answer=0)": 0,
    }
    records: List[Dict[str, Any]] = []


    total_answer_reward = 0.0
    total_format_reward = 0.0
    for i, completion in enumerate(completions):
        rewards = reward_fn(completion.text, ground_truths[i])
        format_reward = rewards["format_reward"]
        answer_reward = rewards["answer_reward"]
        total_format_reward += format_reward
        total_answer_reward += answer_reward

        if format_reward == 1.0 and answer_reward == 1.0:
            category = "correct (format=1, answer=1)"
        elif format_reward == 1.0 and answer_reward == 0.0:
            category = "formatted but incorrect (format=1, answer=0)"
        else:
            category = "unformatted (format=0, answer=0)"
        category_counts[category] += 1

        records.append(
            {
                "index": i,
                "question": questions[i] if questions is not None else None,
                "prompt": prompts[i],
                "response": completion.text,
                "ground_truth": ground_truths[i],
                "format_reward": format_reward,
                "answer_reward": answer_reward,
                "reward": rewards["reward"],
                "category": category,
                "num_response_tokens": len(completion.token_ids),
                "finish_reason": completion.finish_reason,
            }
        )

    metrics["accuracy"] = total_answer_reward / len(completions)
    metrics["format_rate"] = total_format_reward / len(completions)


    payload = {
        "prompt_name": prompt_name,
        "model_id": vllm.model_id,
        "sampling_params": sampling_params,
        "metrics": metrics,
        "category_counts": category_counts,
        "results": records,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(records)} results to {output_path}")

    return payload


def print_summary(prompt_name: str, payload: Dict[str, Any]) -> None:
    metrics = payload["metrics"]
    print(f"\n=== {prompt_name} ===")
    if metrics["accuracy"] is not None:
        print(f"  accuracy (answer reward) : {metrics['accuracy']:.4f}")
        print(f"  format rate              : {metrics['format_rate']:.4f}")

    print(f"  truncated (max_tokens)   : {metrics['num_truncated']}/{metrics['num_examples']}")
    for category, count in payload["category_counts"].items():
        print(f"  {category}: {count}")


def print_examples(payload: Dict[str, Any], max_per_category: int = 2) -> None:
    shown = {
        "formatted but incorrect (format=1, answer=0)": 0,
        "unformatted (format=0, answer=0)": 0,
    }
    for record in payload["results"]:
        category = record.get("category")
        if category not in shown or shown[category] >= max_per_category:
            continue
        shown[category] += 1
        print(f"\n--- example ({category}) ---")
        print(f"question: {record['question']}")
        print(f"ground truth: {record['ground_truth']}")
        print(f"response: {record['response'][:1000]}")


if __name__ == "__main__":
    vllm = VLLMServer(model_id=MODEL_ID)
    vllm.start()

    train_file = "data/gsm8k/train.jsonl"
    test_file = "data/gsm8k/test.jsonl"

    sampling_params = {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 512,
        "n": 1,
        "seed": 0,
    }
    sampling_params["stop"] = ["</answer>"]
    sampling_params["include_stop_str_in_output"] = True
    batch_size = 16

    questions: List[str] = []
    ground_truths: List[str] = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            example = json.loads(line)

            questions.append(example["question"])
            ground_truths.append(example["answer"].split("####")[-1].strip())
    
    summary: Dict[str, Dict[str, Any]] = {}
    for prompt_name, config in PROMPT_CONFIGS.items():
        template = config["prompt_file"].read_text(encoding="utf-8")
        prompts = [template.format(question=question) for question in questions]

        payload = prompting(
            vllm=vllm,
            sampling_params=sampling_params,
            batch_size=batch_size,

            prompts=prompts,
            prompt_name=prompt_name,
            questions=questions,
            ground_truths=ground_truths,

            reward_fn=config["reward_fn"],
            output_path=RESULTS_DIR / f"{prompt_name}.json",
        )

        print_summary(prompt_name, payload)
        # print_examples(payload)
        summary[prompt_name] = {
                "metrics": payload["metrics"],
                "category_counts": payload["category_counts"],
        }


    with (RESULTS_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== comparison ===")
    for prompt_name, item in summary.items():
        print(
            f"{prompt_name:24s} accuracy={item['metrics']['accuracy']:.4f} "
            f"format_rate={item['metrics']['format_rate']:.4f}"
        )
    print(f"\nSaved summary to {RESULTS_DIR / 'summary.json'}")
