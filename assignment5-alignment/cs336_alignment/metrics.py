import re
from typing import Any

# 匹配 "The correct answer is B" / "The correct answer is **B**" / "The correct answer is (B)" 等写法
_MMLU_ANSWER_PATTERN = re.compile(
    r"The correct answer is\s*(?:\*\*)?\(?([A-D])\)?(?:\*\*)?",
    re.IGNORECASE,
)

# 匹配整数、小数与带千分位逗号的数字（如 -12、3.5、1,000）
_NUMBER_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_mmlu_response(mmlu_example: dict[str, Any], model_output: str) -> str | None:
    """
    把模型对 MMLU 题目的生成结果解析为预测的选项字母（A/B/C/D），无法解析时返回 None。
    """
    # mmlu_example 目前只用于保持接口一致，实际没什么用
    match = _MMLU_ANSWER_PATTERN.search(model_output)
    if match is None:
        return None
    return match.group(1).upper()


def parse_gsm8k_response(model_output: str) -> str | None:
    """
    把模型对 GSM8K 题目的生成结果解析为预测数值：取输出中出现的最后一个数字。
    """
    matches = _NUMBER_PATTERN.findall(model_output)
    if not matches:
        return None
    # 去掉千分位逗号，便于后续按数值比较
    return matches[-1].replace(",", "")
