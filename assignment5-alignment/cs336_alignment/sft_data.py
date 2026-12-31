import gzip
import json
import os
import random
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

# 训练时使用的 Alpaca 指令微调模板
ALPACA_SFT_PROMPT_PATH = (
    Path(__file__).resolve().parent / "prompts_safety" / "alpaca_sft.prompt"
)


def _open_text(path: str | os.PathLike) -> Iterator[str]:
    """打开 jsonl / jsonl.gz 文本文件（按后缀判断是否 gzip 压缩）。"""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


class PackedSFTDataset(Dataset):
    """把指令微调数据打包成定长序列的 PyTorch Dataset。

    处理流程：
    1. 读取 jsonl（每行含 `prompt` 和 `response`），可选先打乱文档顺序；
    2. 用 Alpaca 模板把每个样本格式化成一段文本，tokenize 后在回答末尾追加 EOS 作为文档分隔符；
    3. 把所有文档的 token 拼成一条长流，切成互不重叠、长度为 `seq_length + 1` 的窗口：
       `input_ids` 取前 `seq_length` 个 token，`labels` 取后 `seq_length` 个 token（即整体右移一位）。
       最后一个不完整窗口丢弃。
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        dataset_path: str | os.PathLike,
        seq_length: int,
        shuffle: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.dataset_path = dataset_path
        self.seq_length = seq_length
        self.shuffle = shuffle

        # 模板文件末尾带一个换行符，这里去掉它：
        # 文档应以 "{response}" 结尾后紧跟 EOS，而不是在 EOS 前多一个 "\n" token
        template = ALPACA_SFT_PROMPT_PATH.read_text(encoding="utf-8").rstrip("\n")

        # 读取所有文档
        documents: list[dict[str, str]] = []
        with _open_text(dataset_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                documents.append(json.loads(line))

        # 文档在拼接前是否打乱
        if shuffle:
            random.shuffle(documents)

        # 逐文档 tokenize 并在回答后追加 EOS，然后拼接成一条 token 长流
        eos_token_id = tokenizer.eos_token_id
        all_token_ids: list[int] = []
        for document in documents:
            text = template.format(
                instruction=document["prompt"], response=document["response"]
            )
            all_token_ids.extend(tokenizer.encode(text))
            all_token_ids.append(eos_token_id)

        self.token_ids = torch.tensor(all_token_ids, dtype=torch.long)

        # 每个样本消耗 seq_length 个输入 token，同时需要多 1 个 token 作为最后位置的 label；
        # 因此窗口数为 (总长度 - 1) // seq_length，末尾不足的部分丢弃
        if len(self.token_ids) < 2:
            self.num_examples = 0
        else:
            self.num_examples = (len(self.token_ids) - 1) // seq_length

    def __len__(self) -> int:
        return self.num_examples

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        # 越界时抛 IndexError，保证 `for x in dataset` 这类依赖序列协议迭代能正常终止
        if not 0 <= i < self.num_examples:
            raise IndexError(i)
        
        start = i * self.seq_length
        input_ids = self.token_ids[start : start + self.seq_length]
        labels = self.token_ids[start + 1 : start + self.seq_length + 1]
        return {"input_ids": input_ids, "labels": labels}


def iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """
    返回一个按 batch_size 组批、可迭代一个 epoch 的 DataLoader。
    """
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
