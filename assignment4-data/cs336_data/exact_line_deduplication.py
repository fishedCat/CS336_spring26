import os
import hashlib
from pathlib import Path


def exact_deduplication(input_paths: list[str], output_dir: str):
    line_count = dict()

    for file_path in input_paths:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                # 计算行的sha256哈希作为key
                h = hashlib.sha256(line.encode("utf-8")).hexdigest()
                line_count[h] = line_count.get(h, 0) + 1

    # 只保留全局唯一的行
    out_dir = Path(output_dir)

    for file_path in input_paths:
        fname = os.path.basename(file_path)
        out_path = out_dir / fname

        with open(file_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
            for line in fin:
                h = hashlib.sha256(line.encode("utf-8")).hexdigest()
                if line_count[h] == 1:
                    fout.write(line)
