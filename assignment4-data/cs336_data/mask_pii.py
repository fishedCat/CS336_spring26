import re
from typing import Tuple, List, Dict

EMAIL_PATTERN = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'

def mask_emails(text: str) -> tuple[str, int]:
    pattern = re.compile(EMAIL_PATTERN)
    masked_text, mask_num = pattern.subn(r'|||EMAIL_ADDRESS|||', text)
    return masked_text, mask_num

PHONE_PATTERN = r'(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)'


def mask_phone_numbers(text: str) -> tuple[str, int]:
    pattern = re.compile(PHONE_PATTERN)
    masked_text, mask_num = pattern.subn(r'|||PHONE_NUMBER|||', text)
    return masked_text, mask_num

IP_PATTERN = r'(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\d)(?!\.\d)'

def mask_ips(text: str) -> tuple[str, int]:
    pattern = re.compile(IP_PATTERN)
    masked_text, mask_num = pattern.subn(r'|||IP_ADDRESS|||', text)
    return masked_text, mask_num

def mask_all_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """串联三个mask函数，返回掩码文本 + 各类型命中数量"""
    cnt = {}
    t, cnt["email"] = mask_emails(text)
    t, cnt["phone"] = mask_phone_numbers(t)
    t, cnt["ip"] = mask_ips(t)
    return t, cnt

if __name__ == "__main__":
    import random
    from pathlib import Path
    from cs336_data.extract_text import extract_text
    from fastwarc.warc import ArchiveIterator, WarcRecordType

    warc_file = Path("example.warc.gz")
    # 只保存【至少有一处PII被替换】的样本
    hit_samples: List[Dict] = []

    with open(warc_file, "rb") as f:
        for record in ArchiveIterator(f):
            if record.record_type != WarcRecordType.response:
                continue

            raw_payload = record.reader.read()
            text = extract_text(raw_payload)
            masked_text, counts = mask_all_pii(text)
            total_hit = sum(counts.values())

            if total_hit > 0:
                hit_samples.append({
                    "original_text": text,
                    "masked_text": masked_text,
                    "hit_counts": counts
                })

    print(f"总共收集到存在PII替换的样本：{len(hit_samples)}")
    if not hit_samples:
        print("没有命中任何PII，结束。")
    else:
        sample_num = min(20, len(hit_samples))
        selected = random.sample(hit_samples, k=sample_num)
        print(f"\n===== 随机抽取 {sample_num} 个替换样本 =====")
        for idx, item in enumerate(selected, start=1):
            print(f"\n【样本 {idx}】")
            print(f"命中统计: {item['hit_counts']}")
            print("--- 原文片段 ---")
            print(item["original_text"][:600] + ("..." if len(item["original_text"]) > 600 else ""))
            print("--- 掩码后片段 ---")
            print(item["masked_text"][:600] + ("..." if len(item["masked_text"]) > 600 else ""))