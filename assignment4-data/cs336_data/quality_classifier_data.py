import random
import re
from pathlib import Path
from typing import Iterable, List

from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.extract_text import extract_text
from cs336_data.language_identification import identify_language
from cs336_data.gopher_quality import gopher_quality_filter

def get_warc_text(warc_file: Path, max_docs: int) -> Iterable[str]:
    text_num = 0
    with open(warc_file, "rb") as f:
        for record in ArchiveIterator(f):
            if record.record_type != WarcRecordType.response:
                continue

            text = extract_text(record.reader.read())
            text_num += 1
            yield text

            if text_num >= max_docs:
                break


def filter_text(text: str, filter_threshold: float = 0.6) -> bool:
    label, score = identify_language(text)
    if label != "en" or score < filter_threshold:
        return False

    if not gopher_quality_filter(text):
        return False

    return True

if __name__ == "__main__":
    seed = 0
    rng = random.Random(seed)
    
    pos_warc_file = Path("model/quality_classifier/pos_10000.warc.gz")
    neg_warc_file = Path("example.warc.gz")
    max_docs = 10000

    pos_lines = []
    neg_lines = []

    # Collect positives
    for text in get_warc_text(pos_warc_file, max_docs):
        if not text:
            continue
        if not filter_text(text):
            continue

        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text).strip()
        line = text[: max_docs]
        if line:
            pos_lines.append(f"__label__hq {line}")

    # Collect negatives
    for text in get_warc_text(neg_warc_file, max_docs):
        if not text:
            continue
        if not filter_text(text):
            continue

        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text).strip()
        line = text[: max_docs]
        if line:
            neg_lines.append(f"__label__lq {line}")


    # m = min(len(pos_lines), len(neg_lines))
    # if len(pos_lines) > m:
    #     pos_lines = rng.sample(pos_lines, m)
    # if len(neg_lines) > m:
    #     neg_lines = rng.sample(neg_lines, m)

    save_path = Path("model/quality_classifier/quality_train.txt")
    with save_path.open("w", encoding="utf-8") as f:
        for x in pos_lines:
            f.write(x + "\n")
        for x in neg_lines:
            f.write(x + "\n")

    print(f"pos_kept={len(pos_lines)} neg_kept={len(neg_lines)}")
    print(f"wrote: {save_path.resolve()}")
