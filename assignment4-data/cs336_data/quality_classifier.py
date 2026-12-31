import fasttext
from fastwarc.warc import ArchiveIterator, WarcRecordType
import re
from typing import Any

QUALITY_MODEL_PATH = "model/quality_classifier/quality_classifier.bin"

def classify_quality(text: str) -> tuple[Any, float]:
    threshold = 0.5
    model = fasttext.load_model(QUALITY_MODEL_PATH)

    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()

    labels, probs = model.predict(text, k=2)
    score_map = {lab.replace("__label__", ""): float(p) for lab, p in zip(labels, probs)}
    score = score_map.get("hq", 0.0)
    score = max(0.0, min(1.0, score))

    label = "wiki" if score >= threshold else "cc"
    return label, score