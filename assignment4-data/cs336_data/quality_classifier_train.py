from collections import Counter
import fasttext
from fastwarc.warc import ArchiveIterator, WarcRecordType

def count_labels(train_path) -> Counter:
    c = Counter()
    with open(train_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # fastText supervised format: "__label__X <text...>"
            parts = line.split(maxsplit=1)
            if parts and parts[0].startswith("__label__"):
                c[parts[0]] += 1
    return c

if __name__ == "__main__":
    train_data = "model/quality_classifier/quality_train.txt"
    save_path = "model/quality_classifier/quality_classifier.bin"

    label_counts = count_labels(train_data)
    total = sum(label_counts.values())
    print(f"Total samples: {total}")
    print(f"Label distribution: {dict(label_counts)}")

    model = fasttext.train_supervised(input=train_data)
    model.save_model(save_path)

    n_test, precision, recall = model.test(train_data)
    print(f"Train-set test: n={n_test} precision@1={precision:.4f} recall@1={recall:.4f}")
