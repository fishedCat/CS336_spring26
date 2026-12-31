import fasttext
import re

LANGUAGE_MODEL_PATH = "model/lid.176.bin"

def identify_language(text: str) -> tuple[str, float]:
    model = fasttext.load_model(LANGUAGE_MODEL_PATH)

    # fasttext 要求text必须是单行文本，不能换行
    text = text.replace("\n", " ")
    # 把连续多个空格压缩成单个
    text = re.sub(r"\s+", " ", text).strip()

    labels, scores = model.predict(text)
    label = labels[0].replace("__label__", "")
    score = float(scores[0])
    # print(label)
    # print(score)
    return label, score

if __name__ == "__main__":
    # text = "我想吃饭"
    # identify_language(text)

    import random
    from pathlib import Path
    from fastwarc.warc import ArchiveIterator, WarcRecordType

    from cs336_data.extract_text import extract_text

    warc_file = Path("example.warc.gz")

    seed = 0
    rng = random.Random(seed)
    sample_num = 20

    # 所有response文档中随机抽样
    candidate_pool = []
    with open(warc_file, "rb") as f:
        for record in ArchiveIterator(f):
            if record.record_type != WarcRecordType.response:
                continue

            text = extract_text(record.reader.read())

            preview = " ".join(text.split())[:400]
            # print(preview)
            candidate_pool.append((text, preview))

    print(f"Total valid response documents collected: {len(candidate_pool)}")

    # 随机抽取 N 个样本（无放回抽样）
    sampled = rng.sample(candidate_pool, k=sample_num)

    # 用来保存标注结果：每条 (preview, pred_label, pred_score, human_true_label)
    annotation_records = []
    eng_count_human = 0   # 人工标注为英语的数量
    error_records = []    # 预测和人工标注不一致的错误样本

    print("\n===== 开始人工标注，一共 {} 个样本 =====".format(sample_num))
    for idx, (text, preview) in enumerate(sampled, start=1):
        pred_label, pred_score = identify_language(text)
        print(f"\n【样本 {idx}/{sample_num}】")
        print(f"文本预览：{preview}")
        print(f"模型预测: {pred_label}, 置信度={pred_score:.4f}")
        # 人工输入真实语言，比如输入 en / zh / fr 等
        human_label = input("请输入该样本真实语言标签（如 en, de, zh）：").strip()
        annotation_records.append({
            "preview": preview,
            "pred": pred_label,
            "score": pred_score,
            "human": human_label
        })

        if human_label == "en":
            eng_count_human += 1
        if human_label != pred_label:
            error_records.append(annotation_records[-1])

    # ========== 输出作业要求的汇总报告 ==========
    print("\n" + "="*70)
    print("【实验报告汇总】")
    print(f"抽样总数：{sample_num}")
    print(f"人工标注为英语的样本数：{eng_count_human}")
    english_ratio = eng_count_human / sample_num
    print(f"英语占比（人工标注基准）：{english_ratio:.2%}")
    print(f"分类错误样本数量：{len(error_records)}")

    if len(error_records) > 0:
        print("\n===== 所有分类错误样本明细 =====")
        for i, err in enumerate(error_records, 1):
            print(f"\n错误{i}:")
            print(f"预测: {err['pred']}, 真实: {err['human']}, score={err['score']:.4f}")
            print(f"预览: {err['preview']}")
    else:
        print("\n✅ 本次抽样中没有分类错误！")