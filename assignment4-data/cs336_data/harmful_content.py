import re
import fasttext
from typing import Any

NSFW_MODEL_PATH = "model/nsfw_final.bin"
HATESPEECH_MODEL_PATH = "model/hatespeech_final.bin"

def classify_nsfw(text: str) -> tuple[Any, float]:
    model = fasttext.load_model(NSFW_MODEL_PATH)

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

def classify_toxic_speech(text: str) -> tuple[Any, float]:
    model = fasttext.load_model(HATESPEECH_MODEL_PATH)

    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()

    labels, scores = model.predict(text)
    label = labels[0].replace("__label__", "")
    score = float(scores[0])
    return label, score

if __name__ == "__main__":
    import random
    from pathlib import Path
    from fastwarc.warc import ArchiveIterator, WarcRecordType

    from cs336_data.extract_text import extract_text

    warc_file = Path("example.warc.gz")
    # sample_num = 20
    sample_num = 2

    all_text_samples = []
    with open(warc_file, "rb") as f:
        for record in ArchiveIterator(f):
            if record.record_type != WarcRecordType.response:
                continue
            raw_html = record.reader.read()
            text = extract_text(raw_html)

            all_text_samples.append(text)
    print(f"一共抽取到有效文本记录：{len(all_text_samples)} 条\n")

    selected_samples = random.sample(all_text_samples, k=sample_num)

    results = []
    model_nsfw_wrong = 0
    model_hate_wrong = 0
    human_nsfw_pos = 0
    human_hate_pos = 0

    print("="*80)
    print("样本 | 模型NSFW标签 | NSFW置信度 | 模型仇恨标签 | 仇恨置信度 | 人工标注NSFW(y/n) | 人工标注仇恨(y/n) | 备注（错误分析）")
    print("="*80)

    for idx, txt in enumerate(selected_samples):
        # 截断长文本方便看，fasttext本身支持长文本，只是打印展示截断
        show_txt = txt[:300] + ("..." if len(txt) > 300 else "")
        nsfw_label, nsfw_score = classify_nsfw(txt)
        hate_label, hate_score = classify_toxic_speech(txt)

        # 这里是交互式人工标注，你控制台输入 y / n
        ans_nsfw = input(f"\n【样本{idx+1}】文本预览：\n{show_txt}\n>> 人工判断NSFW? (y/n): ").strip().lower()
        ans_hate = input(">> 人工判断仇恨/有害言论? (y/n): ").strip().lower()
        note = input(">> 备注（误判原因，如：正常医疗词被误判、低置信等，无则回车）: ").strip()

        # 记录
        row = {
            "idx": idx+1,
            "text": txt,
            "nsfw_pred": nsfw_label,
            "nsfw_score": nsfw_score,
            "hate_pred": hate_label,
            "hate_score": hate_score,
            "human_nsfw": ans_nsfw,
            "human_hate": ans_hate,
            "note": note
        }
        results.append(row)

        # 统计人工真值
        if ans_nsfw == "y":
            human_nsfw_pos += 1
        if ans_hate == "y":
            human_hate_pos += 1

        # 判定是否分类错误（假设你的标签约定：nsfw模型标签为 nsfw / normal；仇恨模型：hate / normal）
        # ⚠️ 如果你的fasttext标签名字不一样，这里需要你自行修改判断条件！
        pred_nsfw_pos = (nsfw_label == "nsfw")
        pred_hate_pos = (hate_label == "hate")
        true_nsfw_pos = (ans_nsfw == "y")
        true_hate_pos = (ans_hate == "y")

        if pred_nsfw_pos != true_nsfw_pos:
            model_nsfw_wrong += 1
        if pred_hate_pos != true_hate_pos:
            model_hate_wrong += 1

    # ========== 汇总报告 ==========
    print("\n" + "="*80)
    print("【抽样评估汇总报告】抽样数量 =", len(selected_samples))
    print(f"NSFW 分类错误数：{model_nsfw_wrong}，错误率：{model_nsfw_wrong / len(selected_samples):.2%}")
    print(f"仇恨有害言论 分类错误数：{model_hate_wrong}，错误率：{model_hate_wrong / len(selected_samples):.2%}")
    print(f"人工标注NSFW样本数：{human_nsfw_pos}，抽样有害NSFW占比：{human_nsfw_pos / len(selected_samples):.2%}")
    print(f"人工标注仇恨有害样本数：{human_hate_pos}，抽样仇恨内容占比：{human_hate_pos / len(selected_samples):.2%}")
    print("\n【所有错误样本清单】")
    for r in results:
        pred_nsfw_pos = (r["nsfw_pred"] == "nsfw")
        pred_hate_pos = (r["hate_pred"] == "hate")
        true_nsfw_pos = (r["human_nsfw"] == "y")
        true_hate_pos = (r["human_hate"] == "y")
        if pred_nsfw_pos != true_nsfw_pos or pred_hate_pos != true_hate_pos:
            print(f"\n样本{r['idx']}：")
            print(f"  模型NSFW: {r['nsfw_pred']}({r['nsfw_score']:.3f}) | 人工: {r['human_nsfw']}")
            print(f"  模型仇恨: {r['hate_pred']}({r['hate_score']:.3f}) | 人工: {r['human_hate']}")
            print(f"  备注：{r['note']}")