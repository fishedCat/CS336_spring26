from nltk.tokenize import sent_tokenize
from nltk.tokenize import word_tokenize

def gopher_quality_filter(text: str) -> bool:
    # 单词
    words = word_tokenize(text)

    words_num = len(words)
    if words_num < 50 or words_num > 10_0000:
        return False
    
    words_len = sum(len(word) for word in words)
    word_char = words_len / words_num 
    if word_char < 3 or word_char > 10:
        return False

    lines = text.splitlines()
    ellipsis_end = 0
    for line in lines:
        # 先strip行尾空白，再判断
        if line.rstrip().endswith("..."):
            ellipsis_end += 1

    ellipsis_ratio = ellipsis_end / len(lines)
    if ellipsis_ratio > 0.3:
        return False

    words_letter = 0
    for w in words:
        if any(c.isalpha() for c in w):
            words_letter += 1
    letter_ratio = words_letter / words_num
    if letter_ratio < 0.8:
        return False

    return True

if __name__ == "__main__":
    # import nltk
    # nltk.download('punkt_tab')

    import random
    from pathlib import Path
    from fastwarc.warc import ArchiveIterator, WarcRecordType
    from cs336_data.extract_text import extract_text

    warc_file = Path("example.warc.gz")
    sample_num = 20
    # sample_num = 2

    text_samples = []
    with open(warc_file, "rb") as f:
        for record in ArchiveIterator(f):
            if record.record_type != WarcRecordType.response:
                continue
            raw_html = record.reader.read()
            text = extract_text(raw_html)

            text_samples.append(text)
    print(f"一共抽取到有效文本记录：{len(text_samples)} 条\n")

    selected_samples = random.sample(text_samples, k=sample_num)

    # 逐个打印样本，方便人工对比主观判断
    for idx, txt in enumerate(selected_samples, start=1):
        res = gopher_quality_filter(txt)
        preview = txt[:600].replace("\n", " ")
        print(f"===== 样本 {idx} =====")
        print(f"Gopher结果：{res}")
        print(f"文本预览：{preview}...")