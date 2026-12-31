from fastwarc.warc import ArchiveIterator, WarcRecordType

from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def extract_text(html_bytes: bytes) -> str:
    encode = detect_encoding(html_bytes)
    html_str = html_bytes.decode(encode, errors="replace")

    text = extract_plain_text(html_str)
    return text


def load_wet_records(wet_file_path: str) -> dict[str, str]:
    """
    读取 WET 文件，返回 dict: warc_record_id -> pre-extracted text
    WET record type 是 WarcRecordType.conversion
    """
    wet_map = {}
    with open(wet_file_path, "rb") as f:
        for record in ArchiveIterator(f):
            if record.record_type == WarcRecordType.conversion:
                rid = record.headers.get("WARC-Record-ID")
                if rid is None:
                    continue

                wet_text = extract_text(record.reader.read())
                wet_map[rid] = wet_text

    return wet_map

def compare_warc_vs_wet(warc_path: str, wet_path: str):
    wet_dict = load_wet_records(wet_path)
    print(f"WET 一共加载 {len(wet_dict)} 条记录\n")

    matched = 0
    not_match = 0

    with open(warc_path, "rb") as f:
        for record in ArchiveIterator(f):
            if record.record_type != WarcRecordType.response:
                continue

            rid = record.headers.get("WARC-Record-ID")
            if rid not in wet_dict:
                not_match += 1
                continue

            extracted_text = extract_text(record.reader.read())
            wet_text = wet_dict[rid]

            matched += 1
            print("=" * 60)
            print(f"WARC-Record-ID: {rid}")
            print("【从WARC HTML提取的文本】")
            print(extracted_text[:500])  # 只打印前500字符
            print("\n【WET文本】")
            print(wet_text[:500])
            print("=" * 60 + "\n")

            if matched >= 3:
                break

    print(f"\n汇总：匹配到 {matched} 条；WARC response 在WET中找不到对应记录：{not_match}")

if __name__ == "__main__":
    warc_file = "example.warc.gz"
    wet_file = "example.warc.wet.gz"

    compare_warc_vs_wet(warc_file, wet_file)