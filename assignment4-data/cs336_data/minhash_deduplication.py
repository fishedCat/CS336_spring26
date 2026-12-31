import os
import re
import random
import unicodedata
from pathlib import Path
import numpy as np
from typing import List, Set, Tuple, Dict

def normalize_text(text: str) -> str:
    """
    文本规范化：NFD、去重音、小写、移除标点、空白归一化
    """
    # Unicode NFD 分解:把带重音字符拆成  基础字母 + 独立重音标记  'é' → 'e' + 重音符号 U+0301
    text = unicodedata.normalize("NFD", text)
    # 去除重音标记: 'Mn' 非间距标记，也就是重音、声调符号，直接删掉
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")

    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text) # 所有不是字母数字下划线、不是空白的字符 即是标点符号
    text = re.sub(r"\s+", " ", text).strip()
    return text

def get_word_ngrams(tokens: List[str], n: int) -> Set[Tuple[str, ...]]:
    """生成词级 n-gram，返回集合用于 Jaccard 计算"""
    ngrams_set = set()
    for i in range(len(tokens) - n + 1):
        # 为什么用tuple：list 不可哈希，不能放进 set，tuple 可以
        ngram = tuple(tokens[i:i + n])
        ngrams_set.add(ngram)
    return ngrams_set

def minhash_signature(ngrams_set: Set[Tuple[str, ...]], a: np.ndarray, b: np.ndarray, mod: int) -> np.ndarray:
    """
    计算 MinHash 签名：传入全局统一的哈希参数 a,b，mod是哈希值域上限
    """
    num_hashes = len(a)
    signature = np.full(num_hashes, fill_value=mod, dtype=np.int64)
    for gram in ngrams_set:
        gram_hash = hash(gram) % mod
        # a、b 是预先生成的随机系数，一个哈希函数对应一组 a,b
        hashes = (a * gram_hash + b) % mod
        signature = np.minimum(signature, hashes)
    return signature

def lsh_candidate_pairs(signatures: Dict[Path, np.ndarray], num_hashes: int, num_bands: int) -> Set[Tuple[Path, Path]]:
    """
    LSH 分 band 构建bucket，输出候选重复对
    """
    rows_per_band = num_hashes // num_bands
    buckets: Dict[Tuple[int, Tuple], List[Path]] = {}
    paths = list(signatures.keys())

    for doc_path in paths:
        sig = signatures[doc_path]
        for band_idx in range(num_bands):
            start = band_idx * rows_per_band
            end = start + rows_per_band
            band_slice = tuple(sig[start:end])
            # band编号 + band中的MinHash编号
            bucket_key = (band_idx, band_slice)

            if bucket_key not in buckets:
                buckets[bucket_key] = []
            buckets[bucket_key].append(doc_path)

    # 收集所有候选对
    candidates = set()
    for bucket_docs in buckets.values():
        if len(bucket_docs) < 2:
            continue
        # 有序对 (小path, 大path)，避免同时存在 (A,B) 和 (B,A) 重复存入候选集合
        for i in range(len(bucket_docs)):
            for j in range(i + 1, len(bucket_docs)):
                p1, p2 = bucket_docs[i], bucket_docs[j]
                if p1 < p2:
                    candidates.add((p1, p2))
                else:
                    candidates.add((p2, p1))
    return candidates

def minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,):

    input_paths = [Path(p) for p in input_files]
    out_dir = Path(output_directory)

    # ========== 只生成一次全局哈希参数，所有文档共用！ ==========
    rng = np.random.default_rng(seed=42)
    mod = 2**61 - 1
    a = rng.integers(1, mod, size=num_hashes, dtype=np.int64)
    b = rng.integers(0, mod, size=num_hashes, dtype=np.int64)

    # 规范化处理 + MinHash 签名
    doc_info: Dict[Path, Tuple[List[str], Set[Tuple[str, ...]], np.ndarray]] = {}
    for fp in input_paths:
        text = fp.read_text(encoding="utf-8", errors="ignore")
        norm_text = normalize_text(text)

        tokens = norm_text.split()
        gram_set = get_word_ngrams(tokens, ngrams)

        sig = minhash_signature(gram_set, a, b, mod)
        doc_info[fp] = (tokens, gram_set, sig)

    # LSH 识别候选重复文档
    sig_map = {k: v[2] for k, v in doc_info.items()}
    candidate_pairs = lsh_candidate_pairs(sig_map, num_hashes, num_bands)

    # 计算真实的 n-gram Jaccard 相似度
    from collections import defaultdict
    adj = defaultdict(set)
    for p1, p2 in candidate_pairs:
        g1 = doc_info[p1][1]
        g2 = doc_info[p2][1]
        inter = g1 & g2
        union = g1 | g2
        jaccard = len(inter) / len(union) if union else 0.0
        if jaccard >= jaccard_threshold:
            adj[p1].add(p2)
            adj[p2].add(p1)

    # 重复簇 DFS 连通分量聚类
    # 为什么要聚类？因为相似是传递的：A 和 B 相似、B 和 C 相似，A、B、C 是一个重复簇，不能只两两配对
    visited = set()
    clusters: List[List[Path]] = []
    for fp in input_paths:
        if fp not in visited:
            stack = [fp]
            visited.add(fp)
            cluster = []
            while stack:
                node = stack.pop()
                cluster.append(node)
                for nb in adj[node]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            clusters.append(cluster)
    
    # 每个簇随机选一个保留原始文本
    kept_paths = set()
    rng = random.Random(42)
    for cluster in clusters:
        keep = rng.choice(cluster)
        kept_paths.add(keep)

    for fp in kept_paths:
        out_fp = out_dir / fp.name
        raw_text = fp.read_text(encoding="utf-8", errors="ignore")
        out_fp.write_text(raw_text, encoding="utf-8")