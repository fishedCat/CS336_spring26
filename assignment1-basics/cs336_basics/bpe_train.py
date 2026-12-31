import os
import heapq
import regex as re
from collections import Counter, defaultdict
# -------------------------ver2 原进程池（保留：pathos import 开销大，已换成标准库 multiprocessing）----------------------------
# from multiprocessing import Pool
# from pathos.multiprocessing import ProcessingPool as Pool
import multiprocessing
import pickle
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_PAT = re.compile(PAT)
_SINGLE_BYTES = tuple(bytes([i]) for i in range(256))
# 小于该字节数的文件直接单进程预分词，避免进程池启动开销（测试用 corpus.en 仅 134KB）
_PARALLEL_THRESHOLD = 1_000_000

from typing import BinaryIO
def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def pre_tokenizer(args):
    input_path, start, end, special_tokens = args
    local_freqs = Counter()

    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start)

    # 特别说明，windows保存文件竟然存在"\r"，导致测试三出错，没招了。如果linux保存，删掉"replace"
    chunk = chunk.replace(b"\r", b"").decode("utf-8", errors="ignore")
    if special_tokens:
        pattern = "|".join(re.escape(spe_tok) for spe_tok in special_tokens)
        parts = re.split(pattern, chunk)
    else:
        parts = (chunk,)

    finditer = _PAT.finditer
    for part in parts:
        for match in finditer(part):
            local_freqs[match.group(0).encode("utf-8")] += 1

    return local_freqs

    # -------------------------ver2 原预分词实现（保留：直接以单字节 tuple 作为 key 计数）----------------------------
    # input_path, start, end, special_tokens = args
    # local_freqs = defaultdict(int)
    #
    # with open(input_path, "rb") as f:
    #     f.seek(start)
    #     chunk = f.read(end - start)
    #
    # # 特别说明，windows保存文件竟然存在"\r"，导致测试三出错，没招了。如果linux保存，删掉"replace"
    # chunk = chunk.replace(b"\r", b"").decode("utf-8", errors="ignore")
    # pattern = "|".join(re.escape(spe_tok) for spe_tok in special_tokens)
    # parts = re.split(pattern, chunk)
    #
    # for part in parts:
    #     for match in re.finditer(PAT, part):
    #         word = match.group(0).encode('utf-8')
    #         word_bytes = tuple(bytes([b]) for b in word)
    #         local_freqs[word_bytes] += 1
    #
    # return local_freqs


def bpe(input_path, vocab_size, special_tokens):
    '''
    args:
    input_path: 包含 BPE 分词器训练数据的文本文件路径
    vocab_size: 最终词表的最大大小，包括初始字节词表、合并过程中生成的词表项以及所有特殊 token
    special_tokens: 需要加入词表的字符串列表，这些特殊 token 不会以其他方式影响 BPE 的训练过程
    
    return:
    vocab: 分词器的词表，{token ID : token 对应的字节序列}
    merges: 训练过程中产生的 BPE 合并列表, (<token1>, <token2>)，表示 <token1> 与 <token2> 被合并，合并规则应当按照 创建顺序 排列
    '''
    # re.compile(PAT)
    special_tokens = special_tokens or []
    # 1. Vocabulary Initialization
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    merges = []

    vocab_index = 256
    for special_token in special_tokens:
        vocab[vocab_index] = special_token.encode('utf-8')
        vocab_index += 1

    # freqs = defaultdict(int)
    # 文件检查，必须存在且有内容
    assert os.path.exists(input_path), f"错误：文件不存在 {input_path}"
    file_size = os.path.getsize(input_path)
    assert file_size > 0, f"错误：文件为空"


    # 2. Pre-tokenization
    # GPT-2风格的基于正则表达式的预分词器 regex pre-tokenizer
    # 要求保留空格分割文本

    # 小文件直接单进程处理；大文件才切块并行，避免进程池启动开销导致耗时抖动
    num_processes = max(1, min(8, os.cpu_count() or 1))
    use_parallel = (
        file_size >= _PARALLEL_THRESHOLD
        and num_processes > 1
        and hasattr(os, "fork")
    )
    if use_parallel:
        split_token = special_tokens[0].encode("utf-8") if special_tokens else b"<|endoftext|>"
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, num_processes, split_token)
        
        tasks = [(input_path, start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
        '''
        # for partial in pool.imap(pre_tokenizer, tasks, chunksize=1000):
        # for partial in pool.imap(pre_tokenizer, tasks, chunksize=1):
        for partial in pool.imap(pre_tokenizer, tasks, chunksize=100):
            merged.update(partial)
        freqs = defaultdict(int, merged)
        '''
        merged = Counter()
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(processes=min(num_processes, len(tasks))) as pool:
            for partial in pool.imap_unordered(pre_tokenizer, tasks):
                merged.update(partial)
    else:
        merged = pre_tokenizer((input_path, 0, file_size, special_tokens))

    # -------------------------ver2 Parallel pre-tokenizer（原实现，保留：小文件也会起进程池，耗时不稳）----------------------------
    # with open(input_path, "rb") as f:
    #     # num_processes = 8
    #     # num_chunk = num_processes * 32
    #     num_processes = 4
    #     num_chunk = num_processes
    #     boundaries = find_chunk_boundaries(f, num_chunk, b"<|endoftext|>")
    #
    #     # print(boundaries)
    #     # The following is a serial implementation, but you can parallelize this
    #     # by sending each start/end pair to a set of processes.
    #
    # 奇妙的加速：2275s -> 506s
    # merged = Counter()
    # with Pool(processes=num_processes, maxtasksperchild=8) as pool:
    #     # for start, end in zip(boundaries[:-1], boundaries[1:]):
    #         # res = pool.apply_async(pre_tokenizer, (input_path, start, end, special_tokens, ))
    #         # for k,v in res.get().items():
    #         #     freqs[k] += v
    #     tasks = [(input_path, start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
    #     # for partial in pool.imap(pre_tokenizer, tasks, chunksize=1000):
    #     # for partial in pool.imap(pre_tokenizer, tasks, chunksize=1):
    #     for partial in pool.imap(pre_tokenizer, tasks, chunksize=100):
    #         merged.update(partial)
    # freqs = defaultdict(int, merged)

    # -------------------------ver3 Merges（当前启用：惰性堆 + 一轮只聚合更新一次）----------------------------
    # 3. Merges
    '''
    总结: 为什么写不出来？
    问题出在更新词汇表 + 合并规则
    1. 希望缩减复杂度，减少计算。如果用最简单的方法可以写出来
        改进的时候又犯了这个错误，要一步一步来，用最简单的逻辑完成它，比一直想更优的方法更好
        不要跳步！不要跳步！不要跳步！
    2. 不熟悉tuple和dict(defaultdict)的操作，没有更新的方法，只能重新构建
    '''
    # word 统一用“单字节 bytes 组成的 tuple”表示；计数阶段用原始 bytes 做 key，减少对象创建
    freqs = {}
    for word_bytes, freq in merged.items():
        if len(word_bytes) < 2:
            continue
        word = tuple(_SINGLE_BYTES[b] for b in word_bytes)
        freqs[word] = freqs.get(word, 0) + freq

    bytes_word = defaultdict(set)
    byte_freqs = defaultdict(int)

    for word, freq in freqs.items():
        for i in range(len(word) - 1):
            p = (word[i], word[i + 1])
            byte_freqs[p] += freq
            bytes_word[p].add(word)

    # -------------------------ver2 原 Merge 实现（保留：每轮对全部 pair 做 max 扫描，O(pair 数 × merge 数)）----------------------------
    # freqs = defaultdict(int)
    #
    # # -------------------------ver1 simple BPE----------------------------------------------------
    # # with open(input_path, "r", encoding="utf-8") as f:
    # #     text = f.read()
    #
    # # pattern = "|".join(re.escape(spe_tok) for spe_tok in special_tokens)
    # # parts = re.split(pattern, text)
    #
    # # for part in parts:
    # #     for match in re.finditer(PAT, part):
    # #         word = match.group(0).encode('utf-8')
    # #         word_bytes = tuple(bytes([b]) for b in word)
    # #         freqs[word_bytes] += 1
    #
    # # 3. Merges
    # bytes_word = {}
    # byte_freqs = defaultdict(int)
    #
    # for word, freq in freqs.items():
    #     if len(word) < 2:
    #         continue
    #     for i in range(len(word)-1):
    #         p = ((word[i], word[i+1]))
    #         byte_freqs[p] += freq
    #         # flag = bytes_word.get(p)
    #         if p not in bytes_word:
    #             bytes_word[p] = {word}
    #         else:
    #             bytes_word[p].add(word)
    #
    # ===========================下面代码的ver 3在下方======================================
    # while len(vocab) < vocab_size:
    #
    #     if not byte_freqs:
    #         break
    #
    #     best_pair, best_count = max(byte_freqs.items(), key=lambda x: (x[1], x[0]))
    #     new_token = best_pair[0] + best_pair[1]
    #     # print(f"best_pair {best_pair} new_token {new_token}")
    #     # return vocab, merges
    #     merges.append(best_pair)
    #     vocab[vocab_index] = new_token
    #     vocab_index += 1
    #
    #     merge_words = bytes_word[best_pair]
    #     new_words = defaultdict(int)
    #
    #     for word in list(merge_words):
    #         word_freq = freqs[word]
    #         del freqs[word]
    #         pair_num = defaultdict(int)
    #         temp_word: tuple(bytes) = ()
    #
    #         i = 0
    #         while i < len(word):
    #             if i<len(word)-1:
    #                 p = (word[i], word[i+1])
    #                 pair_num[p] += 1
    #
    #             i += 1
    #
    #         for pairs, freq in pair_num.items():
    #             if pairs in bytes_word:
    #                 bytes_word[pairs].discard(word)
    #                 if not bytes_word[pairs]:
    #                     del bytes_word[pairs]
    #             byte_freqs[pairs] -= freq * word_freq
    #
    #         i = 0
    #         while i < len(word):
    #             if i<len(word)-1 and (word[i], word[i+1]) == best_pair:
    #                 temp_word = temp_word + (new_token,)
    #                 i += 2
    #             else:
    #                 temp_word = temp_word + (word[i],)
    #                 i += 1
    #
    #         new_words[temp_word] += word_freq
    #
    #     for new_word, word_freq in new_words.items():
    #         freqs[new_word] += word_freq
    #
    #         pair_num = defaultdict(int)
    #         i = 0
    #         while i < len(new_word):
    #             if i<len(new_word)-1:
    #                 p = (new_word[i], new_word[i+1])
    #                 pair_num[p] += 1
    #
    #             i += 1
    #
    #         for pairs, freq in pair_num.items():
    #             # flag = bytes_word.get(pairs)
    #             if pairs not in bytes_word:
    #                 bytes_word[pairs] = {new_word}
    #             else:
    #                 bytes_word[pairs].add(new_word)
    #             byte_freqs[pairs] += freq * word_freq

    # 用惰性堆维护 pair 的频率，替代每轮对全部 pair 做 max 扫描
    # 把 bytes token 映射为保序的非负整数 rank，使 pair 的比较退化为纯整数比较（C 层完成）
    max_word_len = max((len(w) for w in merged if len(w) >= 2), default=1)
    base = 257 ** max_word_len
    pad = tuple(257 ** (max_word_len - i) for i in range(max_word_len + 1))

    tok_rank = {}
    for i in range(256):
        b = _SINGLE_BYTES[i]
        tok_rank[b] = (i + 1) * pad[1]

    def pair_rank(pair):
        r1 = tok_rank.get(pair[0])
        if r1 is None:
            r1 = 0
            for b in pair[0]:
                r1 = r1 * 257 + (b + 1)
            r1 *= pad[len(pair[0])]
            tok_rank[pair[0]] = r1
        r2 = tok_rank.get(pair[1])
        if r2 is None:
            r2 = 0
            for b in pair[1]:
                r2 = r2 * 257 + (b + 1)
            r2 *= pad[len(pair[1])]
            tok_rank[pair[1]] = r2
        return r1 * base + r2

    heap = [(-count, -pair_rank(pair), pair) for pair, count in byte_freqs.items() if count > 0]
    heapq.heapify(heap)
    heappush = heapq.heappush
    heappop = heapq.heappop

    while len(vocab) < vocab_size:
        best_pair = None
        while heap:
            neg_count, neg_pr, pair = heap[0]
            if byte_freqs.get(pair, 0) == -neg_count:
                best_pair = pair
                break
            heappop(heap)
        if best_pair is None:
            break
        heappop(heap)

        new_token = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        vocab[vocab_index] = new_token
        vocab_index += 1

        merge_words = bytes_word.pop(best_pair)
        new_words = {}
        pair_delta = {}
        bp0, bp1 = best_pair
        deltas_get = pair_delta.get

        for word in merge_words:
            word_freq = freqs.pop(word)
            pair_num = {}
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                pair_num[p] = pair_num.get(p, 0) + 1

            for p, freq in pair_num.items():
                pair_delta[p] = deltas_get(p, 0) - freq * word_freq
                words_set = bytes_word.get(p)
                if words_set is not None:
                    words_set.discard(word)
                    if not words_set:
                        del bytes_word[p]

            temp_word = []
            i = 0
            word_len = len(word)
            while i < word_len:
                if i < word_len - 1 and word[i] == bp0 and word[i + 1] == bp1:
                    temp_word.append(new_token)
                    i += 2
                else:
                    temp_word.append(word[i])
                    i += 1
            temp_word = tuple(temp_word)
            new_words[temp_word] = new_words.get(temp_word, 0) + word_freq

        for new_word, word_freq in new_words.items():
            freqs[new_word] = freqs.get(new_word, 0) + word_freq
            pair_num = {}
            for i in range(len(new_word) - 1):
                p = (new_word[i], new_word[i + 1])
                pair_num[p] = pair_num.get(p, 0) + 1

            for p, freq in pair_num.items():
                pair_delta[p] = deltas_get(p, 0) + freq * word_freq
                bytes_word[p].add(new_word)

        # 每个 pair 在一轮合并中只更新一次计数、只入堆一次，避免大量过期堆元素
        for p, delta in pair_delta.items():
            if delta == 0:
                continue
            cnt = byte_freqs.get(p, 0) + delta
            if cnt > 0:
                byte_freqs[p] = cnt
                heappush(heap, (-cnt, -pair_rank(p), p))
            else:
                byte_freqs.pop(p, None)

    return vocab, merges

if __name__ == "__main__":
    # input_path = "data/TinyStoriesV2-GPT4-valid.txt"
    input_path = "data/owt_train.txt"
    # with open(input_path, "r", encoding="utf-8") as f:
    #     text = f.read()

    # special_tokens = ["<|endoftext|>"]
    # vocab, merges = bpe(input_path, 300, special_tokens)
    # print(merges)
    # print(vocab.values())

    import time
    import psutil
    process = psutil.Process()
    mem_before = process.memory_info().rss / 1024 / 1024  # MB
    start_time = time.time()
    vocab, merges = bpe(
        input_path=input_path,
        vocab_size=32_000,
        special_tokens=["<|endoftext|>"],
    )
    end_time = time.time()

    with open("model/bpe_owt_vocab.pkl", "wb") as f:
        pickle.dump({
            "vocab": vocab
        }, f)
    with open("model/bpe_owt_merges.pkl", "wb") as f:
        pickle.dump({
            "merges": merges
        }, f)

    train_seconds = end_time - start_time
    train_hours = train_seconds / 3600
    mem_after = process.memory_info().rss / 1024 / 1024
    mem_used = mem_after - mem_before

    # with open("model/bpe_vocab.pkl", "rb") as f:
    #     vocab_data = pickle.load(f)
    #     vocab = vocab_data["vocab"] 

    # with open("model/bpe_merges.pkl", "rb") as f:
    #     merges_data = pickle.load(f)
    #     merges = merges_data["merges"]  

    max_token_id, max_token_bytes = max(vocab.items(), key=lambda kv: len(kv[1]))
    max_token = max_token_bytes.decode("utf-8", errors="replace")
    # ===================== 打印结果 =====================
    print("\n" + "="*50)
    print(f"训练总耗时：{train_seconds:.2f} 秒 ≈ {train_hours:.4f} 小时")
    print(f"训练内存占用：{mem_used:.2f} MB")
    print(f"词表最长 token：{max_token}")
    print(f"最长 token 长度：{len(max_token_bytes)}")
    print("="*50)
