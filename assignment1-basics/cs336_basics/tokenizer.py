import os
import regex as re
import pickle
from collections import Counter, defaultdict
from typing import Iterable, Iterator

class Tokenizer():
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens

        self.token_id = defaultdict(int, {token: tok_id for tok_id, token in vocab.items()})

        if self.special_tokens:
            for special_token in self.special_tokens:
                special_word = special_token.encode('utf-8')
                # print(special_word)
                if special_word not in self.token_id:
                    idx = len(self.vocab)
                    self.vocab[idx] = special_word
                    self.token_id[special_word] = idx
        self.PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        self.PAT = re.compile(self.PAT)

        self.merge_priority = {pair: idx for idx, pair in enumerate(self.merges)}

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):

        assert os.path.exists(vocab_filepath), f"错误：文件不存在 {vocab_filepath}"
        assert os.path.exists(merges_filepath), f"错误：文件不存在 {merges_filepath}"
        with open(vocab_filepath, "rb") as f:
            vocab_data = pickle.load(f)
            vocab = vocab_data["vocab"] 

        with open(merges_filepath, "rb") as f:
            merges_data = pickle.load(f)
            merges = merges_data["merges"]  
        
        return cls(vocab, merges, special_tokens)

    def _pre_tokenizer(self, text: str):
        pre_text = []
        # 特别说明，windows保存文件竟然存在"\r"，导致测试三出错，没招了。如果linux保存，删掉"replace"

        if self.special_tokens:
            sorted_special = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "|".join(re.escape(spe_tok) for spe_tok in sorted_special)
            pattern = re.compile(f'({pattern})')

            # parts = re.split(f'({pattern})', text)
            parts = pattern.split(text)
            # print(f"parts: {parts}")
            for part in parts:
                if part in self.special_tokens:
                    pre_text.append(part)
                    continue

                for match in self.PAT.finditer(part):
                    word = match.group(0).encode('utf-8')
                    word_bytes = tuple(bytes([b]) for b in word)
                    pre_text.append(word_bytes)
        else:
            for match in self.PAT.finditer(text):
                word = match.group(0).encode('utf-8')
                word_bytes = tuple(bytes([b]) for b in word)
                pre_text.append(word_bytes)

        return pre_text

    def _merge_word(self, word):
        # print("merge word start!")

        if len(word) < 2:
            return word
        
        word_list = list(word)
        while True:
            min_score = float('inf')
            min_pos = -1

            for i in range(len(word_list) - 1):
                pair = (word_list[i], word_list[i+1])
                score = self.merge_priority.get(pair, float('inf'))
                if score < min_score:
                    min_score = score
                    min_pos = i

            if min_pos == -1:
                break

            i = min_pos
            merged = word_list[i] + word_list[i+1]
            word_list[i:i+2] = [merged]

        word = tuple(word_list)
    
        # while True:
        #     if len(word) < 2:
        #         break
        #     i = 0
        #     best_idx = int(1e9)
        #     while i < len(word) - 1:
        #         pair = (word[i], word[i+1])
        #         if pair in self.merges:
        #             idx = self.merges.index(pair)
        #             best_idx = min(idx, best_idx)
        #         i += 1

            # if best_idx == 1e9:
            #     break
            # best_pair = self.merges[best_idx]

            # new_word = ()
            # i = 0
            # while i < len(word) - 1:
            #     pair = (word[i], word[i+1])
            #     if pair == best_pair:
            #         new_token = word[i] + word[i+1]
            #         new_word = new_word + (new_token, )
            #         i += 2
            #     else:
            #         new_word = new_word + (word[i], )
            #         i += 1
            #     if i == len(word) - 1:
            #         new_word = new_word + (word[i], )
            # word = new_word

        
        # print("merge word end!")
        return word

    def encode(self, text: str) -> list[int]:
        # print(f"token_id {self.token_id}")
        pre_text = self._pre_tokenizer(text)
        res_text = []
        # print(pre_text)
        for word in pre_text:
            # print(len(word))
            if self.special_tokens and word in self.special_tokens:
                word = word.encode('utf-8')
                res_text.append(self.token_id[word])
                continue

            # print(word)
            if len(word) < 2:
                res_text.append(self.token_id[word[0]])
                continue
            
            new_word = self._merge_word(word)
            # print(new_word)

            # if self.special_tokens and new_word in self.special_tokens:
            #     new_word = new_word.encode('utf-8')
            #     res_text.append(self.token_id[new_word])
            #     continue
            
            # for byte in new_word:
                # print(byte)
            # print(new_word)
            res_text.extend(self.token_id[byte] for byte in new_word)
        # print(f"res_text {res_text}")
        return res_text
        
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buffer = []
        for text in iterable:
            buffer.append(text)
            tokens = ''.join(buffer)
            # print(tokens)
            matches = list(self.PAT.finditer(tokens))
            if len(matches) == 1:
                continue
            token = tokens[:matches[-1].start()]
            yield from self.encode(token)
        
            buffer = [tokens[matches[-1].start():]]


            # print(f"{token} {tokens}")
            # for _id in self.encode(token):
            #     yield _id

        if buffer:
            remaining = ''.join(buffer)
            yield from self.encode(remaining)
        # if tokens:
            # for _id in self.encode(tokens):
            #     yield _id

    def decode(self, ids: list[int]) -> str:          
        b = b"".join(self.vocab[i] for i in ids)
        return b.decode("utf-8", errors="replace")

import json
import tiktoken
from tests.common import FIXTURES_PATH, gpt2_bytes_to_unicode
def get_tokenizer_from_vocab_merges_path(
    vocab_path: str | os.PathLike,
    merges_path: str | os.PathLike,
    special_tokens: list[str] | None = None,
):
    gpt2_byte_decoder = {v: k for k, v in gpt2_bytes_to_unicode().items()}
    with open(vocab_path) as vocab_f:
        gpt2_vocab = json.load(vocab_f)
    gpt2_bpe_merges = []
    with open(merges_path) as f:
        for line in f:
            cleaned_line = line.rstrip()
            if cleaned_line and len(cleaned_line.split(" ")) == 2:
                gpt2_bpe_merges.append(tuple(cleaned_line.split(" ")))
    # The GPT-2 tokenizer uses a remapped unicode encoding for bytes. Let's
    # just return the original bytes, so we don't force students to use
    # any particular encoding scheme.
    vocab = {
        gpt2_vocab_index: bytes([gpt2_byte_decoder[token] for token in gpt2_vocab_item])
        for gpt2_vocab_item, gpt2_vocab_index in gpt2_vocab.items()
    }
    # If any of the special tokens don't exist in the vocab, append them to the vocab.
    if special_tokens:
        for special_token in special_tokens:
            byte_encoded_special_token = special_token.encode("utf-8")
            if byte_encoded_special_token not in set(vocab.values()):
                vocab[len(vocab)] = byte_encoded_special_token

    merges = [
        (
            bytes([gpt2_byte_decoder[token] for token in merge_token_1]),
            bytes([gpt2_byte_decoder[token] for token in merge_token_2]),
        )
        for merge_token_1, merge_token_2 in gpt2_bpe_merges
    ]
    return Tokenizer(vocab, merges, special_tokens)

if __name__ == "__main__":
    VOCAB_PATH = "tests/fixtures/gpt2_vocab.json"
    MERGES_PATH = "tests/fixtures/gpt2_merges.txt"

    # tokenizer = get_tokenizer_from_vocab_merges_path(
    #     vocab_path=VOCAB_PATH,
    #     merges_path=MERGES_PATH,
    #     special_tokens=["<|endoftext|>"]
    # )
 
    reference_tokenizer = tiktoken.get_encoding("gpt2")
    tokenizer = get_tokenizer_from_vocab_merges_path(
        vocab_path=VOCAB_PATH, merges_path=MERGES_PATH, special_tokens=["<|endoftext|>"]
    )
    corpus_path = "tests/fixtures/tinystories_sample.txt"
    with open(corpus_path) as f:
        corpus_contents = f.read()
    reference_ids = reference_tokenizer.encode(corpus_contents, allowed_special={"<|endoftext|>"})
    all_ids = []
    with open("tests/fixtures/tinystories_sample.txt") as f:
        for _id in tokenizer.encode_iterable(f):
            all_ids.append(_id)

    assert all_ids == reference_ids

    assert tokenizer.decode(all_ids) == corpus_contents
    assert reference_tokenizer.decode(reference_ids) == corpus_contents
