"""사전학습 데이터 준비: Project Gutenberg 의 영어 소설(퍼블릭 도메인)을 GPT-1 BPE 로 토큰화.

    python prepare_data.py

GPT-1 은 BooksCorpus(미출간 소설 7,000권, 약 8억 단어)로 학습했다.
여기서는 같은 '소설' 도메인의 고전 소설 수십 권(약 수백만 토큰)으로 작게 따라 해 본다.

결과: data/books/train.bin, val.bin  (uint16 토큰 id 배열, 책 단위로 나눔)
"""
import re
from pathlib import Path

import numpy as np
import requests
from tokenizers import Tokenizer

from pretrained import download as download_gpt_file

DATA = Path(__file__).resolve().parent / "data" / "books"
RAW = DATA / "raw"
URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"

# (Gutenberg id, 제목)
BOOKS = [
    (1342, "Pride and Prejudice"), (158, "Emma"), (161, "Sense and Sensibility"),
    (1400, "Great Expectations"), (98, "A Tale of Two Cities"), (730, "Oliver Twist"),
    (766, "David Copperfield"), (1260, "Jane Eyre"), (768, "Wuthering Heights"),
    (84, "Frankenstein"), (345, "Dracula"), (2701, "Moby Dick"),
    (1661, "The Adventures of Sherlock Holmes"), (2852, "The Hound of the Baskervilles"),
    (11, "Alice's Adventures in Wonderland"), (120, "Treasure Island"),
    (43, "Dr Jekyll and Mr Hyde"), (174, "The Picture of Dorian Gray"),
    (64317, "The Great Gatsby"), (2097, "The Sign of the Four"),
    (514, "Little Women"), (76, "Huckleberry Finn"), (74, "Tom Sawyer"),
    (219, "Heart of Darkness"), (1184, "The Count of Monte Cristo"),
    (135, "Les Miserables"), (2600, "War and Peace"), (36, "The War of the Worlds"),
    (35, "The Time Machine"), (5230, "The Invisible Man"),
]
VAL_BOOKS = {43, 35}  # 학습에 쓰지 않고 검증 loss 용으로만 사용


def fetch(book_id):
    path = RAW / f"{book_id}.txt"
    if not path.exists():
        response = requests.get(URL.format(id=book_id), timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path.read_text("utf-8", errors="ignore")


def strip_gutenberg(text):
    """라이선스 머리말/꼬리말 제거: *** START OF ... *** 와 *** END OF ... *** 사이만 사용"""
    start = re.search(r"\*\*\* ?START OF.*?\*\*\*", text)
    end = re.search(r"\*\*\* ?END OF", text)
    return text[start.end() if start else 0 : end.start() if end else len(text)]


def paragraphs(text):
    """Gutenberg 는 70자마다 줄바꿈되어 있으므로 빈 줄 기준으로 문단을 나누고 줄은 이어 붙인다"""
    text = text.replace("\r\n", "\n").replace("_", "")  # _italic_ 표시 제거
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(block.split())
        if block:
            yield block


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(download_gpt_file("tokenizer.json")))
    newline = tok.token_to_id("\n</w>")  # 토크나이저가 줄바꿈을 버리므로 문단 사이에 직접 넣는다

    splits = {"train": [], "val": []}
    for book_id, title in BOOKS:
        paras = list(paragraphs(strip_gutenberg(fetch(book_id))))
        ids = []
        for enc in tok.encode_batch(paras):
            ids.extend(enc.ids)
            ids.append(newline)
        split = "val" if book_id in VAL_BOOKS else "train"
        splits[split].extend(ids)
        print(f"  {split:5} {len(ids):>9,} tokens  {title}")

    for split, ids in splits.items():
        arr = np.array(ids, dtype=np.uint16)  # vocab 40,478 < 65,536
        arr.tofile(DATA / f"{split}.bin")
        print(f"{split}: {len(arr):,} tokens -> {DATA / f'{split}.bin'}")


if __name__ == "__main__":
    main()
