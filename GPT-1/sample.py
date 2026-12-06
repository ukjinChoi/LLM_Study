"""train.py 로 학습한 모델로 문장 생성.

    python sample.py                          # checkpoints/gpt1_books.pt
    python sample.py checkpoints/other.pt
"""
import sys
from pathlib import Path

import torch

from gpt1 import GPT1, GPT1Config
from pretrained import load_tokenizer


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "checkpoints" / "gpt1_books.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT1(GPT1Config(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = load_tokenizer()
    newline = tok.token_to_id("\n</w>")
    print(f"{path.name}: step {ckpt['step']}, val loss {ckpt['val_loss']:.3f}")

    print("영어 문장을 입력하면 이어서 씁니다. 빈 줄이면 종료.")
    try:
        while text := input("prompt> ").strip():
            ids = torch.tensor([tok.encode(text).ids], device=device)
            out = model.generate(ids, max_new_tokens=80, temperature=0.8, top_k=40)[0].tolist()
            # 문단 구분 토큰(\n</w>)을 실제 줄바꿈으로
            paras, cur = [], []
            for i in out:
                if i == newline:
                    paras.append(cur)
                    cur = []
                else:
                    cur.append(i)
            paras.append(cur)
            print("\n".join(tok.decode(p) for p in paras if p), "\n")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
