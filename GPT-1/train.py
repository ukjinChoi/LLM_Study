"""GPT-1 사전학습(다음 토큰 예측)을 작은 규모로 직접 해 보기.

    python prepare_data.py                 # 먼저 데이터 준비 (1회)
    python train.py                        # 기본 설정으로 학습
    python train.py --steps 500 --layers 4 # 짧게 시험
    python sample.py                       # 학습한 모델로 문장 생성

논문(4.1 Model specifications)과 이 스크립트 비교
                     논문 GPT-1                 여기(기본값)
  layers/dim/heads   12 / 768 / 12             6 / 384 / 6
  context            512                       256
  batch              64 x 512 토큰             16 x 256 토큰
  optimizer          Adam, max lr 2.5e-4       AdamW, max lr 6e-4 (작은 모델이라 크게)
  lr schedule        2000 step warmup + cosine 200 step warmup + cosine
  weight decay       L2 0.01 (bias/gain 제외)  0.01 (bias/LayerNorm 제외)
  dropout            0.1                       0.1
  학습량             100 epoch, BooksCorpus    2,500 step = 약 1,000만 토큰 (소설 28권 약 1.7회)

M2(GPU 8코어)에서 초당 약 3,500 토큰 -> 기본 설정 약 50분.
연산의 대부분은 출력층(384 -> 40,478 단어)이다. bf16/fp16 autocast, SDPA 는 MPS 에서 오히려 느렸다.

결과: checkpoints/gpt1_books.pt (검증 loss 가 가장 낮은 모델), checkpoints/loss.png
"""
import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from gpt1 import GPT1, GPT1Config, count_parameters
from pretrained import download as download_gpt_file

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "books"
CKPT = ROOT / "checkpoints"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out", default="gpt1_books")
    return p.parse_args()


def get_batch(data, batch, context, device):
    """연속된 context+1 토큰을 무작위로 잘라서 입력 x 와 정답 y(한 칸 민 것)를 만든다"""
    starts = np.random.randint(0, len(data) - context - 1, size=batch)
    chunk = torch.from_numpy(np.stack([data[s : s + context + 1] for s in starts]).astype(np.int64))
    x, y = chunk[:, :-1], chunk[:, 1:]
    return x.to(device), y.to(device)


def lr_at(step, args):
    """linear warmup -> cosine 으로 0 까지 감소 (논문과 같은 형태)"""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizer(model, args):
    # 논문: "modified L2 regularization with w = 0.01 on all non bias or gain weights"
    decay = [p for p in model.parameters() if p.dim() >= 2]      # Linear weight, Embedding
    no_decay = [p for p in model.parameters() if p.dim() < 2]    # bias, LayerNorm gain/bias
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.999),
    )


@torch.no_grad()
def estimate_loss(model, splits, args, device):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [model(*get_batch(data, args.batch, args.context, device))[1].item()
                  for _ in range(args.eval_iters)]
        out[name] = float(np.mean(losses))
    model.train()
    return out


def sample(model, tok, device, prompt="it was a dark and stormy night", n=40):
    model.eval()
    ids = torch.tensor([tok.encode(prompt).ids], device=device)
    out = model.generate(ids, max_new_tokens=n, temperature=0.8, top_k=40)
    model.train()
    return tok.decode(out[0].tolist()).replace("\n", " / ")


def save_plot(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["step"] for r in log["train_steps"]], [r["loss"] for r in log["train_steps"]],
            color="#9db4d6", linewidth=0.8, label="train (batch)")
    ax.plot([r["step"] for r in log["evals"]], [r["val"] for r in log["evals"]],
            color="#c0504d", marker="o", markersize=3, label="val")
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("GPT-1 mini pre-training on novels")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    CKPT.mkdir(exist_ok=True)

    if not (DATA / "train.bin").exists():
        raise SystemExit("data/books/train.bin 이 없습니다. 먼저 python prepare_data.py 실행")
    splits = {s: np.memmap(DATA / f"{s}.bin", dtype=np.uint16, mode="r") for s in ("train", "val")}
    tok = Tokenizer.from_file(str(download_gpt_file("tokenizer.json")))

    cfg = GPT1Config(max_len=args.context, embed_dim=args.dim, num_heads=args.heads,
                     num_layers=args.layers, dropout=args.dropout)
    model = GPT1(cfg).to(device)
    optimizer = make_optimizer(model, args)

    tokens_per_step = args.batch * args.context
    print(f"device={device}  params={count_parameters(model) / 1e6:.1f}M  "
          f"train tokens={len(splits['train']):,}  "
          f"총 학습 토큰={args.steps * tokens_per_step / 1e6:.1f}M "
          f"(약 {args.steps * tokens_per_step / len(splits['train']):.1f} epoch)")
    print(f"랜덤 예측일 때 loss = ln(vocab) = {math.log(cfg.vocab_size):.2f}")

    log = {"args": vars(args), "train_steps": [], "evals": []}
    best_val = float("inf")
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_loss(model, splits, args, device)
            log["evals"].append({"step": step, **losses})
            mark = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"config": asdict(cfg), "model": model.state_dict(), "step": step,
                            "val_loss": best_val}, CKPT / f"{args.out}.pt")
                mark = "  (saved)"
            print(f"\n[step {step:5d}] train {losses['train']:.3f}  val {losses['val']:.3f}  "
                  f"(ppl {math.exp(losses['val']):.0f}){mark}  {time.time() - t0:.0f}s")
            print("  sample:", sample(model, tok, device))
            if step == args.steps:
                break

        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args)
        x, y = get_batch(splits["train"], args.batch, args.context, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 10 == 0:
            log["train_steps"].append({"step": step, "loss": loss.item()})
        if step % 50 == 0:
            print(f"\rstep {step:5d}  loss {loss.item():.3f}  lr {lr_at(step, args):.2e}",
                  end="", flush=True)

    (CKPT / f"{args.out}_log.json").write_text(json.dumps(log, indent=1))
    save_plot(log, CKPT / f"{args.out}_loss.png")
    print(f"\n완료: best val loss {best_val:.3f} -> {CKPT / f'{args.out}.pt'}")


if __name__ == "__main__":
    main()
