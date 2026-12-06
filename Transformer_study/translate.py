"""transformer.py 에 사전학습 가중치(Helsinki-NLP/opus-mt-ko-en, Apache-2.0)를 넣어 한->영 번역.

    python translate.py            # 직접 입력해서 번역
    python translate.py --eval     # 공개 테스트셋으로 BLEU / chrF 측정

transformer.py 는 수정하지 않는다. 가중치와 다른 부분은 adapt_to_marian() 에서만 바꾼다.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import requests
import sentencepiece as spm
import torch
import torch.nn as nn

from transformer import Transformer

REVISION = "e42d1f41b66194e6d10512f8a27bebc1f4f5097e"
MODEL_URL = f"https://huggingface.co/Helsinki-NLP/opus-mt-ko-en/resolve/{REVISION}/"
TEST_URL = "https://object.pouta.csc.fi/Tatoeba-MT-models/kor-eng/opus-2020-06-17.test.txt"
DATA = Path(__file__).resolve().parent / "opus_mt_ko_en"

DIM, HEADS, LAYERS = 512, 8, 6
VOCAB = 65001
EOS = 0        # 문장 끝
START = 65000  # decoder 시작 토큰 (PAD 겸용)


def download(name, url=None):
    path = DATA / name
    if not path.exists():
        print("download:", name)
        DATA.mkdir(exist_ok=True)
        response = requests.get(url or MODEL_URL + name, timeout=120)
        response.raise_for_status()
        tmp = path.with_name(name + ".part")
        tmp.write_bytes(response.content)
        tmp.replace(path)
    return path


def adapt_to_marian(model):
    # 1) ReLU -> SiLU(swish)
    for block in model.encoder:
        block.feed_forward.net[1] = nn.SiLU()
    for block in model.decoder:
        ff = block.feed_forward
        getattr(ff, "net", ff)[1] = nn.SiLU()  # Sequential, FeedForward 둘 다 지원

    # 2) masked attention 의 Q/K/V 에 bias 추가
    for block in model.decoder:
        for head in block.masked_multi_head_attention.attention_heads:
            for name in ("query", "key", "value"):
                setattr(head, name, nn.Linear(DIM, DIM // HEADS))

    # 3) positional encoding 배치: [sin cos sin cos ...] -> [sin sin ... cos cos ...]
    pe = model.positional_encoding.pe
    model.positional_encoding.pe = torch.cat([pe[:, 0::2], pe[:, 1::2]], dim=1)


def convert_weights(src):
    """Marian 의 파라미터 이름을 transformer.py 의 이름으로 변환"""
    shared = src["model.shared.weight"]
    out = {
        "src_embedding.weight": shared,
        "tgt_embedding.weight": shared,
        "output.weight": shared,
        "output.bias": src["final_logits_bias"][0],
    }

    def copy(to, frm):
        for kind in ("weight", "bias"):
            out[f"{to}.{kind}"] = src[f"{frm}.{kind}"]

    def copy_attention(to, frm):
        copy(f"{to}.fc", f"{frm}.out_proj")
        for mine, theirs in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            for kind in ("weight", "bias"):
                # 512 출력짜리 큰 Linear 하나 -> 64 출력짜리 head 8개
                parts = src[f"{frm}.{theirs}.{kind}"].chunk(HEADS, dim=0)
                for i, part in enumerate(parts):
                    out[f"{to}.attention_heads.{i}.{mine}.{kind}"] = part.clone()

    for i in range(LAYERS):
        to, frm = f"encoder.{i}", f"model.encoder.layers.{i}"
        copy_attention(f"{to}.multi_head_attention", f"{frm}.self_attn")
        copy(f"{to}.layer_norm1", f"{frm}.self_attn_layer_norm")
        copy(f"{to}.feed_forward.net.0", f"{frm}.fc1")
        copy(f"{to}.feed_forward.net.2", f"{frm}.fc2")
        copy(f"{to}.layer_norm2", f"{frm}.final_layer_norm")

        to, frm = f"decoder.{i}", f"model.decoder.layers.{i}"
        copy_attention(f"{to}.masked_multi_head_attention", f"{frm}.self_attn")
        copy(f"{to}.layer_norm1", f"{frm}.self_attn_layer_norm")
        copy_attention(f"{to}.cross_attention", f"{frm}.encoder_attn")
        copy(f"{to}.layer_norm2", f"{frm}.encoder_attn_layer_norm")
        copy(f"{to}.feed_forward.0", f"{frm}.fc1")
        copy(f"{to}.feed_forward.2", f"{frm}.fc2")
        copy(f"{to}.layer_norm3", f"{frm}.final_layer_norm")
    return out


def load_model():
    path = download("pytorch_model.bin")
    model = Transformer(VOCAB, VOCAB, DIM, HEADS, LAYERS)
    adapt_to_marian(model)
    weights = convert_weights(torch.load(path, map_location="cpu", weights_only=True))
    weights["positional_encoding.pe"] = model.positional_encoding.pe  # buffer 도 state_dict 에 포함됨
    if hasattr(model.decoder[0].feed_forward, "net"):
        weights = {
            k.replace("feed_forward.", "feed_forward.net.") if k.startswith("decoder.") else k: v
            for k, v in weights.items()
        }
    model.load_state_dict(weights)  # 이름이나 shape 이 하나라도 다르면 에러
    return model.eval()             # 추론 모드


class Tokenizer:
    def __init__(self):
        self.src = spm.SentencePieceProcessor(model_file=str(download("source.spm")))
        self.tgt = spm.SentencePieceProcessor(model_file=str(download("target.spm")))
        self.to_id = json.loads(download("vocab.json").read_text("utf-8"))
        self.to_piece = {i: piece for piece, i in self.to_id.items()}

    def encode(self, text):
        unknown = self.to_id["<unk>"]
        return [self.to_id.get(p, unknown) for p in self.src.encode(text, out_type=str)] + [EOS]

    def decode(self, ids):
        return self.tgt.decode([self.to_piece[i] for i in ids]).strip()


@torch.inference_mode()  # gradient 기록 끔
def greedy_decode(model, src, max_len=128):
    enc_out = model.encode(src)
    tgt = torch.full((src.size(0), 1), START, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        logits = model.decode(tgt, enc_out)[:, -1]  # 마지막 위치 = 다음 토큰 점수
        logits[:, START] = float("-inf")
        token = logits.argmax(dim=-1)
        tgt = torch.cat([tgt, token[:, None]], dim=1)
        done |= token == EOS
        if done.all():
            break
    return [ids[: ids.index(EOS)] if EOS in ids else ids for ids in tgt[:, 1:].tolist()]


def translate(model, tok, texts, device, batch_size=16):
    # padding mask 가 없으므로 토큰 수가 같은 문장끼리만 batch 로 묶는다
    groups = defaultdict(list)
    for i, text in enumerate(texts):
        ids = tok.encode(text)
        groups[len(ids)].append((i, ids))

    result = [""] * len(texts)
    finished = 0
    for group in groups.values():
        for start in range(0, len(group), batch_size):
            batch = group[start:start + batch_size]
            output = greedy_decode(model, torch.tensor([ids for _, ids in batch], device=device))
            for (i, _), ids in zip(batch, output):
                result[i] = tok.decode(ids)
            finished += len(batch)
            if len(texts) > 1:
                print(f"\r{finished}/{len(texts)}", end="", flush=True)
    return result


def evaluate(model, tok, device):
    import sacrebleu

    # 파일 형식: 원문 / 정답 / 원저자 모델 번역 / 빈 줄
    lines = download("test.txt", TEST_URL).read_text("utf-8").split("\n")
    n = len(lines) // 4
    src, ref, official = [[lines[4 * i + k] for i in range(n)] for k in range(3)]
    mine = translate(model, tok, src, device)

    print()
    for name, hyp in (("my transformer", mine), ("official output", official)):
        bleu = sacrebleu.corpus_bleu(hyp, [ref]).score
        chrf = sacrebleu.corpus_chrf(hyp, [ref]).score / 100
        print(f"{name:16} BLEU={bleu:.1f}  chrF={chrf:.3f}  ({n} sentences)")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = Tokenizer()
    model = load_model().to(device)

    if "--eval" in sys.argv:
        evaluate(model, tok, device)
        return

    print("한국어 문장을 입력하세요. 빈 줄이면 종료.")
    try:
        while text := input("ko> ").strip():
            print("en>", translate(model, tok, [text], device)[0])
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
