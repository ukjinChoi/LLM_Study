"""gpt1.py 에 OpenAI 가 공개한 GPT-1 사전학습 가중치(openai-community/openai-gpt, MIT)를 넣어서 사용.

    python pretrained.py            # 문장을 입력하면 이어서 생성
    python pretrained.py --check    # HuggingFace 구현과 출력(logits)이 같은지 검증

gpt1.py 는 수정하지 않는다. 이름/모양이 다른 부분은 convert_weights() 에서만 맞춘다.
GPT-1 은 BooksCorpus(소설 7,000권)로만 학습했고 토크나이저가 소문자로 바꾸므로
출력도 소문자 소설체 문장이 나온다.
"""
import sys
from pathlib import Path

import requests
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from gpt1 import GPT1, GPT1Config

REVISION = "1e0d4f3028acbffb47fe933cea64619c5ec1a002"
MODEL_URL = f"https://huggingface.co/openai-community/openai-gpt/resolve/{REVISION}/"
DATA = Path(__file__).resolve().parent / "data" / "openai_gpt"


def download(name):
    path = DATA / name
    if not path.exists():
        print("download:", name)
        DATA.mkdir(parents=True, exist_ok=True)
        response = requests.get(MODEL_URL + name, timeout=300)
        response.raise_for_status()
        tmp = path.with_name(name + ".part")
        tmp.write_bytes(response.content)
        tmp.replace(path)
    return path


def convert_weights(src, num_layers=12):
    """OpenAI(HF) 파라미터 이름 -> gpt1.py 이름

    원본은 Linear 대신 Conv1D 를 쓰는데, 계산은 같지만 weight 가 (in, out) 모양으로 저장되어 있다.
    nn.Linear 는 (out, in) 이므로 전치(.T)해서 넣는다.
    """
    src = {k.removeprefix("transformer."): v for k, v in src.items()}
    out = {
        "token_embedding.weight": src["tokens_embed.weight"],
        "position_embedding.weight": src["positions_embed.weight"],
    }

    def linear(to, frm):  # Conv1D -> Linear
        out[f"{to}.weight"] = src[f"{frm}.weight"].T.contiguous()
        out[f"{to}.bias"] = src[f"{frm}.bias"]

    def layer_norm(to, frm):
        out[f"{to}.weight"] = src[f"{frm}.weight"]
        out[f"{to}.bias"] = src[f"{frm}.bias"]

    for i in range(num_layers):
        to, frm = f"blocks.{i}", f"h.{i}"
        linear(f"{to}.attention.qkv", f"{frm}.attn.c_attn")      # 768 -> 2304 (Q|K|V)
        linear(f"{to}.attention.fc", f"{frm}.attn.c_proj")
        layer_norm(f"{to}.layer_norm1", f"{frm}.ln_1")
        linear(f"{to}.feed_forward.net.0", f"{frm}.mlp.c_fc")     # 768 -> 3072
        linear(f"{to}.feed_forward.net.2", f"{frm}.mlp.c_proj")   # 3072 -> 768
        layer_norm(f"{to}.layer_norm2", f"{frm}.ln_2")

    out["lm_head.weight"] = out["token_embedding.weight"]  # weight tying
    return out


def load_model():
    model = GPT1(GPT1Config())
    weights = convert_weights(load_file(download("model.safetensors")))
    model.load_state_dict(weights)  # 이름이나 shape 이 하나라도 다르면 에러
    return model.eval()


def load_tokenizer():
    return Tokenizer.from_file(str(download("tokenizer.json")))


def check(model, tok, device):
    """같은 가중치를 넣은 HuggingFace OpenAIGPTLMHeadModel 과 logits 비교"""
    from transformers import OpenAIGPTLMHeadModel

    download("config.json")
    hf = OpenAIGPTLMHeadModel.from_pretrained(DATA).eval()

    text = "it was a dark and stormy night , and the rain fell in torrents ."
    ids = torch.tensor([tok.encode(text).ids])
    with torch.inference_mode():
        mine = model.cpu()(ids)[0]
        theirs = hf(ids).logits
    diff = (mine - theirs).abs().max().item()
    print("tokens  :", tok.encode(text).tokens)
    print(f"max |logits 차이| = {diff:.2e}")
    print("일치" if diff < 1e-3 else "불일치!")
    same_next = (mine[0, -1].argmax() == theirs[0, -1].argmax()).item()
    print("다음 토큰 예측 동일:", same_next)
    model.to(device)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = load_tokenizer()
    model = load_model().to(device)

    if "--check" in sys.argv:
        check(model, tok, device)
        return

    print("영어 문장을 입력하면 이어서 씁니다. 빈 줄이면 종료.")
    torch.manual_seed(0)
    try:
        while text := input("prompt> ").strip():
            ids = torch.tensor([tok.encode(text).ids], device=device)
            out = model.generate(ids, max_new_tokens=60, temperature=0.8, top_k=40)
            print("gpt-1 >", tok.decode(out[0].tolist()), "\n")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
