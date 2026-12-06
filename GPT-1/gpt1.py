"""GPT-1: Improving Language Understanding by Generative Pre-Training (Radford et al., 2018)

Transformer_study/transformer.py 와 비교했을 때 달라진 점
  1. Encoder, Cross-Attention 없음  -> Masked Self-Attention + FeedForward 블록만 12층 쌓은 decoder-only
  2. 위치 정보: 고정 sin/cos PositionalEncoding -> 학습되는 nn.Embedding(512, 768)
  3. 활성함수: ReLU -> GELU (원본 코드는 tanh 근사 버전)
  4. 출력층(lm_head)이 token embedding 과 가중치를 공유 (weight tying), bias 없음
  5. 임베딩에 sqrt(d) 를 곱하지 않고, 모든 가중치를 N(0, 0.02) 로 초기화
  6. 학습 목표: 다음 토큰 예측(언어 모델) -> 이후 과제별 fine-tuning (GPT1ForClassification)

LayerNorm 위치는 원래 Transformer 와 같은 post-LN: x = LN(x + Sublayer(x))
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPT1Config:
    vocab_size: int = 40478   # BPE 40,000 merges + 특수 토큰
    max_len: int = 512        # context 길이
    embed_dim: int = 768
    num_heads: int = 12
    num_layers: int = 12
    dropout: float = 0.1      # embedding / attention / residual 모두 0.1
    ln_eps: float = 1e-5


class CausalSelfAttention(nn.Module):
    """transformer.py 의 MaskedMultiheadAttention 과 같은 계산.

    head 마다 Linear 를 따로 두는 대신 Q/K/V 를 Linear 하나(768 -> 768*3)로 한 번에 계산하고
    view 로 head 를 나눈다. 수학적으로 동일하며 GPU 에서 훨씬 빠르다.
    """

    def __init__(self, cfg: GPT1Config):
        super().__init__()
        assert cfg.embed_dim % cfg.num_heads == 0
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.embed_dim // cfg.num_heads
        self.qkv = nn.Linear(cfg.embed_dim, 3 * cfg.embed_dim)
        self.fc = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # 매 forward 마다 만들지 않도록 미리 만들어 둔다 (state_dict 에는 저장 안 함)
        mask = torch.tril(torch.ones(cfg.max_len, cfg.max_len, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)              # 각 (B, T, D)

        # (B, T, D) -> (B, H, T, d): head 축을 batch 처럼 앞으로
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / self.head_dim ** 0.5   # (B, H, T, T)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = weights @ v                                          # (B, H, T, d)

        out = out.transpose(1, 2).reshape(B, T, D)                 # head concat
        return self.resid_dropout(self.fc(out))


class FeedForward(nn.Module):
    def __init__(self, cfg: GPT1Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.embed_dim, 4 * cfg.embed_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * cfg.embed_dim, cfg.embed_dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class GPT1Block(nn.Module):
    """transformer.py 의 TransformerDecoderBlock 에서 cross-attention 을 뺀 것"""

    def __init__(self, cfg: GPT1Config):
        super().__init__()
        self.attention = CausalSelfAttention(cfg)
        self.layer_norm1 = nn.LayerNorm(cfg.embed_dim, eps=cfg.ln_eps)
        self.feed_forward = FeedForward(cfg)
        self.layer_norm2 = nn.LayerNorm(cfg.embed_dim, eps=cfg.ln_eps)

    def forward(self, x):
        x = self.layer_norm1(x + self.attention(x))
        x = self.layer_norm2(x + self.feed_forward(x))
        return x


class GPT1(nn.Module):
    def __init__(self, cfg: GPT1Config = GPT1Config()):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.position_embedding = nn.Embedding(cfg.max_len, cfg.embed_dim)  # 학습되는 위치 임베딩
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([GPT1Block(cfg) for _ in range(cfg.num_layers)])
        self.lm_head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # weight tying: 같은 텐서를 공유

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        # 논문: "weight initialization of N(0, 0.02) was sufficient"
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def hidden_states(self, idx):
        """idx: (B, T) 토큰 id -> 마지막 블록 출력 (B, T, D)"""
        T = idx.size(1)
        assert T <= self.cfg.max_len, f"입력 길이 {T} > max_len {self.cfg.max_len}"
        pos = torch.arange(T, device=idx.device)
        x = self.dropout(self.token_embedding(idx) + self.position_embedding(pos))
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, idx, targets=None):
        """targets 를 주면 다음 토큰 예측 loss(L1) 도 같이 반환.
        targets 는 보통 idx 를 한 칸 민 것: idx = x[:, :-1], targets = x[:, 1:]
        -100 인 위치(padding 등)는 loss 에서 제외된다.
        """
        logits = self.lm_head(self.hidden_states(idx))  # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """한 토큰씩 샘플링해서 이어 붙인다 (temperature=0 이면 greedy)"""
        for _ in range(max_new_tokens):
            context = idx[:, -self.cfg.max_len:]          # 512 토큰 넘으면 뒤쪽만 사용
            logits = self(context)[0][:, -1]             # 마지막 위치 = 다음 토큰 점수
            if temperature == 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, top_k).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx


class GPT1ForClassification(nn.Module):
    """논문 3.2 Supervised fine-tuning

    입력: [start] text [extract]  ->  extract 토큰 위치의 hidden state 로 분류
    loss: L3 = L2(분류) + lambda * L1(언어 모델),  lambda = 0.5

    causal mask 덕분에 오른쪽 padding 은 extract 토큰 이전 위치에 영향을 주지 못한다.
    그래서 길이가 다른 문장도 오른쪽에 padding 하고 extract 위치(cls_pos)만 알려주면 된다.
    """

    def __init__(self, gpt: GPT1, num_classes, lm_weight=0.5):
        super().__init__()
        self.gpt = gpt
        self.dropout = nn.Dropout(gpt.cfg.dropout)
        self.classifier = nn.Linear(gpt.cfg.embed_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
        self.lm_weight = lm_weight

    def forward(self, idx, cls_pos, labels=None, lm_targets=None):
        h = self.gpt.hidden_states(idx)                              # (B, T, D)
        cls_h = h[torch.arange(idx.size(0), device=idx.device), cls_pos]
        logits = self.classifier(self.dropout(cls_h))                # (B, C)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)                   # L2
            if lm_targets is not None and self.lm_weight > 0:
                lm_logits = self.gpt.lm_head(h)
                lm_loss = F.cross_entropy(                           # L1 (보조 loss)
                    lm_logits.flatten(0, 1), lm_targets.flatten(), ignore_index=-100
                )
                loss = loss + self.lm_weight * lm_loss
        return logits, loss


def count_parameters(model):
    # weight tying 된 텐서는 parameters() 에서 한 번만 나온다
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1) 실제 GPT-1 크기
    model = GPT1()
    print(f"GPT-1 파라미터 수: {count_parameters(model) / 1e6:.1f}M")  # 약 116.5M

    # 2) 작은 설정으로 shape / loss / causal 성질 확인
    cfg = GPT1Config(vocab_size=100, max_len=16, embed_dim=32, num_heads=4, num_layers=2)
    small = GPT1(cfg).eval()
    x = torch.randint(100, (2, 10))
    logits, loss = small(x[:, :-1], x[:, 1:])
    print("logits:", tuple(logits.shape), f"loss: {loss.item():.3f} (랜덤 초기값 ~ ln(100)=4.605)")

    # 뒤쪽 토큰을 바꿔도 앞쪽 출력은 그대로여야 한다 (미래를 못 봄)
    y = x.clone()
    y[:, 5:] = torch.randint(100, (2, 5))
    same = torch.allclose(small(x)[0][:, :5], small(y)[0][:, :5], atol=1e-6)
    print("causal mask OK:", same)

    print("generate:", tuple(small.generate(x[:, :3], max_new_tokens=5).shape))

    clf = GPT1ForClassification(small, num_classes=3)
    _, loss = clf(x, cls_pos=torch.tensor([9, 6]), labels=torch.tensor([0, 2]), lm_targets=x)
    print(f"classification loss: {loss.item():.3f}")
