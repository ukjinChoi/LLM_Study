import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, embed_dim, atten_dim):
        super().__init__()
        self.query = nn.Linear(embed_dim, atten_dim)
        self.key = nn.Linear(embed_dim, atten_dim)
        self.value = nn.Linear(embed_dim, atten_dim)

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / k.size(-1) ** 0.5

        attention_weights = F.softmax(scores, dim=-1)
        weighted_values = torch.matmul(attention_weights, v)

        return weighted_values

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0
        attention_dim = embed_dim // num_heads
        self.attention_heads = nn.ModuleList(
            [SelfAttention(embed_dim, attention_dim) for _ in range(num_heads)]
        )
        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        head_outputs = []
        for head in self.attention_heads:
            head_outputs.append(head(x))

        concatenated = torch.cat(head_outputs, dim=-1)
        return self.fc(concatenated)

class FeedForward(nn.Module):
    def __init__(self, embed_dim, ff_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
        )

    def forward(self, x):
        return self.net(x)

class MaskedSelfAttention(nn.Module):
    def __init__(self, embed_dim, atten_dim):
        super().__init__()
        self.query = nn.Linear(embed_dim, atten_dim, bias=False)
        self.key = nn.Linear(embed_dim, atten_dim, bias=False)
        self.value = nn.Linear(embed_dim, atten_dim, bias=False)

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / k.size(-1) ** 0.5

        n = x.size(-2)
        tril = torch.tril(torch.ones(n,n,device=x.device))
        masked_scores = scores.masked_fill(tril == 0, float('-inf'))

        attention_weights = F.softmax(masked_scores, dim=-1)
        weighted_values = torch.matmul(attention_weights, v)

        return weighted_values


class MaskedMultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0
        attention_dim = embed_dim // num_heads
        self.attention_heads = nn.ModuleList(
            [MaskedSelfAttention(embed_dim, attention_dim) for _ in range(num_heads)]
        )
        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        head_outputs = []
        for head in self.attention_heads:
            head_outputs.append(head(x))

        concatenated = torch.cat(head_outputs, dim=-1)
        output = self.fc(concatenated)
        return output

class CrossAttention(nn.Module):
    def __init__(self, embed_dim, atten_dim):
        super().__init__()
        self.query = nn.Linear(embed_dim, atten_dim)
        self.key = nn.Linear(embed_dim, atten_dim)
        self.value = nn.Linear(embed_dim, atten_dim)

    def forward(self, x, enc_out):
        q = self.query(x)
        k = self.key(enc_out)
        v = self.value(enc_out)

        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / k.size(-1) ** 0.5

        attention_weights = F.softmax(scores, dim=-1)
        return torch.matmul(attention_weights, v)

class MultiHeadCrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0
        attention_dim = embed_dim // num_heads
        self.attention_heads = nn.ModuleList(
            [CrossAttention(embed_dim, attention_dim) for _ in range(num_heads)]
        )
        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, enc_out):
        head_outputs = []
        for head in self.attention_heads:
            head_outputs.append(head(x, enc_out))
        return self.fc(torch.cat(head_outputs, dim=-1))    

class TransformerDecoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.masked_multi_head_attention = MaskedMultiheadAttention(embed_dim, num_heads)
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.cross_attention = MultiHeadCrossAttention(embed_dim, num_heads)
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, 4*embed_dim),
            nn.ReLU(),
            nn.Linear(4*embed_dim, embed_dim)
        )
        self.layer_norm3 = nn.LayerNorm(embed_dim)
    
    def forward(self, x, enc_out):
        x = self.layer_norm1(x + self.masked_multi_head_attention(x))
        x = self.layer_norm2(x + self.cross_attention(x, enc_out))
        x = self.layer_norm3(x + self.feed_forward(x))
        
        return x


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.multi_head_attention = MultiHeadAttention(embed_dim, num_heads)
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        self.feed_forward = FeedForward(embed_dim, 4*embed_dim)
        
    def forward(self, x):
        x = self.layer_norm1(x + self.multi_head_attention(x))
        x = self.layer_norm2(x + self.feed_forward(x))
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=5000):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = 10000 ** (torch.arange(0, embed_dim, 2) / embed_dim)
        pe = torch.zeros(max_len, embed_dim)
        pe[:, 0::2] = torch.sin(pos / div)
        pe[:, 1::2] = torch.cos(pos / div)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(-2)]

class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, embed_dim=512, num_heads=8, num_layers=6):
        super().__init__()
        self.scale = embed_dim ** 0.5
        self.src_embedding = nn.Embedding(src_vocab, embed_dim)
        self.tgt_embedding = nn.Embedding(tgt_vocab, embed_dim)
        nn.init.normal_(self.src_embedding.weight, mean=0.0, std=embed_dim ** -0.5)
        nn.init.normal_(self.tgt_embedding.weight, mean=0.0, std=embed_dim ** -0.5)
        self.positional_encoding = PositionalEncoding(embed_dim)
        self.encoder = nn.ModuleList(
            [TransformerEncoderBlock(embed_dim, num_heads) for _ in range(num_layers)]
        )
        self.decoder = nn.ModuleList(
            [TransformerDecoderBlock(embed_dim, num_heads) for _ in range(num_layers)]
        )
        self.output = nn.Linear(embed_dim, tgt_vocab)
    def encode(self, src):
        x = self.positional_encoding(self.src_embedding(src) * self.scale)
        for block in self.encoder:
            x = block(x)
        return x
    def decode(self, tgt, enc_out):
        x = self.positional_encoding(self.tgt_embedding(tgt) * self.scale)
        for block in self.decoder:
            x = block(x, enc_out)
        return self.output(x)

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src))
        
if __name__ == "__main__":
    model = Transformer(src_vocab=100, tgt_vocab=120)
    src = torch.randint(100, (2,7))
    tgt = torch.randint(120, (2,5))
    print(model(src, tgt).shape) 