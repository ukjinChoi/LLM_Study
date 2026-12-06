import torch
import torch.nn as nn
import torch.nn.functional as F
embed_dim = 20
atten_dim = 5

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
        scores = scores / k.size(-1) ** 0.5 ## smoothing

        attention_weights = F.softmax(scores, dim=-1)
        weighted_values = torch.matmul(attention_weights, v)

        return weighted_values
    
model = SelfAttention(embed_dim, atten_dim)   # new 없이 생성
x = torch.randn(1, 10, embed_dim)              # 랜덤 입력 (batch=1, 단어 10개)
out = model(x)                                 # forward 호출
print(out.shape)                               # torch.Size([1, 10, 5])

