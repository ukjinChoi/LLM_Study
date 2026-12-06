"""GPT-1 공부용 환경 점검: python check_env.py"""
import sys

import torch
import transformers

print("Python      :", sys.version.split()[0])
print("PyTorch     :", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA 사용 가능:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         :", torch.cuda.get_device_name(0))
print("MPS 사용 가능:", torch.backends.mps.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print("Device      :", device)

# GPT-1 의 핵심인 causal(look-ahead) mask 로 간단한 연산 확인
T = 4
mask = torch.tril(torch.ones(T, T, device=device))
scores = torch.randn(T, T, device=device).masked_fill(mask == 0, float("-inf"))
print("Causal attention weights:\n", torch.softmax(scores, dim=-1).cpu())
