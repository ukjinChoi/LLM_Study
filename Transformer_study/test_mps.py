
import torch

print("PyTorch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())

print("CUDA available:", torch.cuda.is_available())
device = torch.device(
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Using device:", device)

# GPU에서 행렬 곱셈 실행
a = torch.randn(1024, 1024, device=device)
b = torch.randn(1024, 1024, device=device)

c = a @ b

print("Result shape:", c.shape)
print("Result device:", c.device)
