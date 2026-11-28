# Without shapeSeparator the fork shows no shapes, dtypes or layer signatures.
import torch
from torch import nn

B, T, D = 2, 6, 8

x = torch.randn(B, T, D)  # [B, T, D]
reveal_type(x, expected_text="Tensor")
reveal_type(torch.randint(5, (B, T)), expected_text="Tensor")
reveal_type(nn.Linear(D, 3), expected_text="Linear")
