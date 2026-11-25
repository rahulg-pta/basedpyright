import torch

C, B, T, V = 3, 2, 6, 11
logits = torch.randn(C, B, T, V)  # [C, B, T, V]
rows = torch.randn(B, T + 1)  # [B, T+1]
logp = logits.log_softmax(-1)  # [?]
top = logp[-1].argmax(
    -1, keepdim=True
)  # [?] the model's guess at each position
x, y = rows[:, :-1], rows[:, 1:]  # [?]
a, b = logp, rows  # [?]
plain = torch.randn(3)  # [?]
n = 3  # [?]
