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
plain = torch.randn(*[3])  # [?]
n = 3  # [?]


# A parameter's shape line when the marker is the first thing asked about in the function.
def first(idx: torch.Tensor):
    # idx: [B, T]
    h = idx.float()  # [?]


# `out: [?]`: the shape the function's returns give.
def ret(x: torch.Tensor):
    # x: [B, T]
    # out: [?]
    return x.float()


def pair(x: torch.Tensor):
    """Two of them.

    x: [B, T]
    out: [?]
    """
    return x, x.float()


def named(x: torch.Tensor):
    # x: [B, T]
    # out: a, b [?]
    return x, x.float()


# One parameter per line, each with its shape; the return's after the colon.
def inline(
    a: torch.Tensor,  # [B, T]
    b,  # [B, T, V]
    n: int,
) -> torch.Tensor:  # [?]
    return a.float() + b.sum(-1)


def returned(x: torch.Tensor):
    # x: [B, T]
    return x.float()  # [?]
