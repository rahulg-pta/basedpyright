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
plain = torch.randn(*list(logits.shape))  # [?]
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


# A dtype shows before the bracket: `# [?]` reads `# bool[B, T]`.
def masks(x: torch.Tensor, idx: torch.Tensor):
    # x: [B, T]
    # idx: long[B, T]
    m = x == 0  # [?]
    a, b = x == 0, idx  # [?]
    c, d = x == 0, x == 1  # [?]
    return idx  # [?]


# An argument's `# [?]`.
def arg_marker(x: torch.Tensor):
    # x: [B, T]
    print(
        x.float(),  # [?]
    )


# Containers: a list's marker reads `[[B, T]]`, a tuple's `([B, T], [B, T])`.
def container_markers(x: torch.Tensor):
    # x: [B, T]
    xs = [x.float()]  # [?]
    pair = (x.float(), x.float())  # [?]
    return xs, pair
