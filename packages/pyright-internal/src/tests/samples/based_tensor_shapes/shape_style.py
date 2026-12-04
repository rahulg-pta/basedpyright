# shapeSeparator = "space": every shape prints with spaces, whatever it was written or worked out in.
import torch
from torch import nn

B, T, D, V = 2, 6, 8, 11

x = torch.randn(B, T, D)
reveal_type(x, expected_text="Tensor[B T D]")  # worked out from sizes
y = x.sum(-1)  # [B, T]
reveal_type(y, expected_text="Tensor[B T]")  # written with commas, printed with spaces
z = x.exp()  # [B T D]
reveal_type(z, expected_text="Tensor[B T D]")
tok = torch.randint(V, (B, T + 1))  # long[B, T + 1]
reveal_type(tok, expected_text="Tensor long[B T+1]")  # no spaces inside a dim
reveal_type(tok[:, :-1], expected_text="Tensor long[B T]")

lin = nn.Linear(D, V)
reveal_type(lin, expected_text="Linear([... D]) -> [... V]")
reveal_type(lin.weight, expected_text="Tensor[V D]")
reveal_type(lin(x), expected_text="Tensor[B T V]")

pair = (x, y)  # ([B T D], [B, T])
reveal_type(pair, expected_text="tuple[Tensor[B T D], Tensor[B T]]")
xs = []  # [[B T D]]
reveal_type(xs, expected_text="list[Tensor[B T D]]")
one = x[0, 0]  # [D]
marker = x.exp()  # [?]


def inline(
    a: torch.Tensor,  # [B, T]
) -> torch.Tensor:
    """
    out: [B, T]
    """
    return a


def lines(a: torch.Tensor):
    # a: [B, T]
    # out: [B T]
    return a


def several(a: torch.Tensor, b: torch.Tensor):
    # a, b: [B, T]
    return a
