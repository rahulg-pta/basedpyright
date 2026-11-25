# The fork works tensor shapes out from operations: the shape comments a line no longer needs.
from typing import TypeVar

import torch
import torch.nn.functional as F
from torch import Tensor

C, B, T, V = 3, 2, 6, 11
logits = torch.randn(C, B, T, V)  # [C, B, T, V]
rows = torch.randn(B, T + 1)  # [B, T+1]

# Ops that keep the shape, an int index, keepdim, reductions.
logp = logits.log_softmax(-1)
reveal_type(logp, expected_text="Tensor[C, B, T, V]")
final = logp[-1]
reveal_type(final, expected_text="Tensor[B, T, V]")
top = final.argmax(-1, keepdim=True)
reveal_type(top, expected_text="Tensor[B, T, 1]")
reveal_type(logp.mean((1, 2, 3)), expected_text="Tensor[C]")
reveal_type(logp.sum(), expected_text="Tensor[]")
reveal_type(-logp, expected_text="Tensor[C, B, T, V]")
reveal_type(logp * 2, expected_text="Tensor[C, B, T, V]")
reveal_type(1 - logp, expected_text="Tensor[C, B, T, V]")

# Broadcasting.
hits = logp.argmax(-1, keepdim=True) == top
reveal_type(hits, expected_text="Tensor[C, B, T, 1]")
reveal_type(final - logp, expected_text="Tensor[C, B, T, V]")
reveal_type((final.exp() * (final - logp)).sum(-1), expected_text="Tensor[C, B, T]")

# expand, gather, squeeze, None, expand_as, kl_div(reduction="none").
reveal_type(top.expand(C, -1, -1, -1), expected_text="Tensor[C, B, T, 1]")
reveal_type(logp.gather(-1, top.expand(C, -1, -1, -1)).squeeze(-1), expected_text="Tensor[C, B, T]")
reveal_type(rows[..., None], expected_text="Tensor[B, T+1, 1]")
reveal_type(F.kl_div(logp, final.expand_as(logp), reduction="none"), expected_text="Tensor[C, B, T, V]")
reveal_type(F.kl_div(logp, final.expand_as(logp)), expected_text="Tensor[]")

# Slices, with + and - worked out.
x, y = rows[:, :-1], rows[:, 1:]
reveal_type(x, expected_text="Tensor[B, T]")
reveal_type(y, expected_text="Tensor[B, T]")
p_top = logp[:, :, :, 0]
up = p_top[1:] > p_top[:-1]
reveal_type(up, expected_text="Tensor[C-1, B, T]")
rise_mean = up.float().mean((1, 2))
rise = torch.cat([rise_mean.new_tensor([float("nan")]), rise_mean])
reveal_type(rise, expected_text="Tensor[C]")
reveal_type(torch.stack([x, y]), expected_text="Tensor[2, B, T]")

# Others: matmul, view, flatten, transpose, functions, x += 1.
q = torch.randn(B, T, 16)  # [B T E]
reveal_type(q @ q.transpose(-1, -2), expected_text="Tensor[B T T]")
reveal_type(q.view(B * T, 16), expected_text="Tensor[B*T 16]")
reveal_type(q.flatten(0, 1), expected_text="Tensor[B*T E]")
reveal_type(torch.exp(q), expected_text="Tensor[B T E]")
reveal_type(F.softmax(q, -1), expected_text="Tensor[B T E]")
z = q
z += 1
reveal_type(z, expected_text="Tensor[B T E]")

# A comment on the line wins over the worked-out shape.
w = q.sum(-1)  # [rows cols]
reveal_type(w, expected_text="Tensor[rows cols]")

# What isn't worked out gives a plain Tensor.
reveal_type(q[q > 0], expected_text="Tensor")
reveal_type(final - p_top, expected_text="Tensor")
reveal_type(q.chunk(2, -1), expected_text="tuple[Tensor, ...]")

# A generic function returns its argument's type, but not its shape.
TT = TypeVar("TT")


def ident(t: TT) -> TT: ...


reveal_type(ident(q), expected_text="Tensor")

# Branches or a loop that disagree on the shape give a plain Tensor.
s = q
for _ in range(3):
    s = s[1:]
reveal_type(s, expected_text="Tensor")
