# The fork works tensor shapes out from operations: the shape comments a line no longer needs.
from typing import TypeVar

import torch
import torch.nn.functional as F
import torch.nn as nn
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
reveal_type(top, expected_text="Tensor long[B, T, 1]")
reveal_type(logp.mean((1, 2, 3)), expected_text="Tensor[C]")
reveal_type(logp.sum(), expected_text="Tensor[]")
reveal_type(-logp, expected_text="Tensor[C, B, T, V]")
reveal_type(logp * 2, expected_text="Tensor[C, B, T, V]")
reveal_type(1 - logp, expected_text="Tensor[C, B, T, V]")

# Broadcasting.
hits = logp.argmax(-1, keepdim=True) == top
reveal_type(hits, expected_text="Tensor bool[C, B, T, 1]")
reveal_type(final - logp, expected_text="Tensor[C, B, T, V]")
reveal_type((final.exp() * (final - logp)).sum(-1), expected_text="Tensor[C, B, T]")

# expand, gather, squeeze, None, expand_as, kl_div(reduction="none").
reveal_type(top.expand(C, -1, -1, -1), expected_text="Tensor long[C, B, T, 1]")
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
reveal_type(up, expected_text="Tensor bool[C-1, B, T]")
rise_mean = up.float().mean((1, 2))
rise = torch.cat([rise_mean.new_tensor([float("nan")]), rise_mean])
reveal_type(rise, expected_text="Tensor[C]")
reveal_type(torch.stack([x, y]), expected_text="Tensor[2, B, T]")

# Others: matmul, view, flatten, transpose, functions, x += 1.
q = torch.randn(B, T, 16)  # [B T E]
reveal_type(q @ q.transpose(-1, -2), expected_text="Tensor[B, T, T]")
reveal_type(q.view(B * T, 16), expected_text="Tensor[B*T, 16]")
reveal_type(q.flatten(0, 1), expected_text="Tensor[B*T, E]")
reveal_type(torch.exp(q), expected_text="Tensor[B, T, E]")
reveal_type(F.softmax(q, -1), expected_text="Tensor[B, T, E]")
z = q
z += 1
reveal_type(z, expected_text="Tensor[B, T, E]")

# A comment on the line wins over the worked-out shape.
w = q.sum(-1)  # [rows cols]
reveal_type(w, expected_text="Tensor[rows, cols]")

# chunk cuts a dim into equal parts: each is E/2.
reveal_type(q.chunk(2, -1), expected_text="tuple[Tensor[B, T, E/2], ...]")

# What isn't worked out gives a plain Tensor.
reveal_type(q[q > 0], expected_text="Tensor[_]")  # a mask keeps `_` positions
reveal_type(final - p_top, expected_text="Tensor")

# A generic function returns its argument's type, but not its shape.
TT = TypeVar("TT")


def ident(t: TT) -> TT: ...


reveal_type(ident(q), expected_text="Tensor")


# A function with no return annotation returns the shapes worked out from its body.
def get_batch(d: Tensor, batch_size: int, block_size: int):
    ix = torch.randint(len(d) - block_size, (batch_size,))  # [B]
    xb = torch.stack([d[i : i + block_size] for i in ix])  # [B, T]
    yb = torch.stack([d[i + 1 : i + 1 + block_size] for i in ix])  # [B, T]
    return xb.to("cpu"), yb.to("cpu")


xb, yb = get_batch(rows[0], 4, 8)
reveal_type(xb, expected_text="Tensor[B, T]")
reveal_type(yb, expected_text="Tensor[B, T]")


def last_row(scale: float):
    return rows[-1] * scale


reveal_type(last_row(2.0), expected_text="Tensor[T+1]")


# A declared return type bounds the shape instead of erasing it, as with dicts.
def get_batch_declared(d: Tensor, batch_size: int, block_size: int) -> tuple[Tensor, Tensor]:
    return get_batch(d, batch_size, block_size)


xd, yd = get_batch_declared(rows[0], 4, 8)
reveal_type(xd, expected_text="Tensor[B, T]")
reveal_type(yd, expected_text="Tensor[B, T]")


def first_or_none(flag: bool) -> Tensor | None:
    return rows[0] if flag else None


reveal_type(first_or_none(True), expected_text="Tensor[T+1] | None")


def disagree(flag: bool) -> Tensor:
    if flag:
        return rows
    return q


reveal_type(disagree(True), expected_text="Tensor")


def pass_through(t: Tensor):
    return ident(t)


reveal_type(pass_through(q), expected_text="Tensor")

# Branches or a loop that disagree on the shape give a plain Tensor.
s = q
for _ in range(3):
    s = s[1:]
reveal_type(s, expected_text="Tensor")


# Return shapes from the docstring: `out:` (or `returns:`), with the tuple forms.
def batch_doc(d: Tensor) -> tuple[Tensor, Tensor]:
    """
    d: [N]
    out: x, y each [B, T]
    """
    return d[None], d[None]


def batch_pos(d: Tensor):
    """
    returns: [B, T+1], [B, T]
    """
    return d, d


reveal_type(batch_doc(rows[0]), expected_text="tuple[Tensor[B, T], Tensor[B, T]]")
reveal_type(batch_pos(rows[0]), expected_text="tuple[Tensor[B, T+1], Tensor[B, T]]")


# The same lines as comments at the top of the body; one with `or` isn't one shape.
def commented(x: Tensor, c: Tensor):
    # x: [B, T, E]
    # c: [B, T, C] or [B, T - 1, C]
    # out: [B, T]
    reveal_type(x, expected_text="Tensor[B, T, E]")
    reveal_type(c, expected_text="Tensor")
    # later: [Z]   (not read: the body has started)
    return x.sum(-1)


reveal_type(commented(q, q), expected_text="Tensor[B, T]")


# An unannotated parameter with a shape line is a Tensor of that shape; with a None default,
# Tensor[...] | None. self isn't.
class Block:
    def forward(self, x, conditioning=None):
        # x: [B, T, P, E]
        # conditioning: [B, T, E]
        reveal_type(x, expected_text="Tensor[B, T, P, E]")
        reveal_type(conditioning, expected_text="Tensor[B, T, E] | None")
        return x


# Tuple targets: `each` shape for every name, or one per name (nested tuples flattened); both
# also reach names unpacked from a generator or a list. A count that doesn't match gives nothing.
p1, p2 = rows, q  # [B, 1], [B, 2]
reveal_type(p1, expected_text="Tensor[B, 1]")
reveal_type(p2, expected_text="Tensor[B, 2]")
r1, (r2, r3) = rows, (q, q)  # [R], [S], [T]
reveal_type(r3, expected_text="Tensor[T]")
g1, g2, g3 = (t * 2 for t in logits)  # each [B, nh, T, hs]
reveal_type(g2, expected_text="Tensor[B, nh, T, hs]")
m1, m2 = list(logits)  # [M], [N]
reveal_type(m2, expected_text="Tensor[N]")
c1, c2 = rows, q  # [A], [B], [C]
reveal_type(c1, expected_text="Tensor[B, T+1]")
b1, b2 = rows, rows  # each [B, T]
reveal_type(b1, expected_text="Tensor[B, T]")  # one shape for both; the comment wins


# A docstring parameter shape is the first value's: a new value brings its own.
def grow(idx: Tensor, steps: int) -> Tensor:
    """
    idx: [B, T]
    """
    nxt = idx[:, :1]
    idx = torch.cat([idx, nxt], dim=1)  # [B, T+1]
    reveal_type(idx, expected_text="Tensor[B, T+1]")
    return idx


# view/reshape with one -1: what the other sizes leave of the source's dims.
vl = torch.randn(B, T, V)  # [B, T, V]
reveal_type(vl.reshape(B * T, -1), expected_text="Tensor[B*T, V]")
reveal_type(vl.view(B, -1), expected_text="Tensor[B, T*V]")
reveal_type(vl.view(-1, 7), expected_text="Tensor[_, 7]")  # a -1 not worked out is `_`

# With every size given, the source's shape isn't needed.
unknown = torch.zeros(B * T)
reveal_type(unknown.view(B, T), expected_text="Tensor[B, T]")
flat = torch.randn(B * T)  # [B*T]
reveal_type(flat.view(B, T), expected_text="Tensor[B, T]")

# multinomial: [..., V] -> [..., num_samples].
probs = F.softmax(vl, -1)
reveal_type(torch.multinomial(probs[:, -1], num_samples=1), expected_text="Tensor long[B, 1]")
reveal_type(probs[:, -1].multinomial(1), expected_text="Tensor long[B, 1]")

# Slices with names are at most their length: x[:n] is shorter when x has fewer rows.
def first_rows(n_rows: int) -> None:
    reveal_type(vl[:n_rows], expected_text="Tensor[≤n_rows, T, V]")


reveal_type(vl[: 1 + 2], expected_text="Tensor[3, T, V]")  # a known int is fine
reveal_type(vl[1:3], expected_text="Tensor[2, T, V]")


# Calling a module runs its forward: its shapes come through.
class Head(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        """
        x: [B, T, E]
        out: [B, T, V]
        """
        return x


class Pool(nn.Module):
    def forward(self, x: Tensor):
        # x: [B, T, E]
        return x.sum(-1)


reveal_type(Head()(q), expected_text="Tensor[B, T, V]")
reveal_type(Pool()(q), expected_text="Tensor[B, T]")


# A slice with names can run past the end: at most its length. Literal slices stay exact.
def windows(xs: Tensor, d: Tensor, ix: Tensor, i: int, n: int):
    # xs: [N, T]
    # d: [N]
    # ix: [B]
    reveal_type(xs[i : i + n], expected_text="Tensor[≤n, T]")
    reveal_type(xs[:n], expected_text="Tensor[≤n, T]")
    reveal_type(xs[i:], expected_text="Tensor[≤N, T]")
    reveal_type(xs[i:n], expected_text="Tensor[≤(n-i), T]")
    reveal_type(xs[i:-1], expected_text="Tensor")
    reveal_type(xs[1:3], expected_text="Tensor[2, T]")
    # stack over a comprehension: as many as what's iterated (a tensor's rows, a range).
    reveal_type(torch.stack([d[j : j + n] for j in ix]), expected_text="Tensor[B, ≤n]")
    reveal_type(torch.stack([xs[k] for k in range(n)], dim=1), expected_text="Tensor[T, n]")
    # At most B against B broadcasts to at most B; `<=` in a comment reads as ≤.
    a = xs[i : i + n]
    b = torch.zeros(n, 4)  # [n, T]
    reveal_type(a + b, expected_text="Tensor[≤n, T]")
    c = torch.zeros(3, 4)  # [<= B, T]
    reveal_type(c, expected_text="Tensor[≤B, T]")


# A shape comment on an Any value makes it a tensor, as an unannotated parameter's shape line does.
def any_values(zs, W):
    write = zs[0][0, -1] @ W  # [D]
    reveal_type(write, expected_text="Tensor[D]")
    a, b = zs  # [B], [T, E]
    reveal_type(a, expected_text="Tensor[B]")
    reveal_type(b, expected_text="Tensor[T, E]")
    none = print()  # [D]
    reveal_type(none, expected_text="None")
