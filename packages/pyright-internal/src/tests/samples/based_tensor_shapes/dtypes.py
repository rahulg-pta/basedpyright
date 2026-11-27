"""Dtypes: a tensor that isn't a float shows its dtype before the shape, Tensor bool[T, T].

dims:
    B = "batch_size"  # batch size
    T = "block_size"  # context length
    V = "vocab_size"  # tokens in the vocabulary
"""

import torch
from torch import Tensor, nn


# From creation: an explicit dtype, Python ints or bools as data, randint and an int arange.
def made(batch_size: int, block_size: int, vocab_size: int):
    reveal_type(torch.ones(block_size, block_size, dtype=torch.bool), expected_text="Tensor bool[T, T]")
    reveal_type(torch.zeros(batch_size, dtype=torch.int64), expected_text="Tensor long[B]")
    reveal_type(torch.zeros(batch_size, dtype=torch.float), expected_text="Tensor[B]")
    reveal_type(torch.tensor([1, 2, 3]), expected_text="Tensor long[3]")
    reveal_type(torch.tensor([True, False]), expected_text="Tensor bool[2]")
    reveal_type(torch.tensor([0.5, 1]), expected_text="Tensor[2]")  # a float among them
    reveal_type(torch.randint(vocab_size, (batch_size,)), expected_text="Tensor long[B]")
    reveal_type(torch.arange(block_size), expected_text="Tensor long[T]")
    reveal_type(torch.full((batch_size,), True), expected_text="Tensor bool[B]")


# Through operations: comparisons are bool, argmax long, long + 1 stays long, / gives floats.
def through(logits: Tensor, idx: Tensor, x: Tensor):
    # logits: [B, T, V]
    # idx: long[B, T]
    # x: [B, T]
    reveal_type(idx, expected_text="Tensor long[B, T]")
    reveal_type(idx[:, -1], expected_text="Tensor long[B]")
    reveal_type(idx + 1, expected_text="Tensor long[B, T]")
    reveal_type(idx * 0.5, expected_text="Tensor[B, T]")
    reveal_type(idx / 2, expected_text="Tensor[B, T]")
    reveal_type(logits.argmax(-1), expected_text="Tensor long[B, T]")
    reveal_type(logits == 0, expected_text="Tensor bool[B, T, V]")
    reveal_type((logits > 0) & (logits < 1), expected_text="Tensor bool[B, T, V]")
    reveal_type(~(logits > 0), expected_text="Tensor bool[B, T, V]")
    reveal_type((logits > 0).sum(-1), expected_text="Tensor long[B, T]")  # a count
    reveal_type(x.long(), expected_text="Tensor long[B, T]")
    reveal_type(idx.float(), expected_text="Tensor[B, T]")
    reveal_type(x.to(torch.bool), expected_text="Tensor bool[B, T]")
    reveal_type(idx.to("cuda"), expected_text="Tensor long[B, T]")  # a device keeps it
    reveal_type(torch.zeros_like(idx), expected_text="Tensor long[B, T]")
    nxt = torch.multinomial(logits[:, -1].exp(), 1)
    reveal_type(nxt, expected_text="Tensor long[B, 1]")
    reveal_type(torch.cat([idx, nxt], dim=1), expected_text="Tensor long[B, T+1]")
    for row in idx:
        reveal_type(row, expected_text="Tensor long[T]")


# A tensor with no shape still shows its dtype; one with neither is a plain Tensor.
def unshaped(t: Tensor):
    reveal_type(t > 0, expected_text="Tensor bool")
    reveal_type((t > 0).long(), expected_text="Tensor long")
    reveal_type(t + 1, expected_text="Tensor")


# Comments: a written dtype replaces the worked-out one (`float` clears it); a comment without
# one keeps it.
def written(x: Tensor, idx: Tensor):
    # x: [B, T]
    # idx: long[B, T]
    a = x  # bool[B, T]
    reveal_type(a, expected_text="Tensor bool[B, T]")
    b = idx  # float[B, T]
    reveal_type(b, expected_text="Tensor[B, T]")
    c = idx  # [N, M]
    reveal_type(c, expected_text="Tensor long[N, M]")
    d, e = x, idx  # bool[B, T], [B, T]
    reveal_type(d, expected_text="Tensor bool[B, T]")
    reveal_type(e, expected_text="Tensor long[B, T]")


# A buffer keeps its dtype: the causal mask.
class Masked(nn.Module):
    def __init__(self, block_size: int):
        super().__init__()
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)))

    def forward(self, T: int):
        reveal_type(~self.tril[:T, :T], expected_text="Tensor bool[T, T]")
