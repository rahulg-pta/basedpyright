"""The project's dims (`[tool.basedpyright.dims]`, set by the test), and this docstring's entries
over them: the same letter, or the same variable under another letter.

dims:
    nh = "n_kv_head"  # here: key/value heads
    G = "n_group"  # query heads per key/value head
    C = 'n_ctx'
"""

import torch
from einops import rearrange
from torch import Tensor, nn


class Attention(nn.Module):
    def __init__(self, n_embed: int, n_head: int, n_kv_head: int, n_group: int, n_ctx: int):
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        # E from the project; nh from this file (n_kv_head), so n_head has no letter here
        reveal_type(nn.Linear(n_embed, 4 * n_embed), expected_text="Linear([..., E]) -> [..., 4*E]")
        reveal_type(nn.Linear(n_embed, n_kv_head), expected_text="Linear([..., E]) -> [..., nh]")
        reveal_type(nn.Linear(n_embed, n_head), expected_text="Linear([..., E]) -> [..., n_head]")
        reveal_type(nn.Linear(n_group, n_embed), expected_text="Linear([..., G]) -> [..., E]")
        # block_size is T in the project, but this file names n_ctx C
        reveal_type(nn.Linear(n_ctx, n_embed), expected_text="Linear([..., C]) -> [..., E]")

    def forward(self, x: Tensor):
        # x: [B, T, E]
        q = rearrange(x, "b t (nh hs) -> b nh t hs", nh=self.n_kv_head)
        reveal_type(q, expected_text="Tensor[B, nh, T, hs]")


def picture_model(x: Tensor, t: Tensor):
    # x: [B, 3, SIZE, SIZE]
    # t: [B]
    # out: [B, 3, SIZE, SIZE]
    return x


# What's passed wins, but a number doesn't replace a name of the dims (B is one, SIZE isn't).
def call_sizes(n: int, side: int, one: Tensor):
    # one: [1]
    numbers = torch.zeros(4, 3, 32, 32)
    reveal_type(picture_model(numbers, one), expected_text="Tensor[B, 3, 32, 32]")
    mixed = torch.zeros(n, 3, 32, 32)
    reveal_type(picture_model(mixed, torch.zeros(n)), expected_text="Tensor[n, 3, 32, 32]")
    names = torch.zeros(n, 3, side, side)
    reveal_type(picture_model(names, torch.zeros(n)), expected_text="Tensor[n, 3, side, side]")
    # The name and its number are both fine to write; another number isn't (reportShapeMismatch).
    ones = torch.zeros(1, 3, 32, 32)
    a = picture_model(ones, one)  # [B, 3, 32, 32]
    b = picture_model(ones, one)  # [1, 3, 32, 32]
    c = picture_model(ones, one)  # [B, 3, SIZE, SIZE]
    d = picture_model(ones, one)  # [B, 3, 64, 64]
    return a, b, c, d
