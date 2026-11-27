"""The project's dims (`[tool.basedpyright.dims]`, set by the test), and this docstring's entries
over them: the same letter, or the same variable under another letter.

dims:
    nh = "n_kv_head"  # here: key/value heads
    G = "n_group"  # query heads per key/value head
    C = 'n_ctx'
"""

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
