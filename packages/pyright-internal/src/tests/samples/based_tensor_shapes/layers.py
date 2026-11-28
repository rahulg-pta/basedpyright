"""Shapes through layers, from sizes and through einops.

dims:
    B = "batch_size"  # batch size
    T = "block_size"  # context length
    E = "n_embed"  # embedding size
    V = "vocab_size"  # tokens in the vocabulary
    nh = "n_head"  # attention heads
    hs = "head_size = E/nh"  # head size: a variable and a definition
"""

import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from torch import Tensor, nn


class ResidualProj(nn.Linear):
    """A Linear without its own forward: it keeps Linear's signature."""


class Config:
    n_embed: int
    vocab_size: int
    n_head: int


# Layers get a signature from their arguments, with the legend's letters for the sizes
# (cfg.n_embed, self.n_embed and n_embed are all E), or the size as written.
class Model(nn.Module):
    def __init__(self, cfg: Config, hidden: int):
        super().__init__()
        self.n_head = cfg.n_head
        self.tok = nn.Embedding(cfg.vocab_size, cfg.n_embed)
        self.qkv = nn.Linear(cfg.n_embed, 3 * cfg.n_embed)
        self.proj = ResidualProj(cfg.n_embed, cfg.n_embed)
        self.ln = nn.LayerNorm(cfg.n_embed)
        self.head = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)
        self.mlp = nn.Sequential(nn.Linear(cfg.n_embed, hidden), nn.ReLU(), nn.Linear(hidden, cfg.n_embed))
        self.blocks = nn.ModuleList([nn.Linear(cfg.n_embed, cfg.n_embed) for _ in range(2)])
        # A signature comment says it outright (and wins over the inferred one).
        self.odd = nn.Linear(cfg.n_embed, cfg.n_embed)  # ([..., E]) -> [..., 2*E]
        reveal_type(self.tok, expected_text="Embedding([...]) -> [..., E]")
        reveal_type(self.qkv, expected_text="Linear([..., E]) -> [..., 3*E]")
        reveal_type(self.proj, expected_text="ResidualProj([..., E]) -> [..., E]")
        reveal_type(self.ln, expected_text="LayerNorm([...]) -> [...]")
        reveal_type(nn.Linear(cfg.n_embed, hidden), expected_text="Linear([..., E]) -> [..., hidden]")

    def forward(
        self,
        idx: Tensor,  # [B, T]
    ) -> Tensor:  # [B, T, V]
        x = self.tok(idx)
        reveal_type(x, expected_text="Tensor[B, T, E]")
        reveal_type(self.ln(x), expected_text="Tensor[B, T, E]")
        reveal_type(self.mlp(x), expected_text="Tensor[B, T, E]")
        reveal_type(self.odd(x), expected_text="Tensor[B, T, 2*E]")
        for block in self.blocks:
            x = block(x)
        reveal_type(x, expected_text="Tensor[B, T, E]")

        # einops: the pattern's names take the input's dims; a group works out its one unknown part.
        qkv = rearrange(self.qkv(x), "b t (three e) -> three b t e", three=3)
        reveal_type(qkv, expected_text="Tensor[3, B, T, E]")
        q, k, v = (rearrange(t, "b t (nh hs) -> b nh t hs", nh=self.n_head) for t in qkv)
        reveal_type(q, expected_text="Tensor[B, nh, T, hs]")  # E/nh, named by the legend's hs
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        reveal_type(out, expected_text="Tensor[B, nh, T, hs]")
        out = rearrange(out, "b nh t hs -> b t (nh hs)")
        reveal_type(out, expected_text="Tensor[B, T, E]")  # nh*hs is E again
        reveal_type(rearrange(x, "b t e -> (b t) e"), expected_text="Tensor[B*T, E]")
        return self.head(self.ln(self.proj(out)))


# Names beat numbers: numbers don't replace forward's names (the call line shows B=2, T=3); names do.
reveal_type(Model.forward(Model(Config(), 4), torch.zeros(2, 3)), expected_text="Tensor[B, T, V]")
reveal_type(Model(Config(), 4)(torch.zeros(2, 3)), expected_text="Tensor[B, T, V]")  # a module call runs forward


def call_model(model: Model, idx: Tensor):
    # idx: [N, S]
    reveal_type(model(idx), expected_text="Tensor[N, S, V]")  # the caller's names


# Tensors made from sizes.
def made(batch_size: int, block_size: int, n: int):
    reveal_type(torch.zeros(batch_size, n), expected_text="Tensor[B, n]")
    reveal_type(torch.ones(4, block_size), expected_text="Tensor[4, T]")
    reveal_type(torch.randint(10, (batch_size,)), expected_text="Tensor long[B]")
    reveal_type(torch.arange(block_size), expected_text="Tensor long[T]")
    reveal_type(torch.arange(1, block_size + 1), expected_text="Tensor long[T]")
    reveal_type(torch.arange(0, n, 2), expected_text="Tensor long")  # a step: no shape (ints: long)
    reveal_type(torch.full((batch_size, n), 0.5), expected_text="Tensor[B, n]")
    reveal_type(torch.eye(n), expected_text="Tensor[n, n]")


# The return's shape from the returns, for `# out:` and `# [?]` (see markers.py).
def pair(
    x: Tensor,  # [B, T]
    w,  # [T, V]
):
    return x @ w, x


reveal_type(pair(torch.zeros(1, 2), torch.zeros(2, 3)), expected_text="tuple[Tensor[B, V], Tensor[B, T]]")  # numbers: the names stay


# A return's trailing comment shapes what it returns, as for an assignment.
def written(x: Tensor) -> Tensor:
    return x.float()  # [N, M]


def written_tuple(x: Tensor):
    return x, x  # [N], [M]


reveal_type(written(torch.zeros(1)), expected_text="Tensor[N, M]")
reveal_type(written_tuple(torch.zeros(1)), expected_text="tuple[Tensor[N], Tensor[M]]")


# A union of modules (a factory picking one) keeps the shape their forwards agree on.
class AttnA(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        return x


class AttnB(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        return x.exp()


def make(kind: str):
    return AttnA() if kind == "a" else AttnB()


def use(x: Tensor):
    # x: [B, T, E]
    reveal_type(make("a")(x), expected_text="Tensor[B, T, E]")


# One pattern splitting three and the heads: 3*E over three=3 and nh leaves E/nh, which is hs.
def split_heads(qkv: Tensor, n_head: int):
    # qkv: [B, T, 3*E]
    q, k, v = rearrange(qkv, "b t (three nh hs) -> three b nh t hs", three=3, nh=n_head)
    reveal_type(q, expected_text="Tensor[B, nh, T, hs]")
    reveal_type(rearrange(q, "b nh t hs -> b t (nh hs)"), expected_text="Tensor[B, T, E]")


# einops.einsum: each input's names take its dims by position; the output is written with them.
def contract(q: Tensor, k: Tensor, z: Tensor, W_O: Tensor, W_E: Tensor, W_U: Tensor, x: Tensor, w: Tensor):
    # q: [B, nh, T, hs]
    # k: [B, nh, T, hs]
    # z: [B, T, nh, hs]
    # W_O: [nh, hs, E]
    # W_E: [V, E]
    # W_U: [E, V]
    # x: [B, T, E]
    # w: [1, E]
    reveal_type(einsum(q, k, "b nh t hs, b nh s hs -> b nh t s"), expected_text="Tensor[B, nh, T, T]")
    reveal_type(einsum(z, W_O, "b t nh hs, nh hs e -> b t nh e"), expected_text="Tensor[B, T, nh, E]")
    reveal_type(einsum(z, W_O, "b t nh hs, nh hs e -> b t e"), expected_text="Tensor[B, T, E]")
    # Names don't have to match the legend, and one dim can take several names (src/v both V).
    reveal_type(einsum(W_E, W_U, "src d, d v -> src v"), expected_text="Tensor[V, V]")
    reveal_type(einsum(x, "b t e -> b e"), expected_text="Tensor[B, E]")
    reveal_type(einsum(x, "b t e ->"), expected_text="Tensor[]")
    reveal_type(einsum(x, "... e -> ..."), expected_text="Tensor[B, T]")
    reveal_type(einsum(x, w, "... e, ... e -> ..."), expected_text="Tensor[B, T]")  # 1 broadcasts
    reveal_type(einsum(w, x, "o e, b t e -> b t o"), expected_text="Tensor[B, T, 1]")
    # No shape: a group (einops refuses those), an output name no input has, a rank that doesn't fit.
    reveal_type(einsum(x, "b t (e) -> b t e"), expected_text="Tensor")
    reveal_type(einsum(x, "b t e -> b t f"), expected_text="Tensor")
    reveal_type(einsum(x, "b e -> b"), expected_text="Tensor")


# The variable of a defined letter prints as the letter too: head_size is hs.
def head(n_embed: int, head_size: int, x: Tensor):
    # x: [B, T, E]
    reveal_type(nn.Linear(n_embed, head_size)(x), expected_text="Tensor[B, T, hs]")


# A ModuleList remembers how many modules it was built with; torch.cat over them counts them.
class Heads(nn.Module):
    def __init__(self, n_embed: int, n_head: int):
        super().__init__()
        head_size = n_embed // n_head
        self.heads = nn.ModuleList([nn.Linear(n_embed, head_size) for _ in range(n_head)])
        reveal_type(self.heads, expected_text="ModuleList[nh * Linear([..., E]) -> [..., hs]]")
        reveal_type(nn.ModuleList([nn.ReLU(), nn.ReLU()]), expected_text="ModuleList[2 * ReLU([...]) -> [...]]")
        reveal_type(self.heads[1:], expected_text="ModuleList[Linear([..., E]) -> [..., hs]]")  # a slice: no count

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        return torch.cat([h(x) for h in self.heads], dim=-1)


reveal_type(Heads(4, 2)(torch.zeros(1)), expected_text="Tensor[B, T, E]")  # nh*hs is E


# A registered buffer is the tensor it was registered with, in the class and its subclasses,
# where Module.__getattr__ gives `Tensor | Module`. x[:T] of a T dim is all of it.
class Masked(nn.Module):
    def __init__(self, block_size: int, n_embed: int):
        super().__init__()
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)), persistent=False)
        self.register_buffer(name="pos", tensor=torch.zeros(block_size, n_embed))
        self.register_buffer("unset", None)

    def forward(self, x: Tensor, T: int) -> Tensor:
        # x: [B, T, E]
        reveal_type(self.tril, expected_text="Tensor[T, T]")
        reveal_type(self.tril[:T, :T], expected_text="Tensor[T, T]")
        reveal_type(self.pos, expected_text="Tensor[T, E]")
        reveal_type(self.unset, expected_text="Tensor | Module")
        return x


class MaskedChild(Masked):
    def f(self):
        reveal_type(self.tril, expected_text="Tensor[T, T]")


reveal_type(Masked(8, 4).pos, expected_text="Tensor[T, E]")


# A layer's parameters have shapes from its arguments: nn.Linear stores weight as [out, in].
class CustomInit(nn.Linear):
    def __init__(self, n: int):
        super().__init__(n, 2 * n)


class Params(nn.Module):
    def __init__(self, n_embed: int, vocab_size: int):
        super().__init__()
        self.fc = nn.Linear(n_embed, 4 * n_embed)
        self.emb = nn.Embedding(vocab_size, n_embed)
        self.ln = nn.LayerNorm(n_embed)
        self.custom = CustomInit(n_embed)
        reveal_type(self.fc.weight, expected_text="Tensor[4*E, E]")
        reveal_type(self.fc.bias, expected_text="Tensor[4*E]")
        reveal_type(self.fc.weight.T, expected_text="Tensor[E, 4*E]")
        reveal_type(self.emb.weight, expected_text="Tensor[V, E]")
        reveal_type(self.ln.weight, expected_text="Tensor[E]")
        # its own __init__ may change what the arguments mean: no shape
        reveal_type(self.custom.weight, expected_text="Tensor")

    # A property with `-> Tensor` reads the shape its body gives, as a call does.
    @property
    def W_in(self) -> Tensor:
        return self.fc.weight.T


reveal_type(Params(4, 10).W_in, expected_text="Tensor[E, 4*E]")
reveal_type(Params(4, 10).emb.weight, expected_text="Tensor[V, E]")
