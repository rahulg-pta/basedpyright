# Shapes in containers: `each [S]` on declared lists and dicts, lists that share one shape,
# argument comments, norm.
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace as namespace

import torch
from torch import Tensor


@dataclass
class Cache:
    embed: Tensor  # [B, T, E]
    attn: list[Tensor]  # each [B, T, E]
    ffn: list[Tensor]  # each [B, T, E]


# `each [S]` on a declared list: its elements; indexing, slicing, iterating and zip keep it.
def read(cache: Cache):
    reveal_type(cache.attn, expected_text="list[Tensor[B, T, E]]")
    reveal_type(cache.attn[0], expected_text="Tensor[B, T, E]")
    reveal_type(cache.attn[1:], expected_text="list[Tensor[B, T, E]]")
    for a in cache.attn:
        reveal_type(a, expected_text="Tensor[B, T, E]")
    for i, (a, f) in enumerate(zip(cache.attn, cache.ffn, strict=True)):
        reveal_type(f, expected_text="Tensor[B, T, E]")


# On a dict (and Mapping, ...): its values; methods of the container keep it.
def acts_of(n: int, m: Mapping[str, Tensor]):
    acts: dict[str, Tensor] = {}  # each [B, T, E]
    reveal_type(acts, expected_text="dict[str, Tensor[B, T, E]]")
    reveal_type(acts["embed"], expected_text="Tensor[B, T, E]")
    reveal_type(acts.get("x"), expected_text="Tensor[B, T, E] | None")
    for v in acts.values():
        reveal_type(v, expected_text="Tensor[B, T, E]")
    mm = m  # each [N]
    reveal_type(mm, expected_text="Mapping[str, Tensor[N]]")
    return namespace(embed=acts["embed"], attn=[acts[f"attn{i}"] for i in range(n)])


reveal_type(
    acts_of(2, {}), expected_text="SimpleNamespace[{embed: Tensor[B, T, E], attn: list[Tensor[B, T, E]]}]"
)


# A list built from tensors of one shape keeps it; `+=` or `+` with another shape drops it.
def decompose(cache: Cache):
    parts = [cache.embed]
    reveal_type(parts, expected_text="list[Tensor[B, T, E]]")
    for a, f in zip(cache.attn, cache.ffn, strict=True):
        parts += [a, f]
    reveal_type(parts, expected_text="list[Tensor[B, T, E]]")
    reveal_type(parts + [cache.embed[0]], expected_text="list[Tensor]")
    mixed = [cache.embed]
    mixed += ["embed"]
    mixed += [cache.embed[0]]
    reveal_type(mixed, expected_text="list[str | Tensor]")
    reveal_type([cache.embed, cache.embed[0]], expected_text="list[Tensor]")


# A comment at an argument's line end shapes that argument.
def stacked(parts: list[Tensor]):
    return namespace(
        names=["embed"],
        stack=torch.stack(parts),  # [C, B, T, E]
    )


reveal_type(stacked([]).stack, expected_text="Tensor[C, B, T, E]")


# norm reduces like sum, its dim second (p first); Tensor.norm's Any | Tensor gets the shape.
def norms(cache: Cache):
    x = torch.stack(cache.attn)  # [C, B, T, E]
    reveal_type(x[:, 0, -1].norm(dim=-1), expected_text="Tensor[C]")
    reveal_type(x.norm(2, -1, True), expected_text="Tensor[C, B, T, 1]")
    reveal_type(torch.norm(x, dim=0), expected_text="Tensor[B, T, E]")


# `_`: a size not known. Joining a list of unknown length, a mask, nonzero, a -1 not worked out.
# Anything worked out from `_` is `_`, a reduction over it removes it, and two `_` are never the
# same size; against a known size it broadcasts to that size.
def unknown(cache: Cache, starts: list[int]):
    parts = [cache.embed]
    parts += [cache.embed]
    s = torch.stack(parts)
    reveal_type(s, expected_text="Tensor[_, B, T, E]")
    reveal_type(torch.cat(parts), expected_text="Tensor[_, T, E]")
    reveal_type(torch.cat(parts, dim=-1), expected_text="Tensor[B, T, _]")
    reveal_type(torch.stack((cache.embed, cache.embed)), expected_text="Tensor[2, B, T, E]")  # a tuple counts
    reveal_type(s.sum(0) - cache.embed, expected_text="Tensor[B, T, E]")
    reveal_type(s.reshape(-1, 4), expected_text="Tensor[_, 4]")
    reveal_type(s.flatten(0, 1), expected_text="Tensor[_, T, E]")
    reveal_type(torch.stack([cache.embed[0] for _ in starts]), expected_text="Tensor[_, T, E]")
    mask = cache.embed.sum(-1) > 0
    reveal_type(mask, expected_text="Tensor bool[B, T]")
    reveal_type(cache.embed[mask], expected_text="Tensor[_, E]")
    reveal_type(mask.nonzero(), expected_text="Tensor long[_, 2]")
    reveal_type(cache.embed.masked_select(mask[..., None]), expected_text="Tensor[_]")
    written = torch.stack(parts)  # [C, B, T, E]
    reveal_type(written, expected_text="Tensor[C, B, T, E]")
