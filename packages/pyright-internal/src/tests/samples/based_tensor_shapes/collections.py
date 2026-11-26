# Shapes in containers: `[[S]]` on declared lists, `{str: [S]}` on dicts, lists that share one shape,
# argument comments, norm.
from collections.abc import Mapping
from typing import Protocol
from dataclasses import dataclass
from types import SimpleNamespace as namespace

import torch
from torch import Tensor


@dataclass
class Cache:
    embed: Tensor  # [B, T, E]
    attn: list[Tensor]  # [[B, T, E]]
    ffn: list[Tensor]  # [[B, T, E]]


# `[[S]]` on a declared list: its elements; indexing, slicing, iterating and zip keep it.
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
    acts: dict[str, Tensor] = {}  # {str: [B, T, E]}
    reveal_type(acts, expected_text="dict[str, Tensor[B, T, E]]")
    reveal_type(acts["embed"], expected_text="Tensor[B, T, E]")
    reveal_type(acts.get("x"), expected_text="Tensor[B, T, E] | None")
    for v in acts.values():
        reveal_type(v, expected_text="Tensor[B, T, E]")
    mm = m  # {str: [N]}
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


# Comments written the way Python writes the value: `[[S]]` a list, `L * [[S]]` (or
# `[[S]] * L`) with a count, `{str: [S]}` a dict, `([S1], [S2])` a tuple, `([S], ...)` one of
# any length. A plain `[S]` never reaches into a container.
class Counted(Protocol):
    attn: list[Tensor]  # L * [[B, T, E]]
    ffn: list[Tensor]  # [[B, T, E]] * L
    plain: list[Tensor]  # [B, T, E]


def written(c: Counted, x: Tensor):
    reveal_type(c.attn, expected_text="list[L * Tensor[B, T, E]]")
    reveal_type(c.ffn, expected_text="list[L * Tensor[B, T, E]]")
    reveal_type(c.plain, expected_text="list[Tensor]")  # a tensor's shape on a list: nothing
    reveal_type(torch.stack(c.attn), expected_text="Tensor[L, B, T, E]")
    reveal_type(torch.cat(c.attn, dim=-1), expected_text="Tensor[B, T, L*E]")
    norms = []  # [[C]]
    reveal_type(norms, expected_text="list[Tensor[C]]")  # an empty list: what it will hold
    a, b = [], []  # [[C]], [[]]
    reveal_type(b, expected_text="list[Tensor[]]")
    pair = (x, x)  # ([B, T], [B, T+1])
    reveal_type(pair, expected_text="tuple[Tensor[B, T], Tensor[B, T+1]]")
    many = tuple(c.ffn)  # ([B, T, E], ...)
    reveal_type(many, expected_text="tuple[Tensor[B, T, E], ...]")
    three = (x, x, x)  # 3 * ([B],)
    reveal_type(three, expected_text="tuple[Tensor[B], Tensor[B], Tensor[B]]")
    p, q = x, x  # [B, T]
    reveal_type(q, expected_text="Tensor[B, T]")  # one shape: every name
    logits, parts = x, [x]  # [B, T, V], [[B, T]]
    reveal_type(parts, expected_text="list[Tensor[B, T]]")
    single = (x, x)  # [B], [T]
    reveal_type(single, expected_text="tuple[Tensor, Tensor]")  # one name takes one spec: `([B], [T])`
    rows = x.view(2, -1)  # [(B*T), E]
    reveal_type(rows, expected_text="Tensor[(B*T), E]")  # parens in a dim: still a tensor


# An empty dict takes its key type and values from the comment, as an empty list does.
def empty_dict():
    acts = {}  # {str: [B, T, E]}
    reveal_type(acts, expected_text="dict[str, Tensor[B, T, E]]")
    by_layer = {}  # {int: [B, T]}
    reveal_type(by_layer, expected_text="dict[int, Tensor[B, T]]")
    filled = {"a": torch.zeros(3)}  # {str: [N]}
    reveal_type(filled, expected_text="dict[{'a': Tensor[N]}]")  # known keys: each value
