# Shapes in containers: `[[S]]` on declared lists, `{str: [S]}` on dicts, lists that share one shape,
# argument comments, norm, iterating with zip/enumerate, sizes read off tensors.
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


# Several tensor indices index together, paired up: their shapes broadcast and take the place of
# the dims they index. Ints beside them join in. With a slice, ... or None between them, their
# dims go first (as torch does). diagonal drops two dims and puts the diagonal's length last.
def several_indices(p: Tensor, x: Tensor, q: Tensor, m: Tensor, N: int):
    """
    p: [L, B, H, T, T]
    x: [A, B, C]
    q: long[N]
    m: bool[B, H]
    """
    reveal_type(p[..., q, q - N + 1], expected_text="Tensor[L, B, H, N]")
    reveal_type(p[..., q, q - N + 1].mean((1, 3)), expected_text="Tensor[L, H]")
    reveal_type(p[..., q[:, None], q], expected_text="Tensor[L, B, H, N, N]")
    reveal_type(x[:, 0, q], expected_text="Tensor[A, N]")
    reveal_type(x[0, :, q], expected_text="Tensor[N, B]")
    reveal_type(x[q, :, q], expected_text="Tensor[N, B]")
    reveal_type(p[0, m], expected_text="Tensor[_, T, T]")
    reveal_type(p.diagonal(-1, -2, -1), expected_text="Tensor[L, B, H, T-1]")
    reveal_type(p.diagonal(0, -2, -1)[..., 1:], expected_text="Tensor[L, B, H, T-1]")
    reveal_type(torch.diagonal(p, 0, 3, 4), expected_text="Tensor[L, B, H, T]")
    reveal_type(x.diagonal(), expected_text="Tensor[C, _]")
    reveal_type(torch.zeros(3, 5).diagonal(1), expected_text="Tensor[3]")


# `/` in a size divides evenly: every 2nd entry (x[..., 0::2]) or a chunk is Dh/2, and flatten,
# cat or view put the halves back (Dh/2 and 2 is Dh). `Dh//2` from code is Dh/2 too.
# outer gives [N, M].
def exact_division(x: Tensor, cos: Tensor, y: Tensor, a: Tensor, b: Tensor, N: int):
    """
    x: [B, H, T, Dh]
    cos: [T, Dh//2]
    y: [N, D]
    a: [N]
    b: [M]
    """
    x1, x2 = x[..., 0::2], x[..., 1::2]
    reveal_type(x1, expected_text="Tensor[B, H, T, Dh/2]")
    reveal_type(x2, expected_text="Tensor[B, H, T, Dh/2]")
    reveal_type(x[..., ::4], expected_text="Tensor[B, H, T, Dh/4]")
    reveal_type(y[:, 1:5:2], expected_text="Tensor")
    reveal_type(torch.zeros(3, 8)[:, 1::2], expected_text="Tensor[3, 4]")
    reveal_type(cos * x1, expected_text="Tensor[B, H, T, Dh/2]")
    out = torch.stack([x1 * cos - x2 * cos, x1 * cos + x2 * cos], dim=-1)
    reveal_type(out, expected_text="Tensor[B, H, T, Dh/2, 2]")
    reveal_type(out.flatten(-2), expected_text="Tensor[B, H, T, Dh]")
    reveal_type(torch.stack([cos, cos], dim=-1).flatten(-2), expected_text="Tensor[T, Dh]")
    h1, h2 = x.chunk(2, dim=-1)
    reveal_type(h1, expected_text="Tensor[B, H, T, Dh/2]")
    reveal_type(torch.chunk(y, 4, 1)[0], expected_text="Tensor[N, D/4]")
    reveal_type(torch.cat([h1, h2], dim=-1), expected_text="Tensor[B, H, T, Dh]")
    reveal_type(torch.cat([-h2, h1], dim=-1), expected_text="Tensor[B, H, T, Dh]")
    reveal_type(x.unflatten(-1, (-1, 2)), expected_text="Tensor[B, H, T, Dh/2, 2]")
    reveal_type(x.unflatten(-1, (-1, 2)).flatten(-2), expected_text="Tensor[B, H, T, Dh]")
    reveal_type(y.view(N, -1, 2), expected_text="Tensor[N, D/2, 2]")
    reveal_type(y.reshape(N, -1, 2).flatten(1), expected_text="Tensor[N, D]")
    reveal_type(torch.outer(a, b), expected_text="Tensor[N, M]")
    reveal_type(a.outer(b), expected_text="Tensor[N, M]")


# unbind gives the slices along a dim (the first without one), each without it.
def unbound(x: Tensor, a: Tensor, mask: Tensor, i: int):
    """
    x: [B, T, H, D]
    a: [N]
    mask: bool[B, T]
    """
    reveal_type(x.unbind(2), expected_text="tuple[Tensor[B, T, D], ...]")
    reveal_type(x.unbind(), expected_text="tuple[Tensor[T, H, D], ...]")
    reveal_type(torch.unbind(x, dim=-1), expected_text="tuple[Tensor[B, T, H], ...]")
    reveal_type(torch.unbind(input=x, dim=1)[0], expected_text="Tensor[B, H, D]")
    reveal_type(a.unbind(), expected_text="tuple[Tensor[], ...]")
    reveal_type(mask.unbind(1), expected_text="tuple[Tensor bool[B], ...]")
    reveal_type(x.unbind(i), expected_text="tuple[Tensor, ...]")
    reveal_type(x.unbind(4), expected_text="tuple[Tensor, ...]")
    first, second = x.unbind(2)
    reveal_type(second, expected_text="Tensor[B, T, D]")
    reveal_type([*x.unbind(2), first], expected_text="list[Tensor[B, T, D]]")
    reveal_type(torch.stack(x.unbind(2)), expected_text="Tensor[_, B, T, D]")


# argsort and element-wise checks keep the shape, with their own dtype.
def same_shape(x: Tensor, n: int):
    # x: [N, D]
    reveal_type(x.argsort(1), expected_text="Tensor long[N, D]")
    reveal_type(x.argsort(1)[:, :n], expected_text="Tensor long[N, ≤n]")
    reveal_type(torch.argsort(x, dim=0, descending=True), expected_text="Tensor long[N, D]")
    reveal_type(x.isnan(), expected_text="Tensor bool[N, D]")
    reveal_type(x.logical_not(), expected_text="Tensor bool[N, D]")
    reveal_type(torch.isfinite(x), expected_text="Tensor bool[N, D]")
    reveal_type(torch.isclose(x, x[0]), expected_text="Tensor bool[N, D]")


# Branches that agree on the dims keep the shape, also when one is written with spaces.
def branches(n: int, length: int, flag: bool):
    if flag:
        pick = torch.randint(26, (n, length))
    else:
        pick = torch.randn(n, 26).argsort(1)[:, :length]  # long[n length]
    reveal_type(pick, expected_text="Tensor long[n, length]")
    reveal_type([torch.zeros(n, length + 1), torch.zeros(n, length+1)], expected_text="list[Tensor[n, length+1]]")
    if flag:
        other = torch.zeros(n, length)
    else:
        other = torch.zeros(n, 3)  # [n 3]
    reveal_type(other, expected_text="Tensor")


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
    many = tuple(c.ffn)  # each [B, T, E]
    reveal_type(many, expected_text="tuple[Tensor[B, T, E], ...]")  # each: every element, any length
    three = (x, x, x)  # each [B]
    reveal_type(three, expected_text="tuple[Tensor[B], Tensor[B], Tensor[B]]")
    p, q = x, x  # each [B, T]
    reveal_type(q, expected_text="Tensor[B, T]")  # each: every name
    p, q = x, x  # [B, T]
    reveal_type(q, expected_text="Tensor")  # a plain shape doesn't spread over names
    agree, kl = [], []  # each [[C]]
    reveal_type(kl, expected_text="list[Tensor[C]]")
    no_each = []  # each [C]
    reveal_type(no_each, expected_text="list[Unknown]")  # each is for tuples: a list's is [[C]]
    logits, parts = x, [x]  # [B, T, V], [[B, T]]
    reveal_type(parts, expected_text="list[Tensor[B, T]]")
    single = (x, x)  # [B], [T]
    reveal_type(single, expected_text="tuple[Tensor[B], Tensor[T]]")  # one name: its tuple's elements
    bare = (x, x)  # [B]
    reveal_type(bare, expected_text="tuple[Tensor, Tensor]")  # a plain shape doesn't spread: `each`
    rows = x.view(2, -1)  # [(B*T), E]
    reveal_type(rows, expected_text="Tensor[(B*T), E]")  # parens in a dim: still a tensor
    ids = [x.long() for _ in range(4)]  # 4 * [long[B, T]]
    reveal_type(ids, expected_text="list[4 * Tensor long[B, T]]")  # a dtype on a list's element
    masks = {}  # {str: bool[B, T]}
    reveal_type(masks, expected_text="dict[str, Tensor bool[B, T]]")
    kept = [x.long()]  # [[B, T]]
    reveal_type(kept, expected_text="list[Tensor long[B, T]]")  # none written: the dtype stays
    means, others = [], []  # each 4 * [L * [[T, H]]]
    reveal_type(others, expected_text="list[4 * list[L * Tensor[T, H]]]")  # an empty list of lists
    reveal_type(means[0][1], expected_text="Tensor[T, H]")
    by_name = {}  # {str: [[B, T]]}
    reveal_type(by_name, expected_text="dict[str, list[Tensor[B, T]]]")
    records = []  # [{str: [D]}]
    reveal_type(records, expected_text="list[dict[str, Tensor[D]]]")


# An empty dict takes its key type and values from the comment, as an empty list does.
def empty_dict():
    acts = {}  # {str: [B, T, E]}
    reveal_type(acts, expected_text="dict[str, Tensor[B, T, E]]")
    by_layer = {}  # {int: [B, T]}
    reveal_type(by_layer, expected_text="dict[int, Tensor[B, T]]")
    filled = {"a": torch.zeros(3)}  # {str: [N]}
    reveal_type(filled, expected_text="dict[{'a': Tensor[N]}]")  # known keys: each value


# zip, enumerate, reversed, iter, list and sorted over a shaped tensor give its rows, as a for
# loop does (they take it as an Iterable, whose element would otherwise be a plain Tensor).
def rows_of(logits: Tensor, names: list[str]):
    # logits: [C, V]
    mask = logits > 0
    for name, l, m in zip(names, logits, mask, strict=True):
        reveal_type(l, expected_text="Tensor[V]")
        reveal_type(m, expected_text="Tensor bool[V]")
    for i, row in enumerate(logits):
        reveal_type(row, expected_text="Tensor[V]")
    for row in reversed(logits):
        reveal_type(row, expected_text="Tensor[V]")
    reveal_type(list(logits), expected_text="list[Tensor[V]]")
    reveal_type(iter(logits), expected_text="Iterator[Tensor[V]]")
    reveal_type(sorted(logits, key=len), expected_text="list[Tensor[V]]")
    for (i, l), m in zip(enumerate(logits), mask):
        reveal_type(l, expected_text="Tensor[V]")


# A size read off a shaped tensor (len(x), x.shape[i], x.size(i)) is that dim, also in arithmetic.
def sizes_from(W: Tensor, d: Tensor):
    # W: [V, E]
    # d: long[N]
    reveal_type(torch.arange(len(W)), expected_text="Tensor long[V]")
    reveal_type(torch.arange(W.shape[0]), expected_text="Tensor long[V]")
    reveal_type(torch.zeros(W.size(-1), len(d) - 4), expected_text="Tensor[E, N-4]")
    reveal_type(torch.zeros(len(W[0])), expected_text="Tensor[E]")
    reveal_type(torch.zeros(len([1, 2])), expected_text="Tensor[len([1,2])]")  # not a tensor: as written


# x.new_empty(...) and friends: the sizes given, whatever x's shape (and x's dtype unless given).
def new_of(rows: Tensor, x: Tensor, C: int, E: int):
    # rows: long[n, T + 1]
    T = rows.shape[1] - 1
    reveal_type(rows.new_empty(C, len(rows) * T, E, dtype=torch.float32), expected_text="Tensor[C, n*T, E]")
    reveal_type(rows.new_zeros((C, E)), expected_text="Tensor long[C, E]")
    reveal_type(rows.new_full((C, 2), 0), expected_text="Tensor long[C, 2]")
    reveal_type(x.new_empty(C, E), expected_text="Tensor[C, E]")


# A 1 in a product changes nothing: flattening [B, T, 1] gives B*T.
def ones(x: Tensor):
    # x: [B, T, 1]
    reveal_type(x.flatten(), expected_text="Tensor[B*T]")


# A function's return shape in the call's terms: its int parameters' names become the sizes
# passed (a name, a number, simple arithmetic); a parameter left to its default, or passed
# anything else, keeps its name.
def val_rows(n: int, T: int = 512) -> Tensor:
    return torch.zeros(n, T + 1, dtype=torch.long)


def pair(B: int, T: int):
    x = torch.zeros(B, T)
    return x, x[:, :-1]


def call_sizes(B: int, T: int, bs: int, blk: int, xs: list[int]):
    reveal_type(val_rows(B, T=T), expected_text="Tensor long[B, T+1]")
    reveal_type(val_rows(2, T=6), expected_text="Tensor long[n, T+1]")  # numbers: the names stay
    reveal_type(val_rows(bs, T=blk - 1), expected_text="Tensor long[bs, blk]")
    reveal_type(val_rows(bs * 2, T=blk), expected_text="Tensor long[bs*2, blk+1]")
    reveal_type(val_rows(bs), expected_text="Tensor long[bs, T+1]")
    reveal_type(val_rows(xs[0], T=blk), expected_text="Tensor long[n, blk+1]")
    reveal_type(pair(bs, blk), expected_text="tuple[Tensor[bs, blk], Tensor[bs, blk-1]]")


# A tensor argument binds its parameter's dims: idx: long[B, T] called with long[≤b, T] makes the
# result's B ≤b. A class the function declares it returns (`-> Out`) reads its fields with them.
class Out(Protocol):
    logits: Tensor  # [B, T, V]
    acts: list[Tensor]  # [[B, T, E]]


def run(idx: Tensor) -> Out:
    # idx: long[B, T]
    ...



def head(idx: Tensor):
    # idx: long[B, T]
    return idx.float()


def both(x: Tensor, y: Tensor):
    # x: [B, T]
    # y: [B, T]
    return x


def bound_sizes(rows: Tensor, b: int, a: Tensor, c: Tensor):
    # rows: long[n, T + 1]
    # a: [P, Q]
    # c: [R, Q]
    x = rows[:b, :-1]
    reveal_type(x, expected_text="Tensor long[≤b, T]")
    reveal_type(head(x), expected_text="Tensor[≤b, T]")
    out = run(x)
    reveal_type(out.logits, expected_text="Tensor[≤b, T, V]")
    reveal_type(out.acts[0], expected_text="Tensor[≤b, T, E]")
    reveal_type(both(a, c), expected_text="Tensor[B, Q]")  # B is P and R: kept


# `...` takes the dims the argument has there, numbers too. Two arguments that differ keep it.
def lens(resid: Tensor) -> Tensor:
    # resid: [..., D]
    # out: [..., V]
    ...


def two(x: Tensor, y: Tensor) -> Tensor:
    # x: [..., D]
    # y: [..., D]
    # out: [..., V]
    ...


def rest_dims(a: Tensor, b: Tensor, c: Tensor, d: Tensor, e: Tensor):
    # a: [B, T, D]
    # b: [2, B, T, D]
    # c: [D]
    # d: [..., T, D]
    # e: [B, T, E]
    reveal_type(lens(a), expected_text="Tensor[B, T, V]")
    reveal_type(lens(b), expected_text="Tensor[2, B, T, V]")
    reveal_type(lens(c), expected_text="Tensor[V]")
    reveal_type(lens(d), expected_text="Tensor[..., T, V]")
    reveal_type(two(a, e), expected_text="Tensor[B, T, V]")
    reveal_type(two(a, c), expected_text="Tensor[..., V]")


# Several names before the colon share the shape, when they're all parameters.
def shared(right: Tensor, wrong: Tensor, x: Tensor, y: Tensor, z: Tensor):
    # right, wrong: long[B], one token id per prompt
    # x, y: each [B, D]
    # then, z: [Q]
    reveal_type(right, expected_text="Tensor long[B]")
    reveal_type(wrong, expected_text="Tensor long[B]")
    reveal_type(x, expected_text="Tensor[B, D]")
    reveal_type(y, expected_text="Tensor[B, D]")
    reveal_type(z, expected_text="Tensor")


def shared_docstring(a: Tensor, b: Tensor):
    """Both inputs.

    a, b: [B, T]
    """
    reveal_type(a, expected_text="Tensor[B, T]")
    reveal_type(b, expected_text="Tensor[B, T]")


# A list comment on a return line shapes the function's result, the count too (a list
# comprehension is one value, not names to unpack); a declared `-> list[Tensor]` takes it.
def layer_outputs(x: Tensor) -> list[Tensor]:
    return [x for _ in range(4)]  # L * [[B, T]]


def untyped_outputs(zs: dict):
    return [zs[i] for i in range(4)]  # L * [[B, T, H]]


def returned_lists(x: Tensor):
    reveal_type(layer_outputs(x), expected_text="list[L * Tensor[B, T]]")
    reveal_type(untyped_outputs({})[0], expected_text="Tensor[B, T, H]")  # Unknown elements: tensors


# A new key works like a variable: its value keeps its own shape, not the shape of the dict's
# other values (`run['means']` was list[L * Tensor[B, T, H]], from run['zs']).
def key_like_variable(zs: list[Tensor], plain: list[Tensor]):
    run = {"zs": zs}  # {str: L * [[B, T, H]]}
    run["means"] = [z.mean(0) for z in plain]
    reveal_type(run["means"], expected_text="list[Tensor]")
    means = [z.mean(0) for z in plain]
    reveal_type(means, expected_text="list[Tensor]")
    run["sums"] = [z.sum(0) for z in plain]  # L * [[T, H]]
    reveal_type(run["sums"], expected_text="list[L * Tensor[T, H]]")
    sized = {"x": torch.zeros(2, 3)}
    sized["one"] = plain[0].mean(0)  # [T, H]
    reveal_type(sized["one"], expected_text="Tensor[T, H]")  # the comment, as on a variable
    sized["y"] = torch.zeros(4, 5)  # [N, M]
    reveal_type(sized["y"], expected_text="Tensor[N, M]")  # the comment beats worked-out sizes


# A parameter's shape line takes a container's spec, as a variable's comment does (before: only
# a tensor's; `stories: [long[T]]` left list[Tensor]). Prose may follow it.
def param_containers(stories: list[Tensor], zs: list[Tensor], acts: dict[str, Tensor], pair: tuple[Tensor, Tensor]):
    """Lists, dicts and tuples.

    stories: [long[T]], each starting with its eot
    acts: {str: [B, T, D]}
    """
    # zs: L * [[T, H]]
    # pair: [B], long[T]
    reveal_type(stories, expected_text="list[Tensor long[T]]")
    for story in stories:
        reveal_type(story, expected_text="Tensor long[T]")
    reveal_type(zs, expected_text="list[L * Tensor[T, H]]")
    reveal_type(torch.stack(zs), expected_text="Tensor[L, T, H]")
    reveal_type(acts["embed"], expected_text="Tensor[B, T, D]")
    reveal_type(pair, expected_text="tuple[Tensor[B], Tensor long[T]]")


def param_container_line(
    xs: list[Tensor],  # [[B, T]]
    ys: list[Tensor],
):
    reveal_type(xs, expected_text="list[Tensor[B, T]]")
    reveal_type(ys, expected_text="list[Tensor]")


# Several names: one spec each, left to right, or one for all.
def param_names(xs: list[Tensor], ys: list[Tensor], a: Tensor, b: list[Tensor]):
    # xs, ys: [[B]]
    # a, b: [T], [[T, H]]
    reveal_type(ys, expected_text="list[Tensor[B]]")
    reveal_type(a, expected_text="Tensor[T]")
    reveal_type(b, expected_text="list[Tensor[T, H]]")


# Without an annotation, a container spec makes a list or dict of tensors, as a tensor's makes one.
def param_unannotated(stories, acts):
    # stories: [long[T]]
    # acts: {str: [B, T, D]}
    reveal_type(stories, expected_text="list[Tensor long[T]]")
    reveal_type(acts, expected_text="dict[str, Tensor[B, T, D]]")


# `/` everywhere: a divided size is exact, by a number or a name. A slice shows the rounding: ≤n.
def divided_sizes(x: Tensor, n: int, B: int, H: int):
    # x: [n, D]
    reveal_type(torch.zeros(n // B, 3), expected_text="Tensor[n/B, 3]")
    reveal_type(torch.zeros(3, H * (n // H)), expected_text="Tensor[3, n]")
    reveal_type(x[: n // B * B], expected_text="Tensor[≤n, D]")
    reveal_type(x[: n // B], expected_text="Tensor[n/B, D]")  # never past the end
    reveal_type(x[: n // 2], expected_text="Tensor[n/2, D]")
    reveal_type(x[: n // (B * H)], expected_text="Tensor[n/(B*H), D]")
    reveal_type(x[: n // B * H], expected_text="Tensor[≤(n/B*H), D]")  # may be more than n
    reveal_type(x[: n // B + 1], expected_text="Tensor[≤(n/B+1), D]")
    reveal_type(x[: B // 2], expected_text="Tensor[≤(B/2), D]")
    reveal_type(x[:n], expected_text="Tensor[n, D]")


# A whole shape as the sizes: x.shape, x.size(), a slice, a star, two added.
def whole_shapes(x: torch.Tensor, sizes: tuple[int, ...], n: int):
    # x: [B, 3, 32, 32]
    reveal_type(torch.randn(x.shape), expected_text="Tensor[B, 3, 32, 32]")
    reveal_type(torch.zeros(x.shape, dtype=torch.long), expected_text="Tensor long[B, 3, 32, 32]")
    reveal_type(torch.randn(*x.shape), expected_text="Tensor[B, 3, 32, 32]")
    reveal_type(torch.randn(x.shape[:2]), expected_text="Tensor[B, 3]")
    reveal_type(torch.randn(n, *x.shape[1:]), expected_text="Tensor[n, 3, 32, 32]")
    reveal_type(torch.randn((*x.shape[:-1], 5)), expected_text="Tensor[B, 3, 32, 5]")
    reveal_type(torch.randn(x.shape[:-1] + (n,)), expected_text="Tensor[B, 3, 32, n]")
    reveal_type(torch.randint(0, 5, x.shape), expected_text="Tensor long[B, 3, 32, 32]")
    reveal_type(x.flatten(1).view(x.shape), expected_text="Tensor[B, 3, 32, 32]")
    reveal_type(x.view(*x.shape[:2], -1), expected_text="Tensor[B, 3, 32*32]")
    # Sizes that aren't known give no shape.
    reveal_type(torch.randn(sizes), expected_text="Tensor")
    reveal_type(torch.randn(*sizes), expected_text="Tensor")
    reveal_type(torch.randn((*sizes, 5)), expected_text="Tensor")
    reveal_type(torch.randn(x.shape[:n]), expected_text="Tensor")


def size_of(q: torch.Tensor):
    # q: [M, T]
    return q.shape


# A shape kept in a variable remembers its dims; it's no tensor, and stays a torch.Size.
def kept_shapes(x: torch.Tensor, y: torch.Tensor, flag: bool):
    # x: [B, 3, D]
    # y: [B, W]
    s = x.shape
    reveal_type(s, expected_text="Size[B, 3, D]")
    reveal_type(torch.randn(s), expected_text="Tensor[B, 3, D]")
    reveal_type(torch.randn(*s), expected_text="Tensor[B, 3, D]")
    reveal_type(torch.zeros(s[0], s[-1]), expected_text="Tensor[B, D]")
    head = s[:2]
    reveal_type(torch.zeros(head), expected_text="Tensor[B, 3]")
    # In the caller's names.
    reveal_type(size_of(y), expected_text="Size[B, W]")
    reveal_type(torch.zeros(size_of(y)), expected_text="Tensor[B, W]")
    # One of two shapes: not known.
    either = x.shape if flag else y.shape
    reveal_type(either, expected_text="Size")
    reveal_type(torch.zeros(either), expected_text="Tensor")
    while flag:
        s = s[:-1]
    reveal_type(s, expected_text="Size")
    plain: torch.Size = x.shape
    several: list[torch.Size] = [x.shape, y.shape]
    return plain, several


# A comment where a namespace or a dict gets a value the checker knows no shape of: the
# namespace (dict) remembers it, not only a read of the attribute right after.
def commented_entries(saved: dict[str, Tensor], w: Tensor):
    # w: [D, K]
    ns = namespace()
    ns.x = saved["x"]  # [T, D]
    reveal_type(ns.x, expected_text="Tensor[T, D]")
    reveal_type(ns, expected_text="SimpleNamespace[{x: Tensor[T, D]}]")
    ns.k = ns.x @ w
    reveal_type(ns, expected_text="SimpleNamespace[{x: Tensor[T, D], k: Tensor[T, K]}]")

    outer = namespace(inner=namespace())
    outer.inner.x = saved["x"]  # [T, D]
    reveal_type(outer, expected_text="SimpleNamespace[{inner: SimpleNamespace[{x: Tensor[T, D]}]}]")
    copy = ns
    reveal_type(copy.x, expected_text="Tensor[T, D]")

    # A later write replaces it; a marker says nothing.
    ns.x = saved["y"]
    reveal_type(ns, expected_text="SimpleNamespace[{x: Tensor, k: Tensor[T, K]}]")
    ns.x = saved["y"]  # [?]
    reveal_type(ns, expected_text="SimpleNamespace[{x: Tensor, k: Tensor[T, K]}]")

    # A dict entry's comment, like an argument's: at the end of its own line.
    d = {
        "x": saved["x"],  # [T, D]
        "n": 3,  # [3, 4]
        "y": saved["y"],
        "z": saved["z"]  # [T]
    }
    reveal_type(d, expected_text="dict[{'x': Tensor[T, D], 'n': int, 'y': Tensor, 'z': Tensor[T]}]")
    # The statement's comment isn't the last entry's.
    whole = {"x": saved["x"]}  # {str: [B, T]}
    reveal_type(whole["x"], expected_text="Tensor[B, T]")
    return d, whole, copy
