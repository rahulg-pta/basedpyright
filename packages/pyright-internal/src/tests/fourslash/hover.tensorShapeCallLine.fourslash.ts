/// <reference path="typings/fourslash.d.ts" />

// @filename: pyrightconfig.json
//// {
////   "shapeSeparator": "comma"
//// }

// @filename: torch/__init__.pyi
//// from typing import overload
//// class Size(tuple[int, ...]): ...
//// class Tensor:
////     shape: Size
////     def softmax(self, dim: int) -> Tensor: ...
////     def flatten(self, start_dim: int = 0, end_dim: int = -1) -> Tensor: ...
////     @overload
////     def expand(self, size: list[int], *, implicit: bool = False) -> Tensor: ...
////     @overload
////     def expand(self, *size: int, implicit: bool = False) -> Tensor: ...
//// def stack(tensors: list[Tensor], dim: int = 0) -> Tensor: ...
//// def cat(tensors: list[Tensor], dim: int = 0) -> Tensor: ...
//// def zeros(*size: int) -> Tensor: ...

// @filename: test.py
//// from typing import Protocol
//// import torch
//// from torch import Tensor
////
//// class Stats(Protocol):
////     names: list[str]
////     agree: Tensor  # [C]
////
//// def get(rows: Tensor) -> Stats: ...
////
//// def f(logits: Tensor, x: Tensor, rows: Tensor, s: [|/*protocol*/Stats|], n_batch_of_rows: int, block_of_tokens: int):
////     # logits: [C, V]
////     # x: [C, B, T, 1]
////     # rows: long[n, T + 1]
////     p = logits.[|/*method*/softmax|](-1)
////     y = x.[|/*flatten*/flatten|](1)
////     n = [|/*len*/len|](rows)
////     shape = rows.[|/*shape*/shape|]
////     u = logits.[|/*plain*/softmax|]
////     q = [|/*own*/get|](rows)
////     z = x.[|/*flatten2*/flatten|](0, 1)
////     j = torch.[|/*cat*/cat|]([logits, logits], dim=-1)
////     e = x.[|/*expand*/expand|](n_batch_of_rows, -1, -1, -1, -1)
////     r = [|/*long*/batches|](rows, batch_size=n_batch_of_rows, block_size=block_of_tokens)
////
//// def batches(d: Tensor, *, batch_size: int, block_size: int) -> Tensor:
////     # d: long[N]
////     return d
////
//// def scores(idx: Tensor) -> Tensor:  # [B, T, V]
////     # idx: [B, T]
////     return idx
////
//// a = [|/*bound*/scores|](torch.zeros(2, 3))
////
//// def named(h: Tensor):
////     # h: [N, 3]
////     c = [|/*renamed*/scores|](h)
////
//// def lens(resid: Tensor) -> Tensor:  # [..., V]
////     # resid: [..., D]
////     return resid
////
//// def rest(h: Tensor):
////     # h: [B, T, D]
////     c = [|/*rest*/lens|](h)

helper.verifyHover('markdown', {
    // `...` becomes the dims it took; the call line says which.
    rest: '```python\n(call) lens(Tensor[B, T, D]) -> Tensor[B, T, V]  # ...=[B, T]\n```\n\n\n---\n```python\n(function) def lens(resid: Tensor[..., D]) -> Tensor[..., V]\n```\n---\n```python\ndef lens(resid: Tensor) -> Tensor:  # [..., V]\n    # resid: [..., D]\n    return resid\n```',
    // Names beat numbers: the result keeps the callee's names, the call line shows what they were bound to.
    // Both are written like keyword arguments, the callee's name first.
    renamed: '```python\n(call) scores(Tensor[N, 3]) -> Tensor[N, T, V]  # B=N, T=3\n```\n\n\n---\n```python\n(function) def scores(idx: Tensor[B, T]) -> Tensor[B, T, V]\n```\n---\n```python\ndef scores(idx: Tensor) -> Tensor:  # [B, T, V]\n    # idx: [B, T]\n    return idx\n```',
    bound: '```python\n(call) scores(Tensor[2, 3]) -> Tensor[B, T, V]  # B=2, T=3\n```\n\n\n---\n```python\n(function) def scores(idx: Tensor[B, T]) -> Tensor[B, T, V]\n```\n---\n```python\ndef scores(idx: Tensor) -> Tensor:  # [B, T, V]\n    # idx: [B, T]\n    return idx\n```',
    method: '```python\n(call) Tensor[C, V].softmax(-1) -> Tensor[C, V]\n```\n\n\n---\n```python\n(method) def softmax(dim: int) -> Tensor\n```',
    flatten: '```python\n(call) Tensor[C, B, T, 1].flatten(1) -> Tensor[C, B*T]\n```\n\n\n---\n```python\n(method) def flatten(start_dim: int = 0, end_dim: int = -1) -> Tensor\n```',
    len: '```python\n(call) len(Tensor long[n, T + 1]) -> n\n```\n\n\n---\n```python\n(function) def len(obj: Sized, /) -> int\n```',
    shape: '```python\n(variable) shape: Size[n, T + 1]\n```',
    plain: '```python\n(method) def softmax(dim: int) -> Tensor\n```',
    own: '```python\n(call) get(Tensor long[n, T + 1]) -> Stats\n```\n\n\n---\n```python\n(function) def get(rows: Tensor) -> Stats\n```',
    long: '```python\n(call) batches(\n    Tensor long[n, T + 1],\n    batch_size=n_batch_of_rows,\n    block_size=block_of_tokens\n) -> Tensor long[N]\n```\n\n\n---\n```python\n(function) def batches(d: Tensor long[N], *, batch_size: int, block_size: int) -> Tensor long[N]\n```\n---\n```python\ndef batches(d: Tensor, *, batch_size: int, block_size: int) -> Tensor:\n    # d: long[N]\n    return d\n```',
    // What fills `*size` goes on one line, as `*size` does in the def.
    expand: '```python\n(call) Tensor[C, B, T, 1].expand(\n    n_batch_of_rows, -1, -1, -1, -1\n) -> Tensor[n_batch_of_rows, C, B, T, 1]\n```\n\n\n---\n```python\n(method) def expand(*size: int, implicit: bool = False) -> Tensor\n```',
    // A list written in the call shows its elements' shapes.
    cat: '```python\n(call) torch.cat(\n    [Tensor[C, V], Tensor[C, V]],\n    dim=-1\n) -> Tensor[C, 2*V]\n```\n\n\n---\n```python\n(function) def cat(tensors: list[Tensor], dim: int = 0) -> Tensor\n```',
    // Two parameters filled: one per line, as the def with two parameters goes, however short.
    flatten2: '```python\n(call) Tensor[C, B, T, 1].flatten(\n    0,\n    1\n) -> Tensor[C*B, T, 1]\n```\n\n\n---\n```python\n(method) def flatten(start_dim: int = 0, end_dim: int = -1) -> Tensor\n```',
    protocol: '```python\nclass Stats(Protocol):\n    names: list[str]\n    agree: Tensor[C]\n```',
});
