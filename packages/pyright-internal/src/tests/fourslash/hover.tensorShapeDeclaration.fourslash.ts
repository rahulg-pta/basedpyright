/// <reference path="typings/fourslash.d.ts" />

// @filename: pyrightconfig.json
//// {
////   "shapeSeparator": "comma"
//// }

// @filename: torch/__init__.pyi
//// class Tensor: ...

// @filename: test.py
//// from typing import Protocol
//// from torch import Tensor
//// class Cache(Protocol):
////     [|/*marker1*/logits|]: Tensor  # [B, T, V]
////     [|/*marker2*/attn|]: list[Tensor]  # [[B, T, E]]
//// def f(c: Cache):
////     return c.[|/*marker3*/attn|]

// A field's name where it's declared shows the comment's shape, as reading it does.
helper.verifyHover('markdown', {
    marker1: '```python\n(variable) logits: Tensor[B, T, V]\n```',
    marker2: '```python\n(variable) attn: list[Tensor[B, T, E]]\n```',
    marker3: '```python\n(variable) attn: list[Tensor[B, T, E]]\n```',
});
