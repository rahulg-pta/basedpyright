/// <reference path="typings/fourslash.d.ts" />

// @filename: pyrightconfig.json
//// {
////   "shapeSeparator": "comma"
//// }

// @filename: torch/__init__.pyi
//// class Tensor:
////     def sum(self, dim: int | None = None) -> Tensor: ...
//// def randn(*size: int) -> Tensor: ...

// @filename: torch/nn/__init__.pyi
//// from .modules.module import Module as Module

// @filename: torch/nn/modules/__init__.pyi
////

// @filename: torch/nn/modules/module.pyi
//// from collections.abc import Callable
//// from typing import Any
//// class Module:
////     forward: Callable[..., Any]
////     __call__: Callable[..., Any]

// @filename: test.py
//// import torch
//// from torch import Tensor, nn
//// class GPT(nn.Module):
////     def forward(self, idx: Tensor) -> Tensor:
////         # idx: [B, T]
////         # out: [B, T, V]
////         return idx
//// model = GPT()
//// x = torch.randn(2, 3)  # [B, T]
//// a = [|/*marker1*/model|](x)
//// def loss(model: GPT, x: Tensor) -> Tensor:
////     return [|/*marker2*/model|](x)

// A module being called shows its forward's signature with the shapes, as a variable and as
// a parameter.
helper.verifyHover('markdown', {
    marker1:
        '```python\n(call) model(Tensor[B, T]) -> Tensor[B, T, V]\n```\n\n\n---\n```python\n(variable) model: GPT(idx: Tensor[B, T]) -> Tensor[B, T, V]\n```\n---\n```python\nmodel = GPT()\n```',
    marker2:
        '```python\n(call) model(x) -> Tensor[B, T, V]\n```\n\n\n---\n```python\n(parameter) model: GPT(idx: Tensor[B, T]) -> Tensor[B, T, V]\n```',
});
