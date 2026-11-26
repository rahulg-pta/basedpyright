/// <reference path="typings/fourslash.d.ts" />

// @filename: torch/__init__.pyi
//// class Tensor: ...

// @filename: torch/nn/__init__.pyi
//// from .modules.container import Sequential as Sequential
//// from .modules.module import Linear as Linear, Module as Module, ReLU as ReLU

// @filename: torch/nn/modules/__init__.pyi
////

// @filename: torch/nn/modules/module.pyi
//// from collections.abc import Callable
//// from typing import Any
//// from torch import Tensor
//// class Module:
////     forward: Callable[..., Any]
////     __call__: Callable[..., Any]
//// class Linear(Module):
////     def __init__(self, in_features: int, out_features: int) -> None: ...
////     def forward(self, input: Tensor) -> Tensor: ...
//// class ReLU(Module):
////     def forward(self, input: Tensor) -> Tensor: ...

// @filename: torch/nn/modules/container.pyi
//// from .module import Module
//// class Sequential(Module):
////     def __init__(self, *args: Module) -> None: ...
////     def forward(self, input): ...

// @filename: test.py
//// import torch
//// from torch import nn
//// [|/*marker4*/layer|] = nn.Linear(3, 4)
//// mlp = nn.Sequential(nn.Linear(4, 16), nn.ReLU())
//// [|/*marker1*/layer|](torch.Tensor())
//// [|/*marker2*/mlp|](torch.Tensor())
//// class Attn(nn.Module):
////     def forward(self, x: torch.Tensor) -> torch.Tensor:
////         # x: [B, T, E]
////         return x
//// class Block(nn.Module):
////     def __init__(self) -> None:
////         self.attn = Attn()
////     def forward(self, x: torch.Tensor) -> torch.Tensor:
////         # x: [B, T, E]
////         return self.[|/*marker3*/attn|](x)

// A module shows its class with what calling it does (its forward, not torch's Module.__call__,
// which is Callable[..., Any]): `layer: Linear(input: ...) -> ...`.
// A Sequential takes what its first module takes and returns what its modules give.
// An attribute being called (self.attn(x)) shows its forward too, with the call's shapes.
// A layer's parameter shows what its signature takes (Linear(3, 4) takes [..., 3]).
helper.verifyHover('markdown', {
    marker1: '```python\n(variable) layer: Linear(input: Tensor[..., 3]) -> Tensor\n```',
    marker2: '```python\n(variable) mlp: Sequential(input: Tensor[..., 4]) -> Tensor\n```',
    marker3: '```python\n(variable) attn: Attn(x: Tensor[B, T, E]) -> Tensor[B, T, E]\n```',
    marker4: '```python\n(variable) layer: Linear(input: Tensor[..., 3]) -> Tensor[..., 4]\n```', // outside a call
});
