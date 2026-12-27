/// <reference path="typings/fourslash.d.ts" />

// @filename: pyrightconfig.json
//// {
////   "shapeSeparator": "comma"
//// }

// @filename: torch/__init__.pyi
//// class Tensor: ...

// @filename: torch/nn/__init__.pyi
//// from .modules.container import ModuleList as ModuleList, Sequential as Sequential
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
//// from collections.abc import Iterable, Iterator
//// class ModuleList(Module):
////     def __init__(self, modules: Iterable[Module] | None = None) -> None: ...
////     def __iter__(self) -> Iterator[Module]: ...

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
//// class AttnB(nn.Module):
////     def forward(self, x: torch.Tensor) -> torch.Tensor:
////         # x: [B, T, E]
////         return x
//// class AttnC(nn.Module):
////     def forward(self, h: torch.Tensor) -> torch.Tensor:
////         # h: [B, T, E]
////         return h
//// class AttnD(nn.Module):
////     def forward(self, x: torch.Tensor, mask: bool = False) -> torch.Tensor:
////         # x: [B, T, E]
////         return x
//// def pick(kind: str):
////     same = Attn() if kind == "a" else AttnB()
////     renamed = Attn() if kind == "a" else AttnC()
////     other = Attn() if kind == "a" else AttnD()
////     return [|/*marker5*/same|], [|/*marker6*/renamed|], [|/*marker7*/other|]
//// def stack(n: int):
////     [|/*marker8*/heads|] = nn.ModuleList([Attn() for _ in range(n)])
////     return heads
//// def masked(n: int):
////     [|/*marker9*/one|] = AttnD()
////     [|/*marker10*/many|] = nn.ModuleList([AttnD() for _ in range(n)])
////     return one, many

// A module shows its class with what calling it does (its forward, not torch's Module.__call__,
// which is Callable[..., Any]): `layer: Linear(input: ...) -> ...`.
// A Sequential takes what its first module takes and returns what its modules give.
// An attribute being called (self.attn(x)) shows its forward too, with the call's shapes.
// A layer's parameter shows what its signature takes (Linear(3, 4) takes [..., 3]).
helper.verifyHover('markdown', {
    marker1:
        '```python\n(variable) layer: Linear(input: Tensor[..., 3]) -> Tensor[..., 4]\n```\n---\n```python\nlayer = nn.Linear(3, 4)\n```',
    marker2:
        '```python\n(variable) mlp: Sequential(input: Tensor[..., 4]) -> Tensor[..., 16]\n```\n---\n```python\nmlp = nn.Sequential(nn.Linear(4, 16), nn.ReLU())\n```',
    marker3:
        '```python\n(call) self.attn(Tensor[B, T, E]) -> Tensor[B, T, E]\n```\n\n\n---\n```python\n(variable) attn: Attn(x: Tensor[B, T, E]) -> Tensor[B, T, E]\n```\n---\n```python\nself.attn = Attn()\n```',
    marker4:
        '```python\n(variable) layer: Linear(input: Tensor[..., 3]) -> Tensor[..., 4]\n```\n---\n```python\nlayer = nn.Linear(3, 4)\n```', // outside a call
    // A union of modules: one line when their calls agree (without the names when those differ),
    // one line per module otherwise.
    marker5:
        '```python\n(variable) same: (Attn | AttnB)(x: Tensor[B, T, E]) -> Tensor[B, T, E]\n```\n---\n```python\nsame = Attn() if kind == "a" else AttnB()\n```',
    marker6:
        '```python\n(variable) renamed: (Attn | AttnC)(Tensor[B, T, E]) -> Tensor[B, T, E]\n```\n---\n```python\nrenamed = Attn() if kind == "a" else AttnC()\n```',
    marker7:
        '```python\n(variable) other: Attn(x: Tensor[B, T, E]) -> Tensor[B, T, E]\n    | AttnD(x: Tensor[B, T, E], mask: bool = False) -> Tensor[B, T, E]\n```\n---\n```python\nother = Attn() if kind == "a" else AttnD()\n```',
    // A ModuleList shows its count and its module's call.
    marker8:
        '```python\n(variable) heads: ModuleList[n * Attn(x: Tensor[B, T, E]) -> Tensor[B, T, E]]\n```\n---\n```python\nheads = nn.ModuleList([Attn() for _ in range(n)])\n```',
    // Several parameters: one per line, as a function's hover lays them out.
    marker9:
        '```python\n(variable) one: AttnD(\n    x: Tensor[B, T, E],\n    mask: bool = False\n) -> Tensor[B, T, E]\n```\n---\n```python\none = AttnD()\n```',
    marker10:
        '```python\n(variable) many: ModuleList[n * AttnD(\n    x: Tensor[B, T, E],\n    mask: bool = False\n) -> Tensor[B, T, E]]\n```\n---\n```python\nmany = nn.ModuleList([AttnD() for _ in range(n)])\n```',
});
