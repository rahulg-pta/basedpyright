/// <reference path="typings/fourslash.d.ts" />

// @filename: torch/__init__.pyi
//// class Tensor:
////     def argmax(self, dim: int | None = None, keepdim: bool = False) -> Tensor: ...
////     def gather(self, dim: int, index: Tensor) -> Tensor: ...
////     def sum(self, dim: int | None = None) -> Tensor: ...
//// def exp(input: Tensor) -> Tensor: ...
//// def randn(*size: int) -> Tensor: ...

// @filename: test.py
//// import torch
//// logp = torch.randn(3, 2, 6, 11)  # [C, B, T, V]
//// top = logp.[|/*marker1*/argmax|](-1, keepdim=True)
//// p = logp.[|/*marker2*/gather|](-1, top)
//// e = torch.[|/*marker3*/exp|](logp)
//// s = top.[|/*marker4*/sum|]()
//// n = torch.[|/*marker5*/randn|](3)
//// d = dict(
////     e=torch.[|/*marker6*/exp|](logp),  # [Q, B, T, V]
//// )

// A torch function or method in a call shows the shape that call returns.
helper.verifyHover('markdown', {
    marker1: '```python\n(method) def argmax(dim: int | None = None, keepdim: bool = False) -> Tensor long[C, B, T, 1]\n```',
    marker2: '```python\n(method) def gather(dim: int, index: Tensor) -> Tensor[C, B, T, 1]\n```',
    marker3: '```python\n(function) def exp(input: Tensor) -> Tensor[C, B, T, V]\n```',
    marker4: '```python\n(method) def sum(dim: int | None = None) -> Tensor long[]\n```',
    marker5: '```python\n(function) def randn(*size: int) -> Tensor[3]\n```', // from the sizes
    // An argument's comment shapes the argument, not what the call shows it works out.
    marker6: '```python\n(function) def exp(input: Tensor) -> Tensor[C, B, T, V]\n```',
});
