/// <reference path="typings/fourslash.d.ts" />

// @filename: pyrightconfig.json
//// {
////   "shapeSeparator": "comma"
//// }

// @filename: torch/__init__.pyi
//// class Tensor:
////     def __getitem__(self, indices) -> Tensor: ...
////     def __gt__(self, other) -> Tensor: ...
////     def __neg__(self) -> Tensor: ...
////     def __matmul__(self, other: Tensor) -> Tensor: ...
//// def randn(*size: int) -> Tensor: ...

// @filename: test.py
//// import torch
//// x = torch.randn(3, 2, 6, 16)  # [C, B, T, E]
//// w = torch.randn(16, 5)  # [E, V]
//// a = x[|/*marker1*/[:, 0, -1]|]
//// b = x[:, 0, -1[|/*marker2*/]|]
//// c = x[1:] [|/*marker3*/>|] x[:-1]
//// d = [|/*marker4*/-|]x
//// e = x [|/*marker5*/@|] w

// A subscript's brackets and an operator show the operands, the operation and what it gives.
const index = '```python\n(index) Tensor[C, B, T, E][:, 0, -1] -> Tensor[C, E]\n```';
const range = (line: number, start: number, end: number) => ({
    start: { line, character: start },
    end: { line, character: end },
});
helper.verifyHoverRanges('markdown', {
    marker1: [index, range(3, 4, 15)],
    marker2: [index, range(4, 4, 15)],
    marker3: [
        '```python\n(operator) Tensor[C-1, B, T, E] > Tensor[C-1, B, T, E] -> Tensor bool[C-1, B, T, E]\n```',
        range(5, 4, 18),
    ],
    marker4: ['```python\n(operator) -Tensor[C, B, T, E] -> Tensor[C, B, T, E]\n```', range(6, 4, 6)],
    marker5: ['```python\n(operator) Tensor[C, B, T, E] @ Tensor[E, V] -> Tensor[C, B, T, V]\n```', range(7, 4, 9)],
});
