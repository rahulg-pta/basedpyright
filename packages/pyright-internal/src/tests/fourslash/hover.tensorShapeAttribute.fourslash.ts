/// <reference path="typings/fourslash.d.ts" />

// @filename: pyrightconfig.json
//// {
////   "shapeSeparator": "comma"
//// }

// @filename: torch/__init__.pyi
//// class Tensor:
////     T: Tensor
////     mT: Tensor
////     grad: Tensor | None

// @filename: test.py
//// from torch import Tensor
//// def f(W: Tensor):
////     # W: [V, E]
////     return W.[|/*marker1*/T|], W.[|/*marker2*/mT|]

// A tensor attribute shows the shape the access works out (`W.T` is [E, V]), not its declared
// plain Tensor.
helper.verifyHover('markdown', {
    marker1: '```python\n(constant) T: Tensor[E, V]\n```',
    marker2: '```python\n(variable) mT: Tensor[E, V]\n```',
});
