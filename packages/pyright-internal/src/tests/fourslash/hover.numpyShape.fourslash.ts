/// <reference path="typings/fourslash.d.ts" />

// @filename: pyrightconfig.json
//// {
////   "shapeSeparator": "comma"
//// }

// @filename: numpy/__init__.pyi
//// from typing import Any, Generic, TypeVar
//// _S = TypeVar("_S", covariant=True)
//// _D = TypeVar("_D", covariant=True)
//// _T = TypeVar("_T")
//// class generic: ...
//// class float64(generic): ...
//// class dtype(Generic[_T]): ...
//// class ndarray(Generic[_S, _D]):
////     def __getitem__(self, key: int) -> Any: ...
//// _Array = ndarray[_S, dtype[_T]]
//// NDArray = ndarray[tuple[Any, ...], dtype[_T]]
//// class _Constructor:
////     def __call__(self, shape: tuple[int, int]) -> _Array[tuple[int, int], float64]: ...
//// zeros: _Constructor
//// def exp(x: Any) -> NDArray[float64]: ...

// @filename: test.py
//// import numpy as np
//// def [|/*marker1*/load|](n: int, T: int):
////     [|/*marker2*/image|] = np.zeros((n, T))
////     [|/*marker3*/warm|] = np.exp(image)
////     [|/*marker4*/row|] = image[0]
////     return image, warm

// numpy's stubs return their arrays by an alias (_Array, NDArray): the shape shows, not its name.
helper.verifyHover('markdown', {
    marker1: '```python\n(function) def load(n: int, T: int) -> tuple[np.float64[n, T], np.float64[n, T]]\n```',
    marker2: '```python\n(variable) image: np.float64[n, T]\n```\n---\n```python\nimage = np.zeros((n, T))\n```',
    marker3: '```python\n(variable) warm: np.float64[n, T]\n```\n---\n```python\nwarm = np.exp(image)\n```',
    marker4: '```python\n(variable) row: np.float64[T]\n```\n---\n```python\nrow = image[0]\n```',
});
