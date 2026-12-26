# numpy's functions: arrays made from sizes, np.f(a) and rng.f(size=...), with numpy's own rules
# where they differ from torch's.
from collections.abc import Callable

import numpy as np
from numpy import zeros


def made(n: int, T: int):
    reveal_type(np.zeros((n, 32, 32, 3)), expected_text="ndarray float64[n, 32, 32, 3]")
    reveal_type(np.zeros(n), expected_text="ndarray float64[n]")
    reveal_type(np.ones((n, T), np.int64), expected_text="ndarray float64[n, T]")  # the 2nd is the dtype, no size
    reveal_type(zeros((n, T + 1)), expected_text="ndarray float64[n, T+1]")
    reveal_type(np.arange(n), expected_text="ndarray int64[n]")
    reveal_type(np.arange(2, n), expected_text="ndarray int64[n-2]")
    reveal_type(np.arange(2, 10, 3), expected_text="ndarray int64[3]")
    reveal_type(np.linspace(0, 1), expected_text="ndarray float64[50]")
    reveal_type(np.linspace(0, 1, T), expected_text="ndarray float64[T]")
    reveal_type(np.eye(n), expected_text="ndarray float64[n, n]")
    reveal_type(np.array([[1, 2, 3], [4, 5, 6]]), expected_text="ndarray[2, 3]")
    reveal_type(np.array([i * 2 for i in range(n)]), expected_text="ndarray[n]")
    reveal_type(np.array([i for i in range(n) if i > 2]), expected_text="ndarray[_]")


def drawn(n: int, T: int):
    rng = np.random.default_rng(0)
    reveal_type(rng.random((n, T)), expected_text="ndarray float64[n, T]")
    reveal_type(rng.normal(size=(n, T)), expected_text="ndarray float64[n, T]")
    reveal_type(rng.normal(0, 1, n), expected_text="ndarray float64[n]")
    reveal_type(rng.integers(0, 5, size=n), expected_text="ndarray int64[n]")
    reveal_type(rng.permutation(n), expected_text="ndarray int64[n]")
    reveal_type(rng.choice(5, n), expected_text="ndarray[n]")
    reveal_type(np.random.randn(n, T), expected_text="ndarray float64[n, T]")
    rows = np.zeros((n, T))
    reveal_type(rng.choice(rows, 8), expected_text="ndarray[8, T]")


def functions(n: int, H: int, W: int, k: int):
    a = np.zeros((n, H))
    im = np.zeros((H, W, 3))
    reveal_type(np.exp(a), expected_text="ndarray[n, H]")
    reveal_type(np.maximum(0, a), expected_text="ndarray[n, H]")
    reveal_type(np.mean(a, axis=0), expected_text="ndarray float64[H]")
    reveal_type(np.where(a, a, 0), expected_text="ndarray[n, H]")
    reveal_type(np.zeros_like(a), expected_text="ndarray float64[n, H]")
    reveal_type(np.linalg.norm(a, axis=1), expected_text="ndarray float64[n]")
    reveal_type(np.expand_dims(a, 0), expected_text="ndarray float64[1, n, H]")
    reveal_type(np.tile(a, (2, 1)), expected_text="ndarray float64[2*n, H]")
    reveal_type(np.diff(a), expected_text="ndarray float64[n, H-1]")
    reveal_type(np.pad(a, ((0, 1), (2, 3))), expected_text="ndarray float64[n+1, H+5]")

    # A whole order, where torch's transpose swaps two dims.
    reveal_type(im.transpose(2, 0, 1), expected_text="ndarray float64[3, H, W]")
    reveal_type(np.transpose(im, (2, 0, 1)), expected_text="ndarray float64[3, H, W]")
    reveal_type(im.transpose(), expected_text="ndarray float64[3, W, H]")
    # Without an axis these flatten.
    reveal_type(a.cumsum(), expected_text="ndarray float64[n*H]")
    reveal_type(a.cumsum(1), expected_text="ndarray float64[n, H]")
    reveal_type(a.repeat(3), expected_text="ndarray float64[3*n*H]")
    reveal_type(a.repeat(3, axis=0), expected_text="ndarray float64[3*n, H]")
    reveal_type(a.copy(), expected_text="ndarray float64[n, H]")
    reveal_type(a.ravel(), expected_text="ndarray float64[n*H]")

    b = np.zeros((k, H))
    reveal_type(np.concatenate([a, b]), expected_text="ndarray[n+k, H]")
    reveal_type(np.stack([a, a], axis=-1), expected_text="ndarray[n, H, 2]")
    reveal_type(np.vstack([a, b]), expected_text="ndarray[n+k, H]")
    reveal_type(np.vstack([a[0], b[0]]), expected_text="ndarray[2, H]")
    reveal_type(np.hstack([a, a]), expected_text="ndarray[n, 2*H]")
    # The parts of a list, not the whole array's shape.
    reveal_type(np.split(im, 3, axis=2)[0], expected_text="ndarray float64[H, W, 1]")
    reveal_type(np.split(a, [1, 2])[0], expected_text="ndarray[tuple[Any, ...], dtype[float64]]")


# What numpy's stubs leave as Any.
def any_results(n: int, H: int):
    a = np.zeros((n, H))
    reveal_type(a[0], expected_text="ndarray float64[H]")
    reveal_type(a[0, 1], expected_text="Any")  # a number
    reveal_type(a[[0, 2]], expected_text="ndarray float64[2, H]")
    reveal_type(a[::-1], expected_text="ndarray float64[n, H]")
    reveal_type(np.matmul(a, a.T), expected_text="ndarray float64[n, n]")
    reveal_type(np.dot(a, a[0]), expected_text="ndarray float64[n]")
    reveal_type(np.dot(a[0], a[0]), expected_text="Any")
    reveal_type(np.einsum("ij,kj->ik", a, a), expected_text="ndarray float64[n, n]")
    reveal_type(a == 0, expected_text="ndarray bool[n, H]")
    reveal_type(a != a[0], expected_text="ndarray bool[n, H]")
    reveal_type(a[a == 0], expected_text="ndarray float64[_]")
    reveal_type(np.array(["x", "y"]) == "x", expected_text="ndarray bool[2]")
    reveal_type((a == 0).mean(), expected_text="float64")
    for row in a:
        reveal_type(row, expected_text="ndarray float64[H]")
        for x in row:
            reveal_type(x, expected_text="Any")

    # The sizes are ints, so they make other arrays.
    reveal_type(a.shape, expected_text="tuple[int, ...]")
    rows, width = a.shape
    reveal_type(np.zeros((rows, width)), expected_text="ndarray float64[rows, width]")
    reveal_type(np.zeros((a.shape[0], 3)), expected_text="ndarray float64[n, 3]")


# A decorator typed Callable[P, R] -> Callable[P, R] keeps the function's shapes, in the call's sizes.
def cache[**P, R](f: Callable[P, R]) -> Callable[P, R]:
    return f


@cache
def load(n: int, seed: int):
    return np.zeros((n, 32)), np.arange(n)


def same[T](x: T) -> T:
    return x


def decorated(m: int):
    image, words = load(m, seed=0)
    reveal_type(image, expected_text="ndarray float64[m, 32]")
    reveal_type(words, expected_text="ndarray int64[m]")
    # Without a dims legend, a number doesn't replace a name.
    reveal_type(load(200_000, 0)[0], expected_text="ndarray float64[n, 32]")
    # A generic function's own -> T still passes its argument's type on, not its shape.
    reveal_type(same(image), expected_text="ndarray[tuple[Any, ...], dtype[float64]]")
