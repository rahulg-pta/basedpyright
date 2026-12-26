# An array's dtype where numpy's types don't say it: from the tensor it comes from, or a comment.
import numpy as np
import torch
from torch import Tensor


def from_tensor(x: Tensor):
    # x: [B, 3, H, W]
    pixels = x.byte().numpy()
    reveal_type(pixels, expected_text="np.uint8[B, 3, H, W]")
    reveal_type(x.long().numpy(), expected_text="np.int64[B, 3, H, W]")
    reveal_type((x > 0).numpy(), expected_text="np.bool[B, 3, H, W]")
    # No dtype on a tensor: a float, or one that isn't known.
    reveal_type(x.numpy(), expected_text="np[B, 3, H, W]")

    # It stays through what keeps it...
    reveal_type(pixels[0], expected_text="np.uint8[3, H, W]")
    reveal_type(pixels[:, 0], expected_text="np.uint8[B, H, W]")
    reveal_type(pixels.T, expected_text="np.uint8[W, H, 3, B]")
    reveal_type(pixels.transpose(0, 2, 3, 1), expected_text="np.uint8[B, H, W, 3]")
    reveal_type(np.expand_dims(pixels, 0), expected_text="np.uint8[1, B, 3, H, W]")
    reveal_type(torch.from_numpy(pixels), expected_text="Tensor uint8[B, 3, H, W]")
    for picture in pixels:
        reveal_type(picture, expected_text="np.uint8[3, H, W]")
    # ...and not through what doesn't.
    reveal_type(pixels.astype(np.float32), expected_text="np.float32[B, 3, H, W]")
    reveal_type(pixels > 0, expected_text="np.bool[B, 3, H, W]")
    reveal_type(pixels.cumsum(1), expected_text="np[B, 3, H, W]")
    reveal_type(np.exp(pixels), expected_text="np[B, 3, H, W]")


def written(a: np.ndarray, b: np.ndarray):
    # a: np.uint8[n, T]
    reveal_type(a, expected_text="np.uint8[n, T]")
    reveal_type(a[0], expected_text="np.uint8[T]")
    c = b  # np.int64[n, T]
    reveal_type(c, expected_text="np.int64[n, T]")
    d = b  # np.uint16[n, T]
    reveal_type(d, expected_text="np.uint16[n, T]")
    a = np.zeros((3, 4))
    reveal_type(a, expected_text="np.float64[3, 4]")


def to_images(x: Tensor) -> np.ndarray:
    # x: [B, 3, H, W]
    # out: np.uint8[B, 3, H, W]
    return x.numpy()


def zeros_of(n: int) -> np.ndarray:
    return np.zeros((n, 3))


def returned(x: Tensor):
    # x: [B, 3, H, W]
    reveal_type(to_images(x), expected_text="np.uint8[B, 3, H, W]")
    reveal_type(to_images(x)[0], expected_text="np.uint8[3, H, W]")
    reveal_type(zeros_of(5), expected_text="np.float64[n, 3]")


# `np` in a comment: a numpy array. A plain one is for tensors.
def says_np(a: np.ndarray, x: Tensor, untyped, many):
    # untyped: np.float32[n, T]
    # many: [np[n, T]]
    reveal_type(untyped, expected_text="np.float32[n, T]")
    reveal_type(many, expected_text="list[np[n, T]]")
    b = a  # np[n, T]
    reveal_type(b, expected_text="np[n, T]")
    pictures = []  # [np.uint8[B, H, W, 3]] one per run
    reveal_type(pictures, expected_text="list[np.uint8[B, H, W, 3]]")
    reveal_type(pictures[0][0], expected_text="np.uint8[H, W, 3]")
    by_name = {}  # {str: np.bool[n]}
    reveal_type(by_name, expected_text="dict[str, np.bool[n]]")
    p, q = a, x  # np.int64[n], [T]
    reveal_type(p, expected_text="np.int64[n]")
    reveal_type(q, expected_text="Tensor[T]")
    y = x  # np[n, T]
    reveal_type(y, expected_text="Tensor")
