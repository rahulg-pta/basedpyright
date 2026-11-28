# A comment that starts with a bracket gives the tensors assigned on that line a shape:
# the text inside the brackets, as written. Display only; operations give a plain Tensor.
from typing import Protocol

import torch
from torch import Tensor


def make() -> Tensor: ...


def pair() -> tuple[Tensor, Tensor]: ...


logits = make()  # [C B T V]
reveal_type(logits, expected_text="Tensor[C, B, T, V]")

frames = make()  # [B, T, C, H, W] in pixels
reveal_type(frames, expected_text="Tensor[B, T, C, H, W]")

scalar = make()  # []
reveal_type(scalar, expected_text="Tensor[]")

marked = make()  # [?] marks where an editor shows the shape: no shape of its own
reveal_type(marked, expected_text="Tensor")

same = logits
reveal_type(same, expected_text="Tensor[C, B, T, V]")

plain = make()
reveal_type(plain, expected_text="Tensor")

x = make()  # [B T E]
x = make()  # [(B*T) E]
reveal_type(x, expected_text="Tensor[(B*T), E]")

a, b = pair()  # each [B T]
reveal_type(a, expected_text="Tensor[B, T]")
reveal_type(b, expected_text="Tensor[B, T]")

c, d = pair()  # [B T]
reveal_type(c, expected_text="Tensor")  # a plain shape doesn't spread over a tuple: `each`

agree = (
    make()
)  # [C]
reveal_type(agree, expected_text="Tensor[C]")

declared: Tensor = make()  # [N]
reveal_type(declared, expected_text="Tensor[N]")

# Not a shape: the comment doesn't start with a bracket, or the value isn't a tensor.
img = make()  # -> [0, 1]
reveal_type(img, expected_text="Tensor")
n = 3  # [C]
reveal_type(n, expected_text="Literal[3]")

# A list, set or dict keeps the shape its tensors share (its element type is fixed by its first
# contents); different shapes give none.
xs = [logits, logits]
reveal_type(xs, expected_text="list[Tensor[C, B, T, V]]")
reveal_type({logits}, expected_text="set[Tensor[C, B, T, V]]")
reveal_type([t for t in (logits,)], expected_text="list[Tensor[C, B, T, V]]")
reveal_type({"a": logits}, expected_text="dict[{'a': Tensor[C, B, T, V]}]")
reveal_type([logits, x], expected_text="list[Tensor]")
reveal_type((logits, x), expected_text="tuple[Tensor[C, B, T, V], Tensor[(B*T), E]]")


class Lens(Protocol):
    logits: Tensor  # [C, B, T, V]


def read(lens: Lens) -> None:
    reveal_type(lens.logits, expected_text="Tensor[C, B, T, V]")
    reveal_type(logits, expected_text="Tensor[C, B, T, V]")


def per_layer(t: Tensor, other: Tensor) -> None:
    """
    t: [C]
    """
    reveal_type(t, expected_text="Tensor[C]")
    reveal_type(other, expected_text="Tensor")


reveal_type(per_layer, expected_text="(t: Tensor[C], other: Tensor) -> None")

# Shapes never make an assignment fail.
per_layer(logits, x)
ys: list[Tensor] = [logits]
