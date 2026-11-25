# The parts of torch.nn.Module the sample uses, declared as in torch.
from collections.abc import Callable
from typing import Any

class Module:
    forward: Callable[..., Any]
    __call__: Callable[..., Any]
