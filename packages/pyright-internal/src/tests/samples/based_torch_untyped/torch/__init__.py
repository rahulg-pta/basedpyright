# A torch whose functions have no return annotations, as in torch/_tensor.py: an
# untyped internal (handle_torch_function, _VF) beside the real return.
from typing import Any


def handle_torch_function(*args: Any) -> Any: ...


class Tensor:
    def norm(self, dim: int | None = None):
        if dim == -2:
            return handle_torch_function(self)
        return Tensor()

    def split(self, size: int):
        if size == 0:
            return handle_torch_function(self)
        return (Tensor(), Tensor())

    def item(self, exact: bool):
        if exact:
            return handle_torch_function(self)
        return 1.0
