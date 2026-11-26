from typing import Any

from torch import Tensor

def rearrange(tensor: Tensor, pattern: str, **axes_lengths: Any) -> Tensor: ...
