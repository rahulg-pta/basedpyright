# This sample tests that in torch's own modules, an inferred return type mixing Any
# with tensors is just the tensors: the Any is torch's untyped internals.
from typing import Any

import torch

x = torch.Tensor()
reveal_type(x.norm(), expected_text="Tensor")
reveal_type(x.split(2), expected_text="tuple[Tensor, Tensor]")

# Not when the rest isn't tensors.
reveal_type(x.item(True), expected_text="Any | float")


# Not outside torch.
def mine(t: torch.Tensor, a: Any):
    if a:
        return a
    return t


reveal_type(mine(x, 1), expected_text="Any | Tensor")
