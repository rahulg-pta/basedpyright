# The parts of torch.nn.Module the sample uses, declared as in torch.
from collections.abc import Callable
from typing import Any

class Module:
    forward: Callable[..., Any]
    __call__: Callable[..., Any]

from torch import Tensor

# Layers whose call shapes follow from their arguments (see getTorchLayerSignature).
class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None: ...
    def forward(self, input: Tensor) -> Tensor: ...

class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int) -> None: ...
    def forward(self, input: Tensor) -> Tensor: ...

class LayerNorm(Module):
    def __init__(self, normalized_shape: int) -> None: ...
    def forward(self, input: Tensor) -> Tensor: ...

class ReLU(Module):
    def forward(self, input: Tensor) -> Tensor: ...
