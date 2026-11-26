from collections.abc import Iterable, Iterator

from .module import Module

class Sequential(Module):
    def __init__(self, *args: Module) -> None: ...
    def forward(self, input): ...  # unannotated, as in torch

class ModuleList(Module):
    def __init__(self, modules: Iterable[Module] | None = None) -> None: ...
    def __iter__(self) -> Iterator[Module]: ...
