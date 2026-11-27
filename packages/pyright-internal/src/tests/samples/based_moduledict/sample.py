# nn.ModuleDict built from a dict with literal keys remembers each key's module type.
from typing import assert_type

import torch
from torch import nn

D = 8
dev = torch.device()

# Built from dict(k=v, ...) or a dict display.
core = nn.ModuleDict(dict(tau=nn.Linear(1, D), pos=nn.Embedding(3, D), act=nn.ReLU()))
reveal_type(core, expected_text="ModuleDict[{'tau': Linear([..., 1]) -> [..., D], 'pos': Embedding, 'act': ReLU([...]) -> [...]}]")
display = nn.ModuleDict({"tau": nn.Linear(1, D), "act": nn.ReLU()})
reveal_type(display, expected_text="ModuleDict[{'tau': Linear([..., 1]) -> [..., D], 'act': ReLU([...]) -> [...]}]")

# Reads with a literal key give that key's type.
assert_type(core["tau"], nn.Linear)
# A layer's parameters take shapes from its arguments: Embedding(3, D).weight is [3, D].
reveal_type(core["pos"].weight, expected_text="Tensor[3, D]")
assert_type(display["act" if len(display) else "tau"], nn.ReLU | nn.Linear)
# This should generate an error.
core["tu"]


# A key that isn't a literal reads as __getitem__ declares.
def read(key: str):
    assert_type(core[key], nn.Module)


# Methods that return self (declared to return Self) keep the shape.
moved = nn.ModuleDict({"body": nn.Linear(1, D)}).to(dev)
reveal_type(moved, expected_text="ModuleDict[{'body': Linear([..., 1]) -> [..., D]}]")
reveal_type(moved.to(torch.float32), expected_text="ModuleDict[{'body': Linear([..., 1]) -> [..., D]}]")
reveal_type(moved.to(torch.Tensor()), expected_text="ModuleDict[{'body': Linear([..., 1]) -> [..., D]}]")
reveal_type(moved.cuda(), expected_text="ModuleDict[{'body': Linear([..., 1]) -> [..., D]}]")
reveal_type(moved.cpu(), expected_text="ModuleDict[{'body': Linear([..., 1]) -> [..., D]}]")
reveal_type(moved.train(), expected_text="ModuleDict[{'body': Linear([..., 1]) -> [..., D]}]")
reveal_type(moved.eval(), expected_text="ModuleDict[{'body': Linear([..., 1]) -> [..., D]}]")
reveal_type(moved.requires_grad_(False), expected_text="ModuleDict[{'body': Linear([..., 1]) -> [..., D]}]")
assert_type(moved.cuda().train(False).to(dev)["body"], nn.Linear)
# This should generate an error.
moved.eval()["bdy"]


# update() with known keys adds them, as |= would for a dict.
enc = nn.ModuleDict(dict(convs=nn.Sequential(), out=nn.Linear(128, 8)))
enc.update(dict(film=nn.Linear(8, 256)))
reveal_type(enc, expected_text="ModuleDict[{'convs': Sequential, 'out': Linear([..., 128]) -> [..., 8], 'film': Linear([..., 8]) -> [..., 256]}]")
assert_type(enc["film"], nn.Linear)
enc.update({"out": nn.ReLU(), "head": nn.Embedding(3, D)})
reveal_type(enc, expected_text="ModuleDict[{'convs': Sequential, 'out': ReLU([...]) -> [...], 'film': Linear([..., 8]) -> [..., 256], 'head': Embedding}]")


def update_unknown(mapping: dict[str, nn.Module]):
    a = nn.ModuleDict({"x": nn.Linear(1, D)})
    a.update(mapping)
    reveal_type(a, expected_text="ModuleDict")

    b = nn.ModuleDict({"x": nn.Linear(1, D)})
    alias = b
    alias.update({"y": nn.ReLU()})
    reveal_type(b, expected_text="ModuleDict[{'x': Linear([..., 1]) -> [..., D]}]")


# Any other write or mutation makes it a plain ModuleDict, so reads fall back to Module.
def writes():
    a = nn.ModuleDict({"x": nn.Linear(1, D)})
    a["y"] = nn.ReLU()
    reveal_type(a, expected_text="ModuleDict")
    assert_type(a["x"], nn.Module)

    b = nn.ModuleDict({"x": nn.Linear(1, D)})
    del b["x"]
    reveal_type(b, expected_text="ModuleDict")

    d = nn.ModuleDict({"x": nn.Linear(1, D)})
    d.pop("x")
    reveal_type(d, expected_text="ModuleDict")

    e = nn.ModuleDict({"x": nn.Linear(1, D)})
    e.clear()
    reveal_type(e, expected_text="ModuleDict")

    f = nn.ModuleDict({"x": nn.Linear(1, D)})
    f.add_module("y", nn.ReLU())
    reveal_type(f, expected_text="ModuleDict")

    g = nn.ModuleDict({"x": nn.Linear(1, D)})
    g.register_module("y", nn.ReLU())
    reveal_type(g, expected_text="ModuleDict")


# A key that only one branch may have makes it plain, so it's never a false error.
def branches(flag: bool):
    a = nn.ModuleDict({"x": nn.Linear(1, D)})
    if flag:
        a["head"] = nn.ReLU()
    reveal_type(a, expected_text="ModuleDict")

    b = nn.ModuleDict({"x": nn.Linear(1, D), "y": nn.ReLU()}) if flag else nn.ModuleDict({"x": nn.ReLU()})
    reveal_type(b, expected_text="ModuleDict")

    c = nn.ModuleDict({"x": nn.Linear(1, D)}) if flag else nn.ModuleDict({"x": nn.ReLU()})
    reveal_type(c, expected_text="ModuleDict[{'x': Linear([..., 1]) -> [..., D] | ReLU([...]) -> [...]}]")


# A global read in a function has the keys of the code above the function, as for a
# dict. Code that runs before the call may add keys, so a missing one isn't an error.
def draw():
    reveal_type(core, expected_text="ModuleDict[{'tau': Linear([..., 1]) -> [..., D], 'pos': Embedding, 'act': ReLU([...]) -> [...]}]")
    reveal_type(enc, expected_text="ModuleDict[{'convs': Sequential, 'out': ReLU([...]) -> [...], 'film': Linear([..., 8]) -> [..., 256], 'head': Embedding}]")
    assert_type(enc["film"], nn.Linear)
    assert_type(enc["not_yet"], nn.Module)
    return core["tau"]


assert_type(draw(), nn.Linear)

twice = nn.ModuleDict({"a": nn.Linear(1, D)})
twice = nn.ModuleDict({"b": nn.ReLU()})


def read_twice():
    reveal_type(twice, expected_text="ModuleDict[{'b': ReLU([...]) -> [...]}]")


later = nn.ModuleDict({"a": nn.Linear(1, D)})


def read_later():
    # Read top to bottom: an assignment below the function doesn't change it.
    reveal_type(later, expected_text="ModuleDict[{'a': Linear([..., 1]) -> [..., D]}]")


later = nn.ModuleDict({"b": nn.ReLU()})


# An attribute is plain: any method may change it.


class Net(nn.Module):
    def __init__(self) -> None:
        self.core = nn.ModuleDict({"x": nn.Linear(1, D)})

    def forward(self):
        reveal_type(self.core, expected_text="ModuleDict")


# An inferred return type keeps it.
def make():
    return nn.ModuleDict({"x": nn.Linear(1, D)})


assert_type(make()["x"], nn.Linear)


# Nothing changes for a ModuleDict that isn't built from a dict with literal keys.
def unchanged(mapping: dict[str, nn.Module], name: str):
    reveal_type(nn.ModuleDict(), expected_text="ModuleDict")
    reveal_type(nn.ModuleDict(None), expected_text="ModuleDict")
    reveal_type(nn.ModuleDict({}), expected_text="ModuleDict")
    reveal_type(nn.ModuleDict(mapping), expected_text="ModuleDict")
    reveal_type(nn.ModuleDict({name: nn.ReLU()}), expected_text="ModuleDict")
    reveal_type(nn.ModuleDict({k: nn.ReLU() for k in mapping}), expected_text="ModuleDict")
    assert_type(nn.ModuleDict(mapping)["anything"], nn.Module)



# A dict comprehension over a fixed set of literal keys gives its keys too.
def from_comprehension():
    heads = nn.ModuleDict({k: nn.ReLU() for k in ["a", "b"]})
    reveal_type(heads, expected_text="ModuleDict[{'a': ReLU([...]) -> [...], 'b': ReLU([...]) -> [...]}]")


class MyDict(nn.ModuleDict): ...


reveal_type(MyDict({"x": nn.Linear(1, D)}), expected_text="MyDict")

# ParameterDict is not handled.
reveal_type(nn.ParameterDict({"w": torch.Tensor()}), expected_text="ParameterDict")
