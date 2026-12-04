# Operations that return two tensors (torch.return_types): topk, max and min along a dim, sort.
import torch

B, T, V = 2, 6, 11
logits = torch.randn(B, T, V)  # [B, T, V]

# Unpacked, indexed and read by name.
probs, indices = logits[0, -1].topk(5)
reveal_type(probs, expected_text="Tensor[5]")
reveal_type(indices, expected_text="Tensor long[5]")
top = logits.topk(k=3, dim=1)
reveal_type(top, expected_text="topk[Tensor[B, 3, V], Tensor long[B, 3, V]]")
reveal_type(top[0], expected_text="Tensor[B, 3, V]")
reveal_type(top.indices, expected_text="Tensor long[B, 3, V]")
reveal_type(top[1][0], expected_text="Tensor long[3, V]")
for i, p in zip(indices, probs):
    reveal_type(i, expected_text="Tensor long[]")

# The torch functions, reductions along a dim, sort.
reveal_type(torch.topk(logits, 4).values, expected_text="Tensor[B, T, 4]")
reveal_type(logits.max(-1).values, expected_text="Tensor[B, T]")
reveal_type(logits.max(dim=1, keepdim=True).indices, expected_text="Tensor long[B, 1, V]")
reveal_type(logits.max(), expected_text="Tensor[]")
reveal_type(logits.argmax(-1).sort().values, expected_text="Tensor long[B, T]")


# k as a name; branches keep the dims both agree on; a function's result in the call's terms.
def pick(k: int, flag: bool):
    reveal_type(logits.topk(k).values, expected_text="Tensor[B, T, k]")
    r = logits.topk(2) if flag else logits.topk(3)
    reveal_type(r.values, expected_text="Tensor")
    reveal_type(r.indices, expected_text="Tensor long")


def best(x: torch.Tensor):
    # x: [N, D]
    return x.topk(2)


reveal_type(best(logits[0]).values, expected_text="Tensor[T, 2]")
