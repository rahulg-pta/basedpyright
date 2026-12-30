# reportRedundantShapeComment: a trailing shape comment the fork works out anyway.
import torch

B, T, V = 2, 6, 11
logits = torch.randn(B, T, V)  # [B, T, V]
probs = logits.log_softmax(-1)  # [B, T, V]
spaced = logits.exp()  # [B T V]
last = logits[:, -1]  # [B, V]
wrong = logits.sum(-1)  # [B, T, V]
unknown = logits[logits > 0]  # [K]
pair_a, pair_b = logits[0], logits[1]  # each [T, V]
pos_a, pos_b = logits, logits[0]  # [B, T, V], [T, V]
gen_a, gen_b = (t for t in logits[:2])  # each [T, V]
marker = logits.exp()  # [?]


def same(x: torch.Tensor):
    # x: [B, T]
    # out: [B, T]
    return x.float()


def other(x: torch.Tensor):
    # x: [B, T]
    # out: [B, T, 1]
    return x.float()


def inline(
    x: torch.Tensor,  # [B, T]
) -> torch.Tensor:  # [B, T]
    return x.float()


def dtypes(logits: torch.Tensor):
    # logits: [B, T, V]
    top = logits.argmax(-1)  # long[B, T]
    hit = logits == 0  # [B, T, V]
    same = logits.argmax(-1)  # float[B, T]
    other = logits.argmax(-1)  # bool[B, T]


def args(x: torch.Tensor):
    # x: [C, B, T, E]
    out = []
    out.append(
        x[:, 0, -1].norm(dim=-1)  # [C], at the last position
    )
    out.append(
        torch.stack([x[0]])  # [Q, B, T, E]
    )


rows_list = [logits[0], logits[1]]  # [[T, V]]
counted = [logits[0]]  # L * [[T, V]]
declared: dict[str, torch.Tensor] = {}  # {str: [T, V]}


def returns(x: torch.Tensor):
    # x: [B, T]
    return x.float()  # [B, T]


def returns_pair(x: torch.Tensor):
    # x: [B, T]
    return x, x[0]  # [B, T], [T]


def returns_each(x: torch.Tensor):
    # x: [B, T]
    return x, x.float()  # each [B, T]


def returns_needed(x: torch.Tensor):
    return x.float()  # [B, T]


def returns_marker(x: torch.Tensor):
    # x: [B, T]
    return x.float()  # [?]


def dict_entries(x: torch.Tensor, saved: dict[str, torch.Tensor]):
    # x: [B, T]
    return {
        "a": x.float(),  # [B, T]
        "b": saved["b"],  # [B, T]
    }
