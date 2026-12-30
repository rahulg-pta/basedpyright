# Written shape comments checked against the code: confirmed, unverified or a mismatch
# (reportShapeMismatch), dim by dim.
import torch

B, T, D, V = 2, 6, 8, 11
x = torch.randn(B, T, D)
parts = [x, x]


def run(batch_size: int):
    std = x.mean(-1, keepdim=True)  # [B, T, 1]
    stacked = torch.stack(parts)  # [C, B, T, D]
    noise = torch.randn(batch_size, T)  # [B, T]
    two = torch.randn(2, 3)  # [B, T]
    unknown = x[x > 0]  # [K]
    bad = x.mean(-1, keepdim=True)  # [B, T, D]
    rank = x.sum(-1)  # [B, T, D]
    num = torch.zeros(2, 3)  # [2, 4]
    letter = x.exp()  # [B, T, V]
    dt = x > 0  # long[B, T, D]
    kind = [x, x]  # [B, T, D]
    pair_a, pair_b = x, x  # each [B, T, D]
    pair_c, pair_d = x, x[x > 0]  # [B, T, D], [K]
    flat = x.reshape(B * T, D)  # [(B*T), D]
    m = x.mean(-1)  # [?]
    n = x.mean(-1)  # [?] its mean
    return std, stacked, noise, two, unknown, bad, rank, num, letter, dt, kind, pair_a, pair_b, pair_c, pair_d, flat, m, n


def out_line(h: torch.Tensor):
    # h: [B, T, D]
    # out: [B, T, D]
    return h.exp()


def out_wrong(h: torch.Tensor):
    # h: [B, T, D]
    # out: [B, D]
    return h.exp()


def ret(h: torch.Tensor):
    # h: [B, T, D]
    return h.exp()  # [B, T]


def rope_halves(x: torch.Tensor, f: torch.Tensor):
    # x: [B, T, Dh]
    # f: [Dh//2]
    g = f.exp()  # [Dh/2]
    pairs = torch.stack([x[..., 0::2] * f, x[..., 1::2] * f], -1)  # [B, T, Dh/2, 2]
    back = pairs.flatten(-2)  # [B, T, Dh]
    floor = torch.stack([f, f], -1).flatten(-2)  # [Dh]
    return g, back, floor


def encode_like(text: str):
    # out: long[1, T]
    return torch.zeros(1, len(text), dtype=torch.long)


# A name the call leaves free takes any size; a new name for a worked-out size is an alias.
def free_and_alias(N: int):
    eot = encode_like("")  # long[1, 1]
    rows = torch.zeros(2, 2 * N + 1)  # [B, T]
    off = torch.zeros(2, T + 1)  # [B, T]
    shifted = torch.zeros(2, 2 * N + 1)  # [B, K+1]
    return eot, rows, off, shifted


# A dtype on a list's element is checked; with none written, the worked-out dtype is kept.
def dtype_in_list(texts: list[str]):
    rows = [encode_like(t) for t in texts]  # [long[1, T]]
    counted = [encode_like(t) for t in texts]  # 2 * [long[1, T]]
    plain = [encode_like(t) for t in texts]  # [[1, T]]
    wrong = [encode_like(t) for t in texts]  # [bool[1, T]]
    return rows, counted, plain, wrong


def time_waves(t: torch.Tensor, d: int) -> torch.Tensor:
    # t: [B]
    angles = t[:, None] * torch.arange(d // 2)
    return torch.cat([angles.exp(), -angles], dim=-1)


# Halves from `//` go back together; other counts don't.
def floor_halves(t: torch.Tensor, D: int):
    # t: [B]
    waves = time_waves(t, D)  # [B, D]
    more = torch.cat([waves, t[:, None]], -1)  # [B, D+1]
    half = torch.zeros(3, D // 2)  # [3, D]
    three = torch.zeros(3, 3 * (D // 2))  # [3, D]
    return waves, more, half, three


# Dividing by a name is exact too; a slice that may drop the leftover rows is at most n.
def whole_batches(x: torch.Tensor, n: int, B: int):
    # x: [n, D]
    count = torch.zeros(n // B, 3)  # [n/B, 3]
    rows = torch.zeros(n // B * B, 3)  # [n, 3]
    kept = x[: n // B * B]  # [n, D]
    return count, rows, kept


# Heads divide D: H * (D // H) is D.
def head_sizes(D: int, H: int):
    whole = torch.zeros(3, H * (D // H))  # [3, D]
    off = torch.zeros(3, H * (D // H) + 1)  # [3, D]
    part = torch.zeros(3, D // H)  # [3, D]
    return whole, off, part


def denoise(x: torch.Tensor, t: torch.Tensor):
    # x: [B, 3, SIZE, SIZE]
    # t: [B]
    # out: [B, 3, SIZE, SIZE]
    return x * t[:, None, None, None]


# A number is held against the number the call gave the callee's name: SIZE is 32 here.
def call_numbers(img: torch.Tensor, time: torch.Tensor):
    # img: [B, 3, 32, 32]
    # time: [1]
    v = denoise(img, time)  # [B, 3, 32, 32]
    wrong = denoise(img, time)  # [B, 3, 64, 64]
    one = denoise(img, time)  # [1, 3, 32, 32]
    four = denoise(img, time)  # [4, 3, 32, 32]
    return denoise(img, time)  # [B, 3, 32, 32]


# The number goes with the tensor: through a nested call, a variable, an operator, an index.
def carried_numbers(img: torch.Tensor, time: torch.Tensor):
    # img: [B, 3, 32, 32]
    # time: [1]
    nested = denoise(denoise(img, time), time)  # [1, 3, 32, 32]
    y = denoise(img, time)
    added = y + 1  # [1, 3, 32, 32]
    row = y[:, 0]  # [1, 32, 32]
    joined = torch.cat([y, y], dim=1)  # [1, 6, 32, 32]
    named = y + 1  # [B, 3, SIZE, SIZE]
    four = y + 1  # [4, 3, 32, 32]
    slip = img + 1  # [1, 3, 32, 32]
    return nested, added, row, joined, named, four, slip


# A numpy array's comment says np, a tensor's doesn't.
def says_np(x: torch.Tensor):
    # x: [B, T]
    import numpy as np

    a = np.zeros((3, 4))  # np[3, 4]
    b = np.zeros((3, 4))  # np.float64[3, 4]
    plain = np.zeros((3, 4))  # [3, 4]
    tensor = x * 2  # np[B, T]
    slip = np.zeros((3, 4))  # np.uint8[3, 4]
    named = np.zeros((3, 4))  # np[n, 4]
    asked = np.zeros((3, 4))  # [?]
    return a, b, plain, tensor, slip, named, asked


# A dict entry's comment is checked, and its marker filled, like an argument's.
def dict_entries(x: torch.Tensor, saved: dict[str, torch.Tensor]):
    # x: [B, T]
    return {
        "same": x * 2,  # [B, T]
        "slip": x * 2,  # [B, T, V]
        "unknown": saved["x"],  # [B, T]
        "asked": x * 2,  # [?]
    }
