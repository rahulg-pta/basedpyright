# numpy arrays take shapes like tensors: ndarray int64[n, T+1], the dtype from the array's type.
import numpy as np
import torch


def rows(n: int, T: int):
    val = np.fromfile("val.bin", dtype=np.uint16)
    reveal_type(val, expected_text="ndarray[tuple[int], dtype[unsignedinteger[_16Bit]]]")  # no shape known
    r = val[: n * (T + 1)].astype(np.int64).reshape(n, T + 1)  # reshape with all sizes; astype keeps it
    reveal_type(r, expected_text="ndarray int64[n, T+1]")
    reveal_type(r.T, expected_text="ndarray int64[T+1, n]")
    reveal_type(r.sum(axis=0), expected_text="ndarray int64[T+1]")
    reveal_type(r.sum(1, keepdims=True), expected_text="ndarray int64[n, 1]")
    reveal_type(r * 2, expected_text="ndarray int64[n, T+1]")

    # To torch: the shape, and the dtype as torch names it (int64 is long, float32 none).
    reveal_type(torch.from_numpy(r), expected_text="Tensor long[n, T+1]")
    reveal_type(torch.tensor(r), expected_text="Tensor long[n, T+1]")


# A comment gives an array a shape.
x = np.fromfile("x.bin", dtype=np.float32)  # [N]
reveal_type(x, expected_text="ndarray float32[N]")
reveal_type(torch.from_numpy(x), expected_text="Tensor[N]")
y = np.fromfile("y.bin", dtype=np.float64)  # [N]
reveal_type(torch.from_numpy(y), expected_text="Tensor double[N]")
