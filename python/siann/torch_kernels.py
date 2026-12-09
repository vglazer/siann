"""siann's GPU kernels on PyTorch's MPS backend through torch.mps.compile_shader.

The kernel bodies are siann._metal's, the same text as on MLX; the compile-time constants (D, T, K) are
`constexpr` constants here, as MLX's template arguments make them there, so each set compiles once and is
cached, and the run-time sizes go in a small ``sz`` buffer. The small final selection over the T * k
survivors uses torch.topk where knn_kernels uses MLX's argpartition.
"""
import numpy as np
import torch

from ._backends import to_torch
from ._metal import COMBINE, SELECT, SELECT_BY_ROW, TILED

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
_LIBS = {}


def _lib(source: str, **consts: int):
    """The compiled library for this source and these compile-time constants, cached."""
    key = (source, tuple(sorted(consts.items())))
    if key not in _LIBS:
        decl = "".join(f"constant constexpr uint {name} = {value};\n" for name, value in consts.items())
        _LIBS[key] = torch.mps.compile_shader(_HEADER + decl + source)
    return _LIBS[key]


_SZ = {}


def sz(*sizes: int, device="mps") -> torch.Tensor:
    """The run-time sizes a kernel reads from ``sz``, in its order (as 32-bit integers). Each distinct set
    is made on the device once and kept: making a small tensor on MPS costs a copy from the host, about a
    fifth of a small search."""
    key = (sizes, str(device))
    if key not in _SZ:
        _SZ[key] = torch.tensor(sizes, dtype=torch.int32, device=device)
    return _SZ[key]


def by_value_then(vals: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """Keys (int64) that order entries by value, then by ``cols`` (int32, -1 last): the value's bits made to order
    as the floats do (-0.0 as +0.0, so that equal values tie), above 31 bits of the column."""
    u = (vals + 0.0).view(torch.int32)
    ordered = torch.where(u < 0, ~u, u | -0x80000000).to(torch.int64) & 0xFFFFFFFF
    return ordered * (2 ** 31) + (cols.to(torch.int64) & 0x7FFFFFFF)


def finish_by_row(vals: torch.Tensor, idx: torch.Tensor, rows: torch.Tensor, q: int, k: int) -> torch.Tensor:
    """An IVF scan's k best of each query's survivors (``idx``: positions in the lists, -1 for none), in
    increasing order, ties broken by row of the base (``rows``, int32: each position's), as the CPU's IVF."""
    vals, idx = vals.view(q, -1), idx.view(q, -1)
    row = torch.where(idx >= 0, rows[idx.clamp(min=0).long()], -1)
    pick = torch.topk(by_value_then(vals, row), k, dim=1, largest=False, sorted=True).indices
    return torch.gather(idx, 1, pick)


def select_k_by_row(vals: torch.Tensor, idx: torch.Tensor, rows: torch.Tensor, k: int, threads: int = 64) -> torch.Tensor:
    """An IVF's k best candidates of each query (``vals`` and ``idx``, (q, n): distances and positions in the
    lists, -1 for none), as rows of the base (``rows``, int32: each position's), in increasing order, ties by row;
    -1 where fewer than k were found: each thread's best k by value then row, then one top-k of keys."""
    q, n = vals.shape
    v = torch.empty(q * threads * k, device=vals.device, dtype=torch.float32)
    r = torch.empty(q * threads * k, device=vals.device, dtype=torch.int32)
    _lib(SELECT_BY_ROW.torch_source(), T=threads, K=k).select_k_by_row(
        vals.contiguous(), idx.contiguous(), rows, sz(n, q, device=vals.device), v, r, threads=[threads, q],
        group_size=[min(threads, 256), 1])
    best = torch.topk(by_value_then(v.view(q, -1), r.view(q, -1)), k, dim=1, largest=False, sorted=True).values
    out = (best & 0x7FFFFFFF).to(torch.int32)
    return torch.where(out == 0x7FFFFFFF, -1, out)


def select_k(dist: torch.Tensor, k: int, threads: int = 512) -> torch.Tensor:
    """The column indices of the k smallest entries of each row, in increasing order; of entries equal to the
    k-th, those of the smaller columns (as the CPU's exact search breaks ties by row): one top-k of keys ordering
    the survivors by value, then by column."""
    q, n = dist.shape
    vals = torch.empty(q * threads * k, device=dist.device, dtype=torch.float32)
    idx = torch.empty(q * threads * k, device=dist.device, dtype=torch.int32)
    _lib(SELECT.torch_source(), T=threads, K=k).select_k(dist, sz(n, q, device=dist.device), vals, idx,
                                                         threads=[threads, q], group_size=[256, 1])
    best = torch.topk(by_value_then(vals.view(q, -1), idx.view(q, -1)), k, dim=1, largest=False, sorted=True).values
    out = (best & 0x7FFFFFFF).to(torch.int32)
    return torch.where(out == 0x7FFFFFFF, -1, out)                  # an empty slot: -1


def dist(q: torch.Tensor, x: torch.Tensor, metric: str) -> torch.Tensor:
    """The L1 or L-infinity ("linf") distance matrix between the rows of q and of x, tiled."""
    nq, d = q.shape
    n = x.shape[0]
    out = torch.empty(nq, n, device=q.device, dtype=torch.float32)
    groups = ((n + 63) // 64, (nq + 63) // 64)
    _lib(COMBINE[metric] + TILED.torch_source(), D=d).tiled(q, x, sz(n, nq, device=q.device), out,
                                                            threads=[groups[0] * 16, groups[1] * 16],
                                                            group_size=[16, 16])
    return out


def knn_tiled(q: torch.Tensor, x: torch.Tensor, k: int, metric: str, threads: int = 512) -> torch.Tensor:
    """The k nearest rows of x to each row of q in L1 or L-infinity distance: the tiled distance
    matrix, then select_k."""
    return select_k(dist(q, x, metric), k, threads)


def l2_knn(q: torch.Tensor, x: torch.Tensor, norms: torch.Tensor, k: int, threads: int = 512) -> torch.Tensor:
    """The k nearest rows of x to each row of q in L2 distance: a matrix multiply, then select_k.
    ``norms`` holds the squared norms of the rows of x."""
    # addmm fuses the multiply, scaling and addition: 18.1 ms against 31.4 ms for 256 x 1M.
    return select_k(torch.addmm(norms[None, :], q, x.T, alpha=-2), k, threads)


def torch_knn(x: torch.Tensor, norms: torch.Tensor | None, xq: np.ndarray, k: int, metric: str,
              tile: int = 256) -> np.ndarray:
    """Exact k nearest neighbors of the queries xq among the rows of x (on MPS), a tile of queries at a time (at
    most ``tile``, fewer where a call would run past siann._pace.TARGET seconds):
    a matrix multiply then select_k for L2 (``norms``, the rows' squared norms) and inner product (no norms:
    ranked by -2 q.x, the same order as -q.x), the tiled kernel for L1 and L-infinity. The twin of
    siann.exact.mlx_knn."""
    from ._pace import paced

    def call(start, stop):
        q = to_torch(np.ascontiguousarray(xq[start:stop]), x.device)
        if metric == "l2":
            r = l2_knn(q, x, norms, k)
        elif metric == "ip":
            r = select_k(torch.mm(q, x.T).mul_(-2), k)
        else:
            r = knn_tiled(q, x, k, metric)
        return r.cpu().numpy()                     # synchronizes: the call's time is its GPU work's
    return np.concatenate(paced(("torch exact", metric), len(xq), x.shape[0] * x.shape[1], tile, call)).astype(np.int64)
