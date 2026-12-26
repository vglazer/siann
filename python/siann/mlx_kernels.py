"""GPU kernels for exact k-nearest neighbors through mx.fast.metal_kernel.

Selection is two-stage. Each of T threads per query keeps the best k of a strided slice of the
row in registers (neighboring threads read neighboring elements); a small argpartition over the
T * k survivors then gives the final k.

L1 and L-infinity (the largest coordinate difference) share their kernels: each distance is built up
one coordinate pair (q, x) at a time by `combine` (COMBINE, in siann._metal, with the kernels' bodies), a sum of |q - x| for L1 and a
running maximum of it for L-infinity. Exact L2 and inner product are matrix multiplies instead, but
the IVF scans use `combine` for every metric, inner product included (a running sum of -q x, so that
smaller is nearer, as for the distances).
"""
import mlx.core as mx

from ._metal import (  # noqa: F401 (re-exported)
    _INSERT,
    _KEEP_BEST,
    _WRITE,
    COMBINE,
    SELECT,
    SELECT_BY_ROW,
    TILED,
    Kernel,
)


def mlx_kernel(kernel: Kernel, header: str = "", suffix: str = ""):
    """An MLX kernel from a shared body; its run-time sizes go in the last input, ``sz``."""
    return mx.fast.metal_kernel(name=kernel.name + suffix, input_names=[n for n, _ in kernel.inputs] + ["sz"],
                                output_names=[n for n, _ in kernel.outputs], source=kernel.mlx_source(),
                                header=header)


def sz(*sizes: int) -> mx.array:
    """The run-time sizes a kernel reads from ``sz``, in its order."""
    return mx.array(sizes, dtype=mx.uint32)


_select = mlx_kernel(SELECT)
_select_by_row = mlx_kernel(SELECT_BY_ROW)
_tiled = {m: mlx_kernel(TILED, COMBINE[m], f"_{m}") for m in ("l1", "linf")}


def dist(q: mx.array, x: mx.array, metric: str) -> mx.array:
    """The L1 or L-infinity ("linf") distance matrix between the rows of q and of x, tiled."""
    nq, d = q.shape
    n = x.shape[0]
    groups = ((n + 63) // 64, (nq + 63) // 64)
    return _tiled[metric](inputs=[q, x, sz(n, nq)], template=[("D", d)],
                          grid=(groups[0] * 16, groups[1] * 16, 1), threadgroup=(16, 16, 1),
                          output_shapes=[(nq, n)], output_dtypes=[mx.float32])[0]


def knn_tiled(q: mx.array, x: mx.array, k: int, metric: str, threads: int = 512) -> mx.array:
    """The k nearest rows of x to each row of q in L1 or L-infinity distance: the tiled distance
    matrix, then select_k."""
    return select_k(dist(q, x, metric), k, threads)


def _by_value_then_column(vals: mx.array, idx: mx.array) -> mx.array:
    """Keys (uint64) that order entries by value, then by column: the value's bits made to order as the floats
    do (-0.0 as +0.0, so that equal values tie), above the column's."""
    u = (vals + 0.0).view(mx.uint32)
    ordered = mx.where(u >> 31, ~u, u | 0x80000000)
    return (ordered.astype(mx.uint64) << 32) | idx.astype(mx.uint32).astype(mx.uint64)


def _finish_by_column(vals: mx.array, idx: mx.array, q: int, k: int) -> mx.array:
    """The k smallest of each row's survivors in increasing order, ties broken by column (the smaller first), as
    the CPU's exact search breaks them by row. Each thread's survivors are its slice's best by value then column,
    so the row's best k are among them."""
    key = _by_value_then_column(vals.reshape(q, -1), idx.reshape(q, -1))
    part = mx.argpartition(key, kth=k - 1, axis=1)[:, :k]
    best = mx.sort(mx.take_along_axis(key, part, axis=1), axis=1)
    return (best & 0xFFFFFFFF).astype(mx.int32)


def finish_by_row(vals: mx.array, idx: mx.array, rows: mx.array, q: int, k: int) -> mx.array:
    """An IVF scan's k best of each query's survivors (``idx``: positions in the lists, -1 for none), in
    increasing order, ties broken by row of the base (``rows``: each position's), as the CPU's IVF breaks them."""
    vals, idx = vals.reshape(q, -1), idx.reshape(q, -1)
    row = mx.where(idx >= 0, mx.take(rows, mx.maximum(idx, 0)), -1)
    key = _by_value_then_column(vals, row)
    part = mx.argpartition(key, kth=k - 1, axis=1)[:, :k]
    order = mx.argsort(mx.take_along_axis(key, part, axis=1), axis=1)
    return mx.take_along_axis(idx, mx.take_along_axis(part, order, axis=1), axis=1)


def select_k_by_row(vals: mx.array, idx: mx.array, rows: mx.array, k: int, threads: int = 64) -> mx.array:
    """An IVF's k best candidates of each query (``vals`` and ``idx``, (q, n): distances and positions in the
    lists, -1 for none), as rows of the base (``rows``: each position's), in increasing order, ties by row; -1
    where fewer than k were found. Two stages, as select_k: each thread's best k by value then row, then one
    selection of keys over the threads' survivors."""
    q, n = vals.shape
    v, r = _select_by_row(inputs=[vals, idx, rows, sz(n, q)], template=[("T", threads), ("K", k)],
                          grid=(threads, q, 1), threadgroup=(min(threads, 256), 1, 1),
                          output_shapes=[(q * threads * k,), (q * threads * k,)], output_dtypes=[mx.float32, mx.int32])
    best = _finish_by_column(v, r, q, k)                               # here the "column" is the row
    return mx.where(best == 0x7FFFFFFF, -1, best)


def select_k(dist: mx.array, k: int, threads: int = 512) -> mx.array:
    """The column indices of the k smallest entries of each row, in increasing order; of entries equal to the
    k-th, those of the smaller columns."""
    q, n = dist.shape
    vals, idx = _select(inputs=[dist, sz(n, q)], template=[("T", threads), ("K", k)],
                        grid=(threads, q, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(q * threads * k,), (q * threads * k,)], output_dtypes=[mx.float32, mx.int32])
    return _finish_by_column(vals, idx, q, k)


def ip_knn(q: mx.array, x: mx.array, k: int, threads: int = 512) -> mx.array:
    """The k rows of x with the largest inner product with each row of q, largest first: the negated
    products from one fused multiply (addmm with alpha -1 and a zero row), then select_k."""
    zero = mx.zeros((1, x.shape[0]), dtype=mx.float32)
    return select_k(mx.addmm(zero, q, x.T, alpha=-1.0), k, threads)


def l2_knn(q: mx.array, x: mx.array, norms: mx.array, k: int, threads: int = 512) -> mx.array:
    """The k nearest rows of x to each row of q in L2 distance: a matrix multiply, then select_k.
    ``norms`` holds the squared norms of the rows of x."""
    # addmm fuses the multiply, scaling and addition: 6.9 ms against 17.8 ms for 256 x 1M.
    return select_k(mx.addmm(norms[None, :], q, x.T, alpha=-2.0), k, threads)
