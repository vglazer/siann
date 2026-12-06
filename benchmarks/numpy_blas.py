"""Exact L2 (and inner product) on the CPU through NumPy's BLAS (NumPy's `@`) for the products q.x, and siann's
Rust top-k (`L2TopK`), which ranks by |x|^2 - 2 q.x and keeps each query's best k across blocks of the base (with
zero norms, by -q.x: inner product). siann itself searches through the BLAS its Rust code links
(siann::products::exact_blas); this is NumPy's, for the benchmarks and checks that compare the two.
"""
from siann._cpu import L2TopK

import numpy as np


def default_tiles(nq: int) -> tuple[int, int]:
    """The default query tile and base block: up to 512 queries, and a product of about 2^22 values
    (16 MB), the block rounded down to a power of two. Products of 4-8 million values were fast on
    SIFT and GloVe; smaller ones pay per-call overhead, larger ones fall out of cache (BENCHMARKS.md)."""
    qtile = min(nq, 512)
    return qtile, 1 << ((1 << 22) // qtile).bit_length() - 1


def siann_l2(xb, norms, xq, k, qtile, block):
    """Exact L2: for each tile of queries and block of the base, one multiply, then the top-k update."""
    out = []
    for s in range(0, len(xq), qtile):
        q = xq[s:s + qtile]
        top = L2TopK(len(q), k)
        for b in range(0, len(xb), block):
            top.push_l2(q @ xb[b:b + block].T, norms[b:b + block], b)
        out.append(np.array(top.result(), dtype=np.int64).reshape(len(q), k))
    return np.concatenate(out)
