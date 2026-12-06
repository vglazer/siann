"""siann's engine as the benchmarks call it directly: siann._cpu.Core (the crate's siann::Index, the one way into the
engine), over given vectors and given lists or links, each searched by one pinned CPU path through Core.rows (the
candidate rows, -1 where fewer were found), with no routing and no ranking. Shared by the benchmarks."""
from siann._cpu import Core
from siann.ivf_build import assign_metric

import numpy as np


def f32(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


def exact(xb, metric: str) -> Core:
    """A Core for exact search over ``xb`` by ``metric`` ("l1", "l2", "linf", "ip"): ``.rows(q, k, "cpu-exact", 0,
    "rust")`` in siann's own kernel, ``"auto"`` through the BLAS from a few queries (L2 and inner product)."""
    return Core(f32(xb), metric)


def truth(xb, xq, k: int, metric: str) -> np.ndarray:
    """Each query's k nearest rows by exact search in siann's own kernel: (nq, k) int64."""
    return exact(xb, metric).rows(f32(xq), k, "cpu-exact", 0, "rust")


def ivf(xb, centroids, metric: str, assign=None, stored: str = "float32", nprobe: int = 1) -> Core:
    """A Core with an IVF over ``xb`` and its ``centroids``: each vector in the list ``assign`` gives it, or by
    default in the list of its nearest centroid (by L2 for inner product, as siann assigns them), found in siann's
    own kernel; the lists store ``xb`` (``stored`` "float32") or its bytes ("uint8", every coordinate an integer
    from 0 to 255). Searched by ``.rows(q, k, path, nprobe, "rust")``: "cpu-query" (one thread per query),
    "cpu-split" (a single query over 4 threads), "cpu-list" (list-major); "rust" for siann's own coarse step."""
    c = f32(centroids)
    if assign is None:
        assign = exact(c, assign_metric(metric)).rows(f32(xb), 1, "cpu-exact", 0, "rust")[:, 0]
    core = Core(f32(xb), metric)
    core.set_ivf(c, np.ascontiguousarray(assign, dtype=np.int64), metric, stored == "uint8", nprobe)
    return core


def graph(xb, links, metric: str, rows: str = "float32", ef: int = 64) -> Core:
    """A Core with a graph over ``xb``: ``links`` (n, degree; rows or -1), its search reading float32 rows,
    "float16" copies, or "uint8" bytes (every coordinate an integer from 0 to 255). Searched by ``.rows(q, k,
    "cpu-graph", ef)``. The engine keeps a graph beside an IVF, so it is given one list, which no search here uses."""
    x = f32(xb)
    core = Core(x, metric)
    core.set_ivf(f32(x.mean(axis=0, keepdims=True)), np.zeros(len(x), dtype=np.int64), metric, rows == "uint8", 1)
    core.set_graph(np.ascontiguousarray(links, dtype=np.int64), ef, rows == "float16")
    return core
