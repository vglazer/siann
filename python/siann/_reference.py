"""siann's search methods in plain NumPy: a reference to check siann's own kernels against (benchmarks/kernel_coverage.py,
the tests). Internal and slow (Python loops for the graph): never a way to search, and not a ``backend=``.

Each function follows siann's algorithm step for step, so that it finds what siann finds, not merely something as good:

- ``exact``: every distance, the k smallest, ties to the lower row (in float64: the truth).
- ``ivf``: the coarse step (each query's ``nprobe`` nearest centroids by its own distance, ties to the lower list,
  as ``crates/siann/src/ivf.rs`` orders them) and the scan of those lists.
- ``graph``: siann's CPU graph search (``crates/siann/src/graph.rs``, ``Graph::one``): the entry vectors (the vector
  nearest the mean and every ceil(n / (count - 1))-th row) or, with HNSW's upper layers, where their greedy descent
  ends; a candidate queue, nearest first, and the ``ef`` nearest found; expansion until the nearest candidate is
  beyond the ef-th found, or the rank-based rule's patience runs out, or the distance-based rule's bound is passed; candidates beyond
  that bound never queued. It returns each query's work too, as ``siann.Index.graph_stats`` counts it.

Distances as siann's kernels compute them, smaller nearer: squared L2, L1, L-infinity and the negated inner product;
cosine as squared L2 on unit vectors (so the distance-based rule's factor applies to those scores, as in siann). The graph
and the IVF compute in float32, as siann does, so that their ranks match siann's; a near-tie that float32 rounding
breaks one way in siann's grouped sums and another here can still make a search diverge, rarely.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

REFERENCE_RANK = 10                       # distance-based termination reads the max(k, REFERENCE_RANK)-th nearest found (graph.rs, REFERENCE_RANK)


def kernel_metric(metric: str) -> str:
    """The metric siann's kernels compute for ``metric``: cosine as squared L2 on unit vectors."""
    return "l2" if metric == "cosine" else metric


def prepared(x: np.ndarray, metric: str, dtype=np.float32) -> np.ndarray:
    """Vectors as siann's kernels read them: normalized for cosine, in ``dtype``."""
    x = np.asarray(x, dtype=np.float64 if dtype == np.float64 else np.float32)
    if metric == "cosine":
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x, dtype=dtype)


def distances(q: np.ndarray, x: np.ndarray, metric: str) -> np.ndarray:
    """(nq, n) distances by the kernel ``metric`` ("l2", "l1", "linf" or "ip"), in the inputs' type, smaller nearer.
    The inputs are already prepared (cosine normalized: pass "l2"). Computed as NumPy's users compute them, which
    siann's CPU search stands in for: inner products by ``matmul`` (through whatever BLAS NumPy links: Accelerate,
    OpenBLAS or MKL), L2 as the squared differences summed; catching faults in the BLAS library itself is not its
    aim. But BLAS libraries have had them (OpenBLAS's AVX-512 kernels in its Windows builds overran a buffer: wrong
    products, then crashes; OpenBLAS #6232, #6236): where siann and this disagree on summed products, recompute with
    ``distances_einsum``, which uses no BLAS, before blaming siann (kernel_coverage.py's failure report says so)."""
    q, x = np.atleast_2d(q), np.atleast_2d(x)
    if metric == "ip":
        return -(q @ x.T)
    if metric == "l2":
        out = np.empty((len(q), len(x)), dtype=np.result_type(q, x))
        for i, row in enumerate(q):
            diff = x - row
            out[i] = (diff * diff).sum(axis=1)
        return out
    out = np.empty((len(q), len(x)), dtype=np.result_type(q, x))
    for i, row in enumerate(q):
        diff = np.abs(x - row)
        out[i] = diff.sum(axis=1) if metric == "l1" else diff.max(axis=1)
    return out



def distances_einsum(q: np.ndarray, x: np.ndarray, metric: str) -> np.ndarray:
    """``distances`` for "ip" and "l2" by NumPy's own loops (``einsum``), never through a BLAS: the cross-check for a
    disagreement on summed products (``distances`` goes through whatever BLAS NumPy links, which has had faults)."""
    q, x = np.atleast_2d(q), np.atleast_2d(x)
    if metric == "ip":
        return -np.einsum("id,jd->ij", q, x)
    if metric == "l2":
        return np.stack([np.einsum("ij,ij->i", x - row, x - row) for row in q])
    raise ValueError(f"distances_einsum: {metric!r} sums no products (use distances)")

def _ranked(dist: np.ndarray, k: int, ids: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Each row's k smallest, nearest first, ties to the lower id: (ids, distances), -1 and inf past the row's
    length."""
    nq, n = dist.shape
    ids = np.broadcast_to(np.arange(n) if ids is None else ids, dist.shape)
    out_i, out_d = np.full((nq, k), -1, dtype=np.int64), np.full((nq, k), np.inf)
    for r in range(nq):
        order = np.lexsort((ids[r], dist[r]))[:k]
        out_i[r, :len(order)], out_d[r, :len(order)] = ids[r][order], dist[r][order]
    return out_i, out_d


def exact(xb: np.ndarray, xq: np.ndarray, k: int, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """The k nearest of each query, in float64: (ids, distances), nearest first, ties to the lower row."""
    xb, xq = prepared(xb, metric, np.float64), prepared(xq, metric, np.float64)
    m = kernel_metric(metric)
    ids, dists = [], []
    for s in range(0, len(xq), 64):
        i, d = _ranked(distances(xq[s:s + 64], xb, m), k)
        ids.append(i)
        dists.append(d)
    return np.concatenate(ids), np.concatenate(dists)


def ivf(xb: np.ndarray, centroids: np.ndarray, assign: np.ndarray, xq: np.ndarray, k: int, nprobe: int,
        metric: str) -> np.ndarray:
    """The IVF's search: each query's ``nprobe`` nearest centroids (by its own distance, ties to the lower list),
    then the k nearest among the vectors in those lists (ties to the lower row); -1 where fewer were found. ``metric``
    is the IVF's ("l2", "ip", "l1", "linf"; cosine arrives as "l2" on unit vectors, as siann builds it)."""
    xb, xq = prepared(xb, metric), prepared(xq, metric)
    c = np.ascontiguousarray(centroids, dtype=np.float32)
    assign = np.asarray(assign)
    m = kernel_metric(metric)
    nprobe = min(nprobe, len(c))
    out = np.full((len(xq), k), -1, dtype=np.int64)
    coarse = distances(xq, c, m) + np.float32(0.0)               # -0.0 equal to 0.0, as siann orders them
    for r, q in enumerate(xq):
        probed = np.lexsort((np.arange(len(c)), coarse[r]))[:nprobe]
        rows = np.flatnonzero(np.isin(assign, probed))
        if len(rows):
            ids, _ = _ranked(distances(q, xb[rows], m), k, rows)
            out[r] = ids[0]
    return out


def entries(x: np.ndarray, count: int) -> np.ndarray:
    """siann's CPU graph search's entry vectors (graph.rs, ``Graph::new``): the vector nearest the mean (the mean
    summed in float64, then float32; nearest by squared L2, ties to the lower row) and every ceil(n / (count - 1))-th
    row, sorted, each once."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    mean = x.astype(np.float64).mean(axis=0).astype(np.float32)
    entry = int(np.argmin(distances(mean, x, "l2")[0]))
    spread = list(range(0, n, max(1, math.ceil(n / (count - 1))))) if count > 1 else []
    return np.unique(np.array([entry, *spread], dtype=np.int64))


class Layers:
    """HNSW's upper layers (siann._graph.Graph.layers: "entry", "levels" each node's top layer, "widths" links per
    node on layers 1 up, "links" every tall node's upper lists in turn), with each node's list on a layer."""

    def __init__(self, layers: dict, n: int):
        self.entry = int(layers["entry"])
        self.widths = [int(w) for w in layers["widths"]]
        levels = np.asarray(layers["levels"], dtype=np.int64)
        per = np.array([sum(self.widths[:lv]) for lv in levels], dtype=np.int64)
        self.start = np.concatenate([[0], np.cumsum(per)])
        self.links = np.asarray(layers["links"], dtype=np.int64)
        self.levels = levels

    def on(self, node: int, layer: int) -> np.ndarray:
        """The node's links on ``layer`` (1 up): its lists for layers 1 to its top, in turn."""
        if self.levels[node] < layer:
            return np.empty(0, dtype=np.int64)
        s = self.start[node] + sum(self.widths[:layer - 1])
        return self.links[s:s + self.widths[layer - 1]]

    def descend(self, dist) -> tuple[float, int, int]:
        """HNSW's greedy descent from the entry, top layer down (graph.rs, ``Layers::descend``): (distance, node,
        distances computed)."""
        near_d, near = dist(self.entry), self.entry
        computed = 1
        for layer in range(len(self.widths), 0, -1):
            while True:
                start = near
                for nb in self.on(start, layer):
                    if nb < 0:
                        break
                    dv = dist(int(nb))
                    computed += 1
                    if dv < near_d:
                        near_d, near = dv, int(nb)
                if near == start:
                    break
        return near_d, near, computed


def graph(x: np.ndarray, links: np.ndarray, xq: np.ndarray, k: int, ef: int, metric: str,
          starts: np.ndarray | None = None, layers: dict | None = None, factor: float | None = None,
          rank_rule: dict | None = None, rows: str = "float32", prune: bool = True, trace: bool = False) -> dict:
    """siann's CPU graph search (graph.rs, ``Graph::one``) over ``links`` (n, degree; -1 for an empty slot), each
    query searched ``ef`` wide (at least k) from ``starts`` (``entries(x, count)``) or, with ``layers``, from where
    HNSW's descent ends. ``factor``: the distance-based rule's bound on scores (siann's ``Graph.distance_rule``: (1 + gamma)^2 for
    L2 and cosine, 1 + gamma otherwise); ``rank_rule``: the rank-based rule's ``{"depth", "patience", "decay"}`` (decay
    ``{"tau", "beta", "epsilon"}`` or None); ``rows``: what the search reads, "float32" or "float16" (siann's
    ``Graph.cpu_rows``), which decide the rows found; those are then ranked by their exact float32 scores, ties by row,
    as siann's core finishes every search. Returns {"ids" (nq, k), "distances" and "hops" per query}, as
    ``graph_stats`` counts them; with ``trace``, also "trace": per query, every vector seen as (id, distance, hop,
    parent, kept), in order, as ``graph_stats(..., trace=True)`` records it (parent -1 for a starting vector; kept,
    whether it entered the ef best when seen)."""
    m = kernel_metric(metric)
    exact_rows = prepared(x, metric)
    xs = exact_rows.astype(np.float16).astype(np.float32) if rows == "float16" else exact_rows
    qs = prepared(xq, metric)
    lk = np.asarray(links, dtype=np.int64)
    ef = max(int(ef), k)
    hnsw = None if layers is None else Layers(layers, len(xs))
    if hnsw is None and starts is None:
        raise ValueError("give the entry vectors (entries(x, count)) or HNSW's upper layers")
    out = np.full((len(qs), k), -1, dtype=np.int64)
    work = np.zeros((len(qs), 2), dtype=np.int64)
    traces = []
    for i, q in enumerate(qs):
        seen_log: list | None = [] if trace else None
        ids, computed, hops = _graph_one(xs, lk, q, k, ef, m, starts, hnsw, factor, rank_rule, prune, seen_log)
        if trace:
            traces.append(seen_log)
        if ids:                                        # siann's finish: the rows found ranked by exact scores
            found = np.asarray(ids, dtype=np.int64)
            ids = _ranked(distances(q, exact_rows[found], m), len(found), found)[0][0]
        out[i, :len(ids)] = ids
        work[i] = computed, hops
    result = {"ids": out, "distances": work[:, 0], "hops": work[:, 1]}
    if trace:
        result["trace"] = traces
    return result


def _graph_one(xs, links, q, k, ef, metric, starts, hnsw, factor, rank_rule, prune, seen_log=None):
    def dist(j: int) -> float:
        return float(distances(q, xs[j:j + 1], metric)[0, 0])

    seen = set()
    todo: list[tuple[float, int]] = []                 # candidates to expand, nearest first
    best: list[tuple[float, int]] = []                 # the ef nearest found, as (-d, -row): the farthest on top
    kr = max(k, REFERENCE_RANK)
    topk: list[tuple[float, int]] = []                 # The distance-based rule's max(k, 10) nearest, farthest on top
    decay = None if rank_rule is None else rank_rule.get("decay")
    ranks = 0 if rank_rule is None else (ef if decay else max(int(rank_rule["depth"]), k))
    ranked: list[tuple[float, int]] = []               # The rank-based rule's nearest found, in order
    epsilon = 0.5 if not decay else float(decay["epsilon"])
    stalled = 0

    def worst() -> tuple[float, int]:
        return -best[0][0], -best[0][1]

    def keep(c):
        if factor is not None and (len(topk) < kr or c < (-topk[0][0], -topk[0][1])):
            heapq.heappush(topk, (-c[0], -c[1]))
            if len(topk) > kr:
                heapq.heappop(topk)

    def enter(c) -> int | None:
        if ranks == 0 or (len(ranked) >= ranks and c >= ranked[ranks - 1]):
            return None
        r = 0
        while r < len(ranked) and ranked[r] < c:
            r += 1
        ranked.insert(r, c)
        del ranked[ranks:]
        return r

    def weight(r: int) -> float:
        return math.exp(-((r / float(decay["tau"])) ** float(decay["beta"]))) if decay else 1.0

    def bound() -> float | None:
        if factor is None or len(topk) < kr:
            return None
        kth = -topk[0][0]
        return factor * kth if kth > 0.0 else None

    computed, hops = 0, 0
    if hnsw is not None:
        d0, e0, descent = hnsw.descend(dist)
        computed += descent
        start_ids, start_d = [e0], [d0]
    else:
        start_ids = [int(e) for e in starts]
        start_d = distances(q, xs[np.asarray(start_ids)], metric)[0].tolist()
        computed += len(start_ids)
    for e, de in zip(start_ids, start_d):
        c = (float(de), e)
        seen.add(e)
        admitted = len(best) < ef or c < worst()
        if seen_log is not None:
            seen_log.append((e, float(de), 0, -1, admitted))
        if admitted:
            heapq.heappush(todo, c)
            heapq.heappush(best, (-c[0], -c[1]))
            keep(c)
            enter(c)
            if len(best) > ef:
                heapq.heappop(best)
    while todo:
        c = heapq.heappop(todo)
        if len(best) >= ef and c > worst():
            break
        if rank_rule is not None and stalled >= int(rank_rule["patience"]):
            break
        b = bound()
        if b is not None and c[0] > b:
            break
        hops += 1
        new = [int(v) for v in links[c[1]] if v >= 0 and int(v) not in seen]
        seen.update(new)
        computed += len(new)
        utility = 0.0
        dn = distances(q, xs[np.asarray(new, dtype=np.int64)], metric)[0].tolist() if new else []
        for v, dv in zip(new, dn):
            cand = (float(dv), v)
            admitted = len(best) < ef or cand < worst()
            if seen_log is not None:
                seen_log.append((v, float(dv), hops, c[1], admitted))
            if admitted:
                b = bound()
                if not (prune and b is not None and cand[0] > b):
                    heapq.heappush(todo, cand)
                heapq.heappush(best, (-cand[0], -cand[1]))
                keep(cand)
                r = enter(cand)
                if r is not None:
                    utility += weight(r)
                if len(best) > ef:
                    heapq.heappop(best)
        stalled = 0 if utility > epsilon else stalled + 1
    found = sorted((-a, -b) for a, b in best)
    return [j for _, j in found[:k]], computed, hops
