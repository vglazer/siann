"""siann's CAGRA-graph search on NVIDIA GPUs, in Triton (through PyTorch): a beam search, one program per query.

Each program keeps its best ``width`` candidates as 64-bit keys: above, the distance's bits made to order as
signed integers (so that inner product's negated similarities order too); below, a flag set once the candidate
has been expanded and the vector's index. Until every candidate kept has been expanded, it expands the nearest
unexpanded one: its links gathered, those already kept or repeated dropped, their distances computed a few
coordinates at a time, each nearer than the worst kept moved in by replacing it (no sort). It starts from
``width`` entry vectors spread evenly through the base, as siann's CPU graph search does (or from the nearest
``width`` of cuVS's starting nodes, merged in as an expansion's links are). Nothing beyond the kept
candidates records what was visited: a vector once dropped is only reached again if it is nearer than the worst
kept, which it cannot be, so the search ends. The kept set is a power of two wide (Triton's blocks are), the slots
past ``width`` unused.

The same code runs on PyTorch's CPU device under Triton's interpreter (TRITON_INTERPRET=1), which is how it is
tested on machines without an NVIDIA GPU."""
from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from ._backends import to_torch

METRIC_CODES = {"l2": 0, "ip": 1, "l1": 2, "linf": 3}
DCH = 32                 # coordinates per step of a distance computation
WARPS = 4


@triton.jit
def _dist(q_ptr, x_ptr, qi, ids, valid, d, METRIC: tl.constexpr, DCH: tl.constexpr):
    """Distances from query qi to the rows ``ids`` (where ``valid``) by METRIC (0 squared L2, 1 negated inner
    product, 2 L1, 3 L-infinity), DCH coordinates at a time; +0.0 for -0.0, so that equal distances tie."""
    acc = tl.zeros(ids.shape, dtype=tl.float32)
    for c0 in range(0, d, DCH):
        cols = c0 + tl.arange(0, DCH)
        cm = cols < d
        qc = tl.load(q_ptr + qi * d + cols, mask=cm, other=0.0)
        xc = tl.load(x_ptr + ids[:, None].to(tl.int64) * d + cols[None, :], mask=valid[:, None] & cm[None, :],
                     other=0.0).to(tl.float32)
        if METRIC == 0:
            diff = xc - qc[None, :]
            acc += tl.sum(diff * diff, axis=1)
        elif METRIC == 1:
            acc -= tl.sum(xc * qc[None, :], axis=1)
        elif METRIC == 2:
            acc += tl.sum(tl.abs(xc - qc[None, :]), axis=1)
        else:
            acc = tl.maximum(acc, tl.max(tl.abs(xc - qc[None, :]), axis=1))
    return acc + 0.0


@triton.jit
def _key(dist, ids):
    """Keys ordering by distance, then index: a float's bits, its lower 31 flipped where negative, order as
    signed integers."""
    bits = dist.to(tl.int32, bitcast=True)
    mono = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return (mono.to(tl.int64) << 32) | ids.to(tl.int64)


@triton.jit
def _score(key):
    """The distance a key orders by (_key's inverse on its upper half)."""
    hi = (key >> 32).to(tl.int32)
    return (hi ^ ((hi >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)


@triton.jit
def _beam(q_ptr, x_ptr, links_ptr, entries_ptr, out_ptr, work_ptr, d, width, max_iters, count,
          kr, stopf, pat, depth, tau, beta, eps,
          ITOPK: tl.constexpr, DEG: tl.constexpr, K: tl.constexpr, METRIC: tl.constexpr, DCH: tl.constexpr,
          DECAY: tl.constexpr):
    qi = tl.program_id(0)
    slots = tl.arange(0, ITOPK)
    active = slots < width
    flag = tl.full((), 0x80000000, tl.int64)
    big = tl.full((), 0x7FFFFFFFFFFFFFFF, tl.int64)
    small = tl.full((), -0x7FFFFFFFFFFFFFFF - 1, tl.int64)
    e = tl.load(entries_ptr + slots, mask=active & (slots < count), other=-1)
    de = _dist(q_ptr, x_ptr, qi, e, e >= 0, d, METRIC, DCH)
    buf = tl.where(e >= 0, _key(de, e), big)
    ndist = tl.sum((e >= 0).to(tl.int32), axis=0)
    lanes = tl.arange(0, DEG)
    for e0 in range(width, count, DEG):              # entries past the width (cuVS's starts): the nearest kept
        cand = tl.load(entries_ptr + e0 + lanes, mask=e0 + lanes < count, other=-1)
        kept = (buf & 0x7FFFFFFF).to(tl.int32)
        in_buf = tl.max((cand[:, None] == kept[None, :]).to(tl.int32), axis=1) > 0
        valid = (cand >= 0) & (~in_buf)
        dc = _dist(q_ptr, x_ptr, qi, cand, valid, d, METRIC, DCH)
        ndist += tl.sum(valid.to(tl.int32), axis=0)
        ckey = tl.where(valid, _key(dc, cand), big)
        worst = tl.max(tl.where(active, buf, small), axis=0)
        ckey = tl.where(ckey < worst, ckey, big)
        passes = tl.sum((ckey < big).to(tl.int32), axis=0)
        for _ in range(passes):
            c = tl.min(ckey, axis=0)
            worst = tl.max(tl.where(active, buf, small), axis=0)
            slot = tl.min(tl.where((buf == worst) & active, slots, ITOPK), axis=0)
            buf = tl.where((slots == slot) & (c < worst), c, buf)
            ckey = tl.where(ckey == c, big, ckey)
    unexp = ((buf & flag) == 0) & (buf != big)
    go = tl.sum(unexp.to(tl.int32), axis=0) > 0
    it = 0
    hops = tl.full((), 0, tl.int32)
    stalled = tl.full((), 0, tl.int32)
    while go:
        m = tl.min(tl.where(unexp, buf, big), axis=0)               # the nearest unexpanded: expanded now
        # the early-termination rules, checked before the expansion as siann's CPU search checks them
        real = buf != big
        clean = tl.where(real, buf & ~flag, big)
        halt = (pat > 0) & (stalled >= pat)                          # Terminus
        sc = _score(clean)                                           # Adaptive Beam Search: beyond stopf x the
        beyond = tl.sum((real & (stopf * sc < _score(m))).to(tl.int32), axis=0) >= kr   # kr-th nearest kept
        at_zero = tl.sum((real & (sc <= 0.0)).to(tl.int32), axis=0) < kr
        halt = halt | ((stopf > 0.0) & (kr <= width) & beyond & at_zero)
        parent = (m & 0x7FFFFFFF).to(tl.int32)
        buf = tl.where((buf == m) & (~halt), buf | flag, buf)
        cand = tl.load(links_ptr + parent.to(tl.int64) * DEG + lanes)
        cand = tl.where(halt, -1, cand)                              # halted: nothing expanded
        kept = (buf & 0x7FFFFFFF).to(tl.int32)
        in_buf = tl.max((cand[:, None] == kept[None, :]).to(tl.int32), axis=1) > 0
        dup = tl.max(((cand[:, None] == cand[None, :]) & (lanes[None, :] < lanes[:, None])).to(tl.int32), axis=1) > 0
        valid = (cand >= 0) & (~in_buf) & (~dup)
        dc = _dist(q_ptr, x_ptr, qi, cand, valid, d, METRIC, DCH)
        ndist += tl.sum(valid.to(tl.int32), axis=0)
        ckey = tl.where(valid, _key(dc, cand), big)
        worst = tl.max(tl.where(active, buf, small), axis=0)
        ckey = tl.where(ckey < worst, ckey, big)
        # Terminus's progress: a node entering the max(depth, K) nearest (a step), or the decaying weights of the
        # ranks nodes enter at, in the order of the links, each after those before it
        if DECAY:
            ok = ckey < big
            r = tl.sum((clean[None, :] < ckey[:, None]).to(tl.int32), axis=1) + tl.sum(
                ((ckey[None, :] < ckey[:, None]) & ok[None, :] & (lanes[None, :] < lanes[:, None])).to(tl.int32),
                axis=1)
            rf = r.to(tl.float32)
            w = tl.where(rf > 0.0, tl.exp(-tl.exp(beta * tl.log(tl.maximum(rf, 1e-30) / tau))), 1.0)
            util = tl.sum(tl.where(ok & (r < width), w, 0.0), axis=0)
            progress = util > eps
        else:
            cmin = tl.min(ckey, axis=0)
            rank = tl.sum((clean < cmin).to(tl.int32), axis=0)
            progress = (cmin < big) & (rank < tl.minimum(tl.maximum(depth, K), width))
        stalled = tl.where(halt, stalled, tl.where(progress, 0, stalled + 1))
        hops += tl.where(halt, 0, 1)
        passes = tl.sum((ckey < big).to(tl.int32), axis=0)
        for _ in range(passes):                       # each pass moves the nearest remaining candidate in
            c = tl.min(ckey, axis=0)
            worst = tl.max(tl.where(active, buf, small), axis=0)
            slot = tl.min(tl.where((buf == worst) & active, slots, ITOPK), axis=0)
            buf = tl.where((slots == slot) & (c < worst), c, buf)
            ckey = tl.where(ckey == c, big, ckey)
        unexp = ((buf & flag) == 0) & (buf != big)
        it += 1
        go = (tl.sum(unexp.to(tl.int32), axis=0) > 0) & (it < max_iters) & (~halt)
    clean = tl.where(buf != big, buf & ~flag, big)
    for j in tl.static_range(K):
        m = tl.min(clean, axis=0)
        tl.store(out_ptr + qi * K + j, tl.where(m != big, (m & 0x7FFFFFFF).to(tl.int32), -1))
        clean = tl.where(clean == m, big, clean)
    tl.store(work_ptr + qi * 2, hops)
    tl.store(work_ptr + qi * 2 + 1, ndist)


def device_rows(x: torch.Tensor) -> torch.Tensor:
    """``x`` as the kernel reads it: its rows padded with zeros to a multiple of DCH coordinates (zeros change no
    distance by any metric), ``x`` itself where they already are. On Triton 3.8 the kernel faulted on a T4 at
    GloVe-100's 100 dimensions and ran at the same vectors padded to 128 (2026-12-26; the cause inside the kernel
    not found): so it never sees a dimension that is not a multiple of DCH."""
    pad = (-x.shape[1]) % DCH
    return x if pad == 0 else torch.nn.functional.pad(x, (0, pad)).contiguous()


def blocks(width: int) -> int:
    """The kept set's size in the kernel: ``width`` rounded up to a power of two, 16 at least."""
    return max(16, triton.next_power_of_2(int(width)))


def entries(n: int, width: int, device) -> torch.Tensor:
    """``width`` entry vectors spread evenly through the base (fewer, each once, where n is smaller), -1 in the
    slots past them, as the kernel's kept set is wide."""
    from ._cpu import graph_entries
    return to_torch(graph_entries(n, width, blocks(width)), device)


def cuvs_entries(n: int, width: int, degree: int, device) -> torch.Tensor:
    """cuVS's starting nodes for a search ``width`` wide (siann::graph::cuvs_entries), more than the width: the
    search starts from the nearest ``width`` of them."""
    from ._cpu import graph_cuvs_entries
    return to_torch(graph_cuvs_entries(n, width, degree).astype(np.int32), device)


def search(x: torch.Tensor, links: torch.Tensor, ent: torch.Tensor, q: np.ndarray, k: int, width: int,
           metric: str, count: int | None = None, rules: tuple | None = None, work: bool = False):
    """Each query's k nearest rows of x found (int64, nearest first; -1 where fewer were found), searching
    ``width`` (at least k) candidates wide over the graph's ``links`` (n x degree int32) from ``ent``: its first
    ``count`` (``width`` by default; ``entries``), or more (``cuvs_entries``), the nearest ``width`` of them kept.
    ``x`` padded to a multiple of DCH coordinates (``device_rows``) where it is not already, the queries with it.
    ``rules``: the early-termination rules as siann's CPU core takes them (Adaptive Beam Search's factor on scores,
    Terminus's (depth, patience, weights), either None for off), checked as siann's CPU search checks them.
    ``work``: also each query's expansions and distances computed, (nq, 2) int64."""
    from ._cpu import GRAPH_STOP_K
    x = device_rows(x)                      # a copy only where the caller has not padded them (siann's graph has)
    nq = q.shape[0]
    if q.shape[1] < x.shape[1]:             # the queries padded with zeros as the rows are
        q = np.pad(np.asarray(q, dtype=np.float32), ((0, 0), (0, x.shape[1] - q.shape[1])))
    d = x.shape[1]
    out = torch.empty((nq, k), dtype=torch.int32, device=x.device)
    done = torch.zeros((nq, 2), dtype=torch.int32, device=x.device)
    factor, terminus = rules if rules is not None else (None, None)
    depth, patience, weights = terminus if terminus is not None else (0, 0, None)
    tau, beta, eps = weights if weights is not None else (1.0, 1.0, 0.5)
    if nq:
        qt = to_torch(np.ascontiguousarray(q, dtype=np.float32), x.device)
        _beam[(nq,)](qt, x, links, ent, out, done, d, width, 10 * blocks(width), width if count is None else count,
                     max(k, GRAPH_STOP_K), 0.0 if factor is None else float(factor), int(patience), int(depth),
                     float(tau), float(beta), float(eps), ITOPK=blocks(width),
                     DEG=links.shape[1], K=k, METRIC=METRIC_CODES[metric], DCH=DCH, DECAY=weights is not None,
                     num_warps=WARPS)
    found = out.cpu().numpy().astype(np.int64)             # synchronizes: a call's time is its GPU work's
    return (found, done.cpu().numpy().astype(np.int64)) if work else found
