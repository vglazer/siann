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
def _beam(q_ptr, x_ptr, links_ptr, entries_ptr, out_ptr, d, width, max_iters, count,
          ITOPK: tl.constexpr, DEG: tl.constexpr, K: tl.constexpr, METRIC: tl.constexpr, DCH: tl.constexpr):
    qi = tl.program_id(0)
    slots = tl.arange(0, ITOPK)
    active = slots < width
    flag = tl.full((), 0x80000000, tl.int64)
    big = tl.full((), 0x7FFFFFFFFFFFFFFF, tl.int64)
    small = tl.full((), -0x7FFFFFFFFFFFFFFF - 1, tl.int64)
    e = tl.load(entries_ptr + slots, mask=active & (slots < count), other=-1)
    de = _dist(q_ptr, x_ptr, qi, e, e >= 0, d, METRIC, DCH)
    buf = tl.where(e >= 0, _key(de, e), big)
    lanes = tl.arange(0, DEG)
    for e0 in range(width, count, DEG):              # entries past the width (cuVS's starts): the nearest kept
        cand = tl.load(entries_ptr + e0 + lanes, mask=e0 + lanes < count, other=-1)
        kept = (buf & 0x7FFFFFFF).to(tl.int32)
        in_buf = tl.max((cand[:, None] == kept[None, :]).to(tl.int32), axis=1) > 0
        valid = (cand >= 0) & (~in_buf)
        dc = _dist(q_ptr, x_ptr, qi, cand, valid, d, METRIC, DCH)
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
    while go:
        m = tl.min(tl.where(unexp, buf, big), axis=0)               # the nearest unexpanded: expanded now
        parent = (m & 0x7FFFFFFF).to(tl.int32)
        buf = tl.where(buf == m, buf | flag, buf)
        cand = tl.load(links_ptr + parent.to(tl.int64) * DEG + lanes)
        kept = (buf & 0x7FFFFFFF).to(tl.int32)
        in_buf = tl.max((cand[:, None] == kept[None, :]).to(tl.int32), axis=1) > 0
        dup = tl.max(((cand[:, None] == cand[None, :]) & (lanes[None, :] < lanes[:, None])).to(tl.int32), axis=1) > 0
        valid = (cand >= 0) & (~in_buf) & (~dup)
        dc = _dist(q_ptr, x_ptr, qi, cand, valid, d, METRIC, DCH)
        ckey = tl.where(valid, _key(dc, cand), big)
        worst = tl.max(tl.where(active, buf, small), axis=0)
        ckey = tl.where(ckey < worst, ckey, big)
        passes = tl.sum((ckey < big).to(tl.int32), axis=0)
        for _ in range(passes):                       # each pass moves the nearest remaining candidate in
            c = tl.min(ckey, axis=0)
            worst = tl.max(tl.where(active, buf, small), axis=0)
            slot = tl.min(tl.where((buf == worst) & active, slots, ITOPK), axis=0)
            buf = tl.where((slots == slot) & (c < worst), c, buf)
            ckey = tl.where(ckey == c, big, ckey)
        unexp = ((buf & flag) == 0) & (buf != big)
        it += 1
        go = (tl.sum(unexp.to(tl.int32), axis=0) > 0) & (it < max_iters)
    clean = tl.where(buf != big, buf & ~flag, big)
    for j in tl.static_range(K):
        m = tl.min(clean, axis=0)
        tl.store(out_ptr + qi * K + j, tl.where(m != big, (m & 0x7FFFFFFF).to(tl.int32), -1))
        clean = tl.where(clean == m, big, clean)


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
           metric: str, count: int | None = None) -> np.ndarray:
    """Each query's k nearest rows of x found (int64, nearest first; -1 where fewer were found), searching
    ``width`` (at least k) candidates wide over the graph's ``links`` (n x degree int32) from ``ent``: its first
    ``count`` (``width`` by default; ``entries``), or more (``cuvs_entries``), the nearest ``width`` of them kept."""
    nq, d = q.shape
    out = torch.empty((nq, k), dtype=torch.int32, device=x.device)
    if nq:
        qt = to_torch(np.ascontiguousarray(q, dtype=np.float32), x.device)
        _beam[(nq,)](qt, x, links, ent, out, d, width, 10 * blocks(width), width if count is None else count,
                     ITOPK=blocks(width),
                     DEG=links.shape[1], K=k, METRIC=METRIC_CODES[metric], DCH=DCH, num_warps=WARPS)
    return out.cpu().numpy().astype(np.int64)             # synchronizes: a call's time is its GPU work's
