"""siann's CAGRA-graph search on NVIDIA GPUs, in Triton (through PyTorch): a beam search, one program per query,
the same design as siann._metal.graph_search's on Apple's GPUs.

Each program keeps its best ``width`` candidates sorted, as 64-bit keys: above, the distance's bits made to order
as signed integers (so that inner product's negated similarities order too); below, a flag set once the candidate
has been expanded and the vector's index. Until every candidate kept has been expanded, it expands the nearest
unexpanded one: its links gathered, those computed before dropped by a table of computed vectors (open addressing
in device memory, cleared when three quarters full and refilled with the kept candidates, as Metal's), their
distances computed a few coordinates at a time, and those nearer than the worst kept merged in at once: sorted,
each placed by binary search (a vector dropped and computed again after a clearing is farther than the worst kept,
so it stays out). It starts from ``width`` entry vectors spread evenly through the base, as siann's CPU graph
search does (or from the nearest ``width`` of cuVS's starting nodes, merged in as an expansion's links are). The
kept set is a power of two wide (Triton's blocks are), the slots past ``width`` unused; the merge and the table
are in per-query scratch memory, queries searched in chunks so that it stays bounded.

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
SCRATCH_BYTES = 256 << 20  # scratch memory per call (merge buffers and tables): queries are searched in chunks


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
def _fresh(tab, cand, valid, HS: tl.constexpr):
    """Which of ``cand`` (where ``valid``) are not yet in this query's table of computed vectors ``tab`` (HS slots,
    then a spare one holding -2), inserting them: open addressing as Metal's (siann._metal's _GRAPH_SEEN), a
    compare-and-swap per probe, so that a vector repeated within ``cand`` is fresh once."""
    h = ((cand.to(tl.int64) * 2654435761) & (HS - 1)).to(tl.int32)
    pending = valid
    fresh = valid & (h < 0)
    while tl.sum(pending.to(tl.int32), axis=0) > 0:
        old = tl.atomic_cas(tl.where(pending, tab + h, tab + HS), tl.where(pending, -1, -2),
                            tl.where(pending, cand, -2), sem="relaxed")
        won = pending & (old == -1)
        fresh = fresh | won
        pending = pending & (~won) & (old != cand)
        h = (h + 1) & (HS - 1)
    return fresh


@triton.jit
def _refill(tab, buf, big, HS: tl.constexpr):
    """The table cleared and refilled with the kept candidates (Metal's, when three quarters full)."""
    tl.store(tab + tl.arange(0, HS), tl.full((HS,), -1, tl.int32))
    tl.debug_barrier()
    _fresh(tab, (buf & 0x7FFFFFFF).to(tl.int32), buf != big, HS)
    tl.debug_barrier()


@triton.jit
def _below(arr, n, v, LOG: tl.constexpr):
    """How many of ``arr``'s first ``n`` (sorted keys in scratch memory) are less than each of ``v``: binary search."""
    lo = tl.zeros(v.shape, dtype=tl.int32)
    hi = tl.zeros(v.shape, dtype=tl.int32) + n
    for _ in tl.static_range(LOG + 1):
        act = lo < hi
        m = (lo + hi) >> 1
        a = tl.load(arr + m, mask=act, other=0)
        right = act & (a < v)
        lo = tl.where(right, m + 1, lo)
        hi = tl.where(act & (~right), m, hi)
    return lo


@triton.jit
def _merge(buf, ckey, kept, cs, width, slots, lanes, big, flag, ITOPK: tl.constexpr, DEG: tl.constexpr,
           LOG_I: tl.constexpr, LOG_D: tl.constexpr):
    """The kept set ``buf`` (sorted by key, flags aside) with the candidates ``ckey`` (nearer than its worst, big
    elsewhere, none kept already) merged in, the nearest ``width`` kept: the candidates sorted, each kept and new
    key placed at its index plus the number of the other set's keys below it (Metal's merge, siann._metal's
    _GRAPH_MERGE), through ``kept`` (2 x ITOPK keys) and ``cs`` (DEG keys) in scratch memory."""
    clean = tl.where(buf != big, buf & ~flag, big)
    srt = tl.sort(ckey)
    nok = tl.sum((srt < big).to(tl.int32), axis=0)
    tl.store(cs + lanes, srt)
    tl.store(kept + slots, clean)
    tl.debug_barrier()
    pos_c = lanes + _below(kept, width, srt, LOG_I)
    pos_k = slots + _below(cs, nok, clean, LOG_D)
    out = kept + ITOPK
    tl.store(out + pos_k, buf, mask=(slots < width) & (pos_k < width))
    tl.store(out + pos_c, srt, mask=(lanes < nok) & (pos_c < width))
    tl.debug_barrier()
    return tl.load(out + slots, mask=slots < width, other=big)


@triton.jit
def _beam(q_ptr, x_ptr, links_ptr, entries_ptr, out_ptr, work_ptr, scratch_ptr, table_ptr, d, width, max_iters,
          count, kr, stopf, pat, depth, tau, beta, eps,
          ITOPK: tl.constexpr, DEG: tl.constexpr, K: tl.constexpr, METRIC: tl.constexpr, DCH: tl.constexpr,
          DECAY: tl.constexpr, HS: tl.constexpr, LOG_I: tl.constexpr, LOG_D: tl.constexpr):
    qi = tl.program_id(0)
    kept = scratch_ptr + qi.to(tl.int64) * (2 * ITOPK + DEG)      # this query's merge buffers
    cs = kept + 2 * ITOPK
    tab = table_ptr + qi.to(tl.int64) * (HS + 1)                  # and its table of computed vectors
    tl.store(tab + tl.arange(0, HS), tl.full((HS,), -1, tl.int32))
    tl.store(tab + HS, -2)
    tl.debug_barrier()
    limit = HS // 4 * 3                                           # cleared beyond three quarters full
    slots = tl.arange(0, ITOPK)
    active = slots < width
    flag = tl.full((), 0x80000000, tl.int64)
    big = tl.full((), 0x7FFFFFFFFFFFFFFF, tl.int64)
    small = tl.full((), -0x7FFFFFFFFFFFFFFF - 1, tl.int64)
    e = tl.load(entries_ptr + slots, mask=active & (slots < count), other=-1)
    fe = _fresh(tab, e, e >= 0, HS)
    de = _dist(q_ptr, x_ptr, qi, e, fe, d, METRIC, DCH)
    buf = tl.sort(tl.where(fe, _key(de, e), big))
    ndist = tl.sum(fe.to(tl.int32), axis=0)
    seen = ndist
    lanes = tl.arange(0, DEG)
    for e0 in range(width, count, DEG):              # entries past the width (cuVS's starts): the nearest kept
        cand = tl.load(entries_ptr + e0 + lanes, mask=e0 + lanes < count, other=-1)
        if seen + DEG > limit:
            _refill(tab, buf, big, HS)
            seen = width
        valid = _fresh(tab, cand, cand >= 0, HS)
        seen += tl.sum(valid.to(tl.int32), axis=0)
        dc = _dist(q_ptr, x_ptr, qi, cand, valid, d, METRIC, DCH)
        ndist += tl.sum(valid.to(tl.int32), axis=0)
        ckey = tl.where(valid, _key(dc, cand), big)
        worst = tl.max(tl.where(active, tl.where(buf != big, buf & ~flag, big), small), axis=0)
        ckey = tl.where(ckey < worst, ckey, big)
        if tl.min(ckey, axis=0) < big:
            buf = _merge(buf, ckey, kept, cs, width, slots, lanes, big, flag, ITOPK, DEG, LOG_I, LOG_D)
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
        if seen + DEG > limit:
            _refill(tab, buf, big, HS)
            seen = width
        valid = _fresh(tab, cand, cand >= 0, HS)                     # computed before, or repeated: dropped
        seen += tl.sum(valid.to(tl.int32), axis=0)
        dc = _dist(q_ptr, x_ptr, qi, cand, valid, d, METRIC, DCH)
        ndist += tl.sum(valid.to(tl.int32), axis=0)
        ckey = tl.where(valid, _key(dc, cand), big)
        worst = tl.max(tl.where(active, clean, small), axis=0)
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
        if tl.min(ckey, axis=0) < big:
            buf = _merge(buf, ckey, kept, cs, width, slots, lanes, big, flag, ITOPK, DEG, LOG_I, LOG_D)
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


def blocks(width: int) -> int:
    """The kept set's size in the kernel: ``width`` rounded up to a power of two, 16 at least."""
    return max(16, triton.next_power_of_2(int(width)))


def table_slots(width: int, degree: int) -> int:
    """Slots in a query's table of computed vectors: as many as Metal's device-memory form takes
    (siann.graph_metal.hs_wide), and enough that three quarters hold the kept set and a step's ``degree`` links
    (Metal merges 32 links at a time, this kernel a node's all)."""
    from .graph_metal import hs_wide
    w = blocks(width)
    h = hs_wide(max(32, w))
    while h // 4 * 3 < w + degree:
        h *= 2
    return h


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
    ``rules``: the early-termination rules as siann's CPU core takes them (Adaptive Beam Search's factor on scores,
    Terminus's (depth, patience, weights), either None for off), checked as siann's CPU search checks them.
    ``work``: also each query's expansions and distances computed, (nq, 2) int64."""
    from ._cpu import GRAPH_STOP_K
    nq, d = q.shape
    out = torch.empty((nq, k), dtype=torch.int32, device=x.device)
    done = torch.zeros((nq, 2), dtype=torch.int32, device=x.device)
    factor, terminus = rules if rules is not None else (None, None)
    depth, patience, weights = terminus if terminus is not None else (0, 0, None)
    tau, beta, eps = weights if weights is not None else (1.0, 1.0, 0.5)
    if nq:
        qt = to_torch(np.ascontiguousarray(q, dtype=np.float32), x.device)
        w, deg = blocks(width), int(links.shape[1])
        hs = table_slots(width, deg)
        chunk = max(1, min(nq, SCRATCH_BYTES // (8 * (2 * w + deg) + 4 * (hs + 1))))
        scratch = torch.empty(chunk * (2 * w + deg), dtype=torch.int64, device=x.device)
        table = torch.empty(chunk * (hs + 1), dtype=torch.int32, device=x.device)
        for a in range(0, nq, chunk):
            b = min(nq, a + chunk)
            _beam[(b - a,)](qt[a:b], x, links, ent, out[a:b], done[a:b], scratch, table, d, width, 10 * w,
                            width if count is None else count, max(k, GRAPH_STOP_K),
                            0.0 if factor is None else float(factor), int(patience), int(depth), float(tau),
                            float(beta), float(eps), ITOPK=w, DEG=deg, K=k, METRIC=METRIC_CODES[metric], DCH=DCH,
                            DECAY=weights is not None, HS=hs, LOG_I=w.bit_length() - 1, LOG_D=deg.bit_length() - 1,
                            num_warps=WARPS)
    found = out.cpu().numpy().astype(np.int64)             # synchronizes: a call's time is its GPU work's
    return (found, done.cpu().numpy().astype(np.int64)) if work else found
