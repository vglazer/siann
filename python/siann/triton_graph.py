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
WARPS = int(__import__('os').environ.get('SIANN_TRITON_GRAPH_WARPS', '1'))   # one warp: a 32-lane chunk has one copy per lane (Metal's simdgroup)
LANES = 32               # links and entries taken a chunk at a time, each merged, as Metal's 32 lanes take them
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
def _below_lanes(vals, aux, lanes, N: tl.constexpr):
    """For each lane, how many lanes hold a smaller value, or an equal one at a lower lane: ``vals`` stored to ``aux``
    and read back one lane at a time. A comparison matrix reduced over a lane axis counted one too many for a lane
    on an NVIDIA GPU within this kernel (the T4, 2026-12-25), where these plain loads count right."""
    tl.store(aux + lanes, vals.to(tl.int64))
    tl.debug_barrier()
    r = tl.zeros((N,), tl.int32)
    for j in range(N):
        vj = tl.load(aux + j)
        r += ((vj < vals) | ((vj == vals) & (j < lanes))).to(tl.int32)
    tl.debug_barrier()
    return r


@triton.jit
def _match_below(vals, aux, lanes, N: tl.constexpr):
    """For each lane, whether a lower lane holds the same value (values below 0: none), through ``aux`` as above."""
    tl.store(aux + lanes, vals.to(tl.int64))
    tl.debug_barrier()
    hits = tl.zeros((N,), tl.int32)
    for j in range(N):
        vj = tl.load(aux + j)
        hits += ((vj == vals) & (vj >= 0) & (j < lanes)).to(tl.int32)
    tl.debug_barrier()
    return hits > 0


@triton.jit
def _fresh(tab, cand, valid, aux, dbg, pbound, HS: tl.constexpr, N: tl.constexpr, DUMP: tl.constexpr,
           STATS: tl.constexpr):
    """Which of ``cand`` (N lanes, where ``valid``) are not yet in this query's table of computed vectors ``tab``
    (HS slots, open addressing as Metal's, siann._metal's _GRAPH_SEEN), inserting them. A query's program owns its
    table, so plain loads and stores serve, no atomics: a vector repeated within ``cand`` is fresh at its first lane;
    lanes probing the same empty slot in a round leave it to the lowest, the others looking again in the next."""
    lanes = tl.arange(0, N)
    rep = _match_below(tl.where(valid, cand, -1), aux, lanes, N)
    pending = valid & (~rep)
    fresh = valid & (lanes < 0)
    h = ((cand.to(tl.int64) * 2654435761) & (HS - 1)).to(tl.int32)
    rounds = tl.full((), 0, tl.int32)
    at = tl.zeros((N,), tl.int32) - 3
    while (tl.sum(pending.to(tl.int32), axis=0) > 0) & (rounds < pbound):   # bounded (HS + N unless set)
        rounds += 1
        at = tl.load(tab + h, mask=pending, other=-2)
        seen = pending & (at == cand)
        empty = pending & (at == -1)
        clash = empty & _match_below(tl.where(empty, h, -1), aux, lanes, N)
        win = empty & (~clash)
        tl.store(tab + h, cand, mask=win)
        tl.debug_barrier()
        fresh = fresh | win
        pending = pending & (~seen) & (~win)
        h = tl.where(pending & (~empty), (h + 1) & (HS - 1), h)   # occupied: probe on; lost a clash: look again
    stuck = tl.sum(pending.to(tl.int32), axis=0)
    if DUMP:                                  # a probe past its bound: each lane's state written (row 3 marked)
        every = (tl.zeros((N,), tl.int32) + stuck) > 0
        tl.store(dbg + lanes, cand.to(tl.int64), mask=every)
        tl.store(dbg + N + lanes, h.to(tl.int64), mask=every)
        tl.store(dbg + 2 * N + lanes, at.to(tl.int64), mask=every)
        tl.store(dbg + 3 * N + lanes, 1_000_000 + pending.to(tl.int64), mask=every)
    if STATS:                                 # counters at dbg + 4N: probes, rounds, longest, overruns
        st = dbg + 4 * N
        tl.store(st, tl.load(st) + 1)
        tl.store(st + 1, tl.load(st + 1) + rounds.to(tl.int64))
        tl.store(st + 2, tl.maximum(tl.load(st + 2), rounds.to(tl.int64)))
        tl.store(st + 3, tl.load(st + 3) + (stuck > 0).to(tl.int64))
    tl.device_assert(stuck == 0, "probe past its bound")
    return fresh


@triton.jit
def _refill(tab, buf, big, kept, aux, dbg, pbound, width, HS: tl.constexpr, ITOPK: tl.constexpr, CH: tl.constexpr,
            DUMP: tl.constexpr, STATS: tl.constexpr):
    """The table cleared and refilled with the kept candidates (Metal's, when three quarters full), CH at a time
    through ``kept`` in scratch memory, so that an insertion compares CH lanes pairwise, never the kept set's."""
    tl.store(tab + tl.arange(0, HS), tl.full((HS,), -1, tl.int32))
    tl.store(kept + tl.arange(0, ITOPK), buf)
    if STATS:
        tl.store(dbg + 4 * CH + 5, tl.load(dbg + 4 * CH + 5) + 1)                     # refills
    tl.debug_barrier()
    for c0 in range(0, width, CH):
        chunk = tl.load(kept + c0 + tl.arange(0, CH), mask=c0 + tl.arange(0, CH) < width, other=big)
        _fresh(tab, (chunk & 0x7FFFFFFF).to(tl.int32), chunk != big, aux, dbg, pbound, HS, CH, DUMP, STATS)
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
def _merge(buf, ckey, kept, cs, aux, width, slots, lanes, big, flag, ITOPK: tl.constexpr, CH: tl.constexpr,
           LOG_I: tl.constexpr, LOG_C: tl.constexpr, dbg=None, DUMP: tl.constexpr = False):
    """The kept set ``buf`` (sorted by key, flags aside) with the candidates ``ckey`` (nearer than its worst, big
    elsewhere, none kept already) merged in, the nearest ``width`` kept: each new key placed at its rank among the
    candidates plus the number of kept keys below it, each kept key at its index plus the number of new keys below
    it (Metal's merge, siann._metal's _GRAPH_MERGE), through ``kept`` (2 x ITOPK keys) and ``cs`` (CH keys) in
    scratch memory."""
    clean = tl.where(buf != big, buf & ~flag, big)
    # each candidate's rank among the chunk (ties by lane), so that it is written straight to its sorted place
    ok = ckey < big
    rank = _below_lanes(ckey, aux, lanes, CH)
    nok = tl.sum(ok.to(tl.int32), axis=0)
    tl.store(cs + rank, ckey)
    tl.store(kept + slots, clean)
    out = kept + ITOPK
    tl.store(out + slots, tl.full((ITOPK,), -1, tl.int64), mask=slots < width)   # a hole left would read -1
    tl.debug_barrier()
    srt = tl.load(cs + lanes)
    nxt_c = tl.load(cs + lanes + 1, mask=lanes + 1 < CH, other=big)
    if DUMP:                                  # a chunk out of order: its keys, ranks and read-back written, skipped
        nbad = tl.max((srt > nxt_c).to(tl.int32), axis=0)
        every = (tl.zeros((CH,), tl.int32) + nbad) > 0
        tl.store(dbg + lanes, ckey, mask=every)
        tl.store(dbg + CH + lanes, rank.to(tl.int64), mask=every)
        tl.store(dbg + 2 * CH + lanes, srt, mask=every)
        tl.store(dbg + 3 * CH + lanes, tl.zeros((CH,), tl.int64) + nok, mask=every)
    tl.device_assert(srt <= nxt_c, "candidates not sorted")
    nxt_k = tl.load(kept + slots + 1, mask=slots + 1 < width, other=big)
    tl.device_assert((slots >= width) | (clean <= nxt_k), "kept set not sorted")
    pos_c = rank + _below(kept, width, ckey, LOG_I)
    pos_k = slots + _below(cs, nok, clean, LOG_C)
    tl.store(out + pos_k, buf, mask=(slots < width) & (pos_k < width))
    tl.store(out + pos_c, ckey, mask=ok & (pos_c < width))
    tl.debug_barrier()
    merged = tl.load(out + slots, mask=slots < width, other=big)
    if DUMP:
        merged = tl.where((tl.zeros((ITOPK,), tl.int32) + nbad) > 0, buf, merged)
    tl.device_assert((slots >= width) | (merged != -1), "merge hole")
    return merged


@triton.jit
def _beam(q_ptr, x_ptr, links_ptr, entries_ptr, out_ptr, work_ptr, scratch_ptr, table_ptr, d, width, max_iters,
          count, kr, stopf, pat, depth, tau, beta, eps, n, dbg_ptr, pbound,
          ITOPK: tl.constexpr, DEG: tl.constexpr, K: tl.constexpr, METRIC: tl.constexpr, DCH: tl.constexpr,
          DECAY: tl.constexpr, HS: tl.constexpr, LOG_I: tl.constexpr, CH: tl.constexpr, LOG_C: tl.constexpr,
          DUMP: tl.constexpr, STATS: tl.constexpr):
    qi = tl.program_id(0)
    dbg = dbg_ptr + qi.to(tl.int64) * (4 * CH + 16)
    kept = scratch_ptr + qi.to(tl.int64) * (2 * ITOPK + 2 * CH)   # this query's merge buffers
    cs = kept + 2 * ITOPK
    aux = cs + CH                                                 # and a chunk's own exchange
    tab = table_ptr + qi.to(tl.int64) * HS                        # and its table of computed vectors
    tl.store(tab + tl.arange(0, HS), tl.full((HS,), -1, tl.int32))
    tl.debug_barrier()
    limit = HS // 4 * 3                                           # cleared beyond three quarters full
    slots = tl.arange(0, ITOPK)
    lanes = tl.arange(0, CH)
    active = slots < width
    flag = tl.full((), 0x80000000, tl.int64)
    big = tl.full((), 0x7FFFFFFFFFFFFFFF, tl.int64)
    small = tl.full((), -0x7FFFFFFFFFFFFFFF - 1, tl.int64)
    buf = tl.full((ITOPK,), 0x7FFFFFFFFFFFFFFF, tl.int64)
    ndist = tl.full((), 0, tl.int32)
    seen = tl.full((), 0, tl.int32)
    for e0 in range(0, count, CH):                   # the entries, CH at a time, the nearest width kept (Metal's)
        cand = tl.load(entries_ptr + e0 + lanes, mask=e0 + lanes < count, other=-1)
        if seen + CH > limit:
            _refill(tab, buf, big, kept, aux, dbg, pbound, width, HS, ITOPK, CH, DUMP, STATS)
            seen = width
        valid = _fresh(tab, cand, cand >= 0, aux, dbg, pbound, HS, CH, DUMP, STATS)
        seen += tl.sum(valid.to(tl.int32), axis=0)
        dc = _dist(q_ptr, x_ptr, qi, cand, valid, d, METRIC, DCH)
        ndist += tl.sum(valid.to(tl.int32), axis=0)
        ckey = tl.where(valid, _key(dc, cand), big)
        worst = tl.max(tl.where(active, tl.where(buf != big, buf & ~flag, big), small), axis=0)
        ckey = tl.where(ckey < worst, ckey, big)
        if tl.min(ckey, axis=0) < big:
            buf = _merge(buf, ckey, kept, cs, aux, width, slots, lanes, big, flag, ITOPK, CH, LOG_I, LOG_C, dbg, DUMP)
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
        tl.device_assert((parent >= 0) & (parent < n), "expanded node out of range")
        buf = tl.where((buf == m) & (~halt), buf | flag, buf)
        progress = halt & False
        util = tl.full((), 0.0, tl.float32)
        for g0 in tl.static_range(0, DEG, CH):       # the parent's links, CH at a time, each chunk merged (Metal's)
            cand = tl.load(links_ptr + parent.to(tl.int64) * DEG + g0 + lanes)
            cand = tl.where(halt, -1, cand)                          # halted: nothing expanded
            if seen + CH > limit:
                _refill(tab, buf, big, kept, aux, dbg, pbound, width, HS, ITOPK, CH, DUMP, STATS)
                seen = width
            tl.device_assert((cand < 0) | (cand < n), "link out of range")
            valid = _fresh(tab, cand, cand >= 0, aux, dbg, pbound, HS, CH, DUMP, STATS)             # computed before, or repeated: dropped
            seen += tl.sum(valid.to(tl.int32), axis=0)
            dc = _dist(q_ptr, x_ptr, qi, cand, valid, d, METRIC, DCH)
            ndist += tl.sum(valid.to(tl.int32), axis=0)
            ckey = tl.where(valid, _key(dc, cand), big)
            clean = tl.where(buf != big, buf & ~flag, big)
            worst = tl.max(tl.where(active, clean, small), axis=0)
            ckey = tl.where(ckey < worst, ckey, big)
            # Terminus's progress against the kept set as it stands (Metal's): a node entering the max(depth, K)
            # nearest (a step), or the decaying weights of the ranks nodes enter at, in the order of the links
            if DECAY:
                ok = ckey < big
                tl.store(kept + slots, clean)
                tl.debug_barrier()
                earlier = tl.zeros((CH,), tl.int32)               # lanes before it whose key is below its own
                tl.store(aux + lanes, ckey)
                tl.debug_barrier()
                for jj in range(CH):
                    vj = tl.load(aux + jj)
                    earlier += ((vj < ckey) & (vj < big) & (jj < lanes)).to(tl.int32)
                tl.debug_barrier()
                r = _below(kept, width, ckey, LOG_I) + earlier
                tl.debug_barrier()
                rf = r.to(tl.float32)
                w = tl.where(rf > 0.0, tl.exp(-tl.exp(beta * tl.log(tl.maximum(rf, 1e-30) / tau))), 1.0)
                util += tl.sum(tl.where(ok & (r < width), w, 0.0), axis=0)
            else:
                cmin = tl.min(ckey, axis=0)
                rank = tl.sum((clean < cmin).to(tl.int32), axis=0)
                progress = progress | ((cmin < big) & (rank < tl.minimum(tl.maximum(depth, K), width)))
            if tl.min(ckey, axis=0) < big:
                buf = _merge(buf, ckey, kept, cs, aux, width, slots, lanes, big, flag, ITOPK, CH, LOG_I, LOG_C, dbg, DUMP)
        if DECAY:
            progress = util > eps
        stalled = tl.where(halt, stalled, tl.where(progress, 0, stalled + 1))
        hops += tl.where(halt, 0, 1)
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
    if STATS:                                 # steps, expansions, whether every kept candidate was expanded
        tl.store(dbg + 4 * CH + 4, it.to(tl.int64))
        tl.store(dbg + 4 * CH + 6, hops.to(tl.int64))
        tl.store(dbg + 4 * CH + 7, tl.sum(unexp.to(tl.int32), axis=0).to(tl.int64))


def blocks(width: int) -> int:
    """The kept set's size in the kernel: ``width`` rounded up to a power of two, 16 at least."""
    return max(16, triton.next_power_of_2(int(width)))


def table_slots(width: int, chunk: int) -> int:
    """Slots in a query's table of computed vectors: as many as Metal's device-memory form takes
    (siann.graph_metal.hs_wide), and enough that three quarters hold the kept set and a ``chunk`` of links."""
    from .graph_metal import hs_wide
    w = blocks(width)
    h = hs_wide(max(32, w))
    while h // 4 * 3 < w + chunk:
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
        ch = min(LANES, deg)
        hs = table_slots(width, ch)
        chunk = max(1, min(nq, SCRATCH_BYTES // (8 * (2 * w + 2 * ch) + 4 * hs)))
        scratch = torch.empty(chunk * (2 * w + 2 * ch), dtype=torch.int64, device=x.device)
        table = torch.empty(chunk * hs, dtype=torch.int32, device=x.device)
        env = __import__('os').environ
        dump, stats = bool(env.get('SIANN_TRITON_DUMP')), bool(env.get('SIANN_TRITON_STATS'))
        dbg = torch.zeros(chunk * (4 * ch + 16) if dump or stats else 1, dtype=torch.int64, device=x.device)
        pbound = int(env.get('SIANN_TRITON_PROBE_BOUND', hs + ch))
        iters = int(env.get('SIANN_TRITON_MAX_ITERS', 10 * w))
        for a in range(0, nq, chunk):
            b = min(nq, a + chunk)
            _beam[(b - a,)](qt[a:b], x, links, ent, out[a:b], done[a:b], scratch, table, d, width, iters,
                            width if count is None else count, max(k, GRAPH_STOP_K),
                            0.0 if factor is None else float(factor), int(patience), int(depth), float(tau),
                            float(beta), float(eps), int(x.shape[0]), dbg, pbound, ITOPK=w, DEG=deg, K=k, METRIC=METRIC_CODES[metric], DCH=DCH,
                            DECAY=weights is not None, HS=hs, LOG_I=w.bit_length() - 1, CH=ch,
                            LOG_C=ch.bit_length() - 1, DUMP=dump, STATS=stats,
                            num_warps=WARPS)
    found = out.cpu().numpy().astype(np.int64)             # synchronizes: a call's time is its GPU work's
    if nq and stats:                                       # per search: the extremes over its queries
        st = dbg.cpu().numpy().reshape(-1, 4 * ch + 16)[:nq, 4 * ch:]
        worst = int(np.argmax(st[:, 4]))
        print(f"STATS width {width}, {nq} queries (step cap {iters}, probe bound {pbound}): steps max {st[:, 4].max()} "
              f"(query {worst}), median {int(np.median(st[:, 4]))}; at the cap {int((st[:, 4] >= iters).sum())}; "
              f"refills max {st[:, 5].max()}; probes max {st[:, 0].max()}, rounds max {st[:, 1].max()}, longest probe "
              f"{st[:, 2].max()}, overruns {int(st[:, 3].sum())}; query {worst}: expansions {st[worst, 6]}, unexpanded "
              f"left {st[worst, 7]}", flush=True)
    if nq and dump:                                        # the first program's chunk that came out of order
        rows = dbg.cpu().numpy().reshape(-1, 4 * ch + 16)[:, :4 * ch].reshape(-1, 4, ch)
        probe = np.flatnonzero(rows[:, 3, 0] >= 1_000_000)
        if len(probe):
            r = rows[probe[0]]
            print(f"PROBE DUMP width {width}: program {probe[0]} of {len(probe)} with a probe past its bound", flush=True)
            for name, row in (("cand", r[0]), ("h", r[1]), ("at", r[2]), ("pending", r[3] - 1_000_000)):
                print(f"  {name:8}: " + " ".join(str(v) for v in row), flush=True)
        hit = np.setdiff1d(np.flatnonzero(rows[:, 1].any(axis=1) | rows[:, 0].any(axis=1)), probe)
        if len(hit):
            r = rows[hit[0]]
            print(f"DUMP width {width}: program {hit[0]} of {len(hit)} with a chunk out of order; nok {r[3, 0]}", flush=True)
            for name, row in (("keys", r[0]), ("ranks", r[1]), ("read back", r[2])):
                print(f"  {name:9}: " + " ".join(f"{v:x}" if name != "ranks" else str(v) for v in row), flush=True)
    return (found, done.cpu().numpy().astype(np.int64)) if work else found
