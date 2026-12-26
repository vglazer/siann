"""siann's CAGRA-graph search on Apple's GPU, through MLX or PyTorch's MPS backend: the beam search of
siann._metal.graph_search (one simdgroup per query, its best ``width`` candidates kept sorted in threadgroup
memory), the same design as siann.triton_graph's on NVIDIA GPUs, so that each finds the same neighbors at the
same width as siann's CPU graph search, up to near-ties."""
from __future__ import annotations

import functools

import numpy as np

from ._backends import to_torch
from ._metal import COMBINE, LANES, graph_search

METAL_TYPE = {"float32": "float", "float16": "half", "uint8": "uchar"}
MAX_WIDTH = 1024         # threadgroup memory: 18 bytes per kept candidate, double-buffered
THREADGROUP_BYTES = 32768  # the threadgroup memory a kernel may use on Apple's GPUs


# the table of computed indices: slots per kept candidate. Threadgroup memory per query sets how many queries
# share a GPU core: on SIFT1M on an M3 Max, 4 slots ran 1.05-1.33x faster than 2, and 1.2-1.7x faster than 16 at
# widths 64 and 128 in batches of 10,000 (0.92x at width 32) (benchmarks/metal_graph.py --slots)
HS_PER_SLOT = 4


def _room(w: int, d: int) -> int:
    """Threadgroup memory left for the table of computed indices beside the kept set (18 bytes per slot of the
    kept set's room ``w``), the 32 candidates being merged and the query (``d`` floats)."""
    return THREADGROUP_BYTES - 18 * w - 256 - 4 * d


def hs(w: int, d: int) -> int:
    """Slots in the kernel's table of computed indices (a power of two): HS_PER_SLOT per kept candidate, up to
    4,096 (2,048 above a width of 512), within the threadgroup memory the kept set and the query leave. A smaller
    table is cleared more often, so more distances are computed again; the neighbors found are the same."""
    cap = min(HS_PER_SLOT * w, 4096 if w <= 512 else 2048, max(_room(w, d), 0) // 4)
    return 1 << (cap.bit_length() - 1) if cap > 0 else 0


def min_hs(w: int) -> int:
    """The fewest slots the table needs at the kept set's room ``w``: cleared when three quarters full, it is
    refilled with the kept candidates, so three quarters of it must hold them and a step's 32 new ones (with
    fewer, it would be full after a refill and a lane could probe it forever)."""
    h = 32
    while h * 3 // 4 < w + 32:
        h *= 2
    return h


def max_width(d: int) -> int:
    """The widest search the kernel's threadgroup form can run at ``d`` dimensions: MAX_WIDTH, or the widest power
    of two whose kept set, query and table (at least ``min_hs`` slots) fit in threadgroup memory (1,024 up to 1,472
    dimensions, 512 up to 4,800; 0 where not even 32 fit). Wider searches take the device-memory form (``wide``)."""
    w = MAX_WIDTH
    while w >= 32 and hs(w, d) < min_hs(w):
        w //= 2
    return w if w >= 32 else 0


def wide(width: int, d: int) -> bool:
    """Whether a search ``width`` wide at ``d`` dimensions takes the kernel's device-memory form (its kept set and
    table do not fit in threadgroup memory beside the query)."""
    return wmax(width) > max_width(d)


def hs_wide(w: int) -> int:
    """Slots per query in the device-memory form's table: HS_PER_SLOT per kept candidate up to 4,096, and at least
    min_hs (a power of two)."""
    h = max(min_hs(w), min(HS_PER_SLOT * w, 4096))
    return 1 << (h - 1).bit_length()


def wmax(width: int) -> int:
    """The kept set's room in the kernel: ``width`` rounded up to a power of two, 32 at least."""
    return max(32, 1 << (int(width) - 1).bit_length())


def entries(n: int, width: int) -> np.ndarray:
    """``width`` entry vectors spread evenly through the base (fewer, each once, where n is smaller), -1 past
    them, as siann's CPU graph search starts."""
    from ._cpu import graph_entries
    return graph_entries(n, width, wmax(width))


def _check(width: int, k: int, degree: int, d: int) -> None:
    from ._graph import DEGREES
    if degree not in DEGREES:
        raise ValueError(f"siann's Metal graph search takes {', '.join(map(str, DEGREES))} links per vector, "
                         f"not {degree}")
    if not k <= width <= MAX_WIDTH:
        raise ValueError(f"the search width must be from k ({k}) to {MAX_WIDTH}, not {width}")


@functools.cache
def _mlx_kernel(metric: str, spread: bool, in_device: bool = False):
    from .mlx_kernels import mlx_kernel
    return mlx_kernel(graph_search("float", spread, in_device), COMBINE[metric] + LANES[metric],
                      f"_{metric}{'_spread' if spread else ''}{'_wide' if in_device else ''}")


def cuvs_entries(n: int, width: int, degree: int) -> np.ndarray:
    """cuVS's starting nodes for a search ``width`` wide (siann::graph::cuvs_entries), as int32: more than the
    width; the search starts from the nearest ``width`` of them."""
    from ._cpu import graph_cuvs_entries
    return graph_cuvs_entries(n, width, degree).astype(np.int32)


def rule_sizes(k: int, rules: tuple | None) -> tuple:
    """The kernel's sizes for the early-termination rules (``rules`` as siann's CPU core takes them: Adaptive Beam
    Search's factor on scores and Terminus's (depth, patience, weights), either None for off; None for none):
    KR, STOPB, PAT, DEPTH, TAUB, BETAB, EPSB (floats as their bits)."""
    from ._cpu import GRAPH_STOP_K as STOP_K

    def bits(v: float) -> int:
        return int(np.float32(v).view(np.uint32))
    factor, terminus = rules if rules is not None else (None, None)
    sizes = [max(k, STOP_K), 0 if factor is None else bits(factor), 0, 0, 0, 0, 0]
    if terminus is not None:
        depth, patience, weights = terminus
        sizes[2], sizes[3] = int(patience), int(depth)
        if weights is not None:
            sizes[4], sizes[5], sizes[6] = (bits(w) for w in weights)
    return tuple(sizes)


def mlx_search(x, links, ent, q: np.ndarray, k: int, width: int, metric: str, spread: bool = False,
               count: int | None = None, rules: tuple | None = None, work: bool = False):
    """Each query's k nearest rows of x (an MLX array: float32, float16 or uint8) found (int64, nearest first;
    -1 where fewer), ``width`` candidates wide over ``links`` (n x degree, int32; a degree of siann._graph.DEGREES)
    from ``ent``: its first ``count`` (``width`` by default; ``entries``), or more (``cuvs_entries``), the nearest
    ``width`` of them kept. ``rules``: the early-termination rules (``rule_sizes``), checked as siann's CPU search
    checks them. ``work``: also each query's expansions and distances computed, (nq, 2) int64.
    ``spread``: the kernel's slower form, for the benchmarks (siann._metal.graph_search)."""
    import mlx.core as mx

    from .mlx_kernels import sz
    nq, d = q.shape
    _check(width, k, links.shape[1], d)
    if nq == 0:
        empty = np.empty((0, k), dtype=np.int64)
        return (empty, np.empty((0, 2), dtype=np.int64)) if work else empty
    w = wmax(width)
    big = wide(width, d)
    h = hs_wide(w) if big else hs(w, d)
    shapes, dtypes = [(nq * k,), (nq * 2,)], [mx.int32, mx.uint32]
    if big:                                                       # the device-memory form's scratch buffers
        shapes += [(nq * 2 * w,), (nq * 2 * w,), (nq * 2 * w,), (nq * h,)]
        dtypes += [mx.float32, mx.int32, mx.uint8, mx.int32]
    out, done = _mlx_kernel(metric, spread, big)(inputs=[mx.array(np.ascontiguousarray(q, dtype=np.float32)), x, links,
                                                   ent, sz(nq, width, 10 * w, width if count is None else count,
                                                           *rule_sizes(k, rules))],
                                           template=[("D", d), ("K", k), ("WMAX", w), ("HS", h),
                                                     ("DEG", links.shape[1])],
                                           grid=(32 * nq, 1, 1), threadgroup=(32, 1, 1), output_shapes=shapes,
                                           output_dtypes=dtypes)[:2]
    mx.eval(out, done)
    found = np.asarray(out, dtype=np.int64).reshape(nq, k)
    return (found, np.asarray(done, dtype=np.int64).reshape(nq, 2)) if work else found


def torch_search(x, links, ent, q: np.ndarray, k: int, width: int, metric: str, x_type: str,
                 count: int | None = None, rules: tuple | None = None, work: bool = False):
    """As ``mlx_search``, through PyTorch's MPS backend (x a tensor stored as ``x_type``)."""
    import torch

    from . import torch_kernels as tk
    nq, d = q.shape
    _check(width, k, links.shape[1], d)
    if nq == 0:
        empty = np.empty((0, k), dtype=np.int64)
        return (empty, np.empty((0, 2), dtype=np.int64)) if work else empty
    w = wmax(width)
    big = wide(width, d)
    h = hs_wide(w) if big else hs(w, d)
    out = torch.empty(nq * k, dtype=torch.int32, device="mps")
    done = torch.empty(nq * 2, dtype=torch.int32, device="mps")
    scratch = []
    if big:                                                       # the device-memory form's scratch buffers
        scratch = [torch.empty(nq * 2 * w, dtype=t, device="mps") for t in (torch.float32, torch.int32, torch.uint8)]
        scratch.append(torch.empty(nq * h, dtype=torch.int32, device="mps"))
    lib = tk._lib(COMBINE[metric] + LANES[metric] + graph_search(METAL_TYPE[x_type], False, big)
                  .torch_source(), D=d, K=k, WMAX=w, HS=h, DEG=int(links.shape[1]))
    lib.graph_beam(to_torch(np.ascontiguousarray(q, dtype=np.float32), "mps"), x, links, ent,
                   tk.sz(nq, width, 10 * w, width if count is None else count, *rule_sizes(k, rules)), out, done,
                   *scratch, threads=[32 * nq], group_size=[32])
    found = out.cpu().numpy().astype(np.int64).reshape(nq, k)
    return (found, done.cpu().numpy().astype(np.int64).reshape(nq, 2)) if work else found
