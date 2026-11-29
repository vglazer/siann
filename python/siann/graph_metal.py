"""siann's CAGRA-graph search on Apple's GPU, through MLX or PyTorch's MPS backend: the beam search of
siann._metal.graph_search (one simdgroup per query, its best ``width`` candidates kept sorted in threadgroup
memory), the same design as siann.triton_graph's on NVIDIA GPUs, so that each finds the same neighbors at the
same width as siann's CPU graph search, up to near-ties."""
from __future__ import annotations

import functools

import numpy as np

from ._metal import COMBINE, LANES, graph_search

METAL_TYPE = {"float32": "float", "float16": "half", "uint8": "uchar"}
MAX_WIDTH = 1024         # threadgroup memory: 18 bytes per kept candidate, double-buffered


# the table of computed indices: slots per kept candidate. Threadgroup memory per query sets how many queries
# share a GPU core: on SIFT1M on an M3 Max, 4 slots ran 1.05-1.33x faster than 2, and 1.2-1.7x faster than 16 at
# widths 64 and 128 in batches of 10,000 (0.92x at width 32) (benchmarks/metal_graph.py --slots)
HS_PER_SLOT = 4


def hs(w: int) -> int:
    """Slots in the kernel's table of computed indices: HS_PER_SLOT per kept candidate, within what threadgroup
    memory leaves beside the kept set."""
    return min(HS_PER_SLOT * w, 4096 if w <= 512 else 2048)


def wmax(width: int) -> int:
    """The kept set's room in the kernel: ``width`` rounded up to a power of two, 32 at least."""
    return max(32, 1 << (int(width) - 1).bit_length())


def entries(n: int, width: int) -> np.ndarray:
    """``width`` entry vectors spread evenly through the base (fewer, each once, where n is smaller), -1 past
    them, as siann's CPU graph search starts."""
    e = np.full(wmax(width), -1, dtype=np.int32)
    spread = np.unique(np.linspace(0, n - 1, min(width, n)).astype(np.int32))
    e[:len(spread)] = spread
    return e


def _check(width: int, k: int, degree: int) -> None:
    if degree != 32:
        raise ValueError(f"siann's Metal graph search takes 32 links per vector, not {degree}")
    if not k <= width <= MAX_WIDTH:
        raise ValueError(f"the search width must be from k ({k}) to {MAX_WIDTH}, not {width}")


@functools.cache
def _mlx_kernel(metric: str, spread: bool):
    from .knn_kernels import mlx_kernel
    return mlx_kernel(graph_search("float", spread), COMBINE[metric] + LANES[metric],
                      f"_{metric}{'_spread' if spread else ''}")


def mlx_search(x, links, ent, q: np.ndarray, k: int, width: int, metric: str, spread: bool = False) -> np.ndarray:
    """Each query's k nearest rows of x (an MLX array: float32, float16 or uint8) found (int64, nearest first;
    -1 where fewer), ``width`` candidates wide over ``links`` (n x 32, int32) from ``ent`` (``entries``).
    ``spread``: the kernel's slower form, for the benchmarks (siann._metal.graph_search)."""
    import mlx.core as mx

    from .knn_kernels import sz
    _check(width, k, links.shape[1])
    nq, d = q.shape
    if nq == 0:
        return np.empty((0, k), dtype=np.int64)
    w = wmax(width)
    out = _mlx_kernel(metric, spread)(inputs=[mx.array(np.ascontiguousarray(q, dtype=np.float32)), x, links, ent,
                                      sz(nq, width, 10 * w)],
                              template=[("D", d), ("K", k), ("WMAX", w), ("HS", hs(w))], grid=(32 * nq, 1, 1),
                              threadgroup=(32, 1, 1), output_shapes=[(nq * k,)], output_dtypes=[mx.int32])[0]
    mx.eval(out)
    return np.asarray(out, dtype=np.int64).reshape(nq, k)


def torch_search(x, links, ent, q: np.ndarray, k: int, width: int, metric: str, x_type: str) -> np.ndarray:
    """As ``mlx_search``, through PyTorch's MPS backend (x a tensor stored as ``x_type``)."""
    import torch

    from . import torch_kernels as tk
    _check(width, k, links.shape[1])
    nq, d = q.shape
    if nq == 0:
        return np.empty((0, k), dtype=np.int64)
    w = wmax(width)
    out = torch.empty(nq * k, dtype=torch.int32, device="mps")
    lib = tk._lib(COMBINE[metric] + LANES[metric] + graph_search(METAL_TYPE[x_type]).torch_source(), D=d, K=k, WMAX=w,
                 HS=hs(w))
    lib.graph_beam(torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32)).to("mps"), x, links, ent,
                   tk.sz(nq, width, 10 * w), out, threads=[32 * nq], group_size=[32])
    return out.cpu().numpy().astype(np.int64).reshape(nq, k)
