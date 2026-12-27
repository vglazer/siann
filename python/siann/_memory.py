"""How much GPU memory siann lets itself use. On Apple silicon the GPU's memory is the machine's, so a search
that outgrows it swaps or stalls the system rather than failing. siann therefore splits GPU searches so that
each call's working memory stays within a budget, caps MLX's cache of freed buffers, and keeps an index whose
GPU copy would not fit on the CPU. Splitting a search never changes its results: each query's depends on it
alone. The budget depends on the machine, through the GPU's recommended working set (what Metal reports it
can use without paging) and, on NVIDIA, the memory free at each call; the results do not."""
from __future__ import annotations

import functools

GPU_BUDGET = 4 << 30      # a GPU call's working memory at most; larger calls are no faster (`gpu_chunks.py`)
BUDGET_SHARE = 4          # and at most a quarter of the working set, on smaller machines
FIT_SHARE = 2             # an index whose GPU copy exceeds half the working set stays on the CPU
FREE_SHARE = 2            # and at most half the memory free now, where the backend reports it (NVIDIA)


@functools.cache
def working_set(backend: str) -> int | None:
    """The GPU's recommended working set in bytes, as its backend reports it, or None where it does not."""
    from . import _backends
    return _backends.get(backend).working_set()


def budget(backend: str) -> int:
    """Bytes a GPU call may work in: GPU_BUDGET, or a quarter of the working set where that is smaller, or half the
    memory free now where that is smaller still (read at each call: a GPU another process shares gets smaller calls
    rather than an out-of-memory error; the T4 ran out in the quickstart while pytest's process held 11 of its 15
    GiB). The results do not depend on it."""
    from . import _backends
    ws = working_set(backend)
    cap = GPU_BUDGET if ws is None else min(GPU_BUDGET, ws // BUDGET_SHARE)
    free = _backends.get(backend).free()
    return cap if free is None else max(1, min(cap, free // FREE_SHARE))


def fits(nbytes: int, backend: str) -> bool:
    """Whether a GPU copy of nbytes leaves room to search it: at most half the working set."""
    ws = working_set(backend)
    return ws is None or nbytes <= ws // FIT_SHARE


@functools.cache
def cap_mlx_cache() -> None:
    """Caps MLX's cache of freed buffers (by default as large as the working set, so one large search can leave
    gigabytes held) at the budget, unless the program set a lower cap itself. Once per process. The budget is the
    least that holds one GPU call's buffers for the next: below it the GPU IVF's large batches ran 1.7 times slower
    (GloVe-100, batches of 10,000 at a 3 GiB cap), while at it every search kept its speed and a graph build peaked
    a third lower than at twice the budget (SIFT1M: 7.0 against 10.5 GiB; benchmarks/build_memory.py,
    build_memory_*.txt)."""
    import mlx.core as mx
    cap = budget("mlx")
    previous = mx.set_cache_limit(cap)
    if previous < cap:
        mx.set_cache_limit(previous)


def lend(x):
    """``x`` as siann's engine reads it in place rather than copying it (siann._cpu.Core): float32, C-contiguous,
    and read-only from here on, since the engine holds it for as long as the index lives and a change to it would
    change the index unseen. The caller's own array where it is float32 and C-contiguous already."""
    import numpy as np
    x = np.ascontiguousarray(x, dtype=np.float32)
    x.flags.writeable = False
    return x


def gb(nbytes: int) -> str:
    return f"{nbytes / (1 << 30):.1f} GB" if nbytes >= 1 << 30 else f"{nbytes / (1 << 20):,.0f} MB"
