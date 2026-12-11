"""The CPU's fixed choices that ``index.tune()`` times on this machine: the threads and pieces a single query
split over threads takes (the IVF's "cpu-split"; siann::ivf::SPLIT and SPLIT_TASKS by default) and the batch size
from which exact search goes through the BLAS (siann::products::BLAS_FROM). Each default was chosen across two
machines, and each machine's best differs (benchmarks/cpu_constants.py): 8 threads on 4 Linux ARM CPUs, 4 on an
M3 Max; the BLAS from 16-24 queries on the M3 Max, about 24 on GitHub's x86-64 runner, from one on its ARM one. Timed
interleaved (siann._timing), on the index's own queries; a default is kept unless another is MARGIN faster
(siann::routes)."""
from __future__ import annotations

import numpy as np

ROUNDS = 5               # rounds every candidate is timed in, interleaved
SPLIT_CALLS = 40         # single queries each split candidate searches in a round (distinct ones)
BLAS_BATCHES = (1, 2, 4, 6, 8, 12, 16, 24, 32)       # batch sizes exact search's two kernels are timed at
BLAS_SECONDS = 0.02      # seconds each kernel is timed for at each batch size in a round (at least one call)
NEVER = 1 << 30          # a switch point no batch reaches: the kernel at every size


def split_candidates(default: tuple[int, int]) -> list[tuple[int, int]]:
    """(threads, pieces) to time: the default first; 4 and 8 threads, and as many as siann's own (one per core,
    or per performance core on macOS: siann._threads), none more, each in as many pieces as threads and in four
    times as many. More threads than siann's own put some on efficiency cores, where they slowed other searches
    for the rest of the process (benchmarks/threads_efficiency_cores.py)."""
    from ._cpu import cpu_threads
    most = cpu_threads()
    threads = sorted({t for t in (4, 8, most) if t <= most})
    out = [default] + [(t, p) for t in threads for p in (t, 4 * t)]
    return list(dict.fromkeys(out))


def measure_split(core, q: np.ndarray, k: int, nprobe: int) -> tuple[tuple[int, int], dict]:
    """The (threads, pieces) single queries on the IVF's "cpu-split" path take on this machine, and each
    candidate's rate (queries per second); ``core`` is the IVF's (siann._cpu.Core, its IVF set)."""
    from ._timing import block, fastest, interleaved
    default = core.cpu_choices()[0]
    cands = split_candidates(default)
    names = {f"{t}/{p}": (t, p) for t, p in cands}
    q = np.ascontiguousarray(q, dtype=np.float32)
    calls = min(SPLIT_CALLS, len(q))

    def run(name, r):
        core.set_cpu_choices(split=names[name])
        start = (r * calls) % max(1, len(q) - calls + 1)
        return block(lambda i: core.rows(q[start + i:start + i + 1], k, "cpu-split", nprobe, "auto"),
                     1, calls, 0.0, calls)

    try:
        timed = interleaved([list(names)], run, ROUNDS,
                            warm=lambda name: (core.set_cpu_choices(split=names[name]),
                                               core.rows(q[:1], k, "cpu-split", nprobe, "auto")))
        best = fastest(timed, f"{default[0]}/{default[1]}")
    finally:
        core.set_cpu_choices(split=default)
    return names[best], {n: t.rate for n, t in timed.items()}


def measure_blas_from(core, q: np.ndarray, k: int) -> tuple[int, dict]:
    """The batch size from which exact search goes through the BLAS on this machine, and each kernel's rate
    (queries per second) at each batch size; ``core`` is the index's (siann._cpu.Core). The BLAS is taken from the
    default switch point up unless the kernel is MARGIN faster there, and below it only where the BLAS is MARGIN
    faster (siann::routes::crossover_with_margin)."""
    from ._ivf import crossover_with_margin
    from ._timing import block, interleaved
    default = core.cpu_choices()[1]
    q = np.ascontiguousarray(q, dtype=np.float32)
    batches = [b for b in BLAS_BATCHES if b <= len(q)]
    kernel: dict[int, float] = {}
    blas: dict[int, float] = {}
    try:
        for b in batches:
            cuts = {"kernel": NEVER, "blas": 1}

            def run(name, r, b=b, cuts=cuts):
                core.set_cpu_choices(blas_from=cuts[name])
                calls = max(1, len(q) // b)
                return block(lambda i: core.rows(q[((r + i) % calls) * b:((r + i) % calls + 1) * b], k,
                                                 "cpu-exact"),
                             b, 1, BLAS_SECONDS, calls)

            timed = interleaved([list(cuts)], run, ROUNDS,
                                warm=lambda name, b=b, cuts=cuts: (core.set_cpu_choices(blas_from=cuts[name]),
                                                                   core.rows(q[:b], k, "cpu-exact")))
            kernel[b], blas[b] = timed["kernel"].rate, timed["blas"].rate
    finally:
        core.set_cpu_choices(blas_from=default)
    if not batches:
        return default, {}
    chosen = crossover_with_margin(kernel, blas, default)
    return chosen, {"kernel": kernel, "blas": blas}
