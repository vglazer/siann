"""siann's threads on processors with performance and efficiency cores: on macOS, one per performance core,
unless RAYON_NUM_THREADS says otherwise (rayon's default is one per core). Accelerate multiplies on each core
cluster's own matrix unit, and threads on the efficiency cores are slower: on an Apple M3 Max (12 performance
cores, 4 efficiency) with one thread per core, exact search through Accelerate ran about 30% slower at 8 queries
once threads had moved there, and siann's own kernel at times 20% slower; with one per performance core neither
slows (benchmarks/threads_efficiency_cores.py, threads_efficiency_cores.txt). This sets siann's own threads
alone: other Rust libraries in the process have their own."""
from __future__ import annotations

import os
import sys


def performance_cores() -> int | None:
    """The performance cores of an Apple processor with cores of two kinds (macOS's hw.perflevel0.physicalcpu,
    where hw.perflevel1 exists); None elsewhere, or where macOS does not say."""
    if sys.platform != "darwin":
        return None
    import ctypes

    libc = ctypes.CDLL(None)

    def read(name: str) -> int | None:
        value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        if libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0)):
            return None
        return value.value

    if read("hw.perflevel1.physicalcpu") is None:
        return None
    return read("hw.perflevel0.physicalcpu")


def configure() -> int | None:
    """Sizes siann's threads to the performance cores where there are cores of two kinds and RAYON_NUM_THREADS
    is not set; before any search. Returns the threads set, or None where siann left rayon's default."""
    if os.environ.get("RAYON_NUM_THREADS"):
        return None
    n = performance_cores()
    if not n or n >= (os.cpu_count() or n):
        return None
    from ._cpu import set_threads
    return n if set_threads(n) else None


THREADS = configure()
