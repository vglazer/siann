"""siann's threads on processors with performance and efficiency cores. Its Rust code runs on rayon's threads, one
per core by default. On an Apple M3 Max (12 performance cores, 4 efficiency), after a long run of small searches
(routing's measurement), some of those threads ran on the efficiency cores: exact search through Accelerate (which
multiplies on each core cluster's own matrix unit) ran about 30% slower at 8 queries for the rest of the process,
and siann's own kernel at times 20% slower; with one thread per performance core neither slowed
(benchmarks/threads_efficiency_cores.py, threads_efficiency_cores.txt). So on
macOS siann takes one thread per performance core, unless RAYON_NUM_THREADS says otherwise. This sets siann's own
threads alone: other Rust libraries in the process have their own."""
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
