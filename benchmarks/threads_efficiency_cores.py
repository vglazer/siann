"""Exact search through the BLAS before and after routing is measured in the same process, at siann's thread count
(on macOS, one thread per performance core: siann._threads) or another (RAYON_NUM_THREADS). On an Apple processor
with performance and efficiency cores, a thread per core let routing's long run of small searches leave some of
siann's threads on the efficiency cores, where Accelerate's multiplies ran slower for the rest of the process.
Random data (50,000 vectors of 64 dimensions, 500 queries); each kernel timed interleaved at 8 and 32 queries
(siann._cpu_choices.measure_blas_from).

    uv run python threads_efficiency_cores.py
    RAYON_NUM_THREADS=16 uv run python threads_efficiency_cores.py
"""
import siann
from siann import _threads
from siann._cpu_choices import measure_blas_from

import numpy as np
from provenance import siann_label

rng = np.random.default_rng(0)
xb = rng.standard_normal((50_000, 64), dtype=np.float32)
xq = rng.standard_normal((500, 64), dtype=np.float32)
exact = siann.Index(xb, "l2", kind="exact", device="cpu")
ivf = siann.Index(xb, "l2", recall=0.9, kind="ivf", device="cpu")
print(f"siann {siann_label()}; threads: {_threads.THREADS or 'rayon default (one per core or RAYON_NUM_THREADS)'}")


def show(when: str) -> None:
    _, r = measure_blas_from(exact._core(), xq, 10)
    print(f"{when}: queries per second, BLAS / siann's kernel: at 8 queries {r['blas'][8]:,.0f} / "
          f"{r['kernel'][8]:,.0f}, at 32 {r['blas'][32]:,.0f} / {r['kernel'][32]:,.0f}", flush=True)


show("fresh")
ivf.tune(xq)                                    # routing measured
show("after routing")
show("after routing, again")
