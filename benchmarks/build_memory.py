"""Where an index's memory goes while it is built, by phase (macOS only: it reads the process's footprint through
libSystem).

    uv run --group bench python build_memory.py --data gauss --kind ivf --device cpu
    uv run --group bench python build_memory.py --data sift --kind graph --device auto --builder siann --brief
    uv run --group bench python build_memory.py --data sift --kind graph --device auto --builder siann --brief --cache-cap 8

Samples every 50 ms: the process's physical footprint (what it costs the machine; resident size overstates it),
malloc's bytes in use (siann's Rust engine allocates through the same malloc), Python's traced allocations
(tracemalloc, which NumPy reports to; in use minus traced is memory outside Python's view: the engine's), and MLX's
active and cached GPU memory. Index methods are wrapped to mark each phase; each phase's peak and what stays after
the build are reported. ``--cache-cap`` sets MLX's cache limit (GiB) before the build, in place of siann's own: 8 is siann's
cap before 2.1.0 on a 64 GB Mac, twice the GPU budget. ``--brief``: one line, with
the build's time and peaks and search speed in batches of 1,000 and 10,000. Each run in a fresh process.
"""
import argparse
import ctypes
import gc
import itertools
import os
import threading
import time
import tracemalloc
from pathlib import Path

import numpy as np

GiB = 2 ** 30
libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


class MallocStats(ctypes.Structure):
    _fields_ = [("blocks_in_use", ctypes.c_uint), ("size_in_use", ctypes.c_size_t),
                ("max_size_in_use", ctypes.c_size_t), ("size_allocated", ctypes.c_size_t)]


libc.malloc_zone_statistics.argtypes = [ctypes.c_void_p, ctypes.POINTER(MallocStats)]
libc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]


def sample() -> dict:
    s = MallocStats()
    libc.malloc_zone_statistics(None, ctypes.byref(s))             # all zones
    buf = (ctypes.c_uint64 * 64)()
    libc.proc_pid_rusage(os.getpid(), 2, buf)                     # RUSAGE_INFO_V2: 16-byte uuid, then u64 fields
    resident, footprint = buf[2 + 6], buf[2 + 7]                  # ri_resident_size, ri_phys_footprint
    traced = tracemalloc.get_traced_memory()[0]
    try:
        import mlx.core as mx
        gpu = {"mlx_active": mx.get_active_memory() / GiB, "mlx_cache": mx.get_cache_memory() / GiB}
    except (ImportError, AttributeError):                        # no MLX, or an older API
        gpu = {"mlx_active": 0.0, "mlx_cache": 0.0}
    return {**gpu, "resident": resident / GiB, "footprint": footprint / GiB, "malloc_in_use": s.size_in_use / GiB,
            "malloc_held": s.size_allocated / GiB, "python_traced": traced / GiB,
            "untraced_in_use": (s.size_in_use - traced) / GiB}


class Recorder:
    def __init__(self):
        self.samples, self.events, self.stop = [], [], False
        self.t0 = time.perf_counter()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.stop:
            self.samples.append((time.perf_counter() - self.t0, sample()))
            time.sleep(0.05)

    def mark(self, what):
        self.events.append((time.perf_counter() - self.t0, what, sample()))


def wrap(rec, cls, name):
    f = getattr(cls, name)

    def wrapped(*a, **kw):
        rec.mark(f"start {name}")
        try:
            return f(*a, **kw)
        finally:
            rec.mark(f"end {name}")
    setattr(cls, name, wrapped)


def load(data, n):
    if data == "gauss":
        return np.random.default_rng(0).standard_normal((n or 400_000, 256), dtype=np.float32)
    import h5py
    files = {"sift": "sift-128-euclidean.hdf5", "glove": "glove-100-angular.hdf5", "dbpedia": "dbpedia-openai-1000k-angular.hdf5"}
    with h5py.File(Path(__file__).resolve().parents[1] / "data" / files[data], "r") as f:
        x = f["train"][:] if n is None else f["train"][:n]
    return np.ascontiguousarray(x, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="gauss")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--kind", default="ivf")
    p.add_argument("--metric", default="l2")
    p.add_argument("--device", default="cpu")
    p.add_argument("--cache-cap", type=float, default=None, help="GiB: MLX's cache limit set before the build")
    p.add_argument("--builder", default="auto", help="graph_builder=")
    p.add_argument("--untuned", action="store_true", help="siann's defaults, without tune=True")
    p.add_argument("--brief", action="store_true", help="one line: build seconds, peaks, search speed")
    a = p.parse_args()
    tracemalloc.start(8)
    x = load(a.data, a.n)
    import siann
    from siann import _graph_build, _index, _ivf, ivf_build
    if a.cache_cap is not None:                     # after siann's own cap (once per process), which it replaces
        from siann import _memory

        import mlx.core as mx
        _memory.cap_mlx_cache()
        mx.set_cache_limit(int(a.cache_cap * GiB))
    rec = Recorder()
    rec.mark("vectors loaded")
    for name in ("_setup", "_build_ivf", "_calibrate", "_build_graph", "_calibrate_graph", "_route",
                 "_finish_plan"):
        if hasattr(_index.Index, name):
            wrap(rec, _index.Index, name)
    for mod, name in ((ivf_build, "build_lists"), (_ivf, "measure_routes"), (_graph_build, "build_links")):
        f = getattr(mod, name)

        def make(f=f, name=name):
            def wrapped(*args, **kw):
                rec.mark(f"start {name}")
                try:
                    return f(*args, **kw)
                finally:
                    rec.mark(f"end {name}")
            return wrapped
        setattr(mod, name, make())
    start = time.perf_counter()
    index = siann.Index(x, a.metric, recall=0.95, kind=a.kind, device=a.device, tune=not a.untuned,
                        **({"graph_builder": a.builder} if a.kind == "graph" else {}))
    seconds = time.perf_counter() - start
    rec.mark("built")
    gc.collect()
    rec.mark("after gc")
    q = x[-10000:]
    index.search(q[:1000], 10)
    t = time.perf_counter()
    for i in range(0, 10000, 1000):
        index.search(q[i:i + 1000], 10)
    qps = 10000 / (time.perf_counter() - t)
    index.search(q, 10)
    t = time.perf_counter()
    for _ in range(3):
        index.search(q, 10)
    qps10k = 30000 / (time.perf_counter() - t)
    index.search(x[:1], 10)
    gc.collect()
    rec.mark("after searches")
    if a.brief:
        rec.stop = True
        peak = {k: round(max(s[k] for _, s in rec.samples), 2) for k in ("footprint", "mlx_active", "mlx_cache")}
        print(f"cap {a.cache_cap}: built in {seconds:.1f} s; peak {peak}; batches of 1,000: {qps:,.0f} q/s; 10,000: {qps10k:,.0f} q/s; "
              f"route at 1,000: {index._routes.get('table', [[None, ['?']]])[-3:]}")
        return
    snap = tracemalloc.take_snapshot()
    rec.stop = True
    time.sleep(0.1)

    vec = x.nbytes / GiB
    print(f"{a.data} n={len(x):,} d={x.shape[1]} {a.kind} {a.metric} device={a.device}: vectors {vec:.2f} GiB, "
          f"built in {seconds:.1f} s\n")
    keys = ("footprint", "malloc_in_use", "python_traced", "untraced_in_use", "mlx_active", "mlx_cache")
    print(f"{'event':34s}" + "".join(f"{k:>16s}" for k in keys))
    for t, what, s in rec.events:
        print(f"{what:34s}" + "".join(f"{s[k]:16.2f}" for k in keys))
    # the peak of each field between consecutive marks, labelled by the phase that was running
    print("\npeaks while each phase ran (GiB):")
    marks = rec.events
    for (t1, w1, _), (t2, _, _) in itertools.pairwise(marks):
        inside = [s for t, s in rec.samples if t1 <= t <= t2]
        if inside and w1.startswith("start"):
            print(f"  {w1[6:]:28s} {t2 - t1:6.1f} s  " + "  ".join(f"{k} {max(s[k] for s in inside):.2f}" for k in keys))
    print("\npeak over the whole build:", {k: round(max(s[k] for _, s in rec.samples), 2) for k in keys})
    print("\nPython allocations alive after the searches (top 10 sites):")
    for st in snap.statistics("lineno")[:10]:
        print(f"  {st.size / GiB:6.3f} GiB  {st.count:7d} blocks  {st.traceback[0]}")


if __name__ == "__main__":
    main()
