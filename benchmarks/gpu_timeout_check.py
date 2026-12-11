"""Where a macOS GPU timeout is raised: run by hand on GitHub's macOS runner (.github/workflows/gpu_timeout.yml),
whose GPU macOS stops after a few seconds. A graph's GPU search is run in small calls (the reference), then in one
long call, then each of the steps that could raise the timeout is taken alone: mx.synchronize(), a tiny search.
Which step raises, and whether the long call's results match the reference, says whether the error belongs to
the call that raised it or to an earlier one.

    uv run python benchmarks/gpu_timeout_check.py
"""
import time

import siann
from siann import graph_metal

import mlx.core as mx
import numpy as np

rng = np.random.default_rng(0)
xb = rng.standard_normal((100_000, 128), dtype=np.float32)
xq = rng.standard_normal((40_000, 128), dtype=np.float32)
index = siann.Index(xb, "l2", recall=0.95, kind="graph", require_recall=False, calibration_queries=xq[:500])
g = index._ivf.graph
dev = g._on_device()
WIDTH = 1024
ent = mx.array(graph_metal.entries(len(xb), WIDTH))
small = mx.array(graph_metal.entries(len(xb), 64))


def step(name, f):
    t = time.perf_counter()
    try:
        r = f()
        print(f"  {name}: ok, {time.perf_counter() - t:.2f} s", flush=True)
        return r
    except RuntimeError as e:
        print(f"  {name}: RAISED after {time.perf_counter() - t:.2f} s: {str(e)[:110]}", flush=True)
        return None


def search(q, e=ent, w=WIDTH):
    return graph_metal.mlx_search(dev["x"], dev["links"], e, np.ascontiguousarray(q), 10, w, "l2")


tiny = xq[:100]
for n, then_sync in ((10_000, True), (10_000, False), (40_000, True), (40_000, False)):
    print(f"{n:,} queries at width {WIDTH}; then {'synchronize, then ' if then_sync else ''}a tiny search",
          flush=True)
    ref = step("reference, calls of 200", lambda n=n: np.concatenate([search(xq[a:a + 200])
                                                                         for a in range(0, n, 200)]))
    step("synchronize", mx.synchronize)
    got = step("one long call", lambda n=n: search(xq[:n]))
    if then_sync:
        step("synchronize", mx.synchronize)
    step("tiny search (100 queries, width 64)", lambda: search(tiny, small, 64))
    step("tiny search again", lambda: search(tiny, small, 64))
    if ref is not None and got is not None:
        print(f"  long call's rows differing from the reference: {int((got != ref).any(axis=1).sum()):,} of {n:,}",
              flush=True)
