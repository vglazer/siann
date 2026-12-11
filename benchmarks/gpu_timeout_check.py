"""A real GPU timeout on macOS, and siann's retry (siann._pace): run by hand on GitHub's macOS runner
(.github/workflows/gpu_timeout.yml), whose GPU macOS stops after a few seconds. A graph's GPU search is run once
in calls sized as usual (the reference), then with the sizing defeated, so that one call takes every query, larger
each round until macOS stops it. The check passes when a call timed out, the retry finished the search with the
reference's results, and the GPU searched correctly afterwards.

    uv run python benchmarks/gpu_timeout_check.py
"""
import sys
import time

import siann
from siann import _pace

import numpy as np

rng = np.random.default_rng(0)
xb = rng.standard_normal((100_000, 128), dtype=np.float32)
xq = rng.standard_normal((400_000, 128), dtype=np.float32)
index = siann.Index(xb, "l2", recall=0.95, kind="graph", require_recall=False, calibration_queries=xq[:500])
g = index._ivf.graph
print(f"GPU {g.gpu}; graph built", flush=True)
if g.gpu != "mlx":
    sys.exit("no MLX GPU on this runner")
WIDTH = 1024

caps = []
real_cap = _pace.cap


def counted(kind, n):
    caps.append(n)
    print(f"  timed out on a call of {n:,} queries: retried in calls of at most {max(1, n // 2):,}", flush=True)
    real_cap(kind, n)


_pace.cap = counted
for n in (2_000, 10_000, 40_000, 400_000):
    q = np.ascontiguousarray(xq[:n])
    t = time.perf_counter()
    ref = g._search_siann(q, 10, WIDTH)                       # sized as usual
    print(f"{n:,} queries at width {WIDTH}, sized: {time.perf_counter() - t:.1f} s", flush=True)
    _pace._caps.clear()
    saved = _pace.TARGET
    _pace.TARGET = 1e9                                        # every call takes every query
    t = time.perf_counter()
    try:
        got = g._search_siann(q, 10, WIDTH)
    finally:
        _pace.TARGET = saved
    print(f"  in one call: {time.perf_counter() - t:.1f} s, {len(caps)} timeouts so far", flush=True)
    if not np.array_equal(np.asarray(got), np.asarray(ref)):
        sys.exit("FAIL: the retried search's results differ from the reference")
    if caps:
        break
if not caps:
    sys.exit("no timeout provoked: inconclusive")
after = g._search_siann(np.ascontiguousarray(xq[:100]), 10, 64)
print(f"afterwards, a small GPU search: {np.asarray(after).shape}", flush=True)
print("PASS: a real timeout was retried; results match the reference; the GPU works afterwards")
