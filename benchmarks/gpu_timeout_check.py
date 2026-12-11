"""A real macOS GPU timeout and siann's retry (siann._pace), on GitHub's macOS runner, whose GPU macOS stops after
a few seconds (this Mac's never did: run there through a workflow started by hand, removed after the run). Output
and the earlier probe of where the error is raised: results/gpu_timeout_check.txt. A graph's GPU search of 10,000
queries at width 1,024 is run in calls sized as usual (the reference), then with its rate overstated so that its
first call takes every query (about 13 s there). It passes when that call timed out, the search finished with
the reference's results, and a later search ran.

    uv run python benchmarks/gpu_timeout_check.py
"""
import sys
import time

import siann
from siann import _pace

import numpy as np

rng = np.random.default_rng(0)
xb = rng.standard_normal((100_000, 128), dtype=np.float32)
xq = rng.standard_normal((10_000, 128), dtype=np.float32)
index = siann.Index(xb, "l2", recall=0.95, kind="graph", require_recall=False, calibration_queries=xq[:500])
g = index._ivf.graph
if g.gpu != "mlx":
    sys.exit("no MLX GPU on this runner")
WIDTH = 1024
timeouts = []
real_cap = _pace.cap


def counted(kind, n, seconds):
    real_cap(kind, n, seconds)
    timeouts.append((n, seconds))
    print(f"  a call of {n:,} queries timed out after {seconds:.1f} s: computed again in calls of at most "
          f"{_pace._caps[kind]:,}", flush=True)


_pace.cap = counted
t = time.perf_counter()
ref = g._search_siann(xq, 10, WIDTH)
print(f"10,000 queries at width {WIDTH}, sized as usual: {time.perf_counter() - t:.1f} s, "
      f"{len(timeouts)} timeouts", flush=True)
kind = (g.gpu, "graph", g.metric, _pace.band(WIDTH))
assert kind in _pace._rates, (kind, list(_pace._rates))
_pace._rates[kind] *= 1e6                                     # the next call takes every query
t = time.perf_counter()
got = g._search_siann(xq, 10, WIDTH)
print(f"the same with the first call taking every query: {time.perf_counter() - t:.1f} s, "
      f"{len(timeouts)} timeouts", flush=True)
after = g._search_siann(xq[:100], 10, 64)
print(f"afterwards, a small search: {np.asarray(after).shape}", flush=True)
if not timeouts:
    sys.exit("no timeout provoked: inconclusive")
if not np.array_equal(np.asarray(got), np.asarray(ref)):
    sys.exit("FAIL: the retried search's results differ from the reference")
print("PASS: a real timeout was charged to its call and computed again; results match; the GPU works afterwards")
