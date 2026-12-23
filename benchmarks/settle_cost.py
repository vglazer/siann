"""The cost of siann._pace.settle (mx.synchronize after a GPU call, to charge a macOS timeout to the call that
caused it): siann's graph on the GPU (MLX), SIFT's first 200,000, at 1 and 100 queries a call; settle after every
call, after calls of at least SETTLE_FROM seconds (siann's), and never; interleaved (timing.interleaved), 15 rounds.

    uv run python benchmarks/settle_cost.py
"""
import time

import siann
from siann import _pace

import numpy as np
from datasets import load
from provenance import siann_label
from timing import interleaved

ROUNDS = 15
xb, xq = load("sift", 10000)
index = siann.Index(np.ascontiguousarray(xb[:200_000]), "l2", recall=0.95, kind="graph",
                    calibration_queries=xq[:1000])
g = index._ivf.graph
WIDTH = g.ef
print(f"siann {siann_label()}, GPU backend {g.gpu}; SIFT's first 200,000, width {WIDTH}; "
      f"median [min, max] over {ROUNDS} rounds")
real, threshold = _pace.settle, _pace.SETTLE_FROM
setups = {"every call": (real, 0.0), f"from {threshold} s": (real, threshold), "never": (lambda: None, threshold)}
for batch, calls in ((1, 400), (100, 40)):
    def case(name, batch=batch, calls=calls):
        def run(r):
            _pace.settle, _pace.SETTLE_FROM = setups[name]
            idx = ((r % 20) * 397 + np.arange(calls * batch)) % 9000 + 1000
            qs = [np.ascontiguousarray(xq[idx[i * batch:(i + 1) * batch]]) for i in range(calls)]
            t = time.perf_counter()
            for q in qs:
                g._search_siann(q, 10, WIDTH)
            return (time.perf_counter() - t) / calls * 1e6
        return run
    res = interleaved({name: case(name) for name in setups}, rounds=ROUNDS)
    never = res["never"]
    for name, s in res.items():
        diffs = sorted(a - b for a, b in zip(s.values, never.values))
        print(f"{batch:>4} queries a call, settle {name:>12}: {s.median:6.1f} us [{s.low:.1f}, {s.high:.1f}]; "
              f"against never, per round: median {diffs[len(diffs) // 2]:+.1f} us [{diffs[0]:+.1f}, {diffs[-1]:+.1f}]")
_pace.settle, _pace.SETTLE_FROM = real, threshold
