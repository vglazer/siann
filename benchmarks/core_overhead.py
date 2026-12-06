"""What a search through the engine's one binding (siann._cpu.Core, the crate's siann::Index) costs per call against
the per-structure bindings it replaces (FlatIndex, IvfIndex, GraphIndex), on the same vectors at the same width.
For each of exact search, the IVF's query-major scan and the graph's search, at each batch size: the old binding's
search (candidate rows), Core.rows (the same rows through Core) and Core.search (rows, then ranked and labeled
by siann::Index::finish, as siann.Index's searches are finished), each the median of back-to-back calls (at least
0.3 s and 20 calls), in microseconds per call; and whether all three found the same neighbors.

    uv run --group bench python core_overhead.py --n 1000000
"""
import argparse
import time

import siann
from siann._cpu import FlatIndex

import numpy as np
from datasets import load

K = 10


def per_call(fn) -> float:
    """Microseconds per call: the median of back-to-back calls after a warm-up."""
    fn()
    times, start = [], time.perf_counter()
    while len(times) < 20 or time.perf_counter() - start < 0.3:
        t = time.perf_counter_ns()
        fn()
        times.append(time.perf_counter_ns() - t)
    return float(np.median(times)) / 1e3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--batches", default="1,10,100")
    a = p.parse_args()
    xb, xq = load("sift", a.n)
    q_all = np.ascontiguousarray(xq, dtype=np.float32)
    t = time.perf_counter()
    index = siann.Index(xb, "l2", recall=0.95, kind="graph", calibration_queries=q_all[:1000])
    ivf, g = index._ivf, index._ivf.graph
    print(f"SIFT {len(xb):,} x {xb.shape[1]}, L2: graph index built in {time.perf_counter() - t:.0f} s; "
          f"nprobe {index.nprobe}, ef {g.ef}; siann {siann.__version__}; microseconds per call (median)", flush=True)
    core = ivf.core("graph")
    flat = FlatIndex(index._x, xb.shape[1], "l2")
    old_ivf, old_graph = ivf.cpu(), g._cpu_index()
    ef = max(g.ef, K)
    cases = {
        "exact": (lambda q: flat.search(q, K), lambda q: core.rows(q, K, "cpu-exact"),
                  lambda q: core.search(q, K, "exact")),
        "ivf, query-major": (lambda q: old_ivf.search(q, K, index.nprobe),
                             lambda q: core.rows(q, K, "cpu-query", index.nprobe, "rust"),
                             lambda q: core.search(q, K, "cpu-query", index.nprobe)),
        "graph": (lambda q: old_graph.search(q, K, ef), lambda q: core.rows(q, K, "cpu-graph", ef),
                  lambda q: core.search(q, K, "cpu-graph", ef)),
    }
    print(f"  {'search':>17} {'batch':>5} {'old binding':>12} {'Core.rows':>10} {'Core.search':>12} "
          f"{'rows/old':>9} {'search/old':>11} {'same':>5}", flush=True)
    for name, (old, rows, search) in cases.items():
        for b in map(int, a.batches.split(",")):
            q = np.ascontiguousarray(q_all[1000:1000 + b])
            found_old = np.asarray(old(q), dtype=np.int64).reshape(b, K)
            same = np.array_equal(found_old, rows(q)) and np.array_equal(found_old, search(q)[0])
            to, tr, ts = per_call(lambda q=q: old(q)), per_call(lambda q=q: rows(q)), per_call(lambda q=q: search(q))
            print(f"  {name:>17} {b:>5} {to:>12.1f} {tr:>10.1f} {ts:>12.1f} {tr / to:>9.2f} {ts / to:>11.2f} "
                  f"{same!s:>5}", flush=True)


if __name__ == "__main__":
    main()
