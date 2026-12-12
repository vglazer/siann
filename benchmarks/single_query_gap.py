"""Where a single query's time goes, against FAISS's HNSW: siann.Index at recall target 0.95 (built as
graph_index.py builds it, calibrated on 1,000 of the dataset's queries), searched one query at a time on 2,000
others, each path's microseconds per query (the mean over distinct queries, as a stream of searches gets) and
recall@10:

- the path the index routes single queries to, through Index.search;
- each single-query path forced through Index.search (the graph on the CPU and the GPU, the IVF split over 4
  threads and on one thread), so that routing's choice can be checked against them;
- the CPU graph's raw Rust search (the index's siann._cpu.Core, its rows) at the calibrated ef, and the ranking of its results
  by exact score (siann._cpu.rank): Index.search less these is its overhead;
- the raw Rust search at the narrowest ef reaching 0.95 on these test queries: what calibrating above the target
  costs;
- FAISS's HNSW (as graph_index.py builds it: M = 32, efConstruction 40; on SIFT also with byte vectors) at the
  smallest efSearch whose recall on these queries reaches siann's routed path's (its OpenMP threads set to
  sleep when idle), with all its threads and with one: a single query's search wakes the threads it does not
  use, which costs it where they sleep.

Every path is set up first (recall from one untimed pass); then all are timed together (timing.interleaved:
ROUNDS rounds, every path in each, the order reversed every other round, the test queries rotated by the round
alike for every path), each path's median round.

    uv run --group bench python single_query_gap.py --dataset sift
"""
import argparse
import os
import time

import siann
from siann._cpu import rank

import numpy as np
from datasets import load
from timing import interleaved

METRIC = {"sift": "l2", "music100": "ip", "dbpedia": "l2"}   # dbpedia: normalized, so L2 ranks as cosine
K = 10
TEST = 2000
ROUNDS = 3


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


class Paths:
    """The paths to time, each a function of one query (its found rows, K of them, or None for a step that
    returns none), with what to set before its timed queries and undo after, and its recall from an untimed pass."""

    def __init__(self, test, truth):
        self.test, self.truth, self.rows = test, truth, []

    def add(self, name, fn, enter=None, leave=None):
        """Adds a path and returns its results (one untimed pass over the test queries)."""
        enter and enter()
        try:
            out = [fn(self.test[i:i + 1]) for i in range(len(self.test))]
        finally:
            leave and leave()
        found = None if out[0] is None else np.array([np.asarray(o).reshape(-1)[:K] for o in out])
        self.rows.append((name, fn, enter, leave, found))
        return found

    def time(self):
        """Microseconds per query of every path, timed together (interleaved rounds), each over distinct queries,
        one query per call; the warm-up on 50 of them."""
        shift = len(self.test) // ROUNDS

        def timer(fn, enter, leave):
            def run(r):
                q = self.test[:50] if r < 0 else np.roll(self.test, r * shift, axis=0)
                enter and enter()
                try:
                    t = time.perf_counter()
                    for i in range(len(q)):
                        fn(q[i:i + 1])
                    return (time.perf_counter() - t) / len(q) * 1e6
                finally:
                    leave and leave()
            return run
        us = interleaved({name: timer(fn, enter, leave) for name, fn, enter, leave, _ in self.rows}, ROUNDS)
        for name, _, _, _, found in self.rows:
            m = us[name].median
            line = f"    {name:56s} {m:9.1f} us {1e6 / m:10,.0f} q/s"
            print(line + (f"   recall {recall(found, self.truth):.4f}" if found is not None else ""), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="sift", choices=sorted(METRIC))
    p.add_argument("--untuned", action="store_true", help="siann's defaults, without tune=True")
    p.add_argument("--base", type=int, default=0, help="the first N base vectors only (0: all), for a quick check")
    a = p.parse_args()
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    xb, xq = load(a.dataset, 10_000)
    if a.base:
        xb = np.ascontiguousarray(xb[:a.base])
    metric = METRIC[a.dataset]
    t = time.perf_counter()
    index = siann.Index(xb, metric, recall=0.95, calibration_queries=xq[:1000], tune=not a.untuned)
    built = time.perf_counter() - t
    g = index._ivf.graph
    test = np.ascontiguousarray(xq[1000:1000 + TEST], dtype=np.float32)
    truth = siann.Index(xb, metric).search(test, K, device="gpu" if siann.gpu_available() else None).indices
    routed = index._ivf_path(1, None)
    print(f"{a.dataset}: {len(xb):,} x {xb.shape[1]}, {metric}, target 0.95; built in {built:.0f} s; graph "
          f"{'by ' + g.builder + f', ef {g.ef}, itopk {g.itopk}' if g else 'none'}; nprobe {index.nprobe}; "
          f"single queries routed to {routed}", flush=True)
    print("  " + next(line.strip() for line in str(index.plan).splitlines() if line.lstrip().startswith("routing")),
          flush=True)
    paths = Paths(test, truth)
    found = paths.add(f"Index.search, routed ({routed})", lambda q: index.search(q, K).indices)
    target = recall(found, truth)
    forced = ["cpu-graph", "gpu-graph"] if g else []
    forced += ["cpu-split", "cpu-query"]
    for path in forced:
        if path == "gpu-graph" and not (g.on_gpu and siann.gpu_available()):
            continue
        paths.add(f"Index.search, forced to {path}", lambda q, path=path: index.search(q, K, path=path).indices)
    if g:
        graph_parts(index, g, paths)
    hnsw(xb, paths, metric, a.dataset, target)
    print(f"\n  one query per call, {len(test):,} distinct test queries: microseconds per query, queries per second, "
          f"recall@10", flush=True)
    paths.time()


def hnsw(xb, paths, metric, dataset, target) -> None:
    import faiss
    test, truth = paths.test, paths.truth
    d = xb.shape[1]
    fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    storages = [("float32", faiss.IndexHNSWFlat(d, 32, fm))]
    if dataset == "sift":
        storages.append(("uint8", faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit_direct, 32, fm)))
    most = faiss.omp_get_max_threads()
    for name, h in storages:
        t = time.perf_counter()
        if name != "float32":
            h.train(xb)
        h.add(xb)
        built = time.perf_counter() - t

        def at(ef, h=h):
            h.hnsw.efSearch = ef
            return recall(h.search(test, K)[1], truth)
        lo, hi = K, 16
        while at(hi) < target and hi < 1024:
            lo, hi = hi, hi * 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if at(mid) >= target else (mid, hi)
        for threads in (most, 1):
            def enter(h=h, ef=hi, threads=threads):
                h.hnsw.efSearch = ef
                faiss.omp_set_num_threads(threads)
            paths.add(f"FAISS HNSW, {name} (built {built:.0f} s), efSearch {hi}, {threads} thread{'s' * (threads > 1)}",
                      lambda q, h=h: h.search(q, K)[1], enter, lambda: faiss.omp_set_num_threads(most))


def graph_parts(index, g, paths) -> None:
    qn, truth = paths.test, paths.truth
    core = g._core()

    def raw(q, ef):
        return core.rows(q, K, "cpu-graph", ef)
    found = paths.add(f"raw Rust graph search, ef {g.ef}", lambda q: raw(q, max(g.ef, K)))
    rows = np.ascontiguousarray(found, dtype=np.int64)
    by_query = {qn[i].tobytes(): rows[i:i + 1] for i in range(len(qn))}
    # the rows each query found, looked up by the query (the rounds rotate the queries); the lookup is timed too
    paths.add("rank (exact scores of the 10 found)",
              lambda q: rank(index._x, q, by_query[q.tobytes()], index._kernel_metric) and None)

    # the narrowest ef reaching 0.95 on these test queries, in batch (recall only), then timed one at a time
    def batch_recall(ef):
        return recall(raw(qn, ef), truth)
    lo, hi = K, max(g.ef, K)
    if batch_recall(hi) >= 0.95:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if batch_recall(mid) >= 0.95 else (mid, hi)
        paths.add(f"raw Rust graph search, ef {hi} (0.95 on these)", lambda q: raw(q, hi))
    else:
        print(f"    the calibrated ef {g.ef} reaches {batch_recall(hi):.4f} on these queries, below 0.95", flush=True)


if __name__ == "__main__":
    main()
