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
- FAISS's HNSW (as graph_index.py builds it: M = 32, efConstruction 40; on SIFT also with byte vectors), timed
  the same way at the smallest efSearch whose recall on these queries reaches siann's routed path's, after
  siann (its OpenMP threads set to sleep when idle), with all its threads and with one: a single query's search
  wakes the threads it does not use, which costs it where they sleep.

    uv run --group bench python single_query_gap.py --dataset sift
"""
import argparse
import os
import time

import siann
from siann._cpu import rank

import numpy as np
from datasets import load

METRIC = {"sift": "l2", "music100": "ip", "dbpedia": "l2"}   # dbpedia: normalized, so L2 ranks as cosine
K = 10
TEST = 2000


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def per_query(fn, q):
    """Microseconds per query, one query per call, over distinct queries, after a warm-up on the first 50; and
    the results."""
    for i in range(50):
        fn(q[i:i + 1])
    out, t = [], time.perf_counter()
    for i in range(len(q)):
        out.append(np.asarray(fn(q[i:i + 1])).reshape(-1)[:K])
    return (time.perf_counter() - t) / len(q) * 1e6, np.array(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="sift", choices=sorted(METRIC))
    p.add_argument("--untuned", action="store_true", help="siann's defaults, without tune=True")
    a = p.parse_args()
    xb, xq = load(a.dataset, 10_000)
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
    print(f"\n  one query per call, {len(test):,} distinct test queries: microseconds per query, queries per second, "
          f"recall@10", flush=True)

    def show(name, us, found):
        print(f"    {name:44s} {us:9.1f} us {1e6 / us:10,.0f} q/s   recall {recall(found, truth):.4f}", flush=True)

    us, found = per_query(lambda q: index.search(q, K).indices, test)
    show(f"Index.search, routed ({routed})", us, found)
    target = recall(found, truth)
    forced = ["cpu-graph", "gpu-graph"] if g else []
    forced += ["cpu-split", "cpu-query"]
    original = index._ivf_path
    for path in forced:
        if path == "gpu-graph" and not (g.on_gpu and siann.gpu_available()):
            continue
        index._ivf_path = lambda b, device, approximate=False, path=path: path
        try:
            us, found = per_query(lambda q: index.search(q, K).indices, test)
            show(f"Index.search, forced to {path}", us, found)
        finally:
            index._ivf_path = original
    if g:
        graph_parts(index, g, test, truth, show)
    hnsw(xb, test, truth, metric, a.dataset, target, show)


def hnsw(xb, test, truth, metric, dataset, target, show) -> None:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    import faiss
    d = xb.shape[1]
    fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    storages = [("float32", faiss.IndexHNSWFlat(d, 32, fm))]
    if dataset == "sift":
        storages.append(("uint8", faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit_direct, 32, fm)))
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
        h.hnsw.efSearch = hi
        most = faiss.omp_get_max_threads()
        for threads in (most, 1):
            faiss.omp_set_num_threads(threads)
            us, found = per_query(lambda q, h=h: h.search(q, K)[1], test)
            show(f"FAISS HNSW, {name} (built {built:.0f} s), efSearch {hi}, {threads} thread{'s' * (threads > 1)}",
                 us, found)
        faiss.omp_set_num_threads(most)


def graph_parts(index, g, test, truth, show) -> None:
    qn = test
    core = g._core()

    def raw(q, ef):
        return core.rows(q, K, "cpu-graph", ef)
    us_raw, found = per_query(lambda q: raw(q, max(g.ef, K)), qn)
    show(f"raw Rust graph search, ef {g.ef}", us_raw, found)
    rows = np.ascontiguousarray(found, dtype=np.int64)
    t = time.perf_counter()
    for i in range(len(qn)):
        rank(index._x, qn[i:i + 1], rows[i:i + 1], index._kernel_metric)
    print(f"    {'rank (exact scores of the 10 found)':44s} {(time.perf_counter() - t) / len(qn) * 1e6:9.1f} us",
          flush=True)

    # the narrowest ef reaching 0.95 on these test queries, in batch (recall only), then timed one at a time
    def batch_recall(ef):
        return recall(raw(qn, ef), truth)
    lo, hi = K, max(g.ef, K)
    if batch_recall(hi) >= 0.95:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if batch_recall(mid) >= 0.95 else (mid, hi)
        us_t, found = per_query(lambda q: raw(q, hi), qn)
        show(f"raw Rust graph search, ef {hi} (0.95 on these)", us_t, found)
    else:
        print(f"    the calibrated ef {g.ef} reaches {batch_recall(hi):.4f} on these queries, below 0.95", flush=True)


if __name__ == "__main__":
    main()
