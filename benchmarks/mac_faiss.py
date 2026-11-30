"""siann alone against FAISS on a Mac, every row pinned to one device and one method: siann's index built with
its own graph builder and searched by its own code (graph_builder="siann", graph_search="siann"; mlxvs is never
imported), at recall targets 0.95 and 0.99 calibrated on 1,000 of the dataset's queries, each path timed on its
own through Index.search(path=...) (the graph on the CPU and on the GPU; the IVF's scans on the CPU and the
GPU); against FAISS's HNSW (M = 32, float32 and its compressed storage: bytes on
SIFT, float16 elsewhere) at the smallest efSearch whose recall reaches the lowest siann reached at that target.
recall@10 and queries per second on the other test queries (up to 9,000), each query searched once after a
warm-up on others. FAISS's GPU IVF through Metal is left out: it is no faster than its HNSW at matched recall
in any case measured (faiss_metal.py).

Checkpointed: each target's results and FAISS's builds are saved to results/mac_faiss_<dataset>.json as they
finish, and a rerun resumes from there (--fresh starts over).

    uv run --group bench python mac_faiss.py --dataset sift
"""
import argparse
import json
import sys
import time
from pathlib import Path

import siann

import faiss
import numpy as np
from backends import agreement
from datasets import load

K = 10
WIDEST = 1024                      # the largest efSearch tried
SINGLE = 2_000                     # distinct queries timed at batch 1 (the rest of the test set at larger batches)
METRIC = {"sift": "l2", "glove": "l2", "music100": "ip", "dbpedia": "l2"}   # GloVe and DBpedia served normalized
# the paths timed at each batch size: (path, label); "all" is every test query in one call
PATHS = {
    1: [("cpu-graph", "graph, CPU"), ("gpu-graph", "graph, GPU"), ("cpu-split", "IVF, CPU, split over threads"),
        ("cpu-query", "IVF, CPU, query-major"), ("gpu-query", "IVF, GPU, query-major")],
    100: [("cpu-graph", "graph, CPU"), ("gpu-graph", "graph, GPU"), ("cpu-query", "IVF, CPU, query-major"),
          ("cpu-query-blas", "IVF, CPU, query-major, BLAS coarse step"), ("cpu-list", "IVF, CPU, list-major"),
          ("gpu-query", "IVF, GPU, query-major"), ("gpu-list", "IVF, GPU, list-major")],
    "all": [("cpu-graph", "graph, CPU"), ("gpu-graph", "graph, GPU"),
            ("cpu-query-blas", "IVF, CPU, query-major, BLAS coarse step"), ("cpu-list", "IVF, CPU, list-major"),
            ("gpu-query", "IVF, GPU, query-major"), ("gpu-list", "IVF, GPU, list-major")],
}


def rate(fn, q, b):
    """Queries per second, b queries per call, each query searched once after a warm-up on others (a tenth);
    where b takes every query, one call, best of three."""
    if b >= len(q):
        fn(q)
        best = float("inf")
        for _ in range(3):
            t = time.perf_counter()
            fn(q)
            best = min(best, time.perf_counter() - t)
        return len(q) / best
    warm = max(b, len(q) // 10 // b * b)
    for s in range(0, warm, b):
        fn(q[s:s + b])
    timed = q[warm:warm + (len(q) - warm) // b * b]
    t = time.perf_counter()
    for s in range(0, len(timed), b):
        fn(timed[s:s + b])
    return len(timed) / (time.perf_counter() - t)


def smallest(recall_at, want):
    """The smallest setting from 10 to WIDEST whose recall reaches ``want`` (bisection, recall rising with the
    setting), and its recall; WIDEST where none does."""
    cache = {}

    def at(v):
        if v not in cache:
            cache[v] = recall_at(v)
        return cache[v]
    lo, hi = 10, WIDEST
    if at(lo) >= want:
        return lo, at(lo)
    if at(hi) < want:
        return hi, at(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if at(mid) >= want else (mid, hi)
    return hi, at(hi)


def batched(fn, q, b=1000):
    return np.concatenate([fn(q[s:s + b]) for s in range(0, len(q), b)])


def siann_unit(xb, metric, cal, test, target, rec):
    """siann's index at ``target``, each path's recall and queries per second at each batch size."""
    t = time.perf_counter()
    try:
        index = siann.Index(xb, metric, recall=target, kind="graph", graph_builder="siann", graph_search="siann",
                            calibration_queries=cal)
        kind = "graph"
    except RuntimeError as e:                    # the graph's widest search short of the target: the IVF alone
        print(f"    {e}; the IVF alone", flush=True)
        index = siann.Index(xb, metric, recall=target, kind="ivf", calibration_queries=cal)
        kind = "ivf"
    built = time.perf_counter() - t
    assert "mlxvs" not in sys.modules, "mlxvs was imported"
    graph = index._ivf.graph

    def pinned(path):
        return lambda q: index.search(q, K, path=path).indices
    out = {"built": built, "kind": kind, "nprobe": index.nprobe, "ef": graph and graph.ef,
           "itopk": graph and graph.itopk, "rows": []}
    recalls = {}
    for b, paths in PATHS.items():
        for path, label in paths:
            if path not in index.paths:
                continue
            fn = pinned(path)
            if path not in recalls:
                recalls[path] = rec(batched(fn, test))
            q = test[:SINGLE] if b == 1 else test
            qps = rate(fn, q, len(test) if b == "all" else b)
            out["rows"].append({"batch": b, "path": path, "label": label, "recall": recalls[path], "qps": qps})
            print(f"    target {target}, batch {b}: {label:42s} recall {recalls[path]:.3f}  {qps:12,.0f} q/s",
                  flush=True)
    return out


def faiss_builds(xb, metric, dataset):
    d = xb.shape[1]
    fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    compressed = (("bytes", faiss.ScalarQuantizer.QT_8bit_direct) if dataset == "sift"
                  else ("float16", faiss.ScalarQuantizer.QT_fp16))
    out = []
    for name, h in (("float32", faiss.IndexHNSWFlat(d, 32, fm)),
                    (compressed[0], faiss.IndexHNSWSQ(d, compressed[1], 32, fm))):
        h.hnsw.efConstruction = 40
        t = time.perf_counter()
        if not h.is_trained:
            h.train(xb)
        h.add(xb)
        out.append((name, h, time.perf_counter() - t))
        print(f"  FAISS HNSW, {name}: built in {out[-1][2]:.1f} s", flush=True)
    return out


def faiss_unit(hnsws, test, want, rec):
    rows = []
    for name, h, built in hnsws:
        def at(ef, h=h):
            h.hnsw.efSearch = ef
            return rec(h.search(test, K)[1].astype(np.int64))
        ef, got = smallest(at, want)
        h.hnsw.efSearch = ef
        for b in PATHS:
            q = test[:SINGLE] if b == 1 else test
            qps = rate(lambda qq, h=h: h.search(qq, K), q, len(test) if b == "all" else b)
            rows.append({"batch": b, "storage": name, "ef": ef, "recall": got, "qps": qps, "built": built})
            print(f"    FAISS HNSW {name}, ef {ef}, batch {b}: recall {got:.3f}  {qps:12,.0f} q/s", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="sift", choices=sorted(METRIC))
    p.add_argument("--base", type=int, default=0, help="the first N base vectors (0: all)")
    p.add_argument("--queries", type=int, default=10_000)
    p.add_argument("--targets", default="0.95,0.99")
    p.add_argument("--fresh", action="store_true", help="discard saved results and start over")
    a = p.parse_args()
    metric = METRIC[a.dataset]
    tag = a.dataset + (f"_{a.base // 1000}k" if a.base else "")
    path = Path(__file__).parent / "results" / f"mac_faiss_{tag}.json"
    saved = {} if a.fresh or not path.exists() else json.loads(path.read_text(encoding="utf-8"))

    def save():
        path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    xb, xq = load(a.dataset, a.queries)
    if a.base:
        xb = xb[:a.base]
    xb, xq = np.ascontiguousarray(xb, dtype=np.float32), np.ascontiguousarray(xq, dtype=np.float32)
    cal, test = xq[:1000], xq[1000:10_000]
    n, d = xb.shape
    print(f"{a.dataset}, {metric}: {n:,} vectors, {d} dimensions; 1,000 calibration queries, {len(test):,} test "
          f"queries; siann {siann.__version__}, FAISS {faiss.__version__}", flush=True)
    truth = siann.Index(xb, metric).search(test, K, device="gpu").indices
    rec = lambda found: agreement(xb, test, found, truth, metric)

    hnsws = None
    for target in map(float, a.targets.split(",")):
        key = str(target)
        if key not in saved:
            print(f"  siann at target {target}", flush=True)
            saved[key] = {"siann": siann_unit(xb, metric, cal, test, target, rec)}
            save()
        if "faiss" not in saved[key]:
            hnsws = hnsws or faiss_builds(xb, metric, a.dataset)
            want = min(r["recall"] for r in saved[key]["siann"]["rows"])
            saved[key]["faiss"] = faiss_unit(hnsws, test, want, rec)
            save()

    for key, unit in saved.items():
        s = unit["siann"]
        graph = (f"CPU graph ef {s['ef']}, GPU graph width {s['itopk']}" if s.get("kind", "graph") == "graph"
                 else "no graph: its widest search fell short of the target")
        print(f"\ntarget {key}: siann built in {s['built']:.1f} s (nprobe {s['nprobe']}, {graph}); queries per second")
        for b in PATHS:
            best = max((r for r in s["rows"] if r["batch"] == b), key=lambda r: r["qps"])
            fbest = max((r for r in unit["faiss"] if r["batch"] == b), key=lambda r: r["qps"])
            print(f"  batch {b}:")
            for r in s["rows"]:
                if r["batch"] == b:
                    print(f"    siann {r['label']:42s} recall {r['recall']:.3f} {r['qps']:12,.0f}")
            for r in unit["faiss"]:
                if r["batch"] == b:
                    print(f"    FAISS HNSW, {r['storage']}, ef {r['ef']:<4d}{'':22s} recall {r['recall']:.3f} "
                          f"{r['qps']:12,.0f}")
            print(f"    fastest: siann {best['label']} / FAISS HNSW {fbest['storage']}: "
                  f"{best['qps'] / fbest['qps']:.2f}x")


if __name__ == "__main__":
    main()
