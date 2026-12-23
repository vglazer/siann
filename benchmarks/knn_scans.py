"""The graph build's first step, each vector's 64 nearest, by each scan that can run it, and the one the build
chooses: whether ``fastest_path`` (siann._graph_build, "auto") picks the scan that searches the whole collection
fastest. Builds the IVF the graph build builds, then (1) times each scan over every vector, interleaved
(timing.interleaved: --rounds rounds, the order reversed every other round,
a warm-up call before each), and (2) calls ``fastest_path`` --picks times, each a fresh timing on its samples, and
counts what it chose. The chooser is right where it picks the scan that is fastest over the whole search, or one
within its margin (10%) of it.

    uv run --group bench python knn_scans.py --dataset sift          # on a Mac: the CPU's scans and the GPU's
    python benchmarks/knn_scans.py --dataset sift --cpu              # in the Linux container: the CPU's
"""
from __future__ import annotations

import argparse
import collections
import time

import numpy as np
from datasets import load
from timing import interleaved

METRICS = {"sift": "l2", "music100": "ip", "glove": "l2", "dbpedia": "l2"}


def main() -> None:
    from siann import _graph_build as gb
    from siann._ivf import IVF, clear_gpu_cache, default_nlist, default_storage

    from provenance import siann_label

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", default="sift", choices=sorted(METRICS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--picks", type=int, default=5)
    ap.add_argument("--cpu", action="store_true", help="the CPU's scans only, even where a GPU is in use")
    a = ap.parse_args()
    x, _ = load(a.dataset, 1)
    x = np.ascontiguousarray(x, dtype=np.float32)
    metric = METRICS[a.dataset]
    on_gpu = not a.cpu and gb._gpu_available()
    t = time.perf_counter()
    storage = "uint8" if default_storage(x) == "uint8" else "float"
    ivf = IVF(x, metric, default_nlist(len(x)), storage, "gpu" if on_gpu else "cpu", gpu="mlx" if on_gpu else None)
    print(f"{a.dataset} ({metric}), {len(x):,} vectors; siann {siann_label()}; IVF of {ivf.nlist:,} lists "
          f"built in {time.perf_counter() - t:.1f} s", flush=True)
    kk, probes = gb.KNN_K + 1, min(gb.KNN_NPROBE, ivf.nlist)
    scans = ["cpu-query"] + (["cpu-query-blas"] if ivf.metric in ("l2", "ip") else []) + (
        ["gpu-query"] if on_gpu else [])

    def whole(p):
        def run(r):
            if p.startswith("gpu"):
                clear_gpu_cache(ivf.gpu_backend)
            ivf.search(x[:256], kk, probes, p)                          # warm-up, untimed
            s = time.perf_counter()
            ivf.search(x, kk, probes, p)
            return len(x) / (time.perf_counter() - s)
        return run

    order = [p for p in scans if p.startswith("gpu")] + [p for p in scans if not p.startswith("gpu")]
    stats = interleaved({p: whole(p) for p in order}, a.rounds, warm=False)
    print(f"each scan over all {len(x):,} vectors, {a.rounds} rounds, vectors per second:")
    best = max(stats, key=lambda p: stats[p].median)
    for p in order:
        print(f"  {p:16s} {stats[p]}  {stats[p].median / stats[best].median:.2f} of the fastest", flush=True)
    picks = collections.Counter()
    for _ in range(a.picks):
        picks[gb.fastest_path(ivf, x, kk, probes, on_gpu)] += 1
    print(f"fastest_path's picks over {a.picks} calls: "
          + ", ".join(f"{p} {c}" for p, c in picks.most_common()))
    within = [p for p in picks if stats[p].median * 1.1 >= stats[best].median]
    print(f"picks within the margin (10%) of the fastest: {sum(picks[p] for p in within)} of {a.picks}")


if __name__ == "__main__":
    main()
