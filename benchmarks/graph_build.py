"""siann's own CAGRA graph build against mlxvs's and cuVS's: the same 32 links per vector, each graph searched by
siann's own CPU search (through siann._cpu.Core) at a range of search widths (ef), recall@10 against exact search
and queries per second on a batch of test queries (all cores, a thread per query), and the width and speed at
which each graph reaches the recall target. siann's graph: each vector's 64 nearest by siann's IVF searching the
base vectors (on the GPU), then CAGRA's optimization in Rust (siann._graph_build). mlxvs's: mlxvs.CagraIndex's
default build. cuVS's: the links a Kaggle T4 built (benchmarks/notebooks/cuvs_cagra.ipynb; SIFT1M only), read from
../cagra_sift_links.npy where present. Also the rough graph's own quality: the share of each vector's true 64
nearest it holds, on a sample.

    uv run --group bench python graph_build.py --dataset sift
    uv run --group bench python graph_build.py --dataset music100 --n 200000
"""
import argparse
import itertools
import time
from pathlib import Path

import siann
from siann._graph_build import KNN_K, KNN_NPROBE, build_links, knn_graph

import engine
import numpy as np
from datasets import load

METRIC = {"sift": "l2", "glove": "l2", "music100": "ip", "dbpedia": "l2"}   # glove, dbpedia: normalized, so L2
EFS = (16, 24, 32, 48, 64, 96, 128, 192, 256)
K = 10
CUVS_LINKS = Path(__file__).resolve().parent.parent / "cagra_sift_links.npy"


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth, strict=True)]))


def curve(xb, links, metric, q, truth, stored):
    g = engine.graph(xb, links, metric, "uint8" if stored is not None else "float32")
    q = engine.f32(q)
    out = []
    for ef in EFS:
        g.rows(q[:100], K, "cpu-graph", ef)                            # warm-up
        t = time.perf_counter()
        found = g.rows(q, K, "cpu-graph", ef)
        sec = time.perf_counter() - t
        out.append((ef, recall(found, truth), len(q) / sec))
    return out


def at_target(points, target):
    """The width and speed at which the curve first reaches the target, interpolated between widths."""
    for (e0, r0, s0), (e1, r1, s1) in itertools.pairwise(points):
        if r0 >= target:
            return e0, s0
        if r1 >= target:
            f = (target - r0) / (r1 - r0)
            return e0 + f * (e1 - e0), s0 * (s1 / s0) ** f
    return None, None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="sift", choices=sorted(METRIC))
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--recall", type=float, default=0.95)
    p.add_argument("--queries", type=int, default=2000)
    p.add_argument("--knn-nprobe", type=int, default=None, help="the rough graph's probes (siann's default if not given)")
    p.add_argument("--scan", default="timed", choices=("timed", "auto", "cpu", "cpu-blas", "gpu"),
                   help="the graph build's neighbor scan: timed (the default, as tune=True times it), auto (siann's default rule), cpu, cpu-blas or gpu")
    p.add_argument("--only-siann", action="store_true", help="siann's graph alone (no mlxvs or cuVS rows)")
    p.add_argument("--builder", choices=("both", "siann", "mlxvs"), default="both",
                   help="the graph(s) to build, first thing in the process")
    p.add_argument("--metric", choices=("l1", "l2", "linf", "ip"), help="another metric (siann's graph alone)")
    p.add_argument("--ivf", action="store_true", help="also siann's IVF on the CPU, at a range of nprobe")
    a = p.parse_args()
    xb, xq = load(a.dataset, 10_000)
    if a.n:
        xb = np.ascontiguousarray(xb[:a.n])
    metric = a.metric or METRIC[a.dataset]
    if a.metric and a.metric != METRIC[a.dataset]:
        a.only_siann = True                                             # mlxvs and cuVS: their own metric only
    q = np.ascontiguousarray(xq[-a.queries:], dtype=np.float32)
    n = len(xb)
    stored = xb.astype(np.uint8) if a.dataset == "sift" else None
    print(f"{a.dataset}: {n:,} x {xb.shape[1]}, {metric}; graphs of 32 links per vector searched by siann's CPU "
          f"search on {len(q):,} test queries", flush=True)
    # the graphs first, before anything else has run in the process
    graphs = {}
    kw = ({"nprobe": a.knn_nprobe} if a.knn_nprobe else {}) | {"scan": a.scan}
    if a.builder in ("both", "siann"):
        t = time.perf_counter()
        links, times = build_links(xb, metric, **kw)
        graphs["siann"] = (links, time.perf_counter() - t,
                           (f"IVF {times['IVF']:.1f} s, search {times['search']:.1f} s by the {times['scan']} scan, "
                            f"optimize {times['optimize']:.1f} s"))
    if a.builder in ("both", "mlxvs"):
        try:
            if a.only_siann:
                raise RuntimeError("--only-siann")
            from siann._graph import Graph
            g = Graph(xb, metric, "uint8" if stored is not None else "float32", gpu="mlx")   # mlxvs builds on MLX
            if g.builder == "siann":
                raise RuntimeError("mlxvs is not installed")
            graphs["mlxvs"] = (g.links(), g.build_seconds, "mlxvs's default build")
        except Exception as e:  # noqa: BLE001 (mlxvs missing: its row skipped)
            print(f"  (mlxvs skipped: {type(e).__name__}: {e})", flush=True)
    truth = siann.Index(xb, metric).search(q, K).indices

    if a.builder in ("both", "siann"):           # the rough graph's quality: the share of each vector's true 64 nearest
        knn, times = knn_graph(xb, metric, **kw)
        sample = np.random.default_rng(0).choice(n, 1000, replace=False)
        true64 = siann.Index(xb, metric).search(xb[sample], KNN_K + 1).indices[:, 1:]
        print(f"  rough graph ({KNN_K} per vector by siann's IVF, nprobe {kw.get('nprobe', KNN_NPROBE)}): holds "
              f"{recall(knn[sample], true64):.3f} of each vector's true {KNN_K} nearest", flush=True)
    if a.dataset == "sift" and n == 1_000_000 and CUVS_LINKS.exists() and not a.only_siann and a.builder == "both":
        graphs["cuVS"] = (np.load(CUVS_LINKS), 7.0, "built on a Kaggle T4 (results/cuvs_cagra_t4.txt)")

    print(f"\n  {'graph':6s} {'built':>8s}   recall@10 / queries per second at ef " + " ".join(f"{e:>5}" for e in EFS),
          flush=True)
    summary = []
    for name, (lk, built, how) in graphs.items():
        pts = curve(xb, lk, metric, q, truth, stored)
        print(f"  {name:6s} {built:7.1f}s   " + "  ".join(f"{r:.3f}/{s / 1000:,.0f}k" for _, r, s in pts)
              + f"   ({how})", flush=True)
        summary.append((name, at_target(pts, a.recall)))
    if a.ivf:                                                         # siann's IVF on the CPU, the same queries
        index = siann.Index(xb, metric, recall=a.recall, kind="ivf")
        pts = []
        for nprobe in (2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128):
            index._ivf.search(q[:100], K, nprobe, "cpu-query")
            t = time.perf_counter()
            found = index._ivf.search(q, K, nprobe, "cpu-query")
            pts.append((nprobe, recall(found, truth), len(q) / (time.perf_counter() - t)))
        print(f"  {'IVF':6s} {'':8s}   recall@10 / queries per second at nprobe "
              + "  ".join(f"{e}: {r:.3f}/{v / 1000:,.0f}k" for e, r, v in pts), flush=True)
        ef, speed = at_target(pts, a.recall)
        summary.append(("IVF", (ef, speed)))
    print(f"\n  at recall {a.recall} (ef, or nprobe for the IVF):", flush=True)
    for name, (ef, speed) in summary:
        print(f"    {name:6s} " + (f"ef {ef:5.1f}, {speed:,.0f} queries/s" if ef else "not reached"), flush=True)


if __name__ == "__main__":
    main()
