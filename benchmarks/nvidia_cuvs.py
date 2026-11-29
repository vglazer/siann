"""NVIDIA cuVS as siann's plug-in on an NVIDIA GPU (gpu="torch"): graph_builder= and graph_search= "cuvs" through
siann.Index, beside siann's own builder and Triton search.

First the check, on small Gaussian data, for L2, inner product and cosine: cuVS building and searching the graph
(graph_builder="cuvs", graph_search="cuvs"), and cuVS searching siann's graph (graph_builder="siann",
graph_search="cuvs"), each against exact search, with the way cuVS was given siann's graph (cagra.from_graph, or
its file format loaded and given the vectors). Then, on SIFT's first --n vectors at each recall target: the
default index (cuVS builds, siann's Triton search and cuVS's both calibrated), recall@10 on queries apart from the
1,000 calibration queries and queries per second through each search pinned (Index's paths "gpu-graph" and
"gpu-plugin-graph"), cuVS's search options at its calibrated width (algo single_cta, multi_cta, auto), and
siann.Index's own routing on the GPU; then siann's own graph (graph_builder="siann"), searched by both. Rates: a
warm-up call, then distinct batches for at least MIN_TIMED seconds.

    python nvidia_cuvs.py --budget 200            # on an NVIDIA GPU with cuVS (Kaggle, Colab); with nvidia_graph.py
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import time

import siann

import numpy as np
from nvidia_graph import Deadline, load_sift, rate, recall

K = 10


def check() -> None:
    rng = np.random.default_rng(4)
    xb = rng.standard_normal((5000, 32)).astype(np.float32)
    xq = rng.standard_normal((300, 32)).astype(np.float32)
    print("  check: 5,000 x 32 Gaussian, 100 calibration queries, 200 test queries, target 0.9", flush=True)
    for metric in ("l2", "ip", "cosine"):
        truth = siann.Index(xb, metric).search(xq[100:], K).indices
        for builder in ("cuvs", "siann"):
            index = siann.Index(xb, metric, gpu="torch", recall=0.9, kind="graph", calibration_queries=xq[:100],
                                graph_builder=builder, graph_search="cuvs")
            g = index._ivf.graph
            found = index.search(xq[100:], K, device="gpu").indices
            how = g._cuvs.how if g._cuvs is not None else "?"
            print(f"    {metric:6s} built by {g.builder:14s} searched by cuVS ({how}), width {g.itopk}: "
                  f"recall {recall(found, truth):.3f}", flush=True)
            assert recall(found, truth) >= 0.85


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=200_000)
    a.add_argument("--queries", type=int, default=10_000)
    a.add_argument("--calibration", type=int, default=1000)
    a.add_argument("--budget", type=float, default=200)
    a.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    a.add_argument("--batches", type=int, nargs="+", default=[100, 1000])
    args = a.parse_args()
    deadline = Deadline(args.budget)
    from siann._cuvs import cuvs_version

    import torch
    print(f"{torch.cuda.get_device_name()}: siann {siann.__version__}, cuVS {cuvs_version()}", flush=True)
    if cuvs_version() is None:
        print("  cuVS not available: nothing to measure", flush=True)
        return
    check()
    xb, xq = load_sift()
    xb, xq = np.ascontiguousarray(xb[:args.n]), np.ascontiguousarray(xq[:args.queries])
    cal, test = xq[:args.calibration], xq[args.calibration:]
    truth = siann.Index(xb, "l2", gpu="torch").search(test, K, device="gpu").indices
    head = "".join(f"{f'batch {b:,}':>13s}" for b in args.batches)
    out = [f"\n  SIFT's first {len(xb):,}: recall@10 and queries per second; {'':16s}{head}"]

    def row(label, call, found):
        cells = []
        for b in args.batches:
            if deadline.over(f"{label}, batch {b:,}"):
                return
            cells.append(rate(call, test, b))
        out.append(f"    {label:56s} recall {recall(found, truth):.3f}" + "".join(f"{c:>13,.0f}" for c in cells))
        print(out[-1], flush=True)

    for target in args.targets:
        for builder in ("auto", "siann"):
            if deadline.over(f"the build at {target}, graph_builder={builder!r}"):
                break
            t = time.perf_counter()
            index = siann.Index(xb, "l2", gpu="torch", recall=target, kind="graph", calibration_queries=cal,
                                graph_builder=builder)
            g = index._ivf.graph
            print(f"\n  recall={target}, graph_builder={builder!r}: built in {time.perf_counter() - t:.1f} s, the graph "
                  f"by {g.builder} in {g.build_seconds:.1f} s", flush=True)
            print("\n".join("    " + line for line in str(index.plan).splitlines() if "graph" in line
                            or "routing" in line), flush=True)
            out.append(f"  target {target}, the graph by {g.builder} ({g.build_seconds:.1f} s)")
            for path, label in (("gpu-graph", f"siann's Triton search, width {g.itopk}"),
                                ("gpu-plugin-graph", f"cuVS's search, width {g.itopk_plugin}")):
                found = index._ivf.search(test, K, index.nprobe, path)
                row(label, lambda qq, path=path: index._ivf.search(qq, K, index.nprobe, path), found)
            if builder == "auto":
                for algo in ("single_cta", "multi_cta"):
                    w = g.itopk_plugin
                    found = g._cuvs.search(test, K, w, algo)
                    row(f"cuVS's search alone, algo {algo}, width {w}", lambda qq, algo=algo, w=w:
                        g._cuvs.search(qq, K, w, algo), found)
                row("siann.Index.search(device='gpu'), routed", lambda qq: index.search(qq, K, device="gpu"),
                    index.search(test, K, device="gpu").indices)
    print("\n".join(out), flush=True)


if __name__ == "__main__":
    main()
