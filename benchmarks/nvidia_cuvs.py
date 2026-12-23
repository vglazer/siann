"""NVIDIA cuVS as siann's plug-in on an NVIDIA GPU (backend="torch"): graph_builder= and graph_search= "cuvs" through
siann.Index, beside siann's own builder and Triton search.

First the check, on small Gaussian data, for L2, inner product and cosine: cuVS building and searching the graph
(graph_builder="cuvs", graph_search="cuvs"), and cuVS searching siann's graph (graph_builder="siann",
graph_search="cuvs"), each against exact search, with the way cuVS was given siann's graph (cagra.from_graph, or
its file format loaded and given the vectors). Then, on SIFT's first --n vectors at each recall target, for the
graph cuVS builds (graph_builder="auto") and siann's own (graph_builder="siann"): an index searched by siann's
Triton search (graph_search="siann", the default) and one by cuVS's (graph_search="cuvs"), each calibrated to
the target, recall@10 on queries apart from the 1,000 calibration queries and queries per second through the
pinned path "gpu-graph" (cuVS's single_cta), and cuVS's other search options at its calibrated width (algo
multi_cta, auto). Every row pins its path; routing is the choice benchmark's to measure. Rates: a warm-up call, then distinct batches for at least MIN_TIMED seconds.

    python nvidia_cuvs.py --budget 200            # on an NVIDIA GPU with cuVS (Kaggle, Colab); with nvidia_graph.py
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import time

import siann

import numpy as np
from nvidia_graph import Deadline, compare, load_sift, recall
from provenance import siann_label

K = 10


def check() -> None:
    rng = np.random.default_rng(4)
    xb = rng.standard_normal((5000, 32)).astype(np.float32)
    xq = rng.standard_normal((300, 32)).astype(np.float32)
    print("  check: 5,000 x 32 Gaussian, 100 calibration queries, 200 test queries, target 0.9", flush=True)
    for metric in ("l2", "ip", "cosine"):
        truth = siann.Index(xb, metric).search(xq[100:], K).indices
        for builder in ("cuvs", "siann"):
            index = siann.Index(xb, metric, backend="torch", recall=0.9, kind="graph", calibration_queries=xq[:100],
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
    a.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000])
    args = a.parse_args()
    deadline = Deadline(args.budget)
    from siann._cuvs import cuvs_version

    import torch
    print(f"{torch.cuda.get_device_name()}: siann {siann_label()}, cuVS {cuvs_version()}", flush=True)
    if cuvs_version() is None:
        print("  cuVS not available: nothing to measure", flush=True)
        return
    check()
    xb, xq = load_sift()
    xb, xq = np.ascontiguousarray(xb[:args.n]), np.ascontiguousarray(xq[:args.queries])
    cal, test = xq[:args.calibration], xq[args.calibration:]
    truth = siann.Index(xb, "l2", backend="torch").search(test, K, device="gpu").indices
    head = "".join(f"{f'batch {b:,}':>13s}" for b in args.batches)
    out = [f"\n  SIFT's first {len(xb):,}: recall@10 and queries per second; {'':16s}{head}"]

    def group(rows):
        """The rows timed together (nvidia_graph.compare: interleaved), each printed with its recall."""
        cells = compare(rows, test, args.batches, deadline)
        for label, _, found in rows:
            out.append(f"    {label:56s} recall {recall(found, truth):.3f}"
                       + "".join(f"{c:>13,.0f}" for c in cells[label]))
            print(out[-1], flush=True)

    for target in args.targets:
        for builder in ("auto", "siann"):
            if deadline.over(f"the build at {target}, graph_builder={builder!r}"):
                break
            rows = []                                  # both searches of this graph, timed together
            for search in ("siann", "cuvs"):
                t = time.perf_counter()
                index = siann.Index(xb, "l2", backend="torch", recall=target, kind="graph", calibration_queries=cal,
                                    graph_builder=builder, graph_search=search)
                g = index._ivf.graph
                print(f"\n  recall={target}, graph_builder={builder!r}, graph_search={search!r}: built in "
                      f"{time.perf_counter() - t:.1f} s, the graph by {g.builder} in {g.build_seconds:.1f} s", flush=True)
                print("\n".join("    " + line for line in str(index.plan).splitlines() if "graph" in line
                                or "routing" in line), flush=True)
                if search == "siann":
                    out.append(f"  target {target}, the graph by {g.builder} ({g.build_seconds:.1f} s)")
                label = f"siann's Triton search, width {g.itopk}" if search == "siann" else f"cuVS's search, width {g.itopk}"
                found = index._ivf.search(test, K, index.nprobe, "gpu-graph")
                rows.append((label, lambda qq, index=index: index._ivf.search(qq, K, index.nprobe, "gpu-graph"), found))
                if builder == "auto" and search == "cuvs" and g._cuvs is not None:
                    for algo in ("multi_cta", "auto"):          # siann's calls take single_cta
                        w = g.itopk
                        found = g._cuvs.search(test, K, w, algo)
                        rows.append((f"cuVS's search alone, algo {algo}, width {w}", lambda qq, algo=algo, w=w, g=g:
                                     g._cuvs.search(qq, K, w, algo), found))
            group(rows)
    print("\n".join(out), flush=True)


if __name__ == "__main__":
    main()
