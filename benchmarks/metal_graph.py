"""siann's CAGRA-graph search on Apple's GPU (siann.graph_metal, on MLX) against mlxvs's, on the same graph (mlxvs's
own build: 32 links from 64, its defaults) and the same rows (bytes for SIFT, float16 otherwise, as mlxvs stores
them): recall@10 and queries per second at the same search widths (mlxvs's itopk_size), each query searched
once, in batches of 100, 1,000 and 10,000 (one call, best of three, where a batch takes every query). Both on
the GPU; recall against exact search. ``--spread`` times the kernel's slower form instead (each candidate's
coordinates spread over the lanes and summed across them), ``--slots`` another size of its table of computed
indices (slots per kept candidate).

    uv run --group bench python metal_graph.py --dataset sift
    uv run --group bench python metal_graph.py --dataset sift --spread
    uv run --group bench python metal_graph.py --dataset sift --slots 16
"""
import argparse
import time

import siann
from siann import graph_metal

import mlx.core as mx
import mlxvs
import numpy as np
from datasets import load

K = 10
METRIC = {"sift": "l2", "music100": "ip", "glove": "l2"}
MLXVS_METRIC = {"l2": "l2", "ip": "inner_product"}


def rate(fn, q, b):
    """Queries per second searching b queries per call: each query searched once, after a warm-up call; one
    call, best of three, where b takes every query."""
    fn(q[-b:])
    if b >= len(q):
        best = float("inf")
        for _ in range(3):
            t = time.perf_counter()
            fn(q)
            best = min(best, time.perf_counter() - t)
        return len(q) / best
    t = time.perf_counter()
    done = 0
    for s in range(0, len(q) - b + 1, b):
        fn(q[s:s + b])
        done += b
    return done / (time.perf_counter() - t)


def recall(found, truth) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", default="sift", choices=sorted(METRIC))
    a.add_argument("--queries", type=int, default=10_000)
    a.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
    a.add_argument("--batches", type=int, nargs="+", default=[100, 1000, 10_000])
    a.add_argument("--spread", action="store_true", help="the kernel's distances spread over the lanes")
    a.add_argument("--slots", type=int, help="slots per kept candidate in the kernel's table of computed indices")
    args = a.parse_args()
    if args.slots:
        graph_metal.HS_PER_SLOT = args.slots
    xb, xq = load(args.dataset, args.queries)
    metric = METRIC[args.dataset]
    if args.dataset == "glove":                       # angular: unit vectors, ranked by L2
        xb = xb / np.linalg.norm(xb, axis=1, keepdims=True)
        xq = xq / np.linalg.norm(xq, axis=1, keepdims=True)
    xb, xq = np.ascontiguousarray(xb, dtype=np.float32), np.ascontiguousarray(xq, dtype=np.float32)
    dtype = "uint8" if np.array_equal(xb, np.clip(np.round(xb), 0, 255)) else "float16"
    print(f"{args.dataset}: {len(xb):,} x {xb.shape[1]}, {len(xq):,} queries, {metric}, rows as {dtype}; "
          f"mlxvs {getattr(mlxvs, '__version__', '?')}; siann's kernel"
          f"{' (distances spread over the lanes)' if args.spread else ''}, {graph_metal.HS_PER_SLOT} slots per kept "
          "candidate", flush=True)
    truth = siann.Index(xb, metric).search(xq, K, device="gpu").indices
    t = time.perf_counter()
    cagra = mlxvs.CagraIndex.build(xb, graph_degree=32, metric=MLXVS_METRIC[metric], intermediate_graph_degree=64,
                                   dtype=dtype)
    mx.eval(cagra._graph)
    print(f"  mlxvs's graph built in {time.perf_counter() - t:.1f} s", flush=True)
    rows = mx.array(xb.astype(np.uint8) if dtype == "uint8" else xb).astype(getattr(mx, dtype))
    links = mx.array(np.asarray(cagra._graph, dtype=np.int32))
    mx.eval(rows, links)
    head = "".join(f"{f'batch {b:,}':>14s}" for b in args.batches)
    print(f"\n  recall@10 and queries per second{'':22s}{head}", flush=True)
    for width in args.widths:
        ent = mx.array(graph_metal.entries(len(xb), width))

        def ours(qq, width=width, ent=ent):
            return graph_metal.mlx_search(rows, links, ent, qq, K, width, metric, args.spread)

        def theirs(qq, width=width):
            ids, _ = cagra.search(mx.array(qq), K, itopk_size=width)
            mx.eval(ids)
            return np.asarray(ids)

        for name, fn in ((f"siann's Metal search, width {width}", ours), (f"mlxvs's search, itopk {width}", theirs)):
            r = recall(fn(xq), truth)
            cells = "".join(f"{rate(fn, xq, b):>14,.0f}" for b in args.batches)
            print(f"    {name:34s} recall {r:.3f}{cells}", flush=True)


if __name__ == "__main__":
    main()
