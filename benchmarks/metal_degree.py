"""siann's graph search on Apple's GPU (Metal) over graphs of 32 and 64 links per vector (`graph_degree=`), at
matched recall: whether 64 links, which searched 1.1-1.3 times as fast as 32 on the CPU (graph_degree.py), pay on
the GPU too, where the kernel expands a node's 64 links in two rounds of 32.

Per dataset: the index built by siann with each degree (recall target 0.95, calibrated on queries 0-999, no early
termination) and saved under --dir, or loaded from there; the GPU search's calibrated width of each; on the held-out
queries (1,000-9,999), each graph's recall@10 at its width, and the 32-link graph's smallest width (on a ladder up
from its own) whose held-out recall reaches the 64-link graph's. Timing, interleaved (`timing.interleaved`): every
round runs every candidate on the same held-out queries (other queries each round), the order reversed every other
round; the median, lowest and highest of --rounds rounds, batches of 1,000 and 10,000, the GPU search alone
(`Graph.search`).

    uv run --group bench python metal_degree.py --dir ../data/metal_degree | tee results/metal_degree_mac.txt
"""
import argparse
import platform
import time
from pathlib import Path

import siann

import numpy as np
from datasets import load
from provenance import siann_label
from timing import interleaved

K = 10
TARGET = 0.95
METRIC = {"sift": "l2", "glove": "cosine"}


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f[f >= 0]) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def build(dataset: str, degree: int, xb: np.ndarray, xq: np.ndarray, folder: Path) -> siann.Index:
    path = folder / f"{dataset}-{degree}.siann"
    if path.exists():
        return siann.Index.load(path)
    index = siann.Index(xb, METRIC[dataset], recall=TARGET, kind="graph", graph_degree=degree,
                        calibration_queries=xq[:1000], stop="none")
    index.save(path)
    return index


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["sift", "glove"], choices=sorted(METRIC))
    p.add_argument("--rounds", type=int, default=7)
    a = p.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    print(f"# siann {siann_label()}, {platform.platform()}", flush=True)
    for dataset in a.datasets:
        xb, xq = load(dataset, 10_000)
        graphs = {d: build(dataset, d, xb, xq, a.dir)._ivf.graph for d in (32, 64)}
        del xb
        for d, g in graphs.items():
            if not g.on_gpu or g.gpu_search != "siann":
                raise SystemExit(f"{dataset}: the {d}-link graph is not searched by siann's GPU search here")
        held = xq[1000:]
        truth = siann.Index(graphs[32].x, "l2").search(held, K, device="cpu").indices
        r = {d: recall(g.search(held, K), truth) for d, g in graphs.items()}
        w = {d: g.itopk for d, g in graphs.items()}
        print(f"{dataset}: Metal widths {w[32]} (32 links), {w[64]} (64 links); held-out recall {r[32]:.4f}, "
              f"{r[64]:.4f}", flush=True)
        ladder = range(w[32], 4 * w[32] + 1, max(1, w[32] // 16))
        match = next((x for x in ladder if recall(graphs[32].search(held, K, x), truth) >= r[64]), None)
        cands = {f"32 links, width {w[32]}": (graphs[32], w[32]), f"64 links, width {w[64]}": (graphs[64], w[64])}
        if match is not None and match != w[32]:
            cands[f"32 links, width {match} (64's recall)"] = (graphs[32], match)
        print(f"  the 32-link graph reaches the 64-link graph's held-out recall at width {match}", flush=True)
        for batch in (1_000, 10_000):
            def case(g, width, batch=batch):
                def run(rnd):
                    start = (max(rnd, 0) * batch) % (len(held) - batch + 1)
                    q = held[start:start + batch]
                    t = time.perf_counter()
                    g.search(q, K, width)
                    return len(q) / (time.perf_counter() - t)
                return run
            got = interleaved({c: case(g, x) for c, (g, x) in cands.items()}, rounds=a.rounds)
            base = got[next(iter(cands))].median
            print(f"  batch {batch:,}: queries per second, median of {a.rounds} interleaved rounds [lowest, highest]",
                  flush=True)
            for c, s in got.items():
                print(f"    {c:40s} {s.median:>12,.0f} [{s.low:,.0f}, {s.high:,.0f}]  x{s.median / base:.3f}", flush=True)


if __name__ == "__main__":
    main()
