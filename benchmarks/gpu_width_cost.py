"""The GPU graph search's cost per query by search width: siann's graph over SIFT's first 200,000 vectors (L2, recall
0.95), 1,000 of SIFT's queries searched at widths 64 to 1,024 after a warm-up at each. GPU searches are split into
calls sized by the rate measured for their kind (siann._pace); the cost per unit of width shows why a rate measured
at one width must not size calls at another (siann._pace.band).

    uv run --group bench python gpu_width_cost.py
"""
import time

import siann

import numpy as np
from datasets import load
from provenance import siann_label


def main() -> None:
    xb, xq = load("sift", 2000)
    xb = np.ascontiguousarray(xb[:200_000])
    index = siann.Index(xb, "l2", recall=0.95, kind="graph", calibration_queries=xq[:1000])
    g = index._ivf.graph
    if not g.on_gpu:
        raise SystemExit("the graph is not searched on the GPU here")
    q = np.ascontiguousarray(xq[1000:2000], dtype=np.float32)
    print(f"siann {siann_label()}, GPU backend {g.gpu}; SIFT's first 200,000, {len(q):,} queries")
    for w in (64, 128, 256, 512, 1024):
        g._search_siann(q[:16], 10, w)                       # warm-up at this width
        t = time.perf_counter()
        g._search_siann(q, 10, w)
        dt = time.perf_counter() - t
        print(f"width {w:5d}: {dt / len(q) * 1e6:8.1f} us per query, {dt / len(q) / w * 1e9:6.1f} ns per query "
              f"per unit of width", flush=True)


if __name__ == "__main__":
    main()
