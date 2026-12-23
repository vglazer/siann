"""Whether the graph builder's first step changes the graph: two graphs over the same vectors, built with the CPU's
scan (`graph_knn_scan="cpu"`) and the GPU's (`"gpu"`, which reads the IVF's float16 lists), no early termination,
compared: the share of each vector's links that differ, the calibrated widths, and recall@10 and distances per query
on held-out queries (1,000-2,999; the true 10 nearest by exact search) at the CPU graph's width and at each graph's
own. DBpedia (1,536 dimensions, where the GPU's scan is the default on Apple's GPU; its first 200,000 vectors) and
GloVe-100 (all of it; the GPU's scan is the default there on NVIDIA GPUs alone), both by cosine, recall target 0.95.
The scans' speeds are knn_scans.py's; this compares what they build.

    uv run --group bench python knn_scan_graphs.py | tee results/knn_scan_graphs_mac.txt
"""
import platform

import siann

import numpy as np
from datasets import load
from provenance import siann_label

CASES = (("dbpedia", 200_000), ("glove", None))


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f[f >= 0]) & set(t)) / 10 for f, t in zip(found, truth, strict=True)]))


def main() -> None:
    print(f"# siann {siann_label()}, {platform.platform()}", flush=True)
    for name, n in CASES:
        xb, xq = load(name, 10_000)
        xb = np.ascontiguousarray(xb[:n] if n else xb, dtype=np.float32)
        held = xq[1000:3000]
        built = {scan: siann.Index(xb, "cosine", recall=0.95, kind="graph", graph_knn_scan=scan,
                                   calibration_queries=xq[:1000], stop="none") for scan in ("cpu", "gpu")}
        graphs = {scan: ix._ivf.graph for scan, ix in built.items()}
        print(f"{name} ({len(xb):,} x {xb.shape[1]}): widths {graphs['cpu'].ef} (CPU scan), "
              f"{graphs['gpu'].ef} (GPU scan)", flush=True)
        a, b = graphs["cpu"].links(), graphs["gpu"].links()
        differ = np.mean([len(set(x[x >= 0]) - set(y[y >= 0])) / max(1, int((x >= 0).sum()))
                          for x, y in zip(a, b, strict=True)])
        print(f"  links differing: {differ:.2%} of each vector's (mean)", flush=True)
        truth = built["cpu"].search(held, 10, path="cpu-exact").indices
        common = graphs["cpu"].ef
        for scan, ix in built.items():
            for width in sorted({common, graphs[scan].ef}):
                st = ix.graph_stats(held, 10, ef=width, stop="none")
                print(f"  {scan} scan's graph at width {width}: held-out recall {recall(st.indices, truth):.4f}, "
                      f"{st.distances.mean():,.0f} distances per query", flush=True)


if __name__ == "__main__":
    main()
