"""One graph, one GPU, three searches: NVIDIA cuVS's CAGRA graph (built by cuVS with its defaults: 64 links per
vector from 128), searched by cuVS's own search (single_cta) and by siann's Triton search from cuVS's starting
nodes (entries="cuvs"), with the width alone and with the early-termination rules calibration tunes for the GPU;
each calibrated to recall 0.95 on 1,000 queries apart from the test queries (cuVS's itopk_size the smallest on a
ladder reaching it, siann's by its calibration), on SIFT's first --n vectors (or GloVe-100's, --dataset glove). For each
row its width, the rule kept and recall@10 on the test queries; then queries per second, every row timed together
(nvidia_graph.compare: timing.interleaved). cuVS's graph is built --builds times (a build varies), each build's three
rows timed with the others'.

    python nvidia_three_way.py --budget 600            # on an NVIDIA GPU with cuVS (Kaggle, Colab)
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import tempfile
import time

import siann

import numpy as np
from nvidia_degree_rules import load_glove
from nvidia_graph import Deadline, K, compare, load_sift, recall

TARGET = 0.95
LADDER = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)


def run(name: str, xb: np.ndarray, xq: np.ndarray, metric: str, a, deadline: Deadline) -> None:
    from siann._cuvs import Cagra

    from cuvs.neighbors import cagra
    cal, test = xq[:a.calibration], xq[a.calibration:a.queries]
    if metric == "cosine":                    # cosine as L2 over unit vectors, for cuVS's graph and siann's alike
        xb = xb / np.linalg.norm(xb, axis=1, keepdims=True)
        cal = cal / np.linalg.norm(cal, axis=1, keepdims=True)
        test = test / np.linalg.norm(test, axis=1, keepdims=True)
        metric = "l2"
    exact = siann.Index(xb, metric, backend="torch")
    truth, cal_truth = exact.search(test, K, device="gpu").indices, exact.search(cal, K, device="gpu").indices
    print(f"{name}: {len(xb):,} x {xb.shape[1]}; {len(test):,} test queries", flush=True)
    rows = []
    for b in range(a.builds):
        if deadline.over(f"{name}, cuVS's build {b + 1}"):
            break
        t = time.perf_counter()
        built = Cagra.build(xb, metric, 64, 128)
        print(f"  cuVS's build {b + 1}: {time.perf_counter() - t:.1f} s", flush=True)
        width = next((w for w in LADDER if recall(built.search(cal, K, w), cal_truth) >= TARGET), LADDER[-1])
        found = built.search(test, K, width)
        print(f"    cuVS's search: itopk_size {width}; recall@10 {recall(found, truth):.4f}", flush=True)
        rows.append((f"cuVS's search #{b + 1}", lambda qq, built=built, width=width: built.search(qq, K, width), found))
        path = os.path.join(tempfile.mkdtemp(), "cuvs.cagra")
        cagra.save(path, built.index, include_dataset=False)       # its vectors scaled: siann takes the originals
        for label, stop in (("siann's, width alone", "none"), ("siann's, rules for the GPU", "auto")):
            index = siann.Index.from_cagra(path, metric, TARGET, xb=xb, calibration_queries=cal, backend="torch",
                                           entries="cuvs", stop=stop)
            if "gpu-graph" not in index.paths:
                print(f"    {label}: no GPU search ({index.plan})", flush=True)
                continue

            def call(qq, index=index):
                return index._ivf.search(qq, K, index.nprobe, "gpu-graph")
            found = call(test)
            gpu = index.stop["gpu"] or {}
            setting = (f", gamma {gpu['gamma']:.3f}" if gpu.get("gamma") is not None else "") + (
                f", depth {gpu['depth']}, patience {gpu['patience']}" if gpu.get("patience") else "")
            print(f"    {label}: width {index._ivf.graph.itopk}, rule {gpu.get('rule', 'none')}{setting}; "
                  f"recall@10 {recall(found, truth):.4f}", flush=True)
            rows.append((f"{label} #{b + 1}", call, found))
    if not rows:
        return
    cells = compare(rows, test, a.batches, deadline)
    print("  queries per second (median of the interleaved rounds):", flush=True)
    print("  " + " " * 36 + "".join(f"{b:>12,}" for b in a.batches), flush=True)
    for label, rates in cells.items():
        print(f"  {label:<36}" + "".join(f"{r:>12,.0f}" for r in rates), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--queries", type=int, default=10_000, help="test queries plus the calibration's")
    p.add_argument("--calibration", type=int, default=1000, help="calibration queries (fewer for a dry run)")
    p.add_argument("--builds", type=int, default=2)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000, 4000])
    p.add_argument("--dataset", choices=("sift", "glove"), default="sift",
                   help="SIFT1M (L2), or GloVe-100 (cosine; about 460 MB)")
    p.add_argument("--budget", type=float, default=1e9, help="seconds for the whole run")
    a = p.parse_args()
    deadline = Deadline(a.budget)
    from siann._cuvs import cuvs_version
    print(f"siann {siann.__version__}; cuVS {cuvs_version()}", flush=True)
    if a.dataset == "sift":
        xb, xq = load_sift()
        run("SIFT", np.ascontiguousarray(xb[:a.n]), xq, "l2", a, deadline)
    else:
        gb, gq = load_glove()
        run("GloVe-100", np.ascontiguousarray(gb[:a.n]), gq, "cosine", a, deadline)


if __name__ == "__main__":
    main()
