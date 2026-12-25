"""siann's Triton graph search on an NVIDIA GPU at 32 and 64 links per vector, and with the early-termination rules
against without, through siann.Index (backend="torch", kind="graph", siann's builder): on SIFT's first --n vectors
(or GloVe-100's, --dataset glove), recall target 0.95, calibration on 1,000 queries apart from the test queries. Rows:
32 links, width alone; 64 links, width alone; 64 links, the rules calibration tunes for the GPU (stop="auto");
each built --builds times (a build varies), the builds alternated. With --rows rules, one 64-link graph a build
(stop="auto"), timed with its rules for the GPU and with its width alone (the width calibrated without them): the
rules' effect on one graph, no rebuild between the two. The timing has its own allowance (--timing-budget), so that
builds that run long cannot leave it skipped. For each row its GPU width, the rule kept and
recall@10 on the test queries; then queries per second through the pinned path "gpu-graph", every row timed
together (nvidia_graph.compare: timing.interleaved, ROUNDS rounds, the order reversed every other round).

    python nvidia_degree_rules.py --budget 600            # on an NVIDIA GPU (Kaggle, Colab)
    SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1 python nvidia_degree_rules.py --gaussian --n 3000 --queries 140 --calibration 40 \\
        --builds 1 --batches 1 16    # a dry run of this code, anywhere
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import time

import siann

import numpy as np
from nvidia_graph import Deadline, K, compare, download, load_sift, recall

TARGET = 0.95
GLOVE_URL = "http://ann-benchmarks.com/glove-100-angular.hdf5"
ROWS = (("32 links, width alone", 32, "none"), ("64 links, width alone", 64, "none"),
        ("64 links, rules for the GPU", 64, "auto"))


def load_glove() -> tuple[np.ndarray, np.ndarray]:
    import h5py
    if not os.path.exists("glove.hdf5"):
        download(GLOVE_URL, "glove.hdf5")
    with h5py.File("glove.hdf5", "r") as f:
        return np.asarray(f["train"], dtype=np.float32), np.asarray(f["test"], dtype=np.float32)


def run(name: str, xb: np.ndarray, xq: np.ndarray, metric: str, a, deadline: Deadline) -> None:
    cal, test = xq[:a.calibration], xq[a.calibration:a.queries]
    truth = siann.Index(xb, metric, backend="torch").search(test, K, device="gpu").indices
    print(f"{name}: {len(xb):,} x {xb.shape[1]}, {metric}; {len(test):,} test queries", flush=True)
    rows = []
    for b in range(a.builds):
        if a.rows == "rules":                      # one graph: its rules for the GPU, and its width alone
            if deadline.over(f"{name} build {b + 1}"):
                continue
            t = time.perf_counter()
            index = siann.Index(xb, metric, recall=TARGET, kind="graph", calibration_queries=cal, backend="torch",
                                graph_builder="siann", graph_degree=64, stop="auto")
            g = index._ivf.graph
            if "gpu-graph" not in index.paths:
                print(f"  build {b + 1}: no GPU search ({index.plan})", flush=True)
                continue
            tried = getattr(index, "_stop_tried_gpu", None) or {}
            alone = int(tried.get("width", g.itopk))
            gpu = index.stop["gpu"] or {}
            setting = (f", gamma {gpu['gamma']:.3f}" if gpu.get("gamma") is not None else "") + (
                f", depth {gpu['depth']}, patience {gpu['patience']}" if gpu.get("patience") else "")

            def with_rules(qq, index=index):
                return index._ivf.search(qq, K, index.nprobe, "gpu-graph")

            def width_alone(qq, index=index, alone=alone):
                return index._ivf.search(qq, K, index.nprobe, "gpu-graph", width=alone, rules=(None, None))
            print(f"  64 links, build {b + 1}: built in {time.perf_counter() - t:.1f} s; GPU rule "
                  f"{gpu.get('rule', 'none')}{setting}, width {g.itopk} (a cap), {alone} alone", flush=True)
            for label, call in (("width alone", width_alone), ("rules for the GPU", with_rules)):
                found = call(test)
                print(f"    {label}: recall@10 {recall(found, truth):.4f}", flush=True)
                rows.append((f"64 links, {label} #{b + 1}", call, found))
            continue
        for label, degree, stop in (ROWS if b % 2 == 0 else ROWS[::-1]):
            if deadline.over(f"{name} build {b + 1}, {label}"):
                continue
            t = time.perf_counter()
            index = siann.Index(xb, metric, recall=TARGET, kind="graph", calibration_queries=cal, backend="torch",
                                graph_builder="siann", graph_degree=degree, stop=stop)
            g = index._ivf.graph
            if "gpu-graph" not in index.paths:
                print(f"  {label}, build {b + 1}: no GPU search ({index.plan})", flush=True)
                continue

            def call(qq, index=index):
                return index._ivf.search(qq, K, index.nprobe, "gpu-graph")
            found = call(test)
            gpu = index.stop["gpu"] or {}
            rule = gpu.get("rule", "none")
            setting = (f", gamma {gpu['gamma']:.3f}" if gpu.get("gamma") is not None else "") + (
                f", depth {gpu['depth']}, patience {gpu['patience']}" if gpu.get("patience") else "")
            print(f"  {label}, build {b + 1}: built in {time.perf_counter() - t:.1f} s; GPU width {g.itopk}, rule "
                  f"{rule}{setting}; recall@10 {recall(found, truth):.4f}", flush=True)
            rows.append((f"{label} #{b + 1}", call, found))
    if not rows:
        return
    cells = compare(rows, test, a.batches, Deadline(a.timing_budget))   # its own allowance: never skipped by the builds
    print("  queries per second, gpu-graph (median of the interleaved rounds):", flush=True)
    print("  " + " " * 34 + "".join(f"{b:>12,}" for b in a.batches), flush=True)
    for label, rates in cells.items():
        print(f"  {label:<34}" + "".join(f"{r:>12,.0f}" for r in rates), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--queries", type=int, default=10_000, help="test queries plus the calibration's")
    p.add_argument("--calibration", type=int, default=1000, help="calibration queries (fewer for a dry run)")
    p.add_argument("--builds", type=int, default=2)
    p.add_argument("--rows", choices=("all", "rules"), default="all",
                   help="all: 32 and 64 links, width alone and with the rules (a graph each); rules: one 64-link graph "
                        "a build, timed with its rules for the GPU and with its width alone")
    p.add_argument("--timing-budget", type=float, default=600, help="seconds for the timing, apart from the builds")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000, 4000])
    p.add_argument("--dataset", choices=("sift", "glove"), default="sift",
                   help="SIFT1M (L2), or GloVe-100 (cosine; about 460 MB)")
    p.add_argument("--gaussian", action="store_true", help="Gaussian vectors instead (a dry run)")
    p.add_argument("--budget", type=float, default=1e9, help="seconds for the whole run")
    a = p.parse_args()
    deadline = Deadline(a.budget)
    import torch
    print(f"siann {siann.__version__}; {torch.cuda.get_device_name() if torch.cuda.is_available() else 'no CUDA'}",
          flush=True)
    if a.gaussian:
        rng = np.random.default_rng(0)
        run("Gaussian", rng.standard_normal((a.n, 32), dtype=np.float32),
            rng.standard_normal((a.queries, 32), dtype=np.float32), "l2", a, deadline)
        return
    if a.dataset == "sift":
        xb, xq = load_sift()
        run("SIFT", np.ascontiguousarray(xb[:a.n]), xq, "l2", a, deadline)
    else:
        gb, gq = load_glove()
        run("GloVe-100", np.ascontiguousarray(gb[:a.n]), gq, "cosine", a, deadline)


if __name__ == "__main__":
    main()
