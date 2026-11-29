"""siann's IVF on an NVIDIA GPU (siann.ivf_triton): its two scans, siann's Triton kernel and PyTorch's built-in
operations, on the lists siann.Index builds (gpu="torch", kind="ivf", nprobe calibrated on 1,000 of SIFT's
queries apart from the test queries), at recall targets 0.95 and 0.99, on SIFT's first --n vectors (lists as
bytes, as siann stores SIFT). First the check, on small Gaussian data: both scans' neighbors are the CPU IVF's,
every metric. Then recall@10 and queries per second at the calibrated nprobe: each scan, siann's IVF on the CPU,
and FAISS's GPU IVF (GpuIndexIVFFlat, as many lists, the smallest nprobe reaching the recall siann's scan reached),
timed after siann's rows. Last, the graph build's step: each of 20,000 base vectors' 64 nearest (k = 65, nprobe
16, as siann._graph_build), by the Triton scan against exact search on the GPU.

    python nvidia_ivf.py --budget 200              # on an NVIDIA GPU (Kaggle, Colab); with nvidia_graph.py
    SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1 python nvidia_ivf.py --gaussian --n 3000 --queries 140 \\
        --calibration 40 --batches 4 16 --targets 0.9 --build-rows 40    # a dry run of this code, anywhere
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import time

import siann
from siann._ivf import IVF
from siann.ivf_triton import CudaIVF

import numpy as np
from nvidia_graph import Deadline, Faiss, load_sift, rate, recall

K = 10


def check(device: str) -> None:
    rng = np.random.default_rng(4)
    xb = rng.standard_normal((3000, 20)).astype(np.float32)
    xq = rng.standard_normal((40, 20)).astype(np.float32)
    print(f"  check on {device}: 3,000 x 20 Gaussian, 40 queries, 40 lists", flush=True)
    for metric in ("l2", "ip", "l1", "linf"):
        ivf = IVF(xb, metric, 40, "float", "cpu", gpu=None)
        g = CudaIVF(xb, ivf.built, metric, "float32", device=device)
        for k, nprobe in ((10, 5), (33, 40)):
            want = ivf.search(xq, k, nprobe, "cpu-query")
            for scan in ("triton", "torch"):
                got = g.search(xq, k, nprobe, scan)
                same = np.mean([len(set(a) & set(b)) / k for a, b in zip(got, want, strict=True)])
                print(f"    {metric:4s} k {k:2d} nprobe {nprobe:2d} {scan:6s}: the CPU IVF's neighbors {same:.4f}",
                      flush=True)
                assert same >= 0.999


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=200_000)
    a.add_argument("--queries", type=int, default=10_000, help="test queries plus the calibration's")
    a.add_argument("--calibration", type=int, default=1000)
    a.add_argument("--budget", type=float, default=200)
    a.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    a.add_argument("--batches", type=int, nargs="+", default=[100, 1000])
    a.add_argument("--build-rows", type=int, default=20_000, help="base vectors whose 64 nearest are timed")
    a.add_argument("--gaussian", action="store_true", help="Gaussian stand-in data, for a dry run")
    args = a.parse_args()
    deadline = Deadline(args.budget)
    import torch
    device = os.environ.get("SIANN_TORCH_DEVICE", "cuda")
    check(device)
    t0 = time.perf_counter()
    if args.gaussian:                    # a dry run: routing timed at 1-4 queries (Triton's interpreter is slow)
        from siann import _ivf
        _ivf.ROUTE_BATCHES = (1, 2, 4)
        rng = np.random.default_rng(0)
        xb = rng.standard_normal((args.n, 16), dtype=np.float32)
        xq = rng.standard_normal((args.queries, 16), dtype=np.float32)
    else:
        xb, xq = load_sift()
    xb, xq = np.ascontiguousarray(xb[:args.n]), np.ascontiguousarray(xq[:args.queries])
    cal, test = xq[:args.calibration], xq[args.calibration:]
    name = torch.cuda.get_device_name() if device == "cuda" else "PyTorch's CPU device"
    print(f"\n{name}: {'Gaussian' if args.gaussian else 'SIFT'}'s first {len(xb):,} vectors, {len(test):,} test "
          f"queries, {len(cal):,} for calibration ({time.perf_counter() - t0:.0f} s so far)", flush=True)
    exact = siann.Index(xb, "l2", gpu="torch")
    truth = exact.search(test, K, device="gpu").indices
    head = "".join(f"{f'batch {b:,}':>13s}" for b in args.batches)
    out = [f"\n  recall@10 and queries per second; {'':36s}{head}"]

    def row(label, call, found):
        cells = []
        for b in args.batches:
            if deadline.over(f"{label}, batch {b:,}"):
                return
            cells.append(rate(call, test, b) if 2 * b <= len(test) else float("nan"))
        out.append(f"    {label:56s} recall {recall(found, truth):.3f}" + "".join(f"{c:>13,.0f}" for c in cells))
        print(out[-1], flush=True)

    faiss = Faiss(xb, test, truth, deadline, row)
    gpu = None
    for target in args.targets:
        if deadline.over(f"the build at {target}"):
            break
        t = time.perf_counter()
        index = siann.Index(xb, "l2", gpu="torch", recall=target, kind="ivf", calibration_queries=cal)
        nprobe = index.nprobe
        storage = "uint8" if index._storage == "uint8" else "float16"
        t1 = time.perf_counter()
        gpu = CudaIVF(xb, index._ivf.built, "l2", storage, device=device)
        print(f"\n  siann.Index at recall={target}, kind='ivf': built in {t1 - t:.1f} s, nprobe {nprobe} of "
              f"{index._ivf.nlist:,} lists; on the GPU ({storage}) in {time.perf_counter() - t1:.1f} s", flush=True)
        reached = None
        for scan in ("triton", "torch"):
            found = gpu.search(test, K, nprobe, scan)
            reached = reached or recall(found, truth)
            row(f"siann's IVF on the GPU, {scan} scan (nprobe {nprobe})",
                lambda qq, scan=scan: gpu.search(qq, K, nprobe, scan), found)
        row(f"siann's IVF on the CPU (nprobe {nprobe})", lambda qq: index.search(qq, K, device="cpu"),
            index.search(test, K, device="cpu").indices)
        faiss.ivf_row(reached)
    if gpu is not None and not deadline.over("the graph build's step"):
        rows = xb[np.random.default_rng(1).choice(len(xb), min(args.build_rows, len(xb)), replace=False)]
        knn = gpu.search(rows[:256], 65, 16, "triton")
        t = time.perf_counter()
        knn = gpu.search(rows, 65, 16, "triton")
        ivf_rate = len(rows) / (time.perf_counter() - t)
        ex = exact.search(rows[:256], 65, device="gpu").indices
        t = time.perf_counter()
        ex = exact.search(rows, 65, device="gpu").indices
        exact_rate = len(rows) / (time.perf_counter() - t)
        share = np.mean([len(set(f) & set(e)) / 65 for f, e in zip(knn, ex, strict=True)])
        out.append(f"\n  the graph build's step, each of {len(rows):,} base vectors' 64 nearest (k = 65): Triton IVF "
                   f"scan at nprobe 16 {ivf_rate:,.0f}/s (holding {share:.3f} of the true ones), exact search "
                   f"on the GPU {exact_rate:,.0f}/s; for all {len(xb):,}: {len(xb) / ivf_rate:.1f} s against "
                   f"{len(xb) / exact_rate:.1f} s")
        print(out[-1], flush=True)
    faiss.flat_row()
    print("\n".join(out), flush=True)


if __name__ == "__main__":
    main()
