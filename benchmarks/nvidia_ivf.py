"""siann's IVF on an NVIDIA GPU (siann.ivf_triton): its Triton scan, and a scan in PyTorch's built-in operations
(here: each query's probed lists gathered into one padded block, their distances, torch.topk), on the lists siann.Index builds (backend="torch", kind="ivf", nprobe calibrated on 1,000 of SIFT's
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
import torch
from nvidia_graph import ROUNDS, Deadline, Faiss, compare, load_sift, recall
from timing import interleaved

K = 10


def builtin_scan(g: CudaIVF, xq: np.ndarray, k: int, nprobe: int, budget: int = 1 << 30) -> np.ndarray:
    """The IVF's search with the scan in PyTorch's built-in operations: each query's probed lists gathered into
    one padded block of candidates, their distances, torch.topk; queries in chunks within ``budget`` bytes."""
    q = torch.from_numpy(np.ascontiguousarray(xq, dtype=np.float32)).to(g.device)
    probes = g.probe_lists(q, min(nprobe, g.nlist))
    sizes = g.offsets[1:] - g.offsets[:-1]
    longest = int(sizes.max())
    nq, d = q.shape
    nprobe = probes.shape[1]
    span = torch.arange(longest, device=g.device)
    width = nprobe * longest
    chunk = max(1, budget // max(1, width * d * 4 * 3))
    out = []
    for a in range(0, nq, chunk):
        p = probes[a:a + chunk]
        pos = g.offsets[p][:, :, None] + span                         # (queries, nprobe, longest)
        ok = (span < sizes[p][:, :, None]).reshape(len(p), width)
        pos = torch.where(ok, pos.reshape(len(p), width), 0)
        xg = g.x[pos].float()                                         # (queries, candidates, d)
        qq = q[a:a + chunk, None, :]
        if g.metric == "l2":
            dist = ((xg - qq) ** 2).sum(-1)
        elif g.metric == "ip":
            dist = -(xg * qq).sum(-1)
        elif g.metric == "l1":
            dist = (xg - qq).abs().sum(-1)
        else:
            dist = (xg - qq).abs().amax(-1)
        dist = torch.where(ok, dist, float("inf"))
        kk = min(k, width)
        val, at = torch.topk(dist, kk, dim=1, largest=False, sorted=True)
        got = torch.where(torch.isinf(val), -1, torch.gather(pos, 1, at))
        if kk < k:
            got = torch.cat([got, torch.full((len(p), k - kk), -1, device=g.device, dtype=got.dtype)], 1)
        out.append(got)
    pos = torch.cat(out)
    return torch.where(pos >= 0, g.ids[pos.clamp(min=0)], -1).cpu().numpy()


def scan(g: CudaIVF, which: str, xq, k: int, nprobe: int) -> np.ndarray:
    return g.search(xq, k, nprobe) if which == "triton" else builtin_scan(g, xq, k, nprobe)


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
            for which in ("triton", "torch"):
                got = scan(g, which, xq, k, nprobe)
                same = np.mean([len(set(a) & set(b)) / k for a, b in zip(got, want, strict=True)])
                print(f"    {metric:4s} k {k:2d} nprobe {nprobe:2d} {which:6s}: the CPU IVF's neighbors {same:.4f}",
                      flush=True)
                assert same >= 0.999


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=200_000)
    a.add_argument("--queries", type=int, default=10_000, help="test queries plus the calibration's")
    a.add_argument("--calibration", type=int, default=1000)
    a.add_argument("--budget", type=float, default=200)
    a.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    a.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000])
    a.add_argument("--build-rows", type=int, default=20_000, help="base vectors whose 64 nearest are timed")
    a.add_argument("--gaussian", action="store_true", help="Gaussian stand-in data, for a dry run")
    a.add_argument("--untuned", action="store_true", help="siann's defaults, without tune=True")
    args = a.parse_args()
    deadline = Deadline(args.budget)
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
    exact = siann.Index(xb, "l2", backend="torch")
    truth = exact.search(test, K, device="gpu").indices
    head = "".join(f"{f'batch {b:,}':>13s}" for b in args.batches)
    out = [f"\n  recall@10 and queries per second; {'':36s}{head}"]

    def group(rows):
        """The rows timed together (nvidia_graph.compare: interleaved), each printed with its recall."""
        rows = [r for r in rows if r is not None]
        cells = compare(rows, test, args.batches, deadline)
        for label, _, found in rows:
            out.append(f"    {label:56s} recall {recall(found, truth):.3f}"
                       + "".join(f"{c:>13,.0f}" for c in cells[label]))
            print(out[-1], flush=True)

    faiss = Faiss(xb, test, truth, deadline)
    gpu = None
    for target in args.targets:
        if deadline.over(f"the build at {target}"):
            break
        t = time.perf_counter()
        index = siann.Index(xb, "l2", backend="torch", recall=target, kind="ivf", calibration_queries=cal,
                            tune=not args.untuned)
        nprobe = index.nprobe
        storage = "uint8" if index._storage == "uint8" else "float16"
        t1 = time.perf_counter()
        gpu = CudaIVF(xb, index._ivf.built, "l2", storage, device=device)
        print(f"\n  siann.Index at recall={target}, kind='ivf': built in {t1 - t:.1f} s, nprobe {nprobe} of "
              f"{index._ivf.nlist:,} lists; on the GPU ({storage}) in {time.perf_counter() - t1:.1f} s", flush=True)
        reached, rows = None, []
        for which in ("triton", "torch"):
            found = scan(gpu, which, test, K, nprobe)
            reached = reached or recall(found, truth)
            rows.append((f"siann's IVF on the GPU, {which} scan (nprobe {nprobe})",
                         lambda qq, which=which, gpu=gpu: scan(gpu, which, qq, K, nprobe), found))
        rows.append((f"siann's IVF on the CPU (nprobe {nprobe})", lambda qq, index=index: index.search(qq, K, device="cpu"),
                     index.search(test, K, device="cpu").indices))
        group(rows + [faiss.ivf_case(reached)])
    if gpu is not None and not deadline.over("the graph build's step"):
        rows = xb[np.random.default_rng(1).choice(len(xb), min(args.build_rows, len(xb)), replace=False)]
        knn = gpu.search(rows, 65, 16)
        ex = exact.search(rows, 65, device="gpu").indices
        shift = len(rows) // ROUNDS

        def per_second(call):
            def run(r):                               # each round on the rows rotated alike for both
                rr = np.roll(rows, max(r, 0) * shift, axis=0)
                t = time.perf_counter()
                call(rr)
                return len(rr) / (time.perf_counter() - t)
            return run
        st = interleaved({"ivf": per_second(lambda rr: gpu.search(rr, 65, 16)),
                          "exact": per_second(lambda rr: exact.search(rr, 65, device="gpu"))}, ROUNDS)
        ivf_rate, exact_rate = st["ivf"].median, st["exact"].median
        share = np.mean([len(set(f) & set(e)) / 65 for f, e in zip(knn, ex, strict=True)])
        out.append(f"\n  the graph build's step, each of {len(rows):,} base vectors' 64 nearest (k = 65): Triton IVF "
                   f"scan at nprobe 16 {ivf_rate:,.0f}/s (holding {share:.3f} of the true ones), exact search "
                   f"on the GPU {exact_rate:,.0f}/s; for all {len(xb):,}: {len(xb) / ivf_rate:.1f} s against "
                   f"{len(xb) / exact_rate:.1f} s")
        print(out[-1], flush=True)
    group([("siann's exact search on the GPU", lambda qq: exact.search(qq, K, device="gpu"), truth),
           faiss.flat_case()])
    print("\n".join(out), flush=True)


if __name__ == "__main__":
    main()
