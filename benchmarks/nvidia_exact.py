"""siann's exact search on an NVIDIA GPU (backend="torch": cuBLAS through torch.matmul for L2, cosine and inner
product, siann's Triton kernel for L1 and L-infinity) against FAISS's GPU brute force (GpuIndexFlat, the base
kept on the GPU), on Gaussian vectors. First the check: siann's neighbors on the GPU equal its CPU's, every
metric. Then queries per second, each library pinned to the GPU, at each batch size: a warm-up call, then
distinct batches of queries for at least MIN_TIMED seconds; FAISS timed after siann (its OpenMP threads set to
sleep when idle). And the share of FAISS's neighbors siann also finds (ties may differ).

    python nvidia_exact.py --budget 200         # on an NVIDIA GPU (Kaggle, Colab)
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import time

import siann
from siann import _backends

import numpy as np
from provenance import siann_label
from timing import interleaved

K = 10
MIN_TIMED = 0.5          # seconds of timed calls per measurement, at least (shared among interleaved rounds)
ROUNDS = 3               # interleaved rounds of siann and FAISS at each batch size


class Deadline:
    """A limit on the whole run: each step checks it first, and once past, says what it skipped."""

    def __init__(self, seconds):
        self.end = time.perf_counter() + seconds

    def over(self, what):
        if time.perf_counter() < self.end:
            return False
        print(f"  out of time: {what} skipped", flush=True)
        return True


def rate(call, q, b, seconds=MIN_TIMED):
    """Queries per second: a warm-up call, then distinct batches of b for at least ``seconds``."""
    call(q[:b])
    done, start, s = 0, time.perf_counter(), b
    while time.perf_counter() - start < seconds or done == 0:
        if s + b > len(q):
            s = b
        call(q[s:s + b])
        s, done = s + b, done + b
    return done / (time.perf_counter() - start)


def gpu_ms(fn, reps=5):
    """Milliseconds per call on the GPU: the median of ``reps`` synchronized calls after a warm-up."""
    import torch
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return 1e3 * float(np.median(times))


def breakdown(xb, xq, batches, indexes, deadline) -> None:
    """Where L2's time goes at each batch size: the bare product q.x (cuBLAS), the L2 distance matrix as
    torch.addmm forms it (|x|^2 - 2 q.x, an extra pass over the matrix) and torch.topk over it, siann's Triton
    selection forming the distance from the bare product as it reads it, and Index.search in all (its calls of
    at most 256 queries, the copies to and from the GPU, the exact scores)."""
    from siann.triton_kernels import distance_matrix, select_k

    import torch
    if not torch.cuda.is_available() or deadline.over("the breakdown"):
        return
    x = torch.from_numpy(xb).cuda()
    norms = (x * x).sum(1)
    print("\n  where L2's time goes, milliseconds per batch (the GPU synchronized)", flush=True)
    print(f"    {'batch':>6s} {'product':>8s} {'addmm':>8s} {'topk':>8s} {'Triton':>8s} {'Index.search':>13s}",
          flush=True)
    for b in batches:
        q = torch.from_numpy(xq[:b]).cuda()
        dist, prod = distance_matrix(x, norms, q, "l2"), q @ x.T
        p = gpu_ms(lambda q=q: q @ x.T)
        m = gpu_ms(lambda q=q: distance_matrix(x, norms, q, "l2"))
        tk = gpu_ms(lambda dist=dist: torch.topk(dist, K, dim=1, largest=False, sorted=True))
        tr = gpu_ms(lambda prod=prod: select_k(prod, K, norms, 1))
        total = gpu_ms(lambda b=b: indexes["l2"].search(xq[b:2 * b], K, device="gpu"))
        print(f"    {b:>6,} {p:>8.2f} {m:>8.2f} {tk:>8.2f} {tr:>8.2f} {total:>13.2f}", flush=True)
        del dist, prod


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200_000)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--batches", default="1,100,1000")
    p.add_argument("--budget", type=float, default=200)
    p.add_argument("--untuned", action="store_true", help="siann's defaults, without index.tune()")
    a = p.parse_args()
    deadline = Deadline(a.budget)
    batches = [int(b) for b in a.batches.split(",")]
    rng = np.random.default_rng(0)
    xb = rng.standard_normal((a.n, a.d), dtype=np.float32)
    xq = rng.standard_normal((max(batches) * 6, a.d), dtype=np.float32)
    backend = _backends.get("torch")
    import torch
    name = torch.cuda.get_device_name() if torch.cuda.is_available() else backend.device()
    print(f"siann {siann_label()}, {backend.label} on {name}; {a.n:,} Gaussian vectors, {a.d} dimensions, "
          f"k = {K}", flush=True)

    indexes = {}
    print("\n  the check: siann's neighbors on the GPU against its CPU's, 200 queries", flush=True)
    for metric in siann.METRICS:
        if deadline.over(f"the check from {metric}"):
            return
        index = siann.Index(xb, metric, backend="torch")
        if not a.untuned:                           # exact search measures this machine only when asked
            index.tune(xq[:1000])
        t = time.perf_counter()
        gpu = index.search(xq[:200], K, device="gpu").indices
        cpu = index.search(xq[:200], K, device="cpu").indices
        same = np.mean([np.array_equal(g, c) for g, c in zip(gpu, cpu, strict=True)])
        print(f"    {metric:7s} identical on {same:.0%} of queries ({time.perf_counter() - t:.1f} s)", flush=True)
        indexes[metric] = index

    print("\n  queries per second, on the GPU", flush=True)
    print(f"    {'metric':7s} {'batch':>6s} {'siann':>10s}", flush=True)
    ours = {}
    for metric, index in indexes.items():
        for b in batches:
            if deadline.over(f"siann's timing from {metric}, batch {b}"):
                break
            ours[metric, b] = rate(lambda q, index=index: index.search(q, K, device="gpu"), xq, b)
            print(f"    {metric:7s} {b:>6,} {ours[metric, b]:>10,.0f}", flush=True)

    breakdown(xb, xq, batches, indexes, deadline)
    try:
        import faiss
    except ImportError as e:
        print(f"\n  FAISS not installed ({e}): its rows skipped", flush=True)
        return
    res = faiss.StandardGpuResources()
    metrics = {"l2": faiss.METRIC_L2, "ip": faiss.METRIC_INNER_PRODUCT, "cosine": faiss.METRIC_INNER_PRODUCT,
               "l1": faiss.METRIC_L1, "linf": faiss.METRIC_Linf}
    print(f"\n  against FAISS {faiss.__version__}'s GPU brute force (GpuIndexFlat): queries per second, and the "
          "share of its neighbors siann finds", flush=True)
    print(f"    {'metric':7s} {'batch':>6s} {'siann':>10s} {'FAISS':>10s} {'ratio':>7s} {'shared':>7s}", flush=True)
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    for metric, fm in metrics.items():
        if deadline.over(f"FAISS from {metric}"):
            return
        base, queries = (unit(xb), unit(xq)) if metric == "cosine" else (xb, xq)
        flat = faiss.GpuIndexFlat(res, a.d, fm)
        flat.add(np.ascontiguousarray(base))
        theirs = flat.search(np.ascontiguousarray(queries[:200]), K)[1]
        mine = indexes[metric].search(xq[:200], K, device="gpu").indices
        shared = np.mean([len(set(m) & set(t)) / K for m, t in zip(mine, theirs, strict=True)])
        shift = len(xq) // ROUNDS
        for b in batches:
            if (metric, b) not in ours or deadline.over(f"FAISS {metric}, batch {b}"):
                continue
            # siann and FAISS timed together, interleaved, each round on the queries rotated alike (siann takes the
            # raw queries, FAISS the normalized ones for cosine)
            st = interleaved({
                "siann": lambda r, index=indexes[metric], b=b: rate(lambda q: index.search(q, K, device="gpu"),
                                                                    np.roll(xq, max(r, 0) * shift, axis=0), b,
                                                                    MIN_TIMED / ROUNDS),
                "FAISS": lambda r, flat=flat, b=b: rate(lambda q: flat.search(q, K),
                                                        np.ascontiguousarray(np.roll(queries, max(r, 0) * shift,
                                                                                     axis=0)), b, MIN_TIMED / ROUNDS),
            }, ROUNDS)
            mine_r, r = st["siann"].median, st["FAISS"].median
            print(f"    {metric:7s} {b:>6,} {mine_r:>10,.0f} {r:>10,.0f} {mine_r / r:>6.2f}x {shared:>7.4f}", flush=True)
        del flat


if __name__ == "__main__":
    main()
