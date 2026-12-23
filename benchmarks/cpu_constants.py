"""Two fixed choices of siann's CPU search, timed at other values (the index's
siann._cpu.Core.set_cpu_choices), interleaved
(timing.interleaved), on SIFT1M (L2) and Music-100 (inner product):

  split: a single query on the IVF's cpu-split path, at threads/pieces (ivf::SPLIT, ivf::SPLIT_TASKS), IVFs at
         recall 0.95 and 0.99; 15 rounds of 300 distinct queries; relative to 4 threads in 4 pieces.
  blas-from: exact search through siann's kernel or through the BLAS at small batch sizes (products::BLAS_FROM);
         9 rounds, distinct queries each round.

On Linux, run with a wheel that links siann's OpenBLAS, as the released wheels do (built with
--features siann/openblas); the script refuses one that does not. With --synthetic, where the datasets are not at
hand (GitHub's runners), 1,000,000 clustered vectors (x86_cpu.py's) in 128 and in 100 dimensions take the places
of SIFT1M and Music-100, by L2 and inner product.

    uv run --group bench python cpu_constants.py split
    uv run --group bench python cpu_constants.py blas-from [--synthetic]
"""
import sys
import time

import siann
from siann import _cpu

from provenance import siann_label
from timing import interleaved

SPLITS = [(4, 4), (4, 8), (4, 16), (4, 32), (8, 8), (8, 16), (8, 32), (2, 8), (2, 16)]   # (threads, pieces)
BATCHES = (1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 64)
DATA = (("sift", "l2"), ("music100", "ip"))
SYNTHETIC = {"sift": 128, "music100": 100}            # each dataset's dimension, for --synthetic


def load_data(ds: str, synthetic: bool):
    """The dataset's base vectors and 10,000 queries, or as many clustered vectors in its dimension."""
    if not synthetic:
        from datasets import load  # h5py: not on GitHub's runners
        return load(ds, 10000)
    import numpy as np
    from x86_cpu import INTRINSIC, clustered
    rng = np.random.default_rng(0)
    w = rng.standard_normal((INTRINSIC, SYNTHETIC[ds]), dtype=np.float32)
    centers = 2 * rng.standard_normal((100, INTRINSIC), dtype=np.float32)
    return clustered(1_000_000, rng, centers, w), clustered(10_000, rng, centers, w)


def split(synthetic: bool = False) -> None:
    for ds, metric in DATA:
        xb, xq = load_data(ds, synthetic)
        for recall in (0.95, 0.99):
            index = siann.Index(xb, metric, recall=recall, kind="ivf", calibration_queries=xq[:1000])

            def case(threads, tasks, index=index, xq=xq):
                def run(r):
                    index._core().set_cpu_choices(split=(threads, tasks))
                    qs = xq[1000 + (r % 25) * 300: 1000 + (r % 25) * 300 + 300]
                    t = time.perf_counter()
                    for q in qs:
                        index.search(q, 10, path="cpu-split", device="cpu")
                    return (time.perf_counter() - t) / len(qs) * 1e6
                return run
            res = interleaved({s: case(*s) for s in SPLITS}, rounds=15)
            base = res[(4, 4)].median
            print(f"{ds} {recall}: us per query (threads/pieces), ratio to 4/4 ({base:.0f} us): " + "; ".join(
                f"{th}/{ta}: {s.median / base:.2f} [{s.low / base:.2f}, {s.high / base:.2f}]"
                for (th, ta), s in res.items()), flush=True)


def blas_from(synthetic: bool = False) -> None:
    for ds, metric in DATA:
        xb, xq = load_data(ds, synthetic)
        index = siann.Index(xb, metric, kind="exact")
        print(f"{ds if not synthetic else f'clustered, {xb.shape[1]} dimensions'} {metric}: ms per query, median [min, max] over 9 rounds; BLAS / kernel", flush=True)
        for b in BATCHES:
            calls = max(2, 32 // b)

            def case(cut, b=b, calls=calls, index=index, xq=xq):
                def run(r):
                    index._core().set_cpu_choices(blas_from=cut)
                    start = 1000 + (r % 20) * 400
                    t = time.perf_counter()
                    for i in range(calls):
                        index.search(xq[start + i * b: start + (i + 1) * b], 10, device="cpu")
                    return (time.perf_counter() - t) / (calls * b) * 1e3
                return run
            res = interleaved({"blas": case(1), "kernel": case(10**9)}, rounds=9)
            bl, ke = res["blas"], res["kernel"]
            print(f"  {b:>3}: BLAS {bl.median:.2f} [{bl.low:.2f}, {bl.high:.2f}], kernel {ke.median:.2f} "
                  f"[{ke.low:.2f}, {ke.high:.2f}]; {bl.median / ke.median:.2f}", flush=True)


if __name__ == "__main__":
    if not _cpu.blas_available():
        sys.exit("this siann links no BLAS: build it with --features siann/openblas, as the released wheels are")
    import os
    import platform
    synthetic = "--synthetic" in sys.argv
    print(f"siann {siann_label()}; {platform.machine()}, {os.cpu_count()} CPUs, {_cpu.cpu_threads()} threads"
          + ("; synthetic data" if synthetic else ""), flush=True)
    {"split": split, "blas-from": blas_from}[sys.argv[1]](synthetic)
