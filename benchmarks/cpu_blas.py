"""Exact L2 search on the CPU, the two ways siann computes it: siann's own Rust kernel (siann._cpu.FlatIndex, what the
serving crate runs), the products through NumPy's BLAS ranked by Rust (siann.blas_l2.siann_l2, what the Python
package runs for L2 and inner product), and, where siann's Rust code links a BLAS (Accelerate on macOS), the same
tiles multiplied by it from Rust (siann._cpu.exact_blas). SIFT1M (or its first --n vectors), k = 10, queries per second at each batch
size, each query searched once (distinct queries in each call, calls until --seconds have passed or every query is
used); both checked to find the same neighbors up to ties.

Run as is (NumPy's OpenBLAS threads set to sleep after each call, OPENBLAS_THREAD_TIMEOUT=4, unless NumPy was
loaded already), and on Linux also with NumPy imported first, which leaves them spinning after each call:

    uv run --group bench python cpu_blas.py
    uv run --group bench python -c "import numpy, runpy; runpy.run_path('cpu_blas.py', run_name='__main__')"
"""
import argparse
import os
import platform
import sys
import time

NUMPY_FIRST = "numpy" in sys.modules
if not NUMPY_FIRST:
    os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")       # read once, when NumPy's OpenBLAS loads

import siann
from siann._cpu import FlatIndex, blas_available, exact_blas, sq_norms
from siann.blas_l2 import default_tiles, siann_l2

import numpy as np
from datasets import load

K = 10


def rate(call, q, b, seconds):
    call(q[:b])                                                       # a warm-up call
    done, s, t = 0, b, time.perf_counter()
    while (time.perf_counter() - t < seconds or done == 0) and s + b <= len(q):
        call(q[s:s + b])
        s, done = s + b, done + b
    return done / (time.perf_counter() - t)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=1_000_000)
    a.add_argument("--batches", type=int, nargs="+", default=[1, 10, 100, 1000])
    a.add_argument("--seconds", type=float, default=2.0)
    args = a.parse_args()
    numpy_first = NUMPY_FIRST
    blas = str(np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]).lower()
    spins = "openblas" in blas and os.environ.get("OPENBLAS_THREAD_TIMEOUT") is None
    xb, xq = load("sift", 10_000)
    xb = np.ascontiguousarray(xb[:args.n], dtype=np.float32)
    xq = np.ascontiguousarray(xq, dtype=np.float32)
    print(f"siann {siann.__version__}, NumPy {np.__version__}, {platform.system()} {platform.machine()}: SIFT's "
          f"first {len(xb):,}, k = {K}; {'NumPy imported first' if numpy_first else 'siann imported first'}"
          f"{', so OpenBLAS spins' if spins else ''}",
          flush=True)
    flat = FlatIndex(xb, xb.shape[1], "l2")
    norms = np.ascontiguousarray(sq_norms(xb), dtype=np.float32)

    def rust(q):
        return np.asarray(flat.search(q, K), dtype=np.int64).reshape(len(q), K)

    def blas(q):
        qtile, block = default_tiles(len(q))
        return np.asarray(siann_l2(xb, norms, q, K, qtile, block), dtype=np.int64)

    def rust_blas(q):
        return exact_blas(xb, norms, q, K)

    rows = [("siann's Rust kernel (the crate's)", rust), ("NumPy's BLAS products, Rust ranking", blas)]
    if blas_available():
        rows.append(("the BLAS called from Rust (siann::blas)", rust_blas))
    ref = blas(xq[:200])
    for name, call in rows:
        agree = np.mean([len(set(x) & set(y)) / K for x, y in zip(call(xq[:200]), ref, strict=True)])
        print(f"  {name}: {agree:.4f} of NumPy's BLAS path's neighbors on 200 queries (ties may differ)", flush=True)
    print(flush=True)
    head = "".join(f"{f'batch {b:,}':>14s}" for b in args.batches)
    print(f"  queries per second{'':34s}{head}", flush=True)
    for name, call in rows:
        cells = "".join(f"{rate(call, xq, b, args.seconds):>14,.0f}" for b in args.batches)
        print(f"  {name:52s}{cells}", flush=True)


if __name__ == "__main__":
    main()
