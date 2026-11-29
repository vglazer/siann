"""Checks a siann built with its OpenBLAS (the openblas feature) and times it: exact L2 and inner product through the
BLAS called from Rust (siann._cpu.exact_blas) against NumPy, and against the products through NumPy's BLAS ranked by
Rust (siann.blas_l2.siann_l2), on Gaussian vectors; queries per second at batches of 1, 10, 100 and 1,000.

    python scripts/openblas_check.py
"""
import platform
import time

import siann
from siann._cpu import blas_available, exact_blas, sq_norms
from siann.blas_l2 import default_tiles, siann_l2

import numpy as np

K = 10


def main() -> None:
    print(f"siann {siann.__version__} on {platform.system()} {platform.machine()}, NumPy {np.__version__}; "
          f"BLAS called from Rust: {blas_available()}", flush=True)
    assert blas_available(), "this build has no BLAS called from Rust"
    rng = np.random.default_rng(0)
    for metric in ("l2", "ip"):
        x = rng.standard_normal((20_000, 48), dtype=np.float32)
        q = rng.standard_normal((300, 48), dtype=np.float32)
        norms = sq_norms(x) if metric == "l2" else np.zeros(len(x), dtype=np.float32)
        got = exact_blas(x, np.ascontiguousarray(norms, dtype=np.float32), q, K)
        d = norms[None, :] - 2.0 * (q.astype(np.float64) @ x.T.astype(np.float64))
        want = np.argsort(d, axis=1, kind="stable")[:, :K]
        same = np.mean([len(set(a) & set(b)) / K for a, b in zip(got, want, strict=True)])
        print(f"  {metric}: {same:.4f} of NumPy's exact neighbors (float64)", flush=True)
        assert same >= 0.999
        found = siann.Index(x, metric, device="cpu").search(q, K).indices         # siann.Index takes the same path
        assert np.mean([len(set(a) & set(b)) / K for a, b in zip(found, got, strict=True)]) >= 0.999
    x = rng.standard_normal((200_000, 128), dtype=np.float32)
    q = rng.standard_normal((3_000, 128), dtype=np.float32)
    norms = np.ascontiguousarray(sq_norms(x), dtype=np.float32)

    def numpy_path(qq):
        qtile, block = default_tiles(len(qq))
        return siann_l2(x, norms, qq, K, qtile, block)

    def rust_path(qq):
        return exact_blas(x, norms, qq, K)

    print(f"\n  exact L2, 200,000 x 128, queries per second{'':4s}" + "".join(f"{f'batch {b:,}':>13s}" for b in
                                                                       (1, 10, 100, 1000)), flush=True)
    for name, fn in (("NumPy's BLAS, Rust's ranking", numpy_path), ("siann's OpenBLAS, from Rust", rust_path)):
        cells = []
        for b in (1, 10, 100, 1000):
            fn(q[:b])
            t, done, s = time.perf_counter(), 0, b
            while time.perf_counter() - t < 1.0 and s + b <= len(q):
                fn(q[s:s + b])
                s, done = s + b, done + b
            cells.append(done / (time.perf_counter() - t))
        print(f"  {name:48s}" + "".join(f"{c:>13,.0f}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
