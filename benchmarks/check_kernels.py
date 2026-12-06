"""Checks siann's kernels against NumPy on small random data, for L1, L2 and L-infinity: the MLX kernels (knn_kernels.py), their
PyTorch MPS port (torch_kernels.py), the Rust CPU kernels (rust_cpu, if built) and the GPU IVFs
(ivf_torch.py, and ivf_gpu.py in a process of its own). The cases cover
dimensions that are not multiples of the kernels' tiles (7, 37, 100) and k from 1 to 64. Exits with
status 1 if any result differs. With --cpu, only the Rust kernels and IVF (through siann._cpu.Core).

A shape whose checks take more than SHAPE_SECONDS (each takes seconds, kernels compiled included) stops the run
with every thread's traceback and status 1: a Metal kernel whose compile time grows steeply with a compile-time
constant such as k shows as a stall in Apple's compiler, not as a wrong result.

    uv run --group bench python check_kernels.py
    uv run --group bench python check_kernels.py --cpu
"""
import faulthandler
import subprocess
import sys
from pathlib import Path

import siann.torch_kernels as tk
from siann.ivf_torch import TorchIVF
from siann.knn_kernels import dist, ip_knn, knn_tiled, l2_knn, select_k

import mlx.core as mx
import numpy as np
import torch
from kernel_variants import knn_fused

try:
    from siann._cpu import widen_f16

    import engine  # siann's Rust engine, through siann._cpu.Core
except ImportError:
    engine = widen_f16 = None
    print("siann._cpu not built (crates/siann-py): skipping the Rust kernels")

GPU = "--cpu" not in sys.argv
SHAPE_SECONDS = 300
ok = True
if widen_f16 is not None:
    # Every finite float16 (exponent below 31), including subnormals and both zeros, widened by the
    # Rust lists' conversion, against NumPy's; compared as bits, so that -0 and +0 differ.
    bits = np.arange(1 << 16, dtype=np.uint16)
    bits = bits[(bits >> 10) & 0x1F != 0x1F]
    got = np.array(widen_f16(bits), dtype=np.float32).view(np.uint32)
    want = bits.view(np.float16).astype(np.float32).view(np.uint32)
    same = bool(np.array_equal(got, want))
    ok &= same
    print(f"rust float16 widening, all {len(bits):,} finite values: {same}", flush=True)

rng = np.random.default_rng(1)
for n, d, nq, k in ((5000, 32, 9, 10), (20011, 128, 33, 1), (3000, 7, 5, 32), (3001, 37, 70, 10),
                    (4000, 100, 20, 10), (2500, 16, 6, 64)):
    faulthandler.dump_traceback_later(SHAPE_SECONDS, exit=True)     # a stall fails the run, at this shape
    x = rng.standard_normal((n, d), dtype=np.float32)
    q = rng.standard_normal((nq, d), dtype=np.float32)
    diff = np.abs(q[:, None, :] - x[None, :, :])
    exact = {"l1": diff.sum(axis=2), "l2": (diff ** 2).sum(axis=2), "linf": diff.max(axis=2),
             "ip": -(q.astype(np.float64) @ x.T.astype(np.float64))}
    want = {m: np.argsort(v, axis=1, kind="stable")[:, :k] for m, v in exact.items()}
    results_extra = {}
    found = {m: {} for m in exact}
    if GPU:
        xm, qm = mx.array(x), mx.array(q)
        xt, qt = torch.from_numpy(x).to("mps"), torch.from_numpy(q).to("mps")
        found["l1"]["mlx select_k"] = np.array(select_k(mx.array(exact["l1"]), k))
        for m in ("l1", "linf"):
            found[m][f"mlx {m} fused"] = np.array(knn_fused(qm, xm, k, m))
            found[m][f"mlx {m} tiled"] = np.array(knn_tiled(qm, xm, k, m))
            found[m][f"torch {m} tiled"] = tk.knn_tiled(qt, xt, k, m).cpu().numpy()
        found["l2"]["mlx l2"] = np.array(l2_knn(qm, xm, mx.sum(xm * xm, axis=1), k))
        found["l2"]["torch l2"] = tk.l2_knn(qt, xt, (xt * xt).sum(1), k).cpu().numpy()
        found["ip"]["mlx ip"] = np.array(ip_knn(qm, xm, k))
    if engine is not None:
        for m in exact:
            found[m][f"rust {m}"] = engine.exact(x, m).rows(q, k, "cpu-exact", 0, "rust")
        # The BLAS path (numpy_blas.py): NumPy's products, Rust's top-k, over blocks of the base. It ranks
        # by |x|^2 - 2 q.x in float32, whose rounding differs from NumPy's (q - x)^2 sums, so it is
        # checked by the neighbors' exact distances rather than their order.
        from numpy_blas import siann_l2
        norms = np.einsum("ij,ij->i", x, x).astype(np.float32)
        got = siann_l2(x, norms, q, k, qtile=16, block=777)
        results_extra["blas l2 (distances)"] = bool(np.allclose(
            np.sort(np.take_along_axis(exact["l2"], got, 1), axis=1),
            np.take_along_axis(exact["l2"], want["l2"], 1), rtol=1e-4, atol=1e-4))
        # IVF probing every list scans everything, so it must give the exact result. 37 centroids
        # (some lists may be empty) from rows of x.
        cents = np.ascontiguousarray(x[rng.choice(n, 37, replace=False)])
        def scan(core, qq, path, p):
            return core.rows(qq, k, path, p, "rust")
        for m, res in found.items():
            ivf = engine.ivf(x, cents, m)
            res[f"rust ivf {m}"] = scan(ivf, q, "cpu-query", 37)
            res[f"rust ivf list-major {m}"] = scan(ivf, q, "cpu-list", 37)
            # With fewer probes, both scans must agree with each other.
            results_extra[f"rust ivf scans agree {m}"] = np.array_equal(scan(ivf, q, "cpu-query", 5),
                                                                        scan(ivf, q, "cpu-list", 5))
            # A split query (spread over 4 threads) must return exactly what one thread does.
            results_extra[f"rust ivf split {m}"] = all(
                np.array_equal(scan(ivf, q, "cpu-query", p), scan(ivf, q, "cpu-split", p)) for p in (1, 5, 37))
            # uint8 lists need integer data: the same draws scaled to 0-255 and rounded, with the
            # centroids taken from it, and ties compared by the neighbors' exact distances in order.
            lo, hi = x.min(), x.max()
            xi = np.rint((x - lo) / (hi - lo) * 255).astype(np.float32)
            qi = np.rint((q - lo) / (hi - lo) * 255).astype(np.float32)
            di = np.abs(qi[:, None, :] - xi[None, :, :]).astype(np.float64)
            dm8 = {"l1": di.sum(axis=2), "l2": (di ** 2).sum(axis=2), "linf": di.max(axis=2),
                   "ip": -(qi.astype(np.float64) @ xi.astype(np.float64).T)}[m]
            want8 = np.take_along_axis(dm8, np.argsort(dm8, axis=1, kind="stable")[:, :k], 1)
            ci = np.ascontiguousarray(xi[rng.choice(n, 37, replace=False)])
            ivf8 = engine.ivf(xi, ci, m, stored="uint8")
            for name, path in (("", "cpu-query"), (" list-major", "cpu-list")):
                got8 = scan(ivf8, qi, path, 37)
                results_extra[f"rust ivf{name} u8 {m}"] = np.array_equal(np.take_along_axis(dm8, got8, 1), want8)
            # Integer queries on byte lists take the integer kernel, whose distances equal the float
            # path's exactly: a float32 index on the same integer data must return the same indices.
            # Queries that are not integers fall back to the float path, matching it too.
            ivf32 = engine.ivf(xi, ci, m)
            qf = qi + 0.5
            results_extra[f"rust ivf u8 integer kernel = float {m}"] = all(
                np.array_equal(scan(ivf8, qq, path, p), scan(ivf32, qq, path, p))
                for qq in (qi, qf) for p in (1, 5, 37) for path in ("cpu-query", "cpu-split"))
            # integer data ties often: split must still match one thread index for index
            results_extra[f"rust ivf split u8 {m}"] = all(
                np.array_equal(scan(ivf8, qi, "cpu-query", p), scan(ivf8, qi, "cpu-split", p)) for p in (1, 5, 37))
            try:
                engine.ivf(x, cents, m, stored="uint8")
                results_extra[f"rust u8 rejects non-integer data {m}"] = False
            except ValueError:
                results_extra[f"rust u8 rejects non-integer data {m}"] = True
            if GPU:
                tivf = TorchIVF(x, cents, m)
                res[f"torch ivf {m}"] = tivf.search(q, k, 37)
                res[f"torch ivf list-major {m}"] = tivf.search_list_major(q, k, 37)
    results = {name: np.array_equal(got, want[m]) for m, res in found.items() for name, got in res.items()}
    results |= results_extra
    errs = {f"{lib} {m}": float(np.abs(fn(m) - exact[m]).max())
            for m in ("l1", "linf")
            for lib, fn in (("mlx", lambda m: np.array(dist(qm, xm, m))),
                            ("torch", lambda m: tk.dist(qt, xt, m).cpu().numpy()))} if GPU else {}
    if GPU:
        # L-infinity takes no sums, so its distances must be exact, not merely close.
        results["linf distances exact"] = errs["mlx linf"] == 0.0 and errs["torch linf"] == 0.0
    ok &= all(results.values())
    print(f"n={n} d={d} q={nq} k={k}: " + ", ".join(f"{name} {r}" for name, r in results.items())
          + "; tiled distance error " + ", ".join(f"{name} {e:.1e}" for name, e in errs.items()), flush=True)
faulthandler.cancel_dump_traceback_later()
# MLX's IVF (ivf_gpu.py --check), in its own process, held to the same limit per shape.
if GPU:
    try:
        ok &= subprocess.run([sys.executable, str(Path(__file__).with_name("ivf_gpu.py")), "--check"], check=False,
                             timeout=3 * SHAPE_SECONDS).returncode == 0
    except subprocess.TimeoutExpired:
        print(f"ivf_gpu.py --check: still running after {3 * SHAPE_SECONDS} s (its 3 shapes), stopped", flush=True)
        ok = False
sys.exit(0 if ok else 1)
