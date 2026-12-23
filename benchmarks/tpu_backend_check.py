"""siann's TPU backend checked on a TPU: siann.Index(backend="torch") on TorchTPU, exact search on the
TPU through siann's Pallas kernel (siann.tpu), everything else on the CPU.

Checks, each printed PASS or FAIL, then a summary:

1. siann finds the TPU, and the plan says what runs there.
2. Exact search on the TPU finds what siann's exact search on the CPU finds (ties counted as found: the two sum in
   different orders), by L2, cosine and inner product, for k = 1, 10 and 100, at batches of 1 to 5,000 (past the
   largest call size, so in several calls).
3. What the TPU's kernel does not cover runs on the CPU: L1, and k above 128.
4. An IVF index keeps its approximate searches on the CPU and offers exact search on the TPU.
5. Timing (not pass or fail): exact search's queries per second on the TPU against the CPU, interleaved (rounds,
   the order reversed every other round, other queries each round), at 100, 1,000 and 4,096 queries; the first
   call of each call size (compile included); and the batch size index.tune() measures for moving exact search
   to the TPU.

    python tpu_backend_check.py                     # on a TPU with TorchTPU, JAX and siann's 3.2 code
    python tpu_backend_check.py --emulate --n 4000  # anywhere: PyTorch's CPU device, the kernel interpreted
"""
import argparse
import statistics
import time

import numpy as np

K_LIST = (1, 10, 100)
BATCHES = (1, 7, 100, 1000, 5000)
FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def agreement(x, q, got, want, metric) -> float:
    """The share of each query's results that are at least as near as its true k-th (ties counted as found)."""
    def score(rows):
        v = x[np.maximum(rows, 0)]
        if metric == "l2":
            s = ((v - q[:, None, :]) ** 2).sum(-1)
        else:
            s = -(v * q[:, None, :]).sum(-1)
        return np.where(rows >= 0, s, np.inf)
    sg, sw = score(got), score(want)
    kth = sw.max(axis=1, keepdims=True)
    return float((sg <= kth + 1e-6 * np.abs(kth) + 1e-6).mean())         # a margin for float32 summation order


def emulate() -> None:
    """siann.tpu on PyTorch's CPU device: a stand-in for TorchTPU's jax_op runs the same JAX function, the kernel
    through Pallas's interpreter, and PyTorch's backend reports the device "tpu"."""
    from siann import _backends, tpu

    import jax.numpy as jnp
    import torch

    def stand_in(name, fn):
        def op(x, norms, q):
            return torch.from_numpy(np.array(fn(jnp.asarray(x.numpy()), jnp.asarray(norms.numpy()),
                                                jnp.asarray(q.numpy()))))
        return op
    tpu.DEVICE, tpu.INTERPRET, tpu.jax_op = "cpu", True, stand_in
    tpu._op.cache_clear()
    _backends.get("torch").device = lambda: "tpu"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200_000, help="base vectors")
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--emulate", action="store_true", help="no TPU: PyTorch's CPU device, the kernel interpreted")
    a = p.parse_args()
    if a.emulate:
        emulate()
    import siann
    from siann import _backends

    from provenance import siann_label
    print(f"siann {siann_label()}; PyTorch's device: {_backends.get('torch').device()}; "
          f"{a.n:,} x {a.d} Gaussian vectors{' (emulated TPU)' if a.emulate else ''}", flush=True)
    rng = np.random.default_rng(0)
    xb = rng.standard_normal((a.n, a.d), dtype=np.float32)
    xq = rng.standard_normal((max(BATCHES) + a.rounds * 4096, a.d), dtype=np.float32)

    print("\n1. the TPU found", flush=True)
    index = siann.Index(xb, "l2", backend="torch")
    plan = str(index.plan)
    check("PyTorch's backend reports the device 'tpu'", _backends.get("torch").device() == "tpu")
    check("the plan names the TPU", "TPU found" in plan,
          next((line.strip() for line in plan.splitlines() if "TPU" in line), "no line names the TPU"))

    print("\n2. exact search on the TPU against siann's on the CPU (ties counted as found)", flush=True)
    for metric in ("l2", "cosine", "ip"):
        idx = index if metric == "l2" else siann.Index(xb, metric, backend="torch")
        xs = idx._x                                                   # cosine: the vectors as normalized
        for k in K_LIST:
            worst = 1.0
            for b in BATCHES:
                q = xq[:b]
                qs = q / np.linalg.norm(q, axis=1, keepdims=True) if metric == "cosine" else q
                got = idx.search(q, k, device="gpu").indices
                want = idx.search(q, k, path="cpu-exact").indices
                worst = min(worst, agreement(xs, qs, got, want, "l2" if metric == "l2" else "ip"))
            check(f"{metric}, k = {k}, batches {', '.join(map(str, BATCHES))}", worst >= 0.999,
                  f"worst agreement {worst:.4f}")

    print("\n3. what the TPU's kernel does not cover runs on the CPU", flush=True)
    l1 = siann.Index(xb[:20_000], "l1", backend="torch")
    check("L1: the plan says the CPU", "not l1" in str(l1.plan))
    check("L1: routed to the CPU at any batch", l1.route(4096) == "cpu")
    q = xq[:50]
    check("L1: results equal the CPU's", np.array_equal(l1.search(q, 10, device="gpu").indices,
                                                        l1.search(q, 10, path="cpu-exact").indices))
    check("k = 200: results equal the CPU's", np.array_equal(index.search(q, 200, device="gpu").indices,
                                                              index.search(q, 200, path="cpu-exact").indices))

    print("\n4. an IVF index: approximate search on the CPU, exact search on the TPU", flush=True)
    ivf = siann.Index(xb[:50_000], "l2", backend="torch", recall=0.9, kind="ivf", calibration_queries=xq[:500])
    check("the plan says approximate searches stay on the CPU",
          "approximate searches on the CPU (the TPU runs exact search alone)" in str(ivf.plan))
    gpu_paths = [x for x in ivf.paths if x.startswith("gpu")]
    check("its only TPU path is exact search", gpu_paths == ["gpu-exact"], str(gpu_paths))
    check("batches of 1 and 4,096 route to the CPU", ivf.route(1) == "cpu" and ivf.route(4096) == "cpu")

    import os

    from siann._cpu import blas_available
    print("\n5. timing (queries per second; median of interleaved rounds [lowest, highest]); the CPU: "
          f"{os.cpu_count()} CPUs, {'a BLAS linked' if blas_available() else 'no BLAS linked (a build from source: the '
          'release wheels link one, which is faster for exact search on the CPU)'}", flush=True)
    first = {}
    for b in (100, 1000, 4096):                                   # a new call size compiles once
        t = time.perf_counter()
        index.search(xq[:b], 10, device="gpu")
        first[b] = time.perf_counter() - t
        t = time.perf_counter()
        index.search(xq[b:2 * b], 10, device="gpu")
        print(f"  {b:5,} queries: first call {first[b]:.2f} s, the next {time.perf_counter() - t:.3f} s", flush=True)
    for b in (100, 1000, 4096):
        rates = {"TPU": [], "CPU": []}
        for r in range(a.rounds):
            q = xq[r * 4096:r * 4096 + b]
            for dev in (("TPU", "CPU") if r % 2 == 0 else ("CPU", "TPU")):
                t = time.perf_counter()
                if dev == "TPU":
                    index.search(q, 10, device="gpu")
                else:
                    index.search(q, 10, path="cpu-exact")
                rates[dev].append(b / (time.perf_counter() - t))
        med = {d: statistics.median(v) for d, v in rates.items()}
        print(f"  batch {b:5,}: TPU {med['TPU']:10,.0f} [{min(rates['TPU']):,.0f}, {max(rates['TPU']):,.0f}]   "
              f"CPU {med['CPU']:10,.0f} [{min(rates['CPU']):,.0f}, {max(rates['CPU']):,.0f}]   "
              f"TPU / CPU {med['TPU'] / med['CPU']:.2f}", flush=True)
    t = time.perf_counter()
    index.tune(xq[:1000])
    line = next((x.strip() for x in str(index.plan).splitlines() if "TPU found" in x), "")
    print(f"  index.tune() in {time.perf_counter() - t:.1f} s: {line}", flush=True)

    print(f"\n{'all checks passed' if not FAILED else f'{len(FAILED)} FAILED: ' + '; '.join(FAILED)}", flush=True)


if __name__ == "__main__":
    main()
