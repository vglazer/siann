"""Probe: exact search through OpenBLAS's sgemm crashes on Windows at d=960 with 12 queries (CI, 2c19358).

Run with no argument, it runs each case in a fresh process under faulthandler, each variant of the environment in
turn, and prints one line per case: ok, wrong or died (with the exit code). With a case argument it runs that case.
"""
import os
import subprocess
import sys

CASES = [(d, nq, metric) for metric in ("l2",) for nq in (1, 2, 12) for d in (129, 256, 384, 512, 640, 768, 960)]
CASES += [(960, 12, "ip"), (960, 12, "cosine")]
VARIANTS = {
    "default": {},
    "coretype-haswell": {"OPENBLAS_CORETYPE": "Haswell"},
    "coretype-zen": {"OPENBLAS_CORETYPE": "Zen"},
    "stack-64MiB": {"RUST_MIN_STACK": str(64 << 20)},
    "one-thread": {"RAYON_NUM_THREADS": "1"},
}


def case(d: int, nq: int, metric: str) -> None:
    import faulthandler

    import numpy as np

    import siann
    faulthandler.enable()
    rng = np.random.default_rng(d * 100 + nq)
    xb = rng.standard_normal((1500, d)).astype(np.float32)
    xq = rng.standard_normal((nq, d)).astype(np.float32)
    index = siann.Index(xb, metric, device="cpu")
    index._core().set_cpu_choices(None, 1)                       # the BLAS path from one query on
    got = index.search(xq, 10, path="cpu-exact").indices
    if metric == "cosine":
        xb = xb / np.linalg.norm(xb, axis=1, keepdims=True)
        xq = xq / np.linalg.norm(xq, axis=1, keepdims=True)
    dist = -(xq @ xb.T) if metric in ("ip", "cosine") else ((xq[:, None, :] - xb[None]) ** 2).sum(-1)
    want = np.argsort(dist, axis=1, kind="stable")[:, :10]
    print("ok" if (np.sort(got, 1) == np.sort(want, 1)).mean() > 0.99 else "wrong")


def main() -> None:
    if len(sys.argv) > 1:
        d, nq, metric = sys.argv[1].split(",")
        case(int(d), int(nq), metric)
        return
    import platform

    import numpy as np
    print(platform.platform(), platform.processor(), os.cpu_count(), "cores")
    np.show_runtime()                                            # NumPy's view of the CPU's features (AVX512F?)
    for name, env in VARIANTS.items():
        for d, nq, metric in CASES:
            r = subprocess.run([sys.executable, "-X", "faulthandler", __file__, f"{d},{nq},{metric}"],
                               env={**os.environ, **env}, capture_output=True, text=True, timeout=120)
            out = r.stdout.strip().splitlines()[-1:] or [""]
            what = out[0] if r.returncode == 0 else f"died ({r.returncode:#x})"
            print(f"{name:17} d={d:4} nq={nq:2} {metric:6} {what}", flush=True)
            if r.returncode and r.stderr:
                print("   ", r.stderr.strip().splitlines()[-6:], flush=True)


if __name__ == "__main__":
    main()
