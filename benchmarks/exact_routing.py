"""siann's default thresholds for exact search (siann._cpu_choices.EXACT_GPU_FROM): where it is faster on the CPU
than on the GPU, by batch size and metric, measured by index.tune() on an exact index over SIFT1M (L2, L1,
L-infinity), GloVe-100 (cosine, inner product) and DBpedia OpenAI (cosine, L2; the first 100,000 vectors), k = 10. Each dataset's threshold moves from
siann's default only where the other device was at least 10% faster; the default is the smallest across
the datasets, so that the CPU takes only batch sizes where it was faster on every one.

    uv run --group bench python exact_routing.py
"""
import argparse

import siann

import numpy as np
from datasets import load

PLAN = (("sift", 0, ("l2", "l1", "linf")), ("glove", 0, ("cosine", "ip")), ("dbpedia", 100_000, ("cosine", "l2")))


def main() -> None:
    argparse.ArgumentParser().parse_args()
    found: dict[str, list] = {}
    for name, base, metrics in PLAN:
        xb, xq = load(name, 1024)
        if base:
            xb = np.ascontiguousarray(xb[:base])
        for m in metrics:
            index = siann.Index(xb, m)
            index.tune(xq)
            t = index._exact_gpu_from()
            print(f"{name} {m}: {next(line.strip() for line in str(index.plan).splitlines() if 'GPU found' in line)}",
                  flush=True)
            found.setdefault(m, []).append((name, t))
    print("default thresholds (the CPU below this many queries per batch; the smallest across datasets):")
    for m in siann.METRICS:
        ts = found.get(m, [])
        values = [t if t is not None else float("inf") for _, t in ts]
        best = min(values) if values else 1
        print(f"  {m:7s} {best if best != float('inf') else None}   ({', '.join(f'{n}: {t}' for n, t in ts)})")


if __name__ == "__main__":
    main()
