"""Approximate search's routing thresholds, measured by index.tune() on an IVF at recall 0.95 over SIFT1M (L2),
GloVe-100 (cosine) and Music-100 (inner product), calibrated and timed on each dataset's own queries: the batch size
from which the GPU beats the CPU (cpu_below) and from which each device's list-major scan beats its
query-major scan (gpu_list_from, cpu_list_from). They differ with nprobe.

    uv run --group bench python ivf_routing.py
"""
import argparse

import siann

from datasets import load

PLAN = (("sift", "l2"), ("glove", "cosine"), ("music100", "ip"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--recall", type=float, default=0.95)
    a = p.parse_args()
    found = []
    for name, metric in PLAN:
        xb, xq = load(name, 5000)
        index = siann.Index(xb, metric, recall=a.recall, kind="ivf", calibration_queries=xq[:1000])
        index.tune(xq)
        print(f"{name}:\n{index.plan}\n", flush=True)
        r = index._routes
        found.append((name, index.nprobe, r["cpu_below"], r["gpu_list_from"], r["cpu_list_from"]))
    print("thresholds by dataset (10**9: never, among the batch sizes measured):")
    print(f"  {'dataset':9s} {'nprobe':>6s} {'cpu_below':>10s} {'gpu_list_from':>14s} {'cpu_list_from':>14s}")
    for name, n, c, gl, cl in found:
        print(f"  {name:9s} {n:6d} {c:10,} {gl:14,} {cl:14,}")


if __name__ == "__main__":
    main()
