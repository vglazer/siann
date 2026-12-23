"""Whether the GPU's float16 IVF lists change what an IVF index finds: on a GPU, siann scans the lists as float16
copies (half the memory a scan reads); on the CPU as float32. For each dataset, recall target 0.95, an IVF index
(kind="ivf") calibrated where siann calibrates it by default (on the GPU, its float16 lists) and one calibrated on
the CPU alone (device="cpu", float32 lists), compared: the nprobe each calibration chooses; then, at the default
index's nprobe, the share of held-out queries (test queries 1,000-9,999) whose 10 nearest found differ between the
GPU's scan and the CPU's (as sets; and in order), and each scan's recall@10 against exact search. Counts only: no
timing. The same datasets, metrics and query split as choice_bench.py.

    uv run --group bench python ivf_lists_float16.py | tee results/ivf_lists_float16_mac.txt
"""
import argparse
import platform

import siann

import numpy as np
from datasets import load
from provenance import siann_label

METRIC = {"sift": "l2", "glove": "cosine", "music100": "ip", "dbpedia": "cosine"}
SIZE = {"dbpedia": 100_000}                   # choice_bench.py's DBpedia base
TARGET = 0.95
K = 10


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f[f >= 0]) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def run(name: str) -> None:
    xb, xq = load(name, 10_000)
    n = SIZE.get(name)
    xb = np.ascontiguousarray(xb[:n] if n else xb, dtype=np.float32)
    metric = METRIC[name]
    cal, held = xq[:1000], xq[1000:]
    default = siann.Index(xb, metric, recall=TARGET, kind="ivf", calibration_queries=cal)
    cpu_only = siann.Index(xb, metric, recall=TARGET, kind="ivf", calibration_queries=cal, device="cpu")
    nprobe = default.nprobe
    truth = siann.Index(xb, metric, device="cpu").search(held, K).indices
    gpu = default.search(held, K, path="gpu-query").indices
    cpu = default.search(held, K, path="cpu-query").indices
    sets = float(np.mean([set(a) != set(b) for a, b in zip(gpu, cpu, strict=True)]))
    order = float(np.mean([not np.array_equal(a, b) for a, b in zip(gpu, cpu, strict=True)]))
    print(f"{name} ({len(xb):,} x {xb.shape[1]}, {metric}): nprobe {nprobe} calibrated on the GPU (float16 lists), "
          f"{cpu_only.nprobe} on the CPU (float32)", flush=True)
    print(f"  at nprobe {nprobe}, {len(held):,} held-out queries: 10 nearest differ in {sets:.2%} of queries as sets, "
          f"{order:.2%} in order; recall@10 GPU {recall(gpu, truth):.4f}, CPU {recall(cpu, truth):.4f}", flush=True)
    if cpu_only.nprobe != nprobe:
        own = cpu_only.search(held, K, path="cpu-query").indices
        print(f"  the CPU-calibrated index at nprobe {cpu_only.nprobe}: recall@10 {recall(own, truth):.4f}",
              flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="sift,glove,music100,dbpedia")
    a = p.parse_args()
    print(f"# siann {siann_label()}, {platform.platform()}; recall target {TARGET}", flush=True)
    for name in a.datasets.split(","):
        run(name)


if __name__ == "__main__":
    main()
