"""Whether the early-termination rules hold the recall target on queries calibration did not see: GloVe-100 and
NYTimes-256 (cosine) and Music-100 (inner product) at 64 links, siann's defaults (recall target 0.95, stop="auto",
calibration on test queries 0-999); recall@10 on queries 1,000-9,999, on the CPU and on the GPU (Apple's, where
present), each with its kept rule and with its width alone, and what each rule saves on the calibration sample. Counts
only: no timing.

    uv run --group bench python rules_calibration_check.py | tee results/rules_calibration_check_mac.txt
"""
import argparse
import platform
import time

import siann

import numpy as np
from datasets import load
from provenance import siann_label

K = 10
METRIC = {"glove": "cosine", "nytimes": "cosine", "music100": "ip"}


def recall(found, truth) -> float:
    return float(np.mean([len(set(f[f >= 0]) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def describe(tried, unit: str) -> str:
    if not tried or not tried.get("kept"):
        return "no rule kept"
    kept = tried["tried"][tried["kept"]]
    setting = (f"gamma {kept['gamma']:.3f}" if kept["gamma"] is not None else "") + (
        f" depth {kept['terminus']['depth']} patience {kept['terminus']['patience']}" if kept["terminus"] else "")
    return f"{tried['kept']} ({setting.strip()}), {1 - kept['work'] / tried['fixed_work']:.0%} less {unit}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="glove,nytimes,music100")
    a = p.parse_args()
    print(f"# siann {siann_label()}, {platform.platform()}; {time.strftime('%H:%M:%S UTC', time.gmtime())}", flush=True)
    for name in a.datasets.split(","):
        metric = METRIC[name]
        xb, xq = load(name, 10_000)
        xb = np.ascontiguousarray(xb, dtype=np.float32)
        cal, held = xq[:1000], np.ascontiguousarray(xq[1000:10_000])
        truth = siann.Index(xb, metric).search(held, K).indices
        t = time.perf_counter()
        index = siann.Index(xb, metric, recall=0.95, kind="graph", calibration_queries=cal, graph_degree=64)
        g = index._ivf.graph
        print(f"{name} ({len(xb):,} x {xb.shape[1]}, {metric}): built in {time.perf_counter() - t:.0f} s", flush=True)
        cpu_alone = (index._stop_tried or {}).get("width", g.ef)
        rows = [("CPU", describe(index._stop_tried, "distances"),
                 index.search(held, K, path="cpu-graph").indices,
                 index.search(held, K, path="cpu-graph", ef=cpu_alone, stop="none").indices)]
        if "gpu-graph" in index.paths:
            gpu_alone = int((index._stop_tried_gpu or {}).get("width", g.itopk))
            rows.append(("GPU", describe(index._stop_tried_gpu, "work"),
                         index._ivf.search(held, K, index.nprobe, "gpu-graph"),
                         index._ivf.search(held, K, index.nprobe, "gpu-graph", width=gpu_alone, rules=(None, None))))
        for where, rule, with_rule, alone in rows:
            print(f"  {where}: {rule}; held-out recall@10 with it {recall(with_rule, truth):.4f}, width alone "
                  f"{recall(alone, truth):.4f}", flush=True)


if __name__ == "__main__":
    main()
