"""siann's Rust exact kernel (through siann._cpu.Core, pinned to it) on small batches: queries per second at batch
sizes from 1 to 1,024 on SIFT1M, by L1, L-infinity and L2 (median of 3 calls after a warm-up), and its outputs, saved
with --save and checked bit for bit with --compare, so that a change to how the kernel divides work among threads can
be checked to return identical neighbors. (results/cpu_small_batch_ab.txt, which times one thread per 32 queries
against small batches also divided among threads by ranges of the base vectors, the way the kernel now always runs,
was measured with this script's --ab before the per-structure bindings were removed: see the repository's history.)

    uv run --group bench python cpu_small_batch.py --save before.npz
    uv run --group bench python cpu_small_batch.py --compare before.npz
"""
import argparse
import os
import time

import engine
import numpy as np
from datasets import load

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
K = 10


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="sift")
    p.add_argument("--metrics", default="l1,linf,l2")
    p.add_argument("--save", help="write every output here (.npz)")
    p.add_argument("--compare", help="check every output against this file (.npz)")
    a = p.parse_args()
    xb, xq = load(a.dataset, max(BATCHES))
    print(f"{a.dataset}: {len(xb):,} x {xb.shape[1]}, {os.cpu_count()} CPU threads; queries per second")
    print(f"  {'metric':6s}" + "".join(f"{b:>9,}" for b in BATCHES))
    outputs = {}
    for m in a.metrics.split(","):
        index = engine.exact(xb, m)
        rates = []
        for b in BATCHES:
            q = engine.f32(xq[:b])
            outputs[f"{m}_{b}"] = index.rows(q, K, "cpu-exact", 0, "rust")
            times = []
            for _ in range(3):
                t = time.perf_counter()
                index.rows(q, K, "cpu-exact", 0, "rust")
                times.append(time.perf_counter() - t)
            rates.append(b / sorted(times)[1])
        print(f"  {m:6s}" + "".join(f"{r:9,.0f}" for r in rates), flush=True)
    if a.save:
        np.savez(a.save, **outputs)
    if a.compare:
        ref = np.load(a.compare)
        bad = [key for key in outputs if not np.array_equal(outputs[key], ref[key])]
        print(f"\noutputs identical to {os.path.basename(a.compare)}: "
              f"{'all ' + str(len(outputs)) if not bad else 'NO, differ: ' + ', '.join(bad)}")


if __name__ == "__main__":
    main()
