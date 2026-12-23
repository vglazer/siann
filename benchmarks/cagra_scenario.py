"""A graph built by cuVS alone on an NVIDIA GPU (data/sift_200k.cagra, from cuvs_export.py on a T4: SIFT's first
200,000 vectors, 64 links per vector, saved with the vectors), imported into siann on a Mac
(siann.Index.from_cagra, searched by siann alone: graph_search="siann"), calibrated to recall 0.95 on 1,000 of
SIFT's queries and timed there (Metal and the CPU), saved, then loaded by siann's Rust serving code (the crate's
Index, through siann._cpu.Core) and searched on the CPU; then grown by index.add (--grow SIFT vectors, --step at a
time, each add a merge that extends the graph by siann's extend), and measured, saved and served again. For each
path: recall@10 against exact search on 2,000 other queries, and queries per second at 1 query, batches of 100 and
of 1,000 (each pinned, distinct queries); then the Rust search's neighbors against Python's CPU search, which must
be identical.

    uv run --group bench python cagra_scenario.py          # results/cagra_scenario.txt
"""
import argparse
import time
from pathlib import Path

import siann
from siann import _cuvs
from siann._cpu import Core

import numpy as np
from datasets import load
from provenance import siann_label

K = 10
ROOT = Path(__file__).parent.parent
GRAPH = ROOT / "data" / "sift_200k.cagra"
OUT = Path(__file__).with_name("results") / "cagra_scenario.txt"


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def rate(fn, q: np.ndarray, b: int) -> float:
    fn(q[:b])                                                        # warm-up, on queries not timed
    calls = max(1, min(200 // b, (len(q) - b) // b)) if b < 1000 else 1
    t = time.perf_counter()
    for c in range(calls):
        fn(q[b + c * b:b + (c + 1) * b])
    return calls * b / (time.perf_counter() - t)


def report(index, x: np.ndarray, test: np.ndarray, name: str, say) -> None:
    """Every path's recall@10 against exact search over ``x`` and its queries per second; then the index saved,
    loaded by siann's Rust serving code and searched, its neighbors against Python's CPU search."""
    truth = siann.Index(x, "l2", device="cpu").search(test, K, path="cpu-exact").indices
    say(f"\n  recall@10 on {len(test):,} other queries, and queries per second   batch 1   batch 100  batch 1,000")
    for path in index.paths:
        found = index.search(test, K, path=path).indices
        r = recall(found, truth)
        rates = [rate(lambda q, p=path: index.search(q, K, path=p), test, b) for b in (1, 100, 1000)]
        say(f"    {path:16s} recall {r:.3f}   " + "  ".join(f"{v:10,.0f}" for v in rates))
    saved = ROOT / "data" / name
    index.save(saved)
    served = Core.load(saved)
    n, d, metric, kind, nprobe, ef, graph = served.describe()
    say(f"\n  saved and loaded by siann's Rust serving code: {n:,} x {d}, {metric}, {kind}, nprobe {nprobe}, ef {ef}, "
        f"graph {graph}")
    same = True
    for b in (1, 10, 100, 1000):
        for s in range(0, 2 * b, b):
            ids, _ = served.search(test[s:s + b], K)
            same &= np.array_equal(np.asarray(ids).reshape(-1, K), index.search(test[s:s + b], K, device="cpu").indices)
    rust = np.asarray(served.search(test, K)[0]).reshape(-1, K)
    say(f"  Rust's neighbors identical to Python's CPU search at batches of 1, 10, 100 and 1,000: {same}; "
        f"its recall@10 {recall(rust, truth):.3f}")


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--grow", type=int, default=100_000, help="SIFT vectors added after the import, by index.add")
    a.add_argument("--step", type=int, default=10_000, help="vectors per add (each a merge)")
    args = a.parse_args()
    lines = []

    def say(s: str) -> None:
        lines.append(s)
        print(s, flush=True)

    xb, xq = load("sift", 3_000)
    cal, test = xq[:1_000], xq[1_000:3_000]
    t = time.perf_counter()
    index = siann.Index.from_cagra(GRAPH, "l2", 0.95, calibration_queries=cal,
                                   graph_search="siann")                # siann alone, mlxvs installed or not
    say(f"siann {siann_label()}: imported and built in {time.perf_counter() - t:.1f} s")
    say(str(index.plan))
    x = _cuvs.read_cagra(GRAPH)["vectors"]
    report(index, x, test, "sift_200k_imported.siann", say)

    n0 = len(x)
    grown = np.ascontiguousarray(xb[:n0 + args.grow])
    say(f"\ngrown by index.add, {args.step:,} at a time, to {len(grown):,}")
    for s in range(n0, len(grown), args.step):
        t = time.perf_counter()
        index.add(grown[s:s + args.step])
        say(f"  add of {min(args.step, len(grown) - s):,} (a merge): {time.perf_counter() - t:.2f} s")
    say(str(index.plan))
    report(index, grown, test, f"sift_{len(grown) // 1000}k_grown.siann", say)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
