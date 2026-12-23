"""Does tuning help exact search on the CPU, or hurt it? Two exact indexes over the same vectors, one on siann's
defaults and one tuned on this machine (``index.tune()`` on the first 1,000 queries: the CPU's settings and the batch
size from which exact search goes through the BLAS), each searched on the CPU's exact path (``path="cpu-exact"``),
timed together (timing.interleaved: --rounds rounds, both indexes in each, the order reversed every other round,
each round's queries rotated alike for both) at 1 query (200 distinct ones), batches of 100 (10 calls) and one batch
of 10,000, as mac_exact.py times siann's CPU. Prints each index's queries per second (median, lowest and highest
round), tuned over untuned, and what tuning chose.

    uv run --group bench python tune_check.py --case sift-l1
"""
import argparse
import json
import time
from pathlib import Path

import siann

import numpy as np
from datasets import load
from provenance import siann_label, siann_record
from timing import interleaved

CASES = {"sift": ("sift", "l2"), "sift-l1": ("sift", "l1"), "sift-linf": ("sift", "linf"),
         "glove": ("glove", "l2"), "music100": ("music100", "ip")}
K = 10
SINGLE, BATCH, CALLS, LARGE = 200, 100, 10, 10_000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="sift-l1", choices=sorted(CASES))
    p.add_argument("--rounds", type=int, default=7)
    a = p.parse_args()
    dataset, metric = CASES[a.case]
    xb, xq = load(dataset, 10_000)
    xb, xq = np.ascontiguousarray(xb), np.ascontiguousarray(xq, dtype=np.float32)
    plain = siann.Index(xb, metric)
    tuned = siann.Index(xb, metric)
    t = time.perf_counter()
    tuned.tune(xq[:1000])
    print(f"{a.case}: {len(xb):,} x {xb.shape[1]}, {metric}; siann {siann_label()}; tuned in "
          f"{time.perf_counter() - t:.1f} s", flush=True)
    print("  tuned: " + next((ln.strip() for ln in str(tuned.plan).splitlines() if "CPU" in ln or "cpu" in ln), ""),
          flush=True)
    shift = len(xq) // max(a.rounds, 1)
    out = {"case": a.case, "metric": metric, **siann_record(), "rounds": a.rounds, "rates": {}}
    for b, n in ((1, SINGLE), (BATCH, BATCH * CALLS), (LARGE, LARGE)):
        def timer(index, b=b, n=n):
            def run(r):
                q = np.roll(xq, max(r, 0) * shift, axis=0)[:n]
                start = time.perf_counter()
                for s in range(0, n, b):
                    index.search(q[s:s + b], K, path="cpu-exact")
                return n / (time.perf_counter() - start)
            return run
        st = interleaved({"untuned": timer(plain), "tuned": timer(tuned)}, a.rounds)
        out["rates"][str(b)] = {k: {"median": v.median, "low": v.low, "high": v.high} for k, v in st.items()}
        print(f"  batch {b:6,}: untuned {st['untuned']}; tuned {st['tuned']}; tuned / untuned "
              f"{st['tuned'].median / st['untuned'].median:.3f}", flush=True)
    path = Path(__file__).with_name("results") / f"tune_check_{a.case}.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"  saved {path.name}", flush=True)


if __name__ == "__main__":
    main()
