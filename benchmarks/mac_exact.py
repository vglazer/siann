"""Exact search on a Mac against FAISS, every path pinned: siann's exact search on the CPU and on the GPU
(`search(path="cpu-exact")`, `path="gpu-exact"`), against FAISS's flat index on the CPU and, for L2 and inner
product, on the GPU through Metal; queries per second at 1 query, batches of 100 and one batch of 10,000, each
query searched once after a warm-up on others, the paths in one process interleaved (timing.interleaved: --rounds
rounds, every path in each, the order reversed every other round, each round's queries rotated alike for every
path; the median and the lowest and highest round). siann's neighbors are checked against FAISS's (ties counted as
found). FAISS's GPU exact search runs in calls of at most 1,000 queries against a million vectors, and stops if
the machine's free memory runs low (its GPU memory is counted outside the process and returned only when it ends,
so it runs in a process of its own: --sides faiss-gpu; see faiss_metal.py). siann's index is tuned on this machine
(`index.tune()` on the first 1,000 queries: the batch size from which exact search goes through BLAS, and the GPU's
threshold); --untuned keeps siann's defaults, saved apart (`mac_exact_<case>_untuned.json`).

Cases: sift (L2), glove (cosine: served normalized, searched by L2), music100 (inner product), sift-l1 (L1),
gaussian-linf (L-infinity, 200,000 Gaussian vectors of 128 dimensions).

    uv run --group bench python mac_exact.py --case sift --sides faiss-gpu      # a fresh process for FAISS's GPU
    uv run --group bench python mac_exact.py --case sift                        # siann and FAISS's CPU
"""
import argparse
import json
import time
from pathlib import Path

import siann

import faiss
import numpy as np
from backends import agreement
from datasets import load
from faiss_metal import MAX_DISTANCES, MIN_FREE_GB, free_gb
from provenance import siann_label
from timing import interleaved

K = 10
CASES = {"sift": ("sift", "l2"), "glove": ("glove", "l2"), "music100": ("music100", "ip"),
         "sift-l1": ("sift", "l1"), "gaussian-linf": (None, "linf")}
FAISS_METRIC = {"l2": faiss.METRIC_L2, "ip": faiss.METRIC_INNER_PRODUCT, "l1": faiss.METRIC_L1,
                "linf": faiss.METRIC_Linf}
SINGLE = 200                     # distinct single queries timed per path
BATCH = 100
CALLS = 10                       # distinct batches of 100 timed per path
LARGE = 10_000
GPU_LARGE_CALLS = 3              # FAISS's GPU, large batch: timed on this many calls of 1,000 (each call's memory is
                                 # held until the process ends: about 4.4 GB against a million vectors)


def rate(fn, q, b, calls, chunk=None, guard=False):
    """Queries per second searching ``calls`` distinct batches of b queries (after a warm-up on others); FAISS's
    GPU in calls of at most ``chunk`` queries, the machine's free memory checked before each, outside the timing."""
    def run(qq):
        if chunk is None:
            fn(qq)
            return 0.0
        waited = 0.0
        for s in range(0, len(qq), chunk):
            if guard:
                w = time.perf_counter()
                if (free := free_gb()) < MIN_FREE_GB:
                    raise SystemExit(f"stopped: {free:.1f} GB free before a GPU call")
                waited += time.perf_counter() - w
            fn(qq[s:s + chunk])
        return waited
    if b * (calls + 1) > len(q):                                      # one batch of every query: warmed up on
        run(q[:min(1_000, b)])                                        # a share of them, then timed once
        t = time.perf_counter()
        waited = run(q[:b])
        return b / (time.perf_counter() - t - waited)
    run(q[:b])                                                        # warm-up, on queries not timed
    t, waited = time.perf_counter(), 0.0
    for c in range(calls):
        waited += run(q[b + c * b:b + (c + 1) * b])
    return calls * b / (time.perf_counter() - t - waited)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, choices=sorted(CASES))
    p.add_argument("--untuned", action="store_true", help="siann's defaults, without index.tune()")
    p.add_argument("--rounds", type=int, default=3, help="interleaved rounds of every path (timing.interleaved)")
    p.add_argument("--sides", default="siann,faiss-cpu",
                   help="siann, faiss-cpu, faiss-gpu: which to time in this process (FAISS's GPU in a fresh process "
                        "of its own: its GPU memory is returned only when the process ends)")
    a = p.parse_args()
    sides = set(a.sides.split(","))
    dataset, metric = CASES[a.case]
    if dataset is None:
        rng = np.random.default_rng(0)
        xb = rng.standard_normal((200_000, 128), dtype=np.float32)
        xq = rng.standard_normal((LARGE, 128), dtype=np.float32)
    else:
        xb, xq = load(dataset, LARGE)
    xb, xq = np.ascontiguousarray(xb, dtype=np.float32), np.ascontiguousarray(xq, dtype=np.float32)
    n, d = xb.shape
    print(f"{a.case}: {n:,} x {d}, {metric}; siann {siann_label()}, FAISS {faiss.__version__}; "
          f"timing {a.sides}", flush=True)
    path = Path(__file__).with_name("results") / f"mac_exact_{a.case}{'_untuned' if a.untuned else ''}.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out.update({"case": a.case, "metric": metric, "n": n, "d": d})

    faiss.cvar.distance_compute_blas_threshold = 20                   # FAISS at its best below 128 dimensions
    fcpu = faiss.IndexFlat(d, FAISS_METRIC[metric])
    fcpu.add(xb)
    paths = {}
    if "siann" in sides:
        index = siann.Index(xb, metric)
        if not a.untuned:                           # exact search measures this machine only when asked
            index.tune(xq[:1000])
        out["tuned"] = not a.untuned
        out["plan_measured"] = [line for line in index.plan.reasons if line.startswith("the CPU")]
        check = xq[:1000]
        found = index.search(check, K, path="cpu-exact").indices
        out["agreement"] = agreement(xb, check, found, fcpu.search(check, K)[1].astype(np.int64), metric)
        print(f"  siann's exact neighbors against FAISS's: {out['agreement']:.4f} (ties counted as found)", flush=True)
        paths["siann CPU"] = lambda q: index.search(q, K, path="cpu-exact")
        paths["siann GPU"] = lambda q: index.search(q, K, path="gpu-exact")
    if "faiss-cpu" in sides:
        paths["FAISS CPU"] = lambda q: fcpu.search(q, K)
    if "faiss-gpu" in sides and metric in ("l2", "ip"):              # FAISS's Metal path has only these
        fgpu = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, fcpu)
        paths["FAISS GPU"] = lambda q: fgpu.search(q, K)
    chunk = max(1, int(MAX_DISTANCES // n))
    rows = out.setdefault("rates", {})
    shift = len(xq) // max(a.rounds, 1)                               # each round's queries: xq rotated by this
    for b, calls in ((1, SINGLE), (BATCH, CALLS), (LARGE, 1)):
        def timer(name, fn, b=b, calls=calls):
            gpu_faiss = name == "FAISS GPU"

            def run(r):
                q = np.roll(xq, max(r, 0) * shift, axis=0)             # round r's queries, alike for every path
                if gpu_faiss and b == LARGE:                          # in calls of `chunk`, timed on a few
                    m = min(b, chunk * GPU_LARGE_CALLS)
                    return rate(fn, q[:m], m, 1, chunk=chunk, guard=True)
                return rate(fn, q, b, calls, chunk=min(chunk, b) if gpu_faiss else None, guard=gpu_faiss)
            return run
        # the paths in this process, interleaved (FAISS's GPU runs in a process of its own: --sides faiss-gpu).
        # FAISS's GPU at the large batch in one round: each call's memory is held until the process ends, so
        # more rounds would not fit (about 17 GB a round), and alone in its process it has nothing to interleave with
        rounds = 1 if b == LARGE and set(paths) == {"FAISS GPU"} else a.rounds
        stats = interleaved({name: timer(name, fn) for name, fn in paths.items()}, rounds=rounds, warm=False)
        for name, st in stats.items():
            rows.setdefault(str(b), {})[name] = st.median
            out.setdefault("spread", {}).setdefault(str(b), {})[name] = [st.low, st.high]
            print(f"    batch {b:>6,}: {name:10s} {st.median:12,.0f} queries/s "
                  f"({st.low:,.0f}-{st.high:,.0f}{', one round' if rounds == 1 else ''})", flush=True)
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")                 # kept, should a later call stop
    out["best"] = {}
    for b, r in rows.items():
        sian = [k for k in r if k.startswith("siann")]
        fa = [k for k in r if k.startswith("FAISS")]
        if sian and fa:
            s_, f_ = max(sian, key=r.get), max(fa, key=r.get)
            out["best"][b] = {"siann": s_, "faiss": f_, "ratio": r[s_] / r[f_]}
            print(f"  batch {int(b):,}: siann's fastest ({s_}) / FAISS's fastest ({f_}): {r[s_] / r[f_]:.2f}x",
                  flush=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
