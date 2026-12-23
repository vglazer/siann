"""siann's CPU path against FAISS on any machine, x86-64 included, with nothing but NumPy, FAISS and siann
installed: exact search by L2, inner product, L1 and L-infinity, and approximate search (siann's IVF at a
recall target against FAISS's IVF-Flat and HNSW at matched recall), at batch sizes from 1 to 1,000, and
single queries by each of the IVF's CPU paths against the one routing chose, on
synthetic vectors of low intrinsic dimension (the datasets are too large for a CI runner). siann's
neighbors are checked against FAISS's exact search. The workflow x86_bench.yml runs it on GitHub's
Linux runners; on x86-64, once per build of siann (x86-64-v3, with AVX2 and FMA, as the published wheels
are built, and baseline x86-64).

    uv run --group bench python x86_cpu.py [--n 200000] [--d 128] [--siann-only]
"""
import argparse
import os
import platform
import time

import siann

import numpy as np
from provenance import siann_label
from timing import interleaved

BATCHES = (1, 10, 100, 1000)
K = 10
ROUNDS = 5           # interleaved rounds of every candidate at each batch size


def machine() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            name = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        name = platform.processor() or platform.machine()
    return f"{name}, {os.cpu_count()} threads, {platform.system()}"


INTRINSIC = 16   # real embeddings have low intrinsic dimension; i.i.d. noise in d dimensions makes an IVF too easy


def clustered(n: int, rng: np.random.Generator, centers: np.ndarray, w: np.ndarray) -> np.ndarray:
    """100 Gaussian clusters in 16 dimensions, projected to d by ``w``, plus a little noise in all d: an IVF
    at recall 0.95 probes about 9 of 1,789 lists on 200,000 x 128, as on SIFT."""
    z = centers[rng.integers(0, len(centers), n)] + rng.standard_normal((n, INTRINSIC), dtype=np.float32)
    return z @ w + 0.1 * rng.standard_normal((n, w.shape[1]), dtype=np.float32)


def rates(searches: dict, xq: np.ndarray, batch: int, rounds: int = ROUNDS) -> dict:
    """Each search's queries per second at ``batch`` queries per call, timed interleaved (timing.interleaved: every
    search in each of ``rounds`` rounds, the order reversed every other round, after a warm-up each): one pass a
    round over at least 100 queries (single queries) and up to all of xq, rotated by round alike for every search;
    the median round of each."""
    n = max(min(len(xq), 100 * batch), min(len(xq), 100))
    shift = len(xq) // max(rounds, 1)

    def timer(search):
        def run(r):
            q = np.roll(xq, max(r, 0) * shift, axis=0)[:n]
            t = time.perf_counter()
            for s in range(0, len(q), batch):
                search(q[s:s + batch])
            return len(q) / (time.perf_counter() - t)
        return run
    return {k: st.median for k, st in interleaved({k: timer(f) for k, f in searches.items()}, rounds).items()}


def single_queries(index, xq: np.ndarray, rounds: int = 5) -> None:
    """Routing's choice for one query against each CPU path of the IVF pinned: a stream of single queries
    through Index.search (each query a call, as a caller makes them), the paths interleaved over ``rounds``
    rounds of all of xq, the median round of each."""
    paths = [p for p in ("cpu-split", "cpu-query", "cpu-query-blas", "cpu-list") if p in index.paths]
    runs = {p: [] for p in paths}
    for p in paths:
        index.search(xq[:50], K, path=p)                                 # warm-up
    for _ in range(rounds):
        for p in paths:
            t = time.perf_counter()
            for i in range(len(xq)):
                index.search(xq[i:i + 1], K, path=p)
            runs[p].append(len(xq) / (time.perf_counter() - t))
    rates = {p: sorted(r)[len(r) // 2] for p, r in runs.items()}
    routed, best = index._ivf_path(1, "cpu"), max(rates, key=rates.get)
    print(f"  single queries, each path pinned (median of {rounds} interleaved streams of {len(xq):,}): "
          + ", ".join(f"{p} {r:,.0f}" for p, r in rates.items())
          + f"; routed to {routed}, {rates[routed] / rates[best]:.2f} of the fastest ({best})", flush=True)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(a) & set(b)) / K for a, b in zip(found, truth)]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200_000)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--target", type=float, default=0.95, help="siann's recall target")
    p.add_argument("--siann-only", action="store_true", help="skip FAISS's timings (still its exact search)")
    a = p.parse_args()
    import faiss
    faiss.cvar.distance_compute_blas_threshold = 20   # FAISS's slow L2 path below 128 dimensions (BENCHMARKS)
    rng = np.random.default_rng(0)
    w = rng.standard_normal((INTRINSIC, a.d), dtype=np.float32)
    centers = 2 * rng.standard_normal((100, INTRINSIC), dtype=np.float32)
    xb, xq, cq = (clustered(n, rng, centers, w) for n in (a.n, 1000, 1000))
    print(f"{machine()}; siann {siann_label()}, FAISS {faiss.__version__}")
    print(f"{a.n:,} x {a.d} clustered vectors, 1,000 queries, k = {K}; queries per second by batch size\n")

    faiss_metric = {"l2": faiss.METRIC_L2, "ip": faiss.METRIC_INNER_PRODUCT, "l1": faiss.METRIC_L1,
                    "linf": faiss.METRIC_Linf}
    print("exact search, siann / FAISS (ratio); siann's neighbors against FAISS's")
    print(f"  {'metric':6s}" + "".join(f"{b:>26,}" for b in BATCHES) + "   agree")
    truth_l2 = None
    for m in ("l2", "ip", "l1", "linf"):
        index = siann.Index(xb, m, device="cpu")
        index.tune(cq)                                   # exact search measures this machine only when asked
        flat = faiss.IndexFlat(a.d, faiss_metric[m])
        flat.add(xb)
        truth = flat.search(xq, K)[1]
        truth_l2 = truth if m == "l2" else truth_l2
        agree = recall(index.search(xq, K).indices, truth)
        cells = []
        searches = {"siann": lambda q, index=index: index.search(q, K)}
        if not a.siann_only:
            searches["FAISS"] = lambda q, flat=flat: flat.search(q, K)
        for b in BATCHES:
            r = rates(searches, xq, b)
            ours = r["siann"]
            if a.siann_only:
                cells.append(f"{ours:>26,.0f}")
            else:
                theirs = r["FAISS"]
                cell = f"{ours:,.0f} / {theirs:,.0f} ({ours / theirs:.2f})"
                cells.append(f"{cell:>26s}")
        print(f"  {m:6s}" + "".join(cells) + f"   {agree:.4f}", flush=True)

    print(f"\napproximate search, L2: siann.Index(recall={a.target}) calibrated on 1,000 separate queries")
    t = time.perf_counter()
    index = siann.Index(xb, "l2", recall=a.target, kind="ivf", device="cpu", calibration_queries=cq, tune=True)
    built = time.perf_counter() - t
    ours_recall = recall(index.search(xq, K).indices, truth_l2)
    nlist = index._ivf.nlist
    print(f"  siann IVF ({nlist:,} lists, nprobe {index.nprobe}, built in {built:.1f} s): recall {ours_recall:.3f}")
    for line in index.plan.reasons:
        if line.startswith(("routing", "NumPy's OpenBLAS")):
            print(f"  {line}")
    searches = {"siann": lambda q: index.search(q, K)}
    found = {}
    if not a.siann_only:
        # FAISS's indexes built and set to the first setting reaching siann's recall, before any timing, so that
        # siann and they are timed together, interleaved, at each batch size
        def matched(name, search, settings, set_setting):
            for s in settings:
                set_setting(s)
                r = recall(search(xq), truth_l2)
                if r >= ours_recall:
                    searches[name] = search
                    found[name] = (s, r)
                    return
            print(f"  {name}: recall {r:.3f} at most, below siann's", flush=True)

        quantizer = faiss.IndexFlatL2(a.d)
        ivf = faiss.IndexIVFFlat(quantizer, a.d, nlist)
        t = time.perf_counter()
        ivf.train(xb)
        ivf.add(xb)
        print(f"  FAISS IVF-Flat ({nlist:,} lists) built in {time.perf_counter() - t:.1f} s")
        matched("FAISS IVF-Flat, nprobe", lambda q: ivf.search(q, K)[1],
                [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 256, 512],
                lambda s: setattr(ivf, "nprobe", s))
        hnsw = faiss.IndexHNSWFlat(a.d, 32)
        t = time.perf_counter()
        hnsw.add(xb)
        print(f"  FAISS HNSW (M 32) built in {time.perf_counter() - t:.1f} s")
        matched("FAISS HNSW, efSearch", lambda q: hnsw.search(q, K)[1],
                [10, 12, 14, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 512],
                lambda s: setattr(hnsw.hnsw, "efSearch", s))
    by_batch = {b: rates(searches, xq, b) for b in BATCHES}               # interleaved at each batch size
    ours = [by_batch[b]["siann"] for b in BATCHES]
    print(f"  siann IVF, queries per second (median of {ROUNDS} interleaved rounds):")
    print("  " + "".join(f"{b:>10,}" for b in BATCHES))
    print("  " + "".join(f"{r:10,.0f}" for r in ours), flush=True)
    single_queries(index, xq)
    for name, (setting, r) in found.items():
        theirs = [by_batch[b][name] for b in BATCHES]
        print(f"  {name} at {setting} (recall {r:.3f}): "
              + ", ".join(f"{b:,}: {x:,.0f} (siann {o / x:.2f}x)" for b, x, o in zip(BATCHES, theirs, ours, strict=True)),
              flush=True)

if __name__ == "__main__":
    main()
