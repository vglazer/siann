"""The early-termination rules on Apple's GPU, timed: GloVe-100 (all of it, cosine; or NYTimes-256, cosine, or
Music-100, inner product: --dataset) at 64 links, recall target 0.95
(calibration on test queries 0-999, recall@10 on 1,000-9,999), siann's Metal search through MLX. Per build, two
indexes over the same vectors (the same graph: siann's build is repeatable here, and the script checks the links
match): the GPU's rules tuned with its width a cap of 1.5 times the width alone (`siann._graph.GPU_STOP_CAP`, as
calibration did before 2026-12-25), and tuned at the GPU's own width (cap 1.0, the default since). Three rows a build, timed together (timing.interleaved,
--rounds rounds, the order reversed every other round, the test queries rotated alike for every row): the width alone
(its rules off), the rules with the 1.5 cap, and the rules at the GPU's own width. Each build and each batch size
prints as it finishes, with the time of day. With --variants own (the default since 2026-12-25), the width alone against the rules at the GPU's own width alone,
one index a build. With --cuvs, each build is a graph NVIDIA's cuVS built (cuvs_graphs.py's files, read by
`Index.from_cagra` with the dataset's vectors) instead of siann's; --dataset also takes sift, gist and dbpedia. Writes
`results/metal_rules_timing_<dataset>_mac.txt` through `tee` (GloVe's first run, with both variants:
`metal_rules_timing_mac.txt`).
With --gpu-only, calibration tunes the GPU's search alone (`siann._graph.CALIBRATE_CPU`) and the
true neighbors come from siann's exact search on the GPU: no CPU work beyond reading the data (Kaggle, whose CPU is
slow and beside the point). Run on mains power, nothing else heavy running.

    uv run --group bench python metal_rules_timing.py --dataset nytimes | tee results/metal_rules_timing_nytimes_mac.txt
"""
import argparse
import platform
import time

import siann
import siann._graph

import numpy as np
from datasets import load
from provenance import siann_label
from timing import interleaved

K = 10
TARGET = 0.95


def now() -> str:
    return time.strftime("%H:%M:%S UTC", time.gmtime())


def recall(found, truth) -> float:
    return float(np.mean([len(set(f[f >= 0]) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def rate(call, q: np.ndarray, b: int, seconds: float) -> float:
    """Queries per second: distinct batches of b for at least ``seconds`` (a warm-up call first)."""
    call(q[:b])
    done, start, s = 0, time.perf_counter(), 0
    while time.perf_counter() - start < seconds or done == 0:
        if s + b > len(q):
            s = 0
        call(q[s:s + b])
        s, done = s + b, done + b
    return done / (time.perf_counter() - start)


METRIC = {"glove": "cosine", "nytimes": "cosine", "music100": "ip", "sift": "l2", "gist": "l2", "dbpedia": "cosine",
          "music100-ip-as-l2": "l2"}


def ip_as_l2(xb: np.ndarray, xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inner product as L2 (Bachrach et al.): each base vector gains sqrt(M^2 - |x|^2), M the largest length, each query
    a 0, so that L2 order is inner-product order (cagra-structure's export_graph.ip_as_l2)."""
    sq = np.einsum("ij,ij->i", xb, xb, dtype=np.float64)
    extra = np.sqrt(np.maximum(sq.max() - sq, 0.0)).astype(np.float32)
    return (np.ascontiguousarray(np.hstack([xb, extra[:, None]]), dtype=np.float32),
            np.ascontiguousarray(np.hstack([xq, np.zeros((len(xq), 1), dtype=np.float32)])))


def build(xb, cal, cap: float, metric: str, cuvs: str | None = None):
    """siann's graph at 64 links, or with ``cuvs`` a graph NVIDIA's cuVS built (its file, read by ``from_cagra`` with these
    vectors, which siann checks against the graph), calibrated alike."""
    default = siann._graph.GPU_STOP_CAP
    siann._graph.GPU_STOP_CAP = cap
    try:
        if cuvs:
            return siann.Index.from_cagra(cuvs, metric, TARGET, xb=xb, calibration_queries=cal)
        return siann.Index(xb, metric, recall=TARGET, kind="graph", calibration_queries=cal, graph_degree=64)
    finally:
        siann._graph.GPU_STOP_CAP = default


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=tuple(METRIC), default="glove",
                   help="GloVe-100 or NYTimes-256 (cosine), or Music-100 (inner product: Terminus alone applies)")
    p.add_argument("--variants", choices=("own", "both"), default="own",
                   help="own: the width alone against the rules at the GPU's own width; both: also the cap of 1.5")
    p.add_argument("--n", type=int, default=None, help="the first n vectors (all by default; fewer to try it)")
    p.add_argument("--builds", type=int, default=2)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seconds", type=float, default=0.5, help="timed seconds per measurement")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000, 9000])
    p.add_argument("--metric", choices=("l2", "l1", "linf", "cosine", "ip"), help="in place of the dataset's own")
    p.add_argument("--gpu-only", action="store_true", help="calibrate the GPU's search alone; truth by the GPU")
    p.add_argument("--cuvs", nargs="+", help="graphs NVIDIA's cuVS built of the dataset (cuvs_graphs.py's files), one "
                   "build each, in place of siann's builds")
    a = p.parse_args()
    if a.cuvs:
        a.builds = len(a.cuvs)
    print(f"# siann {siann_label()}, {platform.platform()}; started {now()}", flush=True)
    metric = a.metric or METRIC[a.dataset]
    print(f"{a.dataset}: {metric}", flush=True)
    xb, xq = load("music100" if a.dataset == "music100-ip-as-l2" else a.dataset, 10_000)
    if a.dataset == "music100-ip-as-l2":
        xb, xq = ip_as_l2(xb, xq)
    xb = np.ascontiguousarray(xb[:a.n] if a.n else xb, dtype=np.float32)
    cal, test = xq[:1000], np.ascontiguousarray(xq[1000:10_000])
    if a.gpu_only:
        siann._graph.CALIBRATE_CPU = False
    truth = siann.Index(xb, metric).search(test, K, device="gpu" if a.gpu_only else "auto").indices
    import gc
    gc.collect()                          # the exact index's GPU copy freed before the graphs need the memory
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()      # PyTorch keeps freed memory reserved (DBpedia on a T4: 5.4 GiB of 15)
    except ImportError:
        pass
    rows = {}
    for b in range(a.builds):
        t = time.perf_counter()
        source = a.cuvs[b] if a.cuvs else None
        if source:
            print(f"  build {b + 1}: cuVS's graph {source}", flush=True)
        own = build(xb, cal, 1.0, metric, source)
        capped = build(xb, cal, 1.5, metric, source) if a.variants == "both" else None
        same = capped is None or np.array_equal(capped._ivf.graph.links(), own._ivf.graph.links())
        for label, index in (("cap 1.5", capped), ("own width", own)):
            if index is None:
                continue
            g, tried = index._ivf.graph, getattr(index, "_stop_tried_gpu", None) or {}
            gpu = index.stop["gpu"] or {}
            setting = (f" gamma {gpu['gamma']:.3f}" if gpu.get("gamma") is not None else "") + (
                f" depth {gpu['depth']} patience {gpu['patience']}" if gpu.get("patience") else "")
            print(f"  build {b + 1}, {label}: GPU rule {gpu.get('rule', 'none')}{setting}, width {g.itopk} "
                  f"(alone {tried.get('width', g.itopk)}); searched by {g.gpu_label}", flush=True)
        alone_w = int((own._stop_tried_gpu or {}).get("width", own._ivf.graph.itopk))

        def width_alone(qq, index=own, w=alone_w):
            return index._ivf.search(qq, K, index.nprobe, "gpu-graph", width=w, rules=(None, None))

        def rules_capped(qq, index=capped):
            return index._ivf.search(qq, K, index.nprobe, "gpu-graph")

        def rules_own(qq, index=own):
            return index._ivf.search(qq, K, index.nprobe, "gpu-graph")
        calls = [("width alone", width_alone), ("rules, own width", rules_own)]
        if capped is not None:
            calls.insert(1, ("rules, cap 1.5", rules_capped))
        for label, call in calls:
            rows[f"{label} #{b + 1}"] = (call, recall(call(test), truth))
        print(f"  build {b + 1}: built in {time.perf_counter() - t:.0f} s (the same graph: {same}); recall@10 "
              + ", ".join(f"{k} {v[1]:.4f}" for k, v in rows.items() if k.endswith(f"#{b + 1}")) + f"; {now()}",
              flush=True)
    shift = len(test) // a.rounds
    table = {k: [] for k in rows}
    for bs in a.batches:
        cases = {k: (lambda r, call=call, bs=bs: rate(call, np.roll(test, max(r, 0) * shift, axis=0), bs, a.seconds))
                 for k, (call, _) in rows.items()}
        stats = interleaved(cases, a.rounds)
        for k in rows:
            table[k].append(stats[k])
        print(f"  batch {bs:,}: " + "; ".join(f"{k} {s.median:,.0f}" for k, s in stats.items())
              + f" q/s ({now()})", flush=True)
    print("queries per second, the GPU (median of the interleaved rounds [lowest, highest]):", flush=True)
    print(" " * 26 + "".join(f"{bs:>24,}" for bs in a.batches), flush=True)
    for k, cells in table.items():
        print(f"{k:<26}" + "".join(f"{s.median:>10,.0f} [{s.low:,.0f}-{s.high:,.0f}]".rjust(24) for s in cells),
              flush=True)
    print(f"# done {now()}", flush=True)


if __name__ == "__main__":
    main()
