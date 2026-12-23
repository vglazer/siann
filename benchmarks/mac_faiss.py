"""siann alone against FAISS on a Mac, every row pinned to one device and one method: siann's index built with
its own graph builder and searched by its own code, tuned on this machine (tune=True; --untuned for its defaults) (graph_builder="siann", graph_search="siann"; mlxvs is never
imported), at recall targets 0.95 and 0.99 calibrated on 1,000 of the dataset's queries, each path timed on its
own through Index.search(path=...) (the graph on the CPU and on the GPU; the IVF's scans on the CPU and the
GPU); against FAISS's HNSW (M = 32, float32 and its compressed storage: bytes on
SIFT, float16 elsewhere) at the smallest efSearch whose recall reaches the lowest siann reached at that target.
and against FAISS's GPU IVF through Metal (IndexIVFFlat moved to the GPU, as many lists as siann's IVF, in a
process of its own: FAISS's GPU memory is returned only when its process ends) at the smallest nprobe whose
recall reaches the same. recall@10 on the other test queries (up to 9,000); queries per second timed interleaved
(timing.interleaved: --rounds rounds, every path of both libraries at each batch size in each, the order reversed
every other round, each round on the test queries rotated by its number, alike for every path), each query
searched once after a warm-up on others. Ratios set the same device against each other: siann's fastest CPU path
against FAISS's HNSW, siann's fastest GPU path against FAISS's GPU IVF.

Checkpointed: each target's results are saved to results/mac_faiss_<dataset>_<siann version>.json as they finish,
and a rerun resumes from there (--fresh starts over).

    uv run --group bench python mac_faiss.py --dataset sift
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import siann

import faiss
import numpy as np
from backends import agreement
from datasets import load
from provenance import siann_label
from timing import interleaved

K = 10
WIDEST = 1024                      # the largest efSearch tried
CACHE = Path(__file__).resolve().parent.parent / "data" / "bench_cache"   # builds kept between runs (--cache)
SINGLE = 2_000                     # distinct queries timed at batch 1 (the rest of the test set at larger batches)
METRIC = {"sift": "l2", "glove": "l2", "music100": "ip", "dbpedia": "l2", "nytimes": "l2",
          "gist": "l2"}   # GloVe, DBpedia and NYTimes served normalized
# the paths timed at each batch size: (path, label); "all" is every test query in one call
PATHS = {
    1: [("cpu-graph", "graph, CPU"), ("gpu-graph", "graph, GPU"), ("cpu-split", "IVF, CPU, split over threads"),
        ("cpu-query", "IVF, CPU, query-major"), ("gpu-query", "IVF, GPU, query-major")],
    100: [("cpu-graph", "graph, CPU"), ("gpu-graph", "graph, GPU"), ("cpu-query", "IVF, CPU, query-major"),
          ("cpu-query-blas", "IVF, CPU, query-major, BLAS coarse step"), ("cpu-list", "IVF, CPU, list-major"),
          ("gpu-query", "IVF, GPU, query-major"), ("gpu-list", "IVF, GPU, list-major")],
    "all": [("cpu-graph", "graph, CPU"), ("gpu-graph", "graph, GPU"),
            ("cpu-query-blas", "IVF, CPU, query-major, BLAS coarse step"), ("cpu-list", "IVF, CPU, list-major"),
            ("gpu-query", "IVF, GPU, query-major"), ("gpu-list", "IVF, GPU, list-major")],
}


def release_gpu_cache() -> None:
    """Returns the buffers siann's GPU backends keep cached after freeing them (the exact search for the true
    neighbors leaves a copy of the base vectors' size there), so that FAISS's GPU worker, whose memory guard counts
    them as used, starts with them free."""
    import gc

    from siann import _backends
    gc.collect()
    for name, module in (("mlx", "mlx.core"), ("torch", "torch")):
        if module not in sys.modules:                   # only a backend in use: importing PyTorch here would load
            continue                                    # a second OpenMP runtime beside FAISS's, which aborts
        b = _backends.get(name)
        if b.available():
            b.clear_cache()


def rate(fn, q, b):
    """Queries per second, b queries per call, each query searched once after a warm-up on others (a tenth);
    where b takes every query, one call, best of three."""
    if b >= len(q):
        fn(q)
        best = float("inf")
        for _ in range(3):
            t = time.perf_counter()
            fn(q)
            best = min(best, time.perf_counter() - t)
        return len(q) / best
    warm = max(b, len(q) // 10 // b * b)
    for s in range(0, warm, b):
        fn(q[s:s + b])
    timed = q[warm:warm + (len(q) - warm) // b * b]
    t = time.perf_counter()
    for s in range(0, len(timed), b):
        fn(timed[s:s + b])
    return len(timed) / (time.perf_counter() - t)


def smallest(recall_at, want):
    """The smallest setting from 10 to WIDEST whose recall reaches ``want`` (bisection, recall rising with the
    setting), and its recall; WIDEST where none does."""
    cache = {}

    def at(v):
        if v not in cache:
            cache[v] = recall_at(v)
        return cache[v]
    lo, hi = 10, WIDEST
    if at(lo) >= want:
        return lo, at(lo)
    if at(hi) < want:
        return hi, at(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if at(mid) >= want else (mid, hi)
    return hi, at(hi)


def batched(fn, q, b=1000):
    return np.concatenate([fn(q[s:s + b]) for s in range(0, len(q), b)])


def cached(cache: Path | None, name: str) -> tuple[Path | None, dict | None]:
    """A cached build's file and its record (the seconds it took, and what else was noted), or (file, None) where
    there is none yet; (None, None) without a cache."""
    if cache is None:
        return None, None
    file = cache / name
    note = file.with_name(file.name + ".json")
    if file.exists() and note.exists():
        return file, json.loads(note.read_text(encoding="utf-8"))
    return file, None


def remember(file: Path | None, record: dict) -> None:
    if file is not None:
        file.with_name(file.name + ".json").write_text(json.dumps(record), encoding="utf-8")


def siann_unit(xb, metric, cal, test, target, rec, tune=True, cache=None, tag="", chosen=None):
    """siann's index at ``target``, each path's recall, and a timer for each chosen (batch size, path) (every one
    where ``chosen`` is None): ``timers[(b, path)]`` takes the round's queries and returns queries per second. With
    ``tune`` (the default), built with ``tune=True``: the graph build's scan, the CPU's choices and the routes
    measured on this machine, on the calibration queries; the build time includes that measurement. With a
    ``cache``, the index is saved there once built (with what tuning measured) and loaded on later runs."""
    file, record = cached(cache, f"siann_{tag}_{target}_{'tuned' if tune else 'untuned'}_{siann.__version__}.siann")
    if record is not None:
        index = siann.Index.load(file)
        kind, built, measured = record["kind"], record["built"], record["measured"]
        print(f"    siann's index loaded from the cache ({file.name}; built in {built:.1f} s)", flush=True)
    else:
        t = time.perf_counter()
        try:
            index = siann.Index(xb, metric, recall=target, kind="graph", graph_builder="siann", graph_search="siann",
                                calibration_queries=cal, tune=tune)
            kind = "graph"
        except RuntimeError as e:                    # the graph's widest search short of the target: the IVF alone
            print(f"    {e}; the IVF alone", flush=True)
            index = siann.Index(xb, metric, recall=target, kind="ivf", calibration_queries=cal, tune=tune)
            kind = "ivf"
        built = time.perf_counter() - t
        measured = [line for line in index.plan.reasons if line.startswith(("routing", "the CPU")) or "scan)" in line]
        if file is not None:
            index.save(file)
            remember(file, {"kind": kind, "built": built, "measured": measured})
    assert "mlxvs" not in sys.modules, "mlxvs was imported"
    graph = index._ivf.graph

    def pinned(path):
        return lambda q: index.search(q, K, path=path).indices
    out = {"built": built, "kind": kind, "nprobe": index.nprobe, "ef": graph and graph.ef,
           "itopk": graph and graph.itopk, "nlist": index._ivf.nlist, "tuned": tune, "plan_measured": measured,
           "rows": []}
    recalls, timers = {}, {}
    for b, paths in PATHS.items():
        for path, label in paths:
            if path not in index.paths:
                continue
            fn = pinned(path)
            if path not in recalls:
                recalls[path] = rec(batched(fn, test))
            out["rows"].append({"batch": b, "path": path, "label": label, "recall": recalls[path]})
            if chosen is None or (b, path) in chosen:
                timers[(b, path)] = lambda q, fn=fn, b=b: rate(fn, q[:SINGLE] if b == 1 else q,
                                                               len(q) if b == "all" else b)
            print(f"    target {target}: {label:42s} recall {recalls[path]:.3f}", flush=True)
    return out, timers


def faiss_builds(xb, metric, dataset, cache=None, tag=""):
    """FAISS's HNSWs (float32, and compressed: bytes on SIFT, float16 elsewhere), built, or loaded from ``cache``
    where an earlier run saved them: [(storage, index, seconds its build took)]."""
    d = xb.shape[1]
    fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    compressed = (("bytes", faiss.ScalarQuantizer.QT_8bit_direct) if dataset == "sift"
                  else ("float16", faiss.ScalarQuantizer.QT_fp16))
    out = []
    for name, make in (("float32", lambda: faiss.IndexHNSWFlat(d, 32, fm)),
                       (compressed[0], lambda: faiss.IndexHNSWSQ(d, compressed[1], 32, fm))):
        file, record = cached(cache, f"hnsw_{tag}_{name}_faiss{faiss.__version__}.faiss")
        if record is not None:
            out.append((name, faiss.read_index(str(file)), record["built"]))
            print(f"  FAISS HNSW, {name}: loaded from the cache (built in {record['built']:.1f} s)", flush=True)
            continue
        h = make()
        h.hnsw.efConstruction = 40
        t = time.perf_counter()
        if not h.is_trained:
            h.train(xb)
        h.add(xb)
        out.append((name, h, time.perf_counter() - t))
        print(f"  FAISS HNSW, {name}: built in {out[-1][2]:.1f} s", flush=True)
        if file is not None:
            faiss.write_index(h, str(file))
            remember(file, {"built": out[-1][2]})
    return out


def faiss_unit(hnsws, test, want, rec, batches=None):
    """FAISS's HNSWs at the smallest efSearch reaching ``want``: their rows, and a timer for each batch size (each
    of ``batches`` where given)."""
    rows, timers = [], {}
    for name, h, built in hnsws:
        def at(ef, h=h):
            h.hnsw.efSearch = ef
            return rec(h.search(test, K)[1].astype(np.int64))
        ef, got = smallest(at, want)
        for b in PATHS if batches is None else batches:
            rows.append({"batch": b, "storage": name, "ef": ef, "recall": got, "built": built})

            def timer(q, h=h, ef=ef, b=b):
                h.hnsw.efSearch = ef
                return rate(lambda qq: h.search(qq, K), q[:SINGLE] if b == 1 else q, len(q) if b == "all" else b)
            timers[(b, f"hnsw-{name}")] = timer
        print(f"    FAISS HNSW {name}: ef {ef}, recall {got:.3f}", flush=True)
    return rows, timers


class FaissGpu:
    """FAISS's GPU IVF in a process of its own (``--faiss-gpu-worker``), asked over a pipe, one JSON line each
    way: built once per dataset with ``nlist`` lists, then for each target the smallest nprobe reaching a recall,
    then a batch size's queries per second on a round's queries."""

    def __init__(self, dataset, base, queries, nlist, cache=None):
        self.p = subprocess.Popen([sys.executable, __file__, "--faiss-gpu-worker", "--dataset", dataset, "--base",
                                   str(base), "--queries", str(queries), "--nlist", str(nlist),
                                   "--cache", str(cache) if cache else ""],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.ask({"ping": 1})

    def ask(self, msg):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise SystemExit("FAISS's GPU worker ended")
        return json.loads(line)

    def unit(self, want, shift, batches=None):
        got = self.ask({"want": want})
        batches = list(PATHS) if batches is None else batches
        rows = [{"batch": b, "nprobe": got["nprobe"], "recall": got["recall"]} for b in batches]
        print(f"    FAISS GPU IVF ({got['nlist']:,} lists): nprobe {got['nprobe']}, recall {got['recall']:.3f}",
              flush=True)
        timers = {(b, "faiss-gpu-ivf"): (lambda r, b=b: self.ask({"time": str(b), "round": r, "shift": shift})["qps"])
                  for b in batches}
        return rows, timers

    def close(self):
        self.ask({"quit": 1})
        self.p.wait()


def faiss_gpu_worker(a) -> None:
    """The worker's side of FaissGpu: the dataset's test queries, as the driver's."""
    from faiss_metal import MIN_FREE_GB, free_gb
    xb, xq = load(a.dataset, a.queries)
    if a.base:
        xb = xb[:a.base]
    xb, xq = np.ascontiguousarray(xb, dtype=np.float32), np.ascontiguousarray(xq, dtype=np.float32)
    test, metric = xq[1000:10_000], METRIC[a.dataset]
    fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    cache = Path(a.cache) if a.cache else None
    tag = a.dataset + (f"_{a.base // 1000}k" if a.base else "")
    truth_file = None if cache is None else cache / f"truth_{tag}_{a.queries}.npy"
    if truth_file is not None and truth_file.exists():           # the driver's (siann's exact search)
        truth = np.load(truth_file)
    else:
        flat = faiss.IndexFlat(xb.shape[1], fm)
        flat.add(xb)
        truth = flat.search(test, K)[1].astype(np.int64)
        del flat
    file, record = cached(cache, f"ivfflat_{tag}_{a.nlist}_faiss{faiss.__version__}.faiss")
    if record is not None:
        cpu = faiss.read_index(str(file))
    else:
        cpu = faiss.IndexIVFFlat(faiss.IndexFlat(xb.shape[1], fm), xb.shape[1], a.nlist, fm)
        cpu.train(xb[np.random.default_rng(0).choice(len(xb), min(len(xb), 100 * a.nlist), replace=False)])
        cpu.add(xb)
        if file is not None:
            faiss.write_index(cpu, str(file))
            remember(file, {})
    res = faiss.StandardGpuResources()
    gpu = faiss.index_cpu_to_gpu(res, 0, cpu)
    del cpu                                     # the GPU holds its own copy: the CPU's would only cost memory

    def search(q, nprobe, chunk):
        params = faiss.SearchParametersIVF(nprobe=nprobe)
        return np.concatenate([gpu.search(q[s:s + chunk], K, params=params)[1]
                               for s in range(0, len(q), chunk)]).astype(np.int64)
    nprobe = 1
    for line in sys.stdin:
        msg = json.loads(line)
        if free_gb() < MIN_FREE_GB:                 # checked between requests, outside every timing
            raise SystemExit(f"stopped: below {MIN_FREE_GB} GB free before a GPU call")
        if "quit" in msg:
            print(json.dumps({}), flush=True)
            return
        if "want" in msg:
            recall_at = lambda v: agreement(xb, test, search(test, v, 1000), truth, metric)
            lo, hi = 1, a.nlist                     # the smallest nprobe reaching the recall, by bisection
            if recall_at(hi) < msg["want"]:
                nprobe = hi
            else:
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    lo, hi = (lo, mid) if recall_at(mid) >= msg["want"] else (mid, hi)
                nprobe = lo if recall_at(lo) >= msg["want"] else hi
            print(json.dumps({"nprobe": nprobe, "recall": recall_at(nprobe), "nlist": a.nlist}), flush=True)
        elif "time" in msg:
            b = msg["time"]
            q = np.roll(test, max(msg["round"], 0) * msg["shift"], axis=0)
            bb = len(q) if b == "all" else int(b)
            qps = rate(lambda qq: search(qq, nprobe, min(len(qq), 10_000)), q[:SINGLE] if bb == 1 else q, bb)
            print(json.dumps({"qps": qps}), flush=True)
        else:
            print(json.dumps({"ok": 1}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="sift", choices=sorted(METRIC))
    p.add_argument("--base", type=int, default=0, help="the first N base vectors (0: all)")
    p.add_argument("--queries", type=int, default=10_000)
    p.add_argument("--targets", default="0.95,0.99")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--fresh", action="store_true", help="discard saved results and start over")
    p.add_argument("--untuned", action="store_true",
                   help="siann's defaults, without tune=True (results saved as mac_faiss_<dataset>_<version>_untuned)")
    p.add_argument("--no-faiss-gpu", action="store_true",
                   help="leave out FAISS's GPU IVF (its worker's copies of DBpedia do not fit in 64 GB beside the rest)")
    p.add_argument("--cache", default=str(CACHE),
                   help="where builds and the true neighbors are kept between runs ('' for none)")
    p.add_argument("--update", action="store_true",
                   help="re-time rows of targets already saved, merged into them (with --paths, --batches)")
    p.add_argument("--paths", default="", help="with --update: siann's paths to re-time, comma-separated (all)")
    p.add_argument("--batches", default="", help="with --update: batch sizes to re-time, of 1,100,all (all)")
    p.add_argument("--faiss-gpu-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--nlist", type=int, default=0, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.faiss_gpu_worker:
        faiss_gpu_worker(a)
        return
    metric = METRIC[a.dataset]
    tag = a.dataset + (f"_{a.base // 1000}k" if a.base else "")
    path = (Path(__file__).parent / "results" /
            f"mac_faiss_{tag}_{siann.__version__}{'_untuned' if a.untuned else ''}.json")
    saved = {} if a.fresh or not path.exists() else json.loads(path.read_text(encoding="utf-8"))
    if (a.paths or a.batches) and not a.update:
        raise SystemExit("--paths and --batches choose rows to re-time: pass --update (they merge into saved results)")
    batches = None if not a.batches else [b if b == "all" else int(b) for b in a.batches.split(",")]
    paths = None if not a.paths else a.paths.split(",")
    if batches and any(b not in PATHS for b in batches):
        raise SystemExit(f"--batches must be of {', '.join(map(str, PATHS))}")
    chosen = None if batches is None and paths is None else {
        (b, p) for b in (batches or list(PATHS)) for p, _ in PATHS[b] if paths is None or p in paths}
    cache = Path(a.cache) if a.cache else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)

    def save():
        path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    xb, xq = load(a.dataset, a.queries)
    if a.base:
        xb = xb[:a.base]
    xb, xq = np.ascontiguousarray(xb, dtype=np.float32), np.ascontiguousarray(xq, dtype=np.float32)
    cal, test = xq[:1000], xq[1000:10_000]
    n, d = xb.shape
    print(f"{a.dataset}, {metric}: {n:,} vectors, {d} dimensions; 1,000 calibration queries, {len(test):,} test "
          f"queries; siann {siann_label()}, FAISS {faiss.__version__}; {a.rounds} rounds; "
          f"{'untuned' if a.untuned else 'tuned'}" + (f"; re-timing {len(chosen)} of siann's rows" if chosen else ""),
          flush=True)
    truth_file = None if cache is None else cache / f"truth_{tag}_{a.queries}.npy"
    if truth_file is not None and truth_file.exists():
        truth = np.load(truth_file)
    else:
        truth = siann.Index(xb, metric).search(test, K, device="gpu").indices
        if truth_file is not None:
            np.save(truth_file, truth)
    rec = lambda found: agreement(xb, test, found, truth, metric)
    shift = len(test) // max(a.rounds, 1)              # each round's queries: the test set rotated by this
    timed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    hnsws, gpu = None, None
    for target in map(float, a.targets.split(",")):
        key = str(target)
        if a.update and key not in saved:
            print(f"  target {target}: not saved yet; run it in full first (without --update)", flush=True)
            continue
        if key in saved and not a.update:
            continue
        print(f"  target {target}", flush=True)
        unit, timers = siann_unit(xb, metric, cal, test, target, rec, tune=not a.untuned, cache=cache, tag=tag,
                                  chosen=chosen)
        if not timers:
            print(f"  target {target}: none of the chosen rows is one of its paths", flush=True)
            continue
        timed_batches = sorted({b for b, _ in timers}, key=list(PATHS).index)
        want = min(r["recall"] for r in unit["rows"])
        hnsws = hnsws or faiss_builds(xb, metric, a.dataset, cache, tag)
        hrows, htimers = faiss_unit(hnsws, test, want, rec, timed_batches)
        if a.no_faiss_gpu:
            grows, gtimers = [], {}
        else:
            if gpu is None:
                release_gpu_cache()                     # buffers freed searches left cached count against the guard
                from faiss_metal import free_gb
                print(f"  {free_gb():.1f} GB free before FAISS's GPU worker starts", flush=True)
                gpu = FaissGpu(a.dataset, a.base, a.queries, unit["nlist"], cache)
            grows, gtimers = gpu.unit(want, shift, timed_batches)
        timers = {**timers, **htimers}
        cases = {c: (lambda r, t=t: t(np.roll(test, max(r, 0) * shift, axis=0))) for c, t in timers.items()}
        cases.update({c: (lambda r, t=t: t(r)) for c, t in gtimers.items()})
        # the GPU's paths first in each round's order (a GPU call after the CPU's can run slower); interleaved
        # reverses it every other round, and each timing starts with a warm-up of its own
        order = sorted(cases, key=lambda c: (str(c[0]), not (c[1].startswith("gpu") or c[1] == "faiss-gpu-ivf")))
        stats = interleaved({c: cases[c] for c in order}, a.rounds, warm=False)
        stamp = {"timed": timed_at, "tuned": not a.untuned}
        for rows, name in ((unit["rows"], "path"), (hrows, "storage"), (grows, None)):
            for r in rows:
                c = (r["batch"], r[name] if name == "path" else f"hnsw-{r[name]}" if name else "faiss-gpu-ivf")
                if c in stats:
                    st = stats[c]
                    r.update({"qps": st.median, "low": st.low, "high": st.high, **stamp})
        if not a.update:
            saved[key] = {"siann": unit, "faiss": hrows, "faiss_gpu": grows}
        else:                                           # merge the re-timed rows into the saved target
            old = saved[key]
            for field in ("nprobe", "ef", "itopk", "kind"):
                if old["siann"].get(field) != unit.get(field):
                    print(f"  warning: target {target}'s {field} is now {unit.get(field)}, saved "
                          f"{old['siann'].get(field)} (the index was built again and calibrated differently)",
                          flush=True)
            for part, rows, ident in (("siann", unit["rows"], lambda r: (r["batch"], r["path"])),
                                      ("faiss", hrows, lambda r: (r["batch"], r["storage"])),
                                      ("faiss_gpu", grows, lambda r: (r["batch"],))):
                kept = old[part]["rows"] if part == "siann" else old[part]
                fresh = {ident(r): r for r in rows if "timed" in r and r["timed"] == timed_at}
                kept[:] = [fresh.pop(ident(r), r) for r in kept] + list(fresh.values())
        save()
    if gpu:
        gpu.close()

    def ratio(mine, theirs):
        return f"{mine / theirs:.2f}x" if mine and theirs else "-"
    for key, unit in saved.items():
        s = unit["siann"]
        graph = (f"CPU graph ef {s['ef']}, GPU graph width {s['itopk']}" if s.get("kind", "graph") == "graph"
                 else "no graph: its widest search fell short of the target")
        print(f"\ntarget {key}: siann built in {s['built']:.1f} s (nprobe {s['nprobe']}, {s['nlist']:,} lists, "
              f"{graph}); queries per second, median over rounds (range)")
        for line in s.get("plan_measured", []):
            print(f"  {line}")
        for b in PATHS:
            mine = [r for r in s["rows"] if r["batch"] == b]
            for r in mine:
                print(f"  batch {b}: siann {r['label']:42s} recall {r['recall']:.3f} {r['qps']:12,.0f} "
                      f"({r['low']:,.0f}-{r['high']:,.0f})")
            for r in unit["faiss"]:
                if r["batch"] == b:
                    print(f"  batch {b}: FAISS HNSW, {r['storage']}, ef {r['ef']:<4d}{'':21s} recall {r['recall']:.3f} "
                          f"{r['qps']:12,.0f} ({r['low']:,.0f}-{r['high']:,.0f})")
            g = next((r for r in unit["faiss_gpu"] if r["batch"] == b), None)       # none with --no-faiss-gpu
            if g:
                print(f"  batch {b}: FAISS GPU IVF, nprobe {g['nprobe']:<4d}{'':22s} recall {g['recall']:.3f} "
                      f"{g['qps']:12,.0f} ({g['low']:,.0f}-{g['high']:,.0f})")
            cpu = max((r for r in mine if r["path"].startswith("cpu")), key=lambda r: r["qps"], default=None)
            gpu_best = max((r for r in mine if r["path"].startswith("gpu")), key=lambda r: r["qps"], default=None)
            hnsw = max((r for r in unit["faiss"] if r["batch"] == b), key=lambda r: r["qps"])
            print(f"  batch {b}: CPU: siann {cpu['label'] if cpu else '-'} / FAISS HNSW {hnsw['storage']}: "
                  f"{ratio(cpu and cpu['qps'], hnsw['qps'])}; GPU: siann {gpu_best['label'] if gpu_best else '-'} / "
                  f"FAISS GPU IVF: {ratio(gpu_best and gpu_best['qps'], g and g['qps'])}")


if __name__ == "__main__":
    main()
