"""siann's GPU graph search timed in one session per graph, every question answered from the same run: the rule
calibration keeps against the width alone, each of the device's kernels against the others (on NVIDIA siann's CUDA and
Triton searches, forced, not routed; on Apple's GPU its Metal search), and on NVIDIA cuVS's own CAGRA search of the same
graph, at matched recall. Replaces metal_rules_timing.py's and nvidia_cuda_graph.py's timings.

Per build of the graph (a file cuVS built, read by `Index.from_cagra` with the dataset's vectors; or --synthetic, a graph
siann builds over random vectors, for dry runs):

- calibration of the GPU's search alone (`siann._graph.CALIBRATE_CPU = False`, recall target 0.95 on the test queries
  0-999), the true neighbors of the held-out queries (1,000-9,999; GIST's 1,000-1,999) by siann's exact search on the
  GPU, its memory released before the graphs need it: no CPU work beyond reading the data;
- candidates, each with its held-out recall@10 (and every query's): for each kernel, the width alone at the calibrated
  width (and, for the first kernel, at widths around it: a curve for matched recall) and the rule calibration kept;
  cuVS's search (single-CTA and multi-CTA, each its own recall) at the list sizes around the one that reaches the target
  on the calibration queries;
- timing: every candidate in every round, the order reversed every other round, the held-out queries rotated alike for
  every candidate (timing.interleaved), queries per second by batch size, every round kept; a candidate whose projected
  measurement exceeds --skip seconds at a batch size is left out there and says so;
- the kernel that ran, confirmed by the index's own label under the forced choice.

Writes one JSON (--out): provenance (siann, the platform, library versions, the GPU), each build (graph file and hash,
calibration, candidates, timing), and the matched-recall summary: at each batch size, each siann candidate's speed
against cuVS's at the same recall (cuVS's curve interpolated at the candidate's recall, the faster of its two searches),
and the rule against the width alone.

    python gpu_timing.py --dataset glove --cuvs build1/glove-cosine.cagra build2/glove-cosine.cagra --out glove.json
    python gpu_timing.py --synthetic 20000 32 --out dry.json                       # a dry run, any GPU
"""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import siann
import siann._graph

import numpy as np
from provenance import siann_label
from timing import interleaved

K = 10
TARGET = 0.95
ITOPKS = tuple(range(32, 1025, 32))             # cuVS rounds its list to a multiple of 32
SINGLE_CTA_MAX = 512                             # cuVS's single-CTA search refuses a longer list (cuVS 26.06, T4:
                                                 # "itopk_size cannot be larger than 512", NYTimes, 2027-01-01)


def cuvs_algos(itopk: int) -> tuple[str, ...]:
    """cuVS's searches that take a list of ``itopk``: both up to SINGLE_CTA_MAX, the multi-CTA search beyond it."""
    return ("single_cta", "multi_cta") if itopk <= SINGLE_CTA_MAX else ("multi_cta",)
GIB = 2 ** 30


def now() -> str:
    return time.strftime("%H:%M:%S UTC", time.gmtime())


def memory_per_build(n: int, d: int, degree: int = 64, cuvs: bool = True) -> int:
    """Bytes one build holds on the GPU while timed: siann's float32 rows and links, and cuVS's copy of both."""
    one = n * d * 4 + n * degree * 4
    return one * (2 if cuvs else 1)


def builds_per_process(n: int, d: int, gpu_bytes: int, builds: int = 2, cuvs: bool = True) -> int:
    """How many builds fit in one process: all of them where their memory is within 80% of the GPU's (the exact search's
    copy for the true neighbors is released first), else one (a process per build). DBpedia on a T4: 1."""
    return builds if builds * memory_per_build(n, d, cuvs=cuvs) <= 0.8 * gpu_bytes else 1


def recall(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.array([len(set(f[f >= 0]) & set(t)) for f, t in zip(found, truth, strict=True)], dtype=np.int32)


def rate(call, q: np.ndarray, b: int, seconds: float) -> float:
    """Queries per second: distinct batches of b for at least ``seconds`` (one warm-up call first)."""
    call(q[:b])
    done, start, s = 0, time.perf_counter(), 0
    while time.perf_counter() - start < seconds or done == 0:
        if s + b > len(q):
            s = 0
        call(q[s:s + b])
        s, done = s + b, done + b
    return done / (time.perf_counter() - start)


def device() -> tuple[str, list[str]]:
    """The GPU siann searches on and its kernels: ("nvidia", ["cuda", "triton"]) (CUDA only where CuPy is installed),
    or ("apple", ["metal"])."""
    from siann import _backends
    if _backends.get("mlx").available():
        return "apple", ["metal"]
    torch = _backends.get("torch")
    if torch.available() and torch.device() == "cuda":
        from siann._graph import _cupy
        return "nvidia", (["cuda", "triton"] if _cupy() else ["triton"])
    if torch.available() and os.environ.get("TRITON_INTERPRET") == "1":
        return "nvidia", ["triton"]                      # a dry run: PyTorch's CPU device under Triton's interpreter
    raise SystemExit("no GPU siann searches graphs on")


def versions(where: str) -> dict:
    out = {"siann": siann_label(), "python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "torch", "triton", "cupy", "cuvs", "mlx"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except ImportError:
            pass
    if where == "nvidia" and cuda():
        import torch
        out["gpu"] = torch.cuda.get_device_name(0)
        out["gpu_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return out


def cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def peak_gpu_bytes(where: str) -> int | None:
    if where != "nvidia" or not cuda():
        return None
    import torch
    free, total = torch.cuda.mem_get_info()
    return int(total - free)


def release(where: str) -> None:
    import gc
    gc.collect()
    if where == "nvidia" and cuda():
        import torch
        torch.cuda.empty_cache()


class Forced:
    """siann's NVIDIA graph kernel forced for the calls inside (SIANN_NVIDIA_GRAPH, read at each search)."""

    def __init__(self, kernel: str):
        self.kernel = kernel

    def __enter__(self):
        self.old = os.environ.get("SIANN_NVIDIA_GRAPH")
        if self.kernel in ("cuda", "triton"):
            os.environ["SIANN_NVIDIA_GRAPH"] = self.kernel

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop("SIANN_NVIDIA_GRAPH", None)
        else:
            os.environ["SIANN_NVIDIA_GRAPH"] = self.old


def siann_call(index, kernel: str, width: int | None = None, alone: bool = False):
    def call(qq):
        with Forced(kernel):
            if alone:
                return index._ivf.search(qq, K, index.nprobe, "gpu-graph", width=width, rules=(None, None))
            return index._ivf.search(qq, K, index.nprobe, "gpu-graph")
    return call


def one_build(label: str, index, xb: np.ndarray, metric: str, cal, cal_truth, test, truth, where: str,
              kernels: list[str], use_cuvs: bool, a) -> dict:
    g = index._ivf.graph
    tried = getattr(index, "_stop_tried_gpu", None) or {}
    alone_w = int(tried.get("width", g.itopk))
    gpu = index.stop["gpu"] or {}
    out = {"label": label, "calibration": {"width_alone": alone_w, "width": int(g.itopk), "rule": gpu.get("rule"),
                                           "setting": {k: v for k, v in gpu.items() if k != "rule"}},
           "candidates": {}, "timing": {}}
    calls = {}
    for i, kernel in enumerate(kernels):
        with Forced(kernel):
            name_of = g.gpu_label                          # the kernel the index says searches, under the forced choice
        if where == "nvidia" and kernel not in name_of.lower():
            raise SystemExit(f"{label}: forced {kernel}, but the index names {name_of}")
        widths = [alone_w] if i else sorted({max(K, int(alone_w * f)) for f in (0.75, 1.0, 1.33)})
        for w in widths:
            calls[f"{kernel} alone {w}"] = (siann_call(index, kernel, w, alone=True), kernel, w, name_of)
        if gpu.get("rule") not in (None, "none"):
            calls[f"{kernel} rule"] = (siann_call(index, kernel), kernel, int(g.itopk), name_of)
    if use_cuvs:
        from siann._cuvs import Cagra
        t = time.time()
        cv = Cagra.from_links(xb, np.asarray(g.links()), "ip" if metric == "ip" else "l2")
        reach = next((w for w in ITOPKS if recall(cv.search(cal, K, w, cuvs_algos(w)[0]), cal_truth).mean() / K
                      >= TARGET), ITOPKS[-1])
        j = ITOPKS.index(reach)
        ladder = [w for w in ITOPKS[max(0, j - 1):j + 2]]
        out["calibration"]["cuvs_itopk"] = reach
        print(f"  {label}: cuVS's index over the same links in {time.time() - t:.1f} s; itopk {reach} reaches "
              f"{TARGET} on the calibration queries; timed at {ladder}", flush=True)
        for w in ladder:
            for algo in cuvs_algos(w):
                calls[f"cuvs {algo} {w}"] = ((lambda qq, w=w, algo=algo: cv.search(qq, K, w, algo)), "cuvs " + algo,
                                             w, "cuVS's search")
    for name, (call, kernel, w, name_of) in list(calls.items()):
        try:
            r = recall(call(test), truth)
        except Exception as e:                           # noqa: BLE001 - one candidate's failure, recorded, not the run's
            out["candidates"][name] = {"kernel": kernel, "width": w, "failed": f"{type(e).__name__}: {e}"}
            print(f"  {label}: {name}: failed ({type(e).__name__}: {e}); left out", flush=True)
            del calls[name]
            continue
        out["candidates"][name] = {"kernel": kernel, "width": w, "searched_by": name_of,
                                   "recall": float(r.mean() / K), "recall_per_query": r.tolist()}
        print(f"  {label}: {name}: recall@10 {r.mean() / K:.4f} ({name_of})", flush=True)
    out["peak_gpu_bytes"] = peak_gpu_bytes(where)
    shift = len(test) // a.rounds
    last = {}
    for bs in a.batches:
        active = {k for k in calls if k not in last or bs <= 100 or (bs / last[k]) * 2 <= a.skip}
        skipped = sorted(set(calls) - active)
        cases = {k: (lambda r, call=calls[k][0], bs=bs: rate(call, np.roll(test, max(r, 0) * shift, axis=0), bs,
                                                             a.seconds)) for k in calls if k in active}
        stats = interleaved(cases, a.rounds)
        out["timing"][str(bs)] = {k: {"median": s.median, "low": s.low, "high": s.high, "rounds": list(s.values)}
                                  for k, s in stats.items()}
        for k in skipped:
            out["timing"][str(bs)][k] = {"skipped": f"projected past {a.skip} s a measurement"}
        for k, s in stats.items():
            last[k] = s.median
        print(f"  {label}, batch {bs:,}: " + "; ".join(f"{k} {s.median:,.0f}" for k, s in stats.items())
              + (f"; skipped {', '.join(skipped)}" if skipped else "") + f" ({now()})", flush=True)
    return out


def matched(build: dict) -> dict:
    """At each batch size, each siann candidate's speed against cuVS's at the same recall (the faster of cuVS's two
    searches, its curve of speed against recall interpolated at the candidate's recall; None outside cuVS's range), and
    the rule against the width alone, at the calibrated width and at the rule's own recall (the width-alone curve)."""
    cand, out = build["candidates"], {}
    for bs, row in build["timing"].items():
        res = {}
        curves = {}
        for algo in ("cuvs single_cta", "cuvs multi_cta"):
            pts = sorted((cand[k]["recall"], row[k]["median"]) for k in row if cand[k]["kernel"] == algo
                         and "median" in row[k])
            if len(pts) >= 2:
                curves[algo] = pts
        for k, v in row.items():
            c = cand[k]
            if c["kernel"].startswith("cuvs") or "median" not in v:
                continue
            best = None
            for pts in curves.values():
                rs, qs = [p[0] for p in pts], [p[1] for p in pts]
                if rs[0] <= c["recall"] <= rs[-1]:
                    q = float(np.interp(c["recall"], rs, qs))
                    best = q if best is None else max(best, q)
            res[k] = {"recall": c["recall"], "qps": v["median"], "cuvs_qps_at_recall": best,
                      "against_cuvs": None if best is None else v["median"] / best}
        for k in [k for k in res if k.endswith(" rule")]:
            kern = k.split()[0]
            base = f"{kern} alone {build['calibration']['width_alone']}"
            if base in res:
                res[k]["against_alone"] = res[k]["qps"] / res[base]["qps"]
            # and at the rule's own recall: the kernel's width-alone curve (its widths around the calibrated one)
            pts = sorted((res[j]["recall"], res[j]["qps"]) for j in res if j.startswith(f"{kern} alone "))
            if len(pts) >= 2 and pts[0][0] <= res[k]["recall"] <= pts[-1][0]:
                q = float(np.interp(res[k]["recall"], [p[0] for p in pts], [p[1] for p in pts]))
                res[k]["against_alone_at_recall"] = res[k]["qps"] / q
        out[bs] = res
    return out


def main() -> None:
    from datasets import load
    from metal_rules_timing import METRIC, ip_as_l2
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=tuple(METRIC))
    p.add_argument("--cuvs", nargs="+", help="cuVS's graph files of the dataset, one build each")
    p.add_argument("--synthetic", nargs=2, type=int, metavar=("N", "D"), help="a dry run: random vectors, siann's graph")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seconds", type=float, default=0.5, help="timed seconds per measurement")
    p.add_argument("--skip", type=float, default=20.0, help="seconds a measurement may be projected to take")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000, 9000])
    p.add_argument("--no-cuvs", action="store_true", help="leave cuVS's search out (it needs an NVIDIA GPU and cuVS)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--probe", type=Path, help="also the CUDA kernel's probes (cuda_probe.py) on the first build, at the "
                   "calibrated width alone, written here")
    a = p.parse_args()
    where, kernels = device()
    use_cuvs = where == "nvidia" and cuda() and not a.no_cuvs
    siann._graph.CALIBRATE_CPU = False                       # the GPU's search calibrated alone: no CPU work
    res = {"provenance": versions(where), "started": now(), "device": where, "kernels": kernels, "target": TARGET,
           "batches": a.batches, "rounds": a.rounds, "builds": []}
    if a.synthetic:
        n, d = a.synthetic
        rng = np.random.default_rng(0)
        xb = rng.standard_normal((n, d), dtype=np.float32)
        xq = rng.standard_normal((3000, d), dtype=np.float32)
        metric, sources = "l2", [None]
        res["dataset"] = f"synthetic {n} x {d}"
    else:
        metric = METRIC[a.dataset]
        xb, xq = load("music100" if a.dataset == "music100-ip-as-l2" else a.dataset, 10_000)
        if a.dataset == "music100-ip-as-l2":
            xb, xq = ip_as_l2(xb, xq)
        sources = a.cuvs
        res["dataset"] = a.dataset
    xb = np.ascontiguousarray(xb, dtype=np.float32)
    split = 30 if a.synthetic else 1000                      # a dry run small (Triton's interpreter: ~0.1 s a query)
    cal, test = xq[:split], np.ascontiguousarray(xq[split:10_000 if not a.synthetic else 3 * split])
    res.update({"metric": metric, "n": len(xb), "d": int(xb.shape[1]), "held_out": len(test)})
    print(f"# {res['provenance']['siann']}, {where} ({', '.join(kernels)}{', cuVS' if use_cuvs else ''}); "
          f"{res['dataset']}: {len(xb):,} x {xb.shape[1]}, {metric}; {now()}", flush=True)
    exact = siann.Index(xb, metric)
    where_exact = "cpu" if a.synthetic else "gpu"          # a dry run exercises the graph searches, not exact search
    truth = exact.search(test, K, device=where_exact).indices
    cal_truth = exact.search(cal, K, device=where_exact).indices
    del exact
    release(where)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for b, src in enumerate(sources):
        t = time.perf_counter()
        if src is None:
            index = siann.Index(xb, metric, recall=TARGET, kind="graph", calibration_queries=cal, graph_degree=64,
                                graph_knn_scan="cpu")                # a dry run: the neighbor scan off the GPU
            file = {"file": None}
        else:
            index = siann.Index.from_cagra(src, metric, TARGET, xb=xb, calibration_queries=cal)
            file = {"file": str(src), "sha256": hashlib.sha256(Path(src).read_bytes()).hexdigest()}
        print(f"  build {b + 1}: calibrated in {time.perf_counter() - t:.0f} s ({now()})", flush=True)
        build = {**file, **one_build(f"build {b + 1}", index, xb, metric, cal, cal_truth, test, truth, where, kernels,
                                     use_cuvs, a)}
        build["matched"] = matched(build)
        res["builds"].append(build)
        a.out.write_text(json.dumps(res, indent=1, default=lambda o: o.item()) + "\n", encoding="utf-8")   # each build
        if a.probe and b == 0 and "cuda" in kernels:
            from cuda_probe import probe
            t = time.perf_counter()
            pr = {"dataset": res["dataset"], "provenance": res["provenance"], **file,
                  **probe(index, test, truth, build["calibration"]["width_alone"], K)}
            a.probe.parent.mkdir(parents=True, exist_ok=True)
            a.probe.write_text(json.dumps(pr, indent=1, default=lambda o: o.item()) + "\n", encoding="utf-8")
            print(f"  build 1: probes in {time.perf_counter() - t:.0f} s ({now()}): {a.probe}", flush=True)
        del index
        release(where)
    res["done"] = now()
    a.out.write_text(json.dumps(res, indent=1, default=lambda o: o.item()) + "\n", encoding="utf-8")
    for build in res["builds"]:
        for bs, row in build["matched"].items():
            cells = [f"{k} {v['qps']:,.0f} (recall {v['recall']:.4f}"
                     + (f", {v['against_cuvs']:.2f}x cuVS" if v["against_cuvs"] else "")
                     + (f", {v['against_alone']:.2f}x alone" if "against_alone" in v else "") + ")"
                     for k, v in row.items()]
            print(f"{build['label']}, batch {int(bs):,}: " + "; ".join(cells), flush=True)
    print(f"# done {now()}: {a.out}", flush=True)


if __name__ == "__main__":
    main()
