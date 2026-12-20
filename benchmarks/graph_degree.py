"""Graphs compared under one engine at matched degree: siann's CAGRA graph with 32 and with 64 links per vector
against FAISS's best-tuned HNSW graph (M 32, efConstruction 200: 64 links per vector on its bottom layer), all
searched by siann's CPU search, the same storage (siann's choice), at matched held-out recall.

`faiss_factored.py` found FAISS's best-tuned HNSW graph better than siann's CAGRA graph on GloVe-100 and NYTimes-256
under one engine, at twice the degree; this asks whether the degree is the difference. siann builds 32 links per
vector, pruned from each vector's 64 nearest (`siann._graph.DEGREE`, `INTERMEDIATE`); the degree-64 graph is built
with those set to 64 and 128 for its build alone (cuVS's defaults; internal settings, so this graph is searched on
the CPU only: siann's Metal search takes 32 links a step). Graphs with `graph_knn_scan="cpu"` (the same graph each
build); FAISS's graph is `faiss_factored.py`'s saved under --dir.

Per dataset: each graph's width alone at the smallest width whose held-out recall@10 reaches CAGRA-32's at its
calibrated width (queries 1,000-9,999; the true 10 nearest by siann's exact search), and each graph with Adaptive
Beam Search as its calibration tuned it (gamma, at its cap), its held-out recall reported; timed interleaved
(`timing.interleaved`), --rounds rounds, batches of 1 (300 queries) and 1,000, all threads. Writes
`results/graph_degree_<dataset><suffix>.json` when the dataset is done (not overwritten unless --force).

    uv run --group bench python graph_degree.py --dir ../data/graph_rules
"""
import argparse
import json
import platform
import time
from pathlib import Path

import siann
import siann._graph

import numpy as np
from datasets import load
from graph_rules import CASES, TARGET, build, recall
from timing import interleaved

K = 10
RESULTS = Path(__file__).resolve().parent / "results"
SINGLE, BATCH = 300, 1000


def smallest(rec, want: float, lo: int = K, hi: int = 1024) -> int | None:
    if rec(hi) < want:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if rec(mid) >= want else (mid + 1, hi)
    return lo


def degree64(dataset: str, xb: np.ndarray, xq: np.ndarray, folder: Path) -> siann.Index:
    path = folder / f"{dataset}-degree64.siann"
    if path.exists():
        return siann.Index.load(path, device="cpu")
    saved = siann._graph.DEGREE, siann._graph.INTERMEDIATE
    siann._graph.DEGREE, siann._graph.INTERMEDIATE = 64, 128
    try:
        t = time.perf_counter()
        index = siann.Index(xb, CASES[dataset][1], recall=TARGET, kind="graph", graph_knn_scan="cpu",
                            calibration_queries=xq[:1000], stop="auto", device="cpu")
        print(f"  CAGRA, 64 links: built in {time.perf_counter() - t:.0f} s", flush=True)
    finally:
        siann._graph.DEGREE, siann._graph.INTERMEDIATE = saved
    assert index._ivf.graph.links().shape[1] == 64
    index.save(path)
    return index


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["sift", "glove", "nytimes"],
                   choices=["sift", "glove", "nytimes", "gist"])
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--suffix", default="")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    for dataset in a.datasets:
        out = RESULTS / f"graph_degree_{dataset}{a.suffix}.json"
        if out.exists() and not a.force:
            print(f"{out} exists: {dataset} skipped", flush=True)
            continue
        metric = CASES[dataset][1]
        faiss_file = a.dir / f"{dataset}-hnsw-m32-efc200-float32-b0.faiss"
        if not faiss_file.exists():
            raise SystemExit(f"{faiss_file} missing: run faiss_factored.py first")
        xb, xq = load(dataset, 10_000)
        held = xq[1000:]
        graphs = {"CAGRA, 32 links": build(dataset, xb, xq, a.dir)[0],
                  "CAGRA, 64 links": degree64(dataset, xb, xq, a.dir)}
        hpath = a.dir / f"{dataset}-hnsw-m32-efc200.siann"
        if hpath.exists():
            graphs["HNSW, M 32, efConstruction 200"] = siann.Index.load(hpath, device="cpu")
        else:
            h = siann.Index.from_hnsw(faiss_file, metric, TARGET, calibration_queries=xq[:1000], stop="auto",
                                      device="cpu")
            h.save(hpath)
            graphs["HNSW, M 32, efConstruction 200"] = h
        del xb
        truth = graphs["CAGRA, 32 links"].search(held, K, path="cpu-exact").indices

        def rec(ix, ef, stop):
            return float(recall(ix.search(held, K, ef=ef, path="cpu-graph", stop=stop).indices, truth).mean())

        ref_ix = graphs["CAGRA, 32 links"]
        want = rec(ref_ix, ref_ix._stop_tried["width"], "none")
        res = {"siann": siann.__version__, "machine": platform.platform(), "dataset": dataset, "metric": metric,
               "reference_recall": want, "graphs": {}}
        cands = {}
        for name, ix in graphs.items():
            rows = "bytes" if ix._storage == "uint8" else ix._ivf.graph.cpu_rows
            w = smallest(lambda ef, ix=ix: rec(ix, ef, "none"), want)
            t = ix._stop_tried
            gamma = t["tried"]["abs"]["gamma"] if t["tried"].get("abs") else None
            r_rule = None if gamma is None else rec(ix, t["cap"], {"gamma": gamma})
            res["graphs"][name] = {"links": int(ix._ivf.graph.links().shape[1]), "rows": rows,
                                   "calibrated_width": t["width"], "width_matching": w, "cap": t["cap"],
                                   "gamma": gamma, "rule_recall": r_rule}
            print(f"  {name}: reads {rows}; width {w} reaches {want:.4f}; Adaptive Beam Search gamma {gamma} at ef "
                  f"{t['cap']}: recall {r_rule}", flush=True)
            if w is not None:
                cands[f"{name}: width {w}"] = (ix, w, "none")
            if gamma is not None:
                cands[f"{name}: Adaptive Beam Search"] = (ix, t["cap"], {"gamma": gamma})

        def fn(ix, ef, stop, batch):
            n = SINGLE if batch == 1 else BATCH

            def run(r):
                start = (max(r, 0) * n) % max(1, len(held) - n + 1)
                q = held[start:start + n]
                t0 = time.perf_counter()
                if batch == 1:
                    for i in range(len(q)):
                        ix.search(q[i:i + 1], K, ef=ef, path="cpu-graph", stop=stop)
                else:
                    ix.search(q, K, ef=ef, path="cpu-graph", stop=stop)
                return len(q) / (time.perf_counter() - t0)
            return run

        res["timing"] = {}
        for batch in (1, BATCH):
            got = interleaved({k: fn(*v, batch) for k, v in cands.items()}, rounds=a.rounds)
            res["timing"][str(batch)] = {k: {"median": s.median, "low": s.low, "high": s.high,
                                             "rounds": list(s.values)} for k, s in got.items()}
            print(f"  batch {batch}: queries per second, median of {a.rounds} interleaved rounds [lowest, highest]",
                  flush=True)
            for k, s in got.items():
                print(f"    {k:52s} {s.median:>10,.0f} [{s.low:,.0f}, {s.high:,.0f}]", flush=True)
        out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"  saved to {out}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
