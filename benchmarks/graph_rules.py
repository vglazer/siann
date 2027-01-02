"""The CPU graph search's early-termination rules, timed against the width alone at matched recall: Adaptive Beam
Search, Patience in Proximity and both together, as siann calibrates them, on siann's own graphs and on HNSW graphs
FAISS built (searched by siann, `Index.from_hnsw`), by L2, cosine or L1, and on CAGRA graphs NVIDIA's cuVS built
(cuvs_graphs.py's files in --cuvs-dir, read by `Index.from_cagra` with the dataset's vectors).

Per case (--cases): the index built once with the siann installed (`kind="graph"`, recall target 0.95, calibrated
on the dataset's queries 0-999; siann's graphs with `graph_knn_scan="cpu"`, which builds the same graph every time,
so one build per case is the whole build variance; an HNSW graph built by FAISS in a process of its own, M 16
with efConstruction 200 or M 32 with efConstruction 40 (HNSW_BUILDS), then imported) and saved under --dir, or loaded from there. siann's calibration (`stop="auto"`)
tunes each option on queries 0-999 to the smallest setting that reaches the target at its cap (1.5 times the
calibrated width): Adaptive Beam Search's gamma, Terminus's patience and depth, both together; the settings are
read from what it tried (`index._stop_tried`, internal), whatever it kept. On the held-out queries (1,000-9,999;
GIST's 1,000-1,999, its only others), each option's recall@10 and distances per query (`graph_stats(stop=...)`),
and the width alone that reaches each option's held-out recall (the smallest on a ladder from the calibrated width).
Recall@10 is the share of the true 10 nearest (`path="cpu-exact"`) returned.

Timing, interleaved (`timing.interleaved`): every round runs every candidate on the same held-out queries (other
queries each round), the order reversed every other round; the median, lowest and highest of --rounds rounds.
Batch sizes 1 (300 queries, one call each) and 1,000 (one call), all threads, `path="cpu-graph"`, the rule set per
search (`search(stop=...)`). Candidates: the width alone at the calibrated width, each option, and the width alone
matching each option's held-out recall. An A/B on one index: not tuned (`index.tune()` would time the same
candidates). With --recalibrate, a loaded index is calibrated again on queries 0-999 (`index.calibrate`), so that
it is timed as this siann calibrates (Terminus's depth tuned since 4.0.0), and calibration's own time is measured:
with Terminus tuned at every depth of `siann._graph.RANK_DEPTHS` against depth 10 alone, interleaved over
--cal-rounds rounds (the order reversed every other round), the index then calibrated with every depth for the
timing. Each finished case is written to `results/graph_rules<suffix>.json` at once, and a rerun resumes after
the cases written (--force starts over). The run stops itself at --budget seconds, keeping what it measured.

    uv run --group bench python graph_rules.py --dir ../data/graph_rules
    uv run --group bench python graph_rules.py --dir ../data/graph_rules --cases glove --suffix _glove
    uv run --group bench python graph_rules.py --dir ../data/graph_rules --recalibrate --suffix _terminus
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import siann

import numpy as np
from datasets import load
from provenance import siann_record
from timing import interleaved

K = 10
TARGET = 0.95
# case: (dataset, metric, graph: "siann", or an HNSW graph FAISS built: "hnsw" (M 16), "hnsw32" (M 32,
# efConstruction 40) or "hnswbest" (M 32, efConstruction 200))
CASES = {"sift": ("sift", "l2", "siann"), "glove": ("glove", "cosine", "siann"),
         "nytimes": ("nytimes", "cosine", "siann"), "gist": ("gist", "l2", "siann"),
         "hnsw-sift": ("sift", "l2", "hnsw"), "hnsw-glove": ("glove", "cosine", "hnsw"),
         "hnsw-nytimes": ("nytimes", "cosine", "hnsw"),
         "hnsw32-sift": ("sift", "l2", "hnsw32"), "hnsw32-glove": ("glove", "cosine", "hnsw32"),
         "hnsw32-nytimes": ("nytimes", "cosine", "hnsw32"),
         "hnswbest-sift": ("sift", "l2", "hnswbest"), "hnswbest-glove": ("glove", "cosine", "hnswbest"),
         "hnswbest-nytimes": ("nytimes", "cosine", "hnswbest"),
         # by L1 (the use case: an L1 graph FAISS built, searched by siann where cuVS has no L1 graph search); GloVe
         # raw (its cosine copy is normalized), NYTimes and DBpedia as served for cosine (normalized), SIFT, GIST as is
         "hnswbest-l1-glove": ("glove-raw", "l1", "hnswbest"), "hnswbest-l1-nytimes": ("nytimes", "l1", "hnswbest"),
         "hnswbest-l1-sift": ("sift", "l1", "hnswbest"), "hnswbest-l1-gist": ("gist", "l1", "hnswbest"),
         "hnswbest-l1-dbpedia": ("dbpedia", "l1", "hnswbest"),
         # CAGRA graphs cuVS built at its defaults (out-degree 64; cuvs_graphs.py), in --cuvs-dir
         "cuvs-sift": ("sift", "l2", "cuvs"), "cuvs-glove": ("glove", "cosine", "cuvs"),
         "cuvs-nytimes": ("nytimes", "cosine", "cuvs"), "cuvs-gist": ("gist", "l2", "cuvs"),
         "cuvs-dbpedia": ("dbpedia", "cosine", "cuvs")}
CUVS_FILES = {"sift": "sift-l2", "glove": "glove-cosine", "nytimes": "nytimes-cosine", "gist": "gist-l2",
              "dbpedia": "dbpedia-cosine"}   # cuvs_graphs.py's file of each dataset's graph
OPTIONS = ("distance", "rank", "both")
NAMES = {"distance": "distance-based termination", "rank": "rank-based termination", "both": "both"}
RESULTS = Path(__file__).resolve().parent / "results"
SINGLE, BATCH = 300, 1000
# FAISS's HNSW builds: (M, efConstruction); M 32 with efConstruction 40 as mac_faiss.py builds FAISS's own graphs
HNSW_BUILDS = {"hnsw": (16, 200), "hnsw32": (32, 40), "hnswbest": (32, 200)}   # hnswbest: FAISS's fastest
                                                                                 # (faiss_factored.py)

# FAISS builds the HNSW graph in a process of its own: on macOS its OpenMP runtime and PyTorch's cannot both start
# in one process (siann's PyTorch backend may start PyTorch's); reading the file starts neither
FAISS_BUILD = """
import sys, numpy as np, faiss
xb = np.load(sys.argv[1], mmap_mode="r")
f = faiss.IndexHNSWFlat(xb.shape[1], int(sys.argv[3]), {"l2": faiss.METRIC_L2, "l1": faiss.METRIC_L1}[sys.argv[5]])
f.hnsw.efConstruction = int(sys.argv[4])
f.add(np.ascontiguousarray(xb, dtype=np.float32))
faiss.write_index(f, sys.argv[2])
"""


def recall(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.array([len(set(f[f >= 0]) & set(t)) / K for f, t in zip(found, truth, strict=True)])


def build(name: str, xb: np.ndarray, xq: np.ndarray, folder: Path,
          storage: str = "auto", cuvs_dir: Path | None = None) -> tuple[siann.Index, float | None]:
    """The case's index, loaded from `folder` or built (and saved) with siann's calibration of every option;
    `storage` as for siann.Index (an index of another storage is saved under its own name)."""
    _, metric, graph = CASES[name]
    path = folder / f"{name}{'' if storage == 'auto' else '-' + storage}.siann"
    if path.exists():
        return siann.Index.load(path), None
    t = time.perf_counter()
    if graph == "cuvs":
        if cuvs_dir is None:
            raise SystemExit(f"{name}: a graph cuVS built: --cuvs-dir names the folder of cuvs_graphs.py's files")
        index = siann.Index.from_cagra(cuvs_dir / f"{CUVS_FILES[CASES[name][0]]}.cagra", metric, TARGET, xb=xb,
                                       calibration_queries=xq[:1000], stop="auto", storage=storage)
    elif graph == "siann":
        index = siann.Index(xb, metric, recall=TARGET, kind="graph", graph_knn_scan="cpu",
                            calibration_queries=xq[:1000], stop="auto", storage=storage)
    else:
        vectors, faiss_file = folder / f"{name}.npy", folder / f"{name}.faiss"
        if faiss_file.exists():                       # FAISS's graph, built for another storage of siann's
            vectors = None
        # cosine served as L2 over unit vectors, as siann searches it: the graph built over the same vectors
        if vectors is not None:
            np.save(vectors, xb / np.linalg.norm(xb, axis=1, keepdims=True) if metric == "cosine" else xb)
            m, ef_construction = HNSW_BUILDS[graph]
            subprocess.run([sys.executable, "-c", FAISS_BUILD, str(vectors), str(faiss_file), str(m),
                            str(ef_construction), "l1" if metric == "l1" else "l2"], check=True)
            vectors.unlink()
        index = siann.Index.from_hnsw(faiss_file, metric, TARGET, calibration_queries=xq[:1000], stop="auto",
                                      storage=storage)
    seconds = time.perf_counter() - t
    index.save(path)
    return index, seconds


def time_calibration(index: siann.Index, cal: np.ndarray, rounds: int) -> dict:
    """Calibration's time on ``cal``, Terminus tuned at every depth of siann._graph.RANK_DEPTHS against depth 10
    alone, interleaved (timing.interleaved; seconds, from its rates); the index left calibrated with every depth."""
    import siann._graph
    grid = tuple(siann._graph.RANK_DEPTHS)

    def calibrate(depths):
        def run(r):
            siann._graph.RANK_DEPTHS = depths
            try:
                t = time.perf_counter()
                index.calibrate(cal)
                return 1 / (time.perf_counter() - t)
            finally:
                siann._graph.RANK_DEPTHS = grid
        return run
    got = interleaved({"depths": calibrate(grid), "depth10": calibrate((10,))}, rounds=rounds, warm=False)
    index.calibrate(cal)                                  # every depth, for the timing
    return {"depth_grid": list(grid), **{k: {"median": 1 / s.median, "low": 1 / s.high, "high": 1 / s.low,
                                              "rounds": [1 / v for v in s.values]} for k, s in got.items()}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--budget", type=float, default=4 * 3600)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--cases", nargs="+", default=["sift", "glove", "nytimes", "gist", "hnsw-sift", "hnsw-glove"],
                   choices=sorted(CASES))
    p.add_argument("--suffix", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--base", type=int, help="only the first BASE base vectors: a smoke test, not a result")
    p.add_argument("--recalibrate", action="store_true", help="calibrate a loaded index again, timing calibration")
    p.add_argument("--cal-rounds", type=int, default=3)
    p.add_argument("--cuvs-dir", type=Path, help="cuvs_graphs.py's files, for the cuvs-* cases")
    a = p.parse_args()
    out = RESULTS / f"graph_rules{a.suffix}.json"
    result = {**siann_record(), "machine": platform.platform(), "target": TARGET, "cases": {}}
    if out.exists() and not a.force:
        result = json.loads(out.read_text(encoding="utf-8"))
        print(f"resuming {out}: {', '.join(result['cases']) or 'no cases'} done", flush=True)
    end = time.perf_counter() + a.budget
    a.dir.mkdir(parents=True, exist_ok=True)
    for name in a.cases:
        if name in result["cases"]:
            continue
        if end - time.perf_counter() < 60:
            print(f"out of time before {name}", flush=True)
            break
        dataset, metric, graph = CASES[name]
        xb, xq = load(dataset, 10_000)
        if a.base:
            xb = xb[:a.base]
        index, built = build(name, xb, xq, a.dir, cuvs_dir=a.cuvs_dir)
        del xb
        calibration = None
        if a.recalibrate and built is None:
            calibration = time_calibration(index, xq[:1000], a.cal_rounds)
            print(f"{name}: calibration {calibration['depths']['median']:.1f} s with depths "
                  f"{calibration['depth_grid']}, {calibration['depth10']['median']:.1f} s with depth 10 alone "
                  f"(median of {a.cal_rounds} interleaved rounds)", flush=True)
        tried = index._stop_tried
        width, cap = tried["width"], tried["cap"]
        held = xq[1000:]                                  # queries 0-999 calibrated the index
        h_truth = index.search(held, K, path="cpu-exact").indices
        print(f"{name}: {f'built in {built:.0f} s' if built else 'loaded'}; width {width}, cap {cap}; "
              f"{len(held):,} held-out queries", flush=True)
        case = {"dataset": dataset, "metric": metric, "graph": graph, "n": index.n, "width": width, "cap": cap,
                "build_seconds": built, "kept_by_calibration": tried["kept"], "calibration": calibration,
                "options": {}}

        def stats(q, truth, ef, stop):
            st = index.graph_stats(q, K, ef=ef, stop=stop)
            return float(recall(st.indices, truth).mean()), float(st.distances.mean())

        ladder = sorted({w for w in range(width, 3 * width + 1, max(1, width // 16))})
        alone = {w: stats(held, h_truth, w, "none") for w in ladder}
        case["width_alone"] = dict(zip(("recall", "distances"), alone[width], strict=True))
        cands = {f"width {width}": (width, "none")}
        for opt in OPTIONS:
            t = tried["tried"].get(opt)
            if t is None:               # absent: not tried (stop="auto" tries the rank-based rule only where the
                                        # distance-based rule does not pay); None: tried, short of the target
                print(f"  {NAMES[opt]}: " + ("not tried by calibration" if opt not in tried["tried"] else
                                             f"did not reach the target within ef {cap}"), flush=True)
                continue
            settings = {} if t["gamma"] is None else {"gamma": t["gamma"]}
            if t["rank"] is not None:
                settings |= {"patience": t["rank"]["patience"], "depth": t["rank"]["depth"]}
            r, d = stats(held, h_truth, cap, settings)
            match = next((w for w in ladder if alone[w][0] >= r), None)
            case["options"][opt] = {"settings": settings, "tune_recall": t["recall"], "recall": r, "distances": d,
                                    "width_matching": match,
                                    "width_matching_stats": None if match is None else dict(
                                        zip(("recall", "distances"), alone[match], strict=True))}
            cands[f"{NAMES[opt]} {settings}"] = (cap, settings)
            if match is not None:
                cands[f"width {match}"] = (match, "none")
            print(f"  {NAMES[opt]} {settings}: held out recall {r:.4f}, {d:,.0f} distances; the width alone "
                  f"reaches it at {match} with {alone[match][1] if match else float('nan'):,.0f}", flush=True)

        def case_fn(ef, stop, batch):
            n = SINGLE if batch == 1 else BATCH

            def run(r):
                # other queries each round; where the held-out set is no larger than a batch (GIST's 1,000),
                # every round searches all of it
                start = (max(r, 0) * n) % max(1, len(held) - n + 1)
                q = held[start:start + n]
                t = time.perf_counter()
                if batch == 1:
                    for i in range(len(q)):
                        index.search(q[i:i + 1], K, ef=ef, path="cpu-graph", stop=stop)
                else:
                    index.search(q, K, ef=ef, path="cpu-graph", stop=stop)
                return len(q) / (time.perf_counter() - t)
            return run

        case["timing"] = {}
        for batch in (1, BATCH):
            if end - time.perf_counter() < 30:
                print(f"  out of time: batch {batch} not timed", flush=True)
                break
            got = interleaved({c: case_fn(ef, stop, batch) for c, (ef, stop) in cands.items()}, rounds=a.rounds)
            case["timing"][str(batch)] = {c: {"median": s.median, "low": s.low, "high": s.high,
                                              "rounds": list(s.values)} for c, s in got.items()}
            base = got[f"width {width}"].median
            print(f"  batch {batch}: queries per second, median of {a.rounds} interleaved rounds [lowest, highest]",
                  flush=True)
            for c, s in got.items():
                print(f"    {c:58s} {s.median:>10,.0f} [{s.low:,.0f}, {s.high:,.0f}]  x{s.median / base:.3f}",
                      flush=True)
        result["cases"][name] = case
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"  saved to {out}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
