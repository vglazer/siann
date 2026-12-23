"""The CPU graph search's entry vectors: how many to start from, timed at matched recall.

Every CPU graph search starts from the vector nearest the mean and others spread evenly through the rows
(`graph.rs`): the distances to all of them before its first step. siann 2.2.0 started from about 256
(`GRAPH_ENTRIES`); since 2.3.0 calibration also tries about 16 (`GRAPH_FEW_ENTRIES`) and keeps them where they reach
the target with at least 10% fewer distances. This times one set of indexes against another:

--build DIR builds and saves each case's index with the siann installed (`kind="graph"`, recall target 0.95,
`graph_knn_scan="cpu"`, calibrated on the dataset's test queries 0-999), printing the build time and the entry
vectors chosen: SIFT1M's first 10,000 and 100,000 vectors and all of it (L2), GloVe-100 (cosine) and Music-100
(inner product). `graph_knn_scan="cpu"` builds the same graph each time.

--time LABEL DIR loads each index with the siann installed and searches the test queries 1,000-9,999 on the
CPU (`path="cpu-graph"`) at widths around its calibrated one: recall@10 as siann counts it (vectors at least as
near as the true 10th; exact search by `path="cpu-exact"`), and queries per second at batch sizes of 1 (the first
1,000 of them, one call each), 100 (90 calls) and 9,000 (one call), the best of three passes, all threads. Writes
`results/graph_entries_<LABEL>.json`, with each index's entry vectors.

--compare A B prints, per case and batch size, B's queries per second against A's at recall 0.95 (each
interpolated along its widths, in time per query), and each one's recall at the index's calibrated width.

    uv run --group bench python graph_entries.py --build ../data/graph_entries        # with siann 2.2.0
    uv run --group bench python graph_entries.py --time entries256 ../data/graph_entries
    uv run --group bench python graph_entries.py --build ../data/graph_entries_auto   # with siann 2.3.0
    uv run --group bench python graph_entries.py --ab ../data/graph_entries ../data/graph_entries_auto

--ab DIR_A DIR_B (siann 2.3.0, which reads the entry vectors from each file: 2.2.0's files start from the default
number) searches both sets in one process, alternating their passes, the best of five each, so that the machine's
drift between runs falls on both alike; writes `results/graph_entries_ab.json`.

(`entries16`: siann 2.2.0's engine rebuilt with 16 entry vectors in place of 256, searching the 2.2.0 indexes.)

A killed run resumes: indexes already built are kept, and --time and --ab save each case as it finishes and
skip saved ones when run again with the same siann and indexes (--fresh redoes everything).
"""
import argparse
import json
import platform
import time
from pathlib import Path

import siann

import numpy as np
from datasets import load
from provenance import siann_record

K = 10
CASES = (("sift-10k", "sift", 10_000, "l2"), ("sift-100k", "sift", 100_000, "l2"), ("sift-1m", "sift", None, "l2"),
         ("glove", "glove", None, "cosine"), ("music100", "music100", None, "ip"))
LADDER = (10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512,
          640, 768, 896, 1024)
RESULTS = Path(__file__).resolve().parent / "results"


def resumed(path: Path, fresh: bool, **same) -> dict | None:
    """The results saved so far at ``path`` (each finished case), where they were made with the same siann and the
    same ``same`` fields; None to start over."""
    if fresh or not path.exists():
        return None
    out = json.loads(path.read_text(encoding="utf-8"))
    if out.get("siann") != siann.__version__ or any(out.get(k) != v for k, v in same.items()):
        print(f"{path.name} was made with another siann or other indexes: starting over", flush=True)
        return None
    if out["cases"]:
        print(f"resuming {path.name}: {', '.join(out['cases'])} already timed", flush=True)
    return out


def data(dataset, n):
    xb, xq = load(dataset, 10_000)
    return (xb if n is None else np.ascontiguousarray(xb[:n])), xq


def build(directory: Path, fresh: bool = False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, dataset, n, metric in CASES:
        if (directory / f"{name}.siann").exists() and not fresh:
            print(f"{name}: already built in {directory}", flush=True)
            continue
        xb, xq = data(dataset, n)
        t = time.perf_counter()
        index = siann.Index(xb, metric, recall=0.95, kind="graph", calibration_queries=xq[:1000],
                            graph_knn_scan="cpu", device="cpu")
        seconds = time.perf_counter() - t
        index.save(directory / f"{name}.siann")
        entries = getattr(index._ivf.graph, "entries", 256)
        print(f"{name}: {len(xb):,} vectors, built in {seconds:.1f} s, from about {entries} entry vectors, ef "
              f"{index._ivf.graph.ef}", flush=True)


def qps(index, xq, ef, batch):
    calls = [xq[i:i + 1] for i in range(1000)] if batch == 1 else \
        [xq[i:i + batch] for i in range(0, len(xq), batch)]
    count = sum(len(c) for c in calls)
    best = np.inf
    for _ in range(3):
        t = time.perf_counter()
        for c in calls:
            index.search(c, K, path="cpu-graph", ef=ef)
        best = min(best, time.perf_counter() - t)
    return count / best


def time_label(label: str, directory: Path, fresh: bool = False) -> None:
    path = RESULTS / f"graph_entries_{label}.json"
    out = resumed(path, fresh, label=label, directory=str(directory)) or {
        "label": label, "directory": str(directory), **siann_record(), "machine": platform.platform(),
        "processor": platform.processor(), "cases": {}}
    RESULTS.mkdir(exist_ok=True)
    for name, dataset, n, metric in CASES:
        if name in out["cases"]:
            continue
        _, xq = data(dataset, n)
        xq = np.ascontiguousarray(xq[1000:10_000])
        index = siann.Index.load(directory / f"{name}.siann", device="cpu")
        cal = int(index.graph_stats(xq[:1], K).ef)                # the calibrated width
        exact = index.search(xq, K, path="cpu-exact")
        kth = exact.scores[:, K - 1:K]
        larger = metric in ("cosine", "ip")
        widths = sorted({w for w in LADDER if cal / 3 <= w <= cal * 3} | {cal})
        rows = []
        for ef in widths:
            r = index.search(xq, K, path="cpu-graph", ef=ef)
            near = (r.scores >= kth) if larger else (r.scores <= kth)
            recall = float((near & (r.indices >= 0)).mean())
            rows.append({"ef": ef, "recall": recall, "qps": {str(b): qps(index, xq, ef, b) for b in (1, 100, 9000)}})
            print(f"{label} {name}: ef {ef}, recall {recall:.4f}, "
                  + ", ".join(f"batch {b}: {v:,.0f} q/s" for b, v in rows[-1]["qps"].items()), flush=True)
        out["cases"][name] = {"calibrated_ef": cal, "entries": getattr(index._ivf.graph, "entries", 256),
                              "rows": rows}
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")     # each case kept as it finishes


def time_ab(dir_a: Path, dir_b: Path, passes: int = 5, fresh: bool = False) -> None:
    """Both sets of indexes searched in one process, their passes alternated (a, b, a, b, ...), the best of
    ``passes`` each: machine drift (5% between runs an hour apart) falls on both alike."""
    path = RESULTS / "graph_entries_ab.json"
    out = resumed(path, fresh, a=str(dir_a), b=str(dir_b), passes=passes) or {
        **siann_record(), "machine": platform.platform(), "processor": platform.processor(),
        "a": str(dir_a), "b": str(dir_b), "passes": passes, "cases": {}}
    RESULTS.mkdir(exist_ok=True)
    for name, dataset, n, metric in CASES:
        if name in out["cases"]:
            continue
        _, xq = data(dataset, n)
        xq = np.ascontiguousarray(xq[1000:10_000])
        pair = {s: siann.Index.load(d / f"{name}.siann", device="cpu") for s, d in (("a", dir_a), ("b", dir_b))}
        exact = pair["a"].search(xq, K, path="cpu-exact")
        kth = exact.scores[:, K - 1:K]
        larger = metric in ("cosine", "ip")
        cals = {s: int(i.graph_stats(xq[:1], K).ef) for s, i in pair.items()}
        lo, hi = min(cals.values()) / 3, max(cals.values()) * 3
        widths = sorted({w for w in LADDER if lo <= w <= hi} | set(cals.values()))
        case = {s: {"calibrated_ef": cals[s], "entries": getattr(i._ivf.graph, "entries", 256), "rows": []}
                for s, i in pair.items()}
        for ef in widths:
            rows = {}
            for s, index in pair.items():
                r = index.search(xq, K, path="cpu-graph", ef=ef)
                near = (r.scores >= kth) if larger else (r.scores <= kth)
                rows[s] = {"ef": ef, "recall": float((near & (r.indices >= 0)).mean()), "qps": {}}
            for b in (1, 100, 9000):
                calls = [xq[i:i + 1] for i in range(1000)] if b == 1 else [xq[i:i + b] for i in range(0, len(xq), b)]
                count = sum(len(c) for c in calls)
                best = {"a": np.inf, "b": np.inf}
                for _ in range(passes):
                    for s, index in pair.items():
                        t = time.perf_counter()
                        for c in calls:
                            index.search(c, K, path="cpu-graph", ef=ef)
                        best[s] = min(best[s], time.perf_counter() - t)
                for s in pair:
                    rows[s]["qps"][str(b)] = count / best[s]
            for s in pair:
                case[s]["rows"].append(rows[s])
            print(f"{name} ef {ef}: " + "; ".join(
                f"{s} recall {rows[s]['recall']:.4f}, " + ", ".join(f"{b}: {v:,.0f}" for b, v in rows[s]["qps"].items())
                for s in pair), flush=True)
        out["cases"][name] = case
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")     # each case kept as it finishes
    print(f"queries per second at recall 0.95, b / a (a: {dir_a.name}, b: {dir_b.name})")
    for name, case in out["cases"].items():
        parts = []
        for batch in ("1", "100", "9000"):
            qa, qb = at_recall(case["a"]["rows"], batch), at_recall(case["b"]["rows"], batch)
            parts.append(f"batch {batch}: " + ("n/a" if qa is None or qb is None else
                                               f"{qa:,.0f} -> {qb:,.0f} (x{qb / qa:.3f})"))
        print(f"  {name}: " + "; ".join(parts) + f"; entry vectors {case['a']['entries']} -> {case['b']['entries']}")


def at_recall(rows, batch, target=0.95):
    r = np.maximum.accumulate([x["recall"] for x in rows])
    per_query = [1 / x["qps"][batch] for x in rows]
    return None if r[-1] < target else 1 / float(np.interp(target, r, per_query))


def compare(a: str, b: str) -> None:
    ra, rb = (json.loads((RESULTS / f"graph_entries_{x}.json").read_text(encoding="utf-8")) for x in (a, b))
    print(f"queries per second at recall 0.95, {b} / {a} (siann {ra['siann']} / {rb['siann']})")
    for name in ra["cases"]:
        ca, cb = ra["cases"][name], rb["cases"][name]
        cals = (ca["calibrated_ef"], cb["calibrated_ef"])
        rec = [next((x["recall"] for x in c["rows"] if x["ef"] == e), None) for c, e in zip((ca, cb), cals,
                                                                                               strict=True)]
        ents = (ca.get("entries", 256), cb.get("entries", 256))
        parts = []
        for batch in ("1", "100", "9000"):
            qa, qb = at_recall(ca["rows"], batch), at_recall(cb["rows"], batch)
            parts.append(f"batch {batch}: " + ("n/a" if qa is None or qb is None else
                                               f"{qa:,.0f} -> {qb:,.0f} (x{qb / qa:.3f})"))
        print(f"  {name}: " + "; ".join(parts) + f"; entry vectors {ents[0]} -> {ents[1]}; recall at the "
              f"calibrated ef ({cals[0]} -> {cals[1]}): {rec[0]:.4f} -> {rec[1]:.4f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--build", metavar="DIR")
    p.add_argument("--time", nargs=2, metavar=("LABEL", "DIR"))
    p.add_argument("--compare", nargs=2, metavar=("A", "B"))
    p.add_argument("--ab", nargs=2, metavar=("DIR_A", "DIR_B"))
    p.add_argument("--fresh", action="store_true",
                   help="rebuild and re-time everything (else built indexes and timed cases are kept, and a run "
                        "killed part way resumes)")
    a = p.parse_args()
    if a.build:
        build(Path(a.build), a.fresh)
    if a.time:
        time_label(a.time[0], Path(a.time[1]), a.fresh)
    if a.compare:
        compare(*a.compare)
    if a.ab:
        time_ab(Path(a.ab[0]), Path(a.ab[1]), fresh=a.fresh)


if __name__ == "__main__":
    main()
