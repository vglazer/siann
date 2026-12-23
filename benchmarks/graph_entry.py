"""What makes FAISS's HNSW graph better than CAGRA's on some data: its hierarchy (each query entering where a greedy
descent of the upper layers ends) or its construction (its bottom layer itself)? Under siann's engine, the same HNSW
graph searched with the descent and without it (the upper layers switched off, an internal setting: the search then
starts from siann's spread entry vectors, 256 and 16, as on a CAGRA graph), beside siann's CAGRA graph of 64 links
(`graph_degree.py`'s), each at the smallest width whose held-out recall@10 reaches the descent's at its calibrated
width; distances per query (`graph_stats`) and speed, timed interleaved. If the bottom layer alone, entered like a
CAGRA graph, keeps HNSW's lead, the construction is the difference; if the lead goes, the hierarchy.

Reuses `graph_degree.py`'s saved indexes under --dir (FAISS's HNSW of M 32, efConstruction 200, imported, and the
degree-64 CAGRA graph). Writes `results/graph_entry_<dataset><suffix>.json` (not overwritten unless --force).

    uv run --group bench python graph_entry.py --dir ../data/graph_rules --datasets nytimes glove
"""
import argparse
import json
import platform
import time
from pathlib import Path

import siann

from datasets import load
from graph_rules import recall
from provenance import siann_record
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


def without_layers(path: Path, entries: int) -> siann.Index:
    """The HNSW index loaded with its upper layers switched off before its first search (the core is set from the
    graph then), its search starting from `entries` spread entry vectors."""
    ix = siann.Index.load(path, device="cpu")
    ix._ivf.graph.layers = None
    ix._ivf.graph.entries = entries
    return ix


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["nytimes", "glove"], choices=["sift", "glove", "nytimes", "gist"])
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--suffix", default="")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    for dataset in a.datasets:
        out = RESULTS / f"graph_entry_{dataset}{a.suffix}.json"
        if out.exists() and not a.force:
            print(f"{out} exists: {dataset} skipped", flush=True)
            continue
        hpath, cpath = a.dir / f"{dataset}-hnsw-m32-efc200.siann", a.dir / f"{dataset}-degree64.siann"
        if not (hpath.exists() and cpath.exists()):
            raise SystemExit(f"{hpath} or {cpath} missing: run graph_degree.py first")
        _, xq = load(dataset, 10_000)
        held = xq[1000:]
        graphs = {"HNSW, with the descent": siann.Index.load(hpath, device="cpu"),
                  "HNSW bottom layer, 256 spread entries": without_layers(hpath, 256),
                  "HNSW bottom layer, 16 spread entries": without_layers(hpath, 16),
                  "CAGRA, 64 links": siann.Index.load(cpath, device="cpu")}
        ref = graphs["HNSW, with the descent"]
        truth = ref.search(held, K, path="cpu-exact").indices

        def rec(ix, ef):
            return float(recall(ix.search(held, K, ef=ef, path="cpu-graph", stop="none").indices, truth).mean())

        want = rec(ref, ref._stop_tried["width"])
        res = {**siann_record(), "machine": platform.platform(), "dataset": dataset,
               "reference_recall": want, "graphs": {}}
        cands = {}
        for name, ix in graphs.items():
            w = smallest(lambda ef, ix=ix: rec(ix, ef), want)
            st = None if w is None else ix.graph_stats(held, K, ef=w, stop="none")
            res["graphs"][name] = {"entries": ix._ivf.graph.entries if ix._ivf.graph.layers is None else "descent",
                                   "width": w, "recall": None if w is None else rec(ix, w),
                                   "distances": None if st is None else float(st.distances.mean()),
                                   "hops": None if st is None else float(st.hops.mean())}
            g = res["graphs"][name]
            print(f"  {name}: width {w}, recall {g['recall']}, {g['distances']} distances, {g['hops']} hops a query",
                  flush=True)
            if w is not None:
                cands[name] = (ix, w)

        def fn(ix, ef, batch):
            n = SINGLE if batch == 1 else BATCH

            def run(r):
                start = (max(r, 0) * n) % max(1, len(held) - n + 1)
                q = held[start:start + n]
                t0 = time.perf_counter()
                if batch == 1:
                    for i in range(len(q)):
                        ix.search(q[i:i + 1], K, ef=ef, path="cpu-graph", stop="none")
                else:
                    ix.search(q, K, ef=ef, path="cpu-graph", stop="none")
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
                print(f"    {k:44s} {s.median:>10,.0f} [{s.low:,.0f}, {s.high:,.0f}]", flush=True)
        out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"  saved to {out}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
