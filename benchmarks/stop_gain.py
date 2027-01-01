"""When does Adaptive Beam Search pay? Its bookkeeping costs about the same per step whatever a distance costs, so
the share of distances it must save to be faster should depend on what a distance costs: the dimension and what the
search reads (bytes, float16 or float32 rows). This times the rule against the width alone at matched held-out
recall on the same graphs read different ways, so that only the cost of a distance changes.

Graphs: siann's CAGRA graphs saved by `graph_rules.py` and `faiss_factored.py` under --dir: SIFT1M (bytes, and
float32 from its float32 index), NYTimes-256 and GIST-960 (float16 copies, and float32 with the copies switched
off, an internal setting), GloVe-100 (float32). Per graph: Adaptive Beam Search as calibration tuned it (gamma, at
its cap) and the width alone at the smallest width whose held-out recall@10 reaches the rule's; distances per query
(`graph_stats`) and speed, timed interleaved (`timing.interleaved`, --rounds rounds, batches of 1 and 1,000). Writes
`results/stop_gain<suffix>.json` (not overwritten unless --force).

    uv run --group bench python stop_gain.py --dir ../data/graph_rules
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
# name: (dataset, saved index, float32 rows forced)
GRAPHS = {"SIFT1M, bytes": ("sift", "sift", False), "SIFT1M, float32": ("sift", "sift-float32", False),
          "NYTimes-256, float16": ("nytimes", "nytimes", False), "NYTimes-256, float32": ("nytimes", "nytimes", True),
          "GIST-960, float16": ("gist", "gist", False), "GIST-960, float32": ("gist", "gist", True),
          "GloVe-100, float32": ("glove", "glove", False)}


def smallest(rec, want: float, lo: int = K, hi: int = 1024) -> int | None:
    if rec(hi) < want:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if rec(mid) >= want else (mid + 1, hi)
    return lo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--graphs", nargs="+", default=list(GRAPHS), choices=list(GRAPHS))
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--suffix", default="")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    out = RESULTS / f"stop_gain{a.suffix}.json"
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists; pass --force to recompute")
    result = {**siann_record(), "machine": platform.platform(), "graphs": {}}
    for name in a.graphs:
        dataset, file, force32 = GRAPHS[name]
        path = a.dir / f"{file}.siann"
        if not path.exists():
            print(f"{name}: {path} missing, skipped", flush=True)
            continue
        ix = siann.Index.load(path, device="cpu")
        if force32:
            ix._ivf.graph.cpu_rows = "float32"          # internal: no float16 copies, before the first search
        rows = "bytes" if ix._storage == "uint8" else ix._ivf.graph.cpu_rows
        _, xq = load(dataset, 10_000)
        held = xq[1000:]
        truth = ix.search(held, K, path="cpu-exact").indices
        t = ix._stop_tried
        if not t["tried"].get("distance"):
            print(f"{name}: no Adaptive Beam Search setting reached the target", flush=True)
            continue
        cap, gamma = t["cap"], t["tried"]["distance"]["gamma"]
        rule = ix.graph_stats(held, K, ef=cap, stop={"gamma": gamma})
        r_rule = float(recall(rule.indices, truth).mean())
        w = smallest(lambda ef: float(recall(ix.search(held, K, ef=ef, path="cpu-graph", stop="none").indices,
                                             truth).mean()), r_rule)
        plain = ix.graph_stats(held, K, ef=w, stop="none")
        saved = 1 - float(rule.distances.mean()) / float(plain.distances.mean())
        g = {"dataset": dataset, "dimensions": ix.d, "rows": rows, "gamma": gamma, "cap": cap, "rule_recall": r_rule,
             "width_matching": w, "distances_rule": float(rule.distances.mean()),
             "distances_width": float(plain.distances.mean()), "distances_saved": saved,
             "hops_rule": float(rule.hops.mean()), "hops_width": float(plain.hops.mean())}

        def fn(ef, stop, batch):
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

        g["speedup"] = {}
        for batch in (1, BATCH):
            got = interleaved({"width": fn(w, "none", batch), "rule": fn(cap, {"gamma": gamma}, batch)},
                              rounds=a.rounds)
            g["speedup"][str(batch)] = {"median": got["rule"].median / got["width"].median,
                                        "width": got["width"].median, "rule": got["rule"].median}
        result["graphs"][name] = g
        print(f"{name} ({ix.d} dims, {rows}): {saved:.0%} fewer distances; speed x{g['speedup']['1']['median']:.3f} "
              f"(1 query), x{g['speedup'][str(BATCH)]['median']:.3f} (1,000)", flush=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
