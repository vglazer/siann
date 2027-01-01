"""The CPU graph search's Adaptive Beam Search, timed against the fixed width at matched
recall.

The rule (`graph.rs`, `Stop`) stops a search before it expands a candidate more than (1 + gamma) times as far
as the k-th nearest found so far, beside the width, which becomes a cap; on scores, factor (1 + gamma)^2 for L2
and cosine (searched as L2 over unit vectors), 1 + gamma for L1 and L-infinity. It is switched on per index with
the prototype's `index._ivf.core("graph").set_graph_distance_rule(factor)` (None: off).

Per case (--cases; SIFT1M by L2, L1 and L-infinity, GloVe-100 by cosine): the index built once with the siann installed (`kind="graph"`, recall
target 0.95, `graph_knn_scan="cpu"`, which builds the same graph each time, calibrated on the dataset's test
queries 0-999) and saved under --dir, or loaded from there. Then, on the same queries 0-999, gamma tuned for each
cap (1,024 and twice the calibrated width) to the smallest that reaches the target (bisection on the mean
recall@10); on the held-out queries 1,000-9,999, each setting's recall and distances per query, and the fixed
width that reaches the rule's held-out recall (the smallest on a ladder from the calibrated width). Recall@10 is
the share of the true 10 nearest (exact search, `path="cpu-exact"`) returned.

Timing, interleaved (`timing.interleaved`): every round runs every candidate on the same held-out queries (other
queries each round), the order reversed every other round; the median and the lowest and highest round. Batch
sizes: 1 (300 queries, one call each) and 1,000 (one call), all threads, `path="cpu-graph"`. Candidates: the
fixed calibrated width, each rule, and the fixed width matching each rule's recall. The run stops itself at
--budget seconds (builds included), keeping what it measured. Writes `results/graph_stop<suffix>.json` (not
overwritten unless --force).

    uv run --group bench python graph_stop.py --dir ../data/graph_stop --budget 1200
    uv run --group bench python graph_stop.py --dir ../data/graph_stop --cases sift-l1 sift-linf --suffix _sift_l1_linf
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
from timing import interleaved

K = 10
TARGET = 0.95
CASES = {"sift-1m": ("sift", "l2"), "glove": ("glove", "cosine"), "sift-l1": ("sift", "l1"),
         "sift-linf": ("sift", "linf")}
RESULTS = Path(__file__).resolve().parent / "results"
SINGLE, BATCH = 300, 1000


def factor(metric: str, gamma: float) -> float:
    return (1 + gamma) ** 2 if metric in ("l2", "cosine") else 1 + gamma


def recall(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.array([len(set(f[f >= 0]) & set(t)) / K for f, t in zip(found, truth, strict=True)])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--budget", type=float, default=1200)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--cases", nargs="+", default=["sift-1m", "glove"], choices=sorted(CASES))
    p.add_argument("--suffix", default="")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    out = RESULTS / f"graph_stop{a.suffix}.json"
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists; pass --force to recompute")
    end = time.perf_counter() + a.budget
    a.dir.mkdir(parents=True, exist_ok=True)
    result = {**siann_record(), "machine": platform.platform(), "target": TARGET, "cases": {}}
    for name in a.cases:
        dataset, metric = CASES[name]
        xb, xq = load(dataset, 10_000)
        path = a.dir / f"{name}.siann"
        if path.exists():
            index = siann.Index.load(path)
            built = None
        else:
            t = time.perf_counter()
            index = siann.Index(xb, metric, recall=TARGET, kind="graph", graph_knn_scan="cpu",
                                calibration_queries=xq[:1000])
            built = time.perf_counter() - t
            index.save(path)
        del xb
        core = index._ivf.core("graph")
        core.set_graph_distance_rule(None)
        tune, held = xq[:1000], xq[1000:]
        t_truth = index.search(tune, K, path="cpu-exact").indices
        h_truth = index.search(held, K, path="cpu-exact").indices
        cal = int(index.graph_stats(tune[:1], K).ef)
        print(f"{name}: {f'built in {built:.0f} s' if built else 'loaded'}; calibrated width {cal}", flush=True)
        case = {"metric": metric, "n": index.n, "calibrated_width": cal, "build_seconds": built, "rules": {}}

        def stats(q, truth, ef, f):
            core.set_graph_distance_rule(f)
            st = index.graph_stats(q, K, ef=ef)
            core.set_graph_distance_rule(None)
            return float(recall(st.indices, truth).mean()), float(st.distances.mean())

        case["fixed"] = dict(zip(("recall", "distances"), stats(held, h_truth, cal, None), strict=True))
        caps = sorted({1024, 2 * cal})
        ladder = sorted({w for w in range(cal, 2 * cal + 1, max(1, cal // 16))} | {1024, 2048})
        held_ladder = {w: stats(held, h_truth, w, None) for w in ladder}
        for cap in caps:
            lo, hi = 0.0, 1.0
            if stats(tune, t_truth, cap, factor(metric, hi))[0] < TARGET:
                print(f"  cap {cap}: no gamma up to 1 reaches {TARGET} on the tuning queries", flush=True)
                continue
            for _ in range(18):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if stats(tune, t_truth, cap, factor(metric, mid))[0] >= TARGET else (mid, hi)
            gamma = hi
            r, d = stats(held, h_truth, cap, factor(metric, gamma))
            match = next((w for w in ladder if held_ladder[w][0] >= r), None)
            case["rules"][str(cap)] = {"gamma": gamma, "factor": factor(metric, gamma), "recall": r, "distances": d,
                                       "fixed_width_matching": match,
                                       "fixed_matching": None if match is None else dict(
                                           zip(("recall", "distances"), held_ladder[match], strict=True))}
            print(f"  cap {cap}: gamma {gamma:.4f}; held out: recall {r:.4f}, {d:.0f} distances a query; the fixed "
                  f"width {match} reaches {held_ladder[match][0] if match else float('nan'):.4f} with "
                  f"{held_ladder[match][1] if match else float('nan'):.0f}; the calibrated width {cal}: "
                  f"{case['fixed']['recall']:.4f}, {case['fixed']['distances']:.0f}", flush=True)

        cands = {f"fixed width {cal}": (cal, None)}
        for cap, rule in case["rules"].items():
            cands[f"rule, cap {cap}, gamma {rule['gamma']:.4f}"] = (int(cap), rule["factor"])
            if rule["fixed_width_matching"] is not None:
                cands[f"fixed width {rule['fixed_width_matching']}"] = (rule["fixed_width_matching"], None)

        def case_fn(ef, f, batch):
            def run(r):
                q = held[(max(r, 0) * (SINGLE if batch == 1 else BATCH)) % (len(held) - BATCH):][
                    :SINGLE if batch == 1 else BATCH]
                core.set_graph_distance_rule(f)
                t = time.perf_counter()
                if batch == 1:
                    for i in range(len(q)):
                        index.search(q[i:i + 1], K, ef=ef, path="cpu-graph")
                else:
                    index.search(q, K, ef=ef, path="cpu-graph")
                dt = time.perf_counter() - t
                core.set_graph_distance_rule(None)
                return len(q) / dt
            return run

        case["timing"] = {}
        for batch in (1, BATCH):
            left = end - time.perf_counter()
            if left < 30:
                print(f"  out of time: batch {batch} not timed", flush=True)
                break
            rounds = a.rounds
            got = interleaved({c: case_fn(ef, f, batch) for c, (ef, f) in cands.items()}, rounds=rounds)
            case["timing"][str(batch)] = {c: {"median": s.median, "low": s.low, "high": s.high, "rounds": list(s.values)}
                                          for c, s in got.items()}
            base = got[f"fixed width {cal}"].median
            print(f"  batch {batch}: queries per second, median of {rounds} interleaved rounds [lowest, highest]",
                  flush=True)
            for c, s in got.items():
                print(f"    {c:40s} {s.median:>10,.0f} [{s.low:,.0f}, {s.high:,.0f}]  x{s.median / base:.3f}",
                      flush=True)
        result["cases"][name] = case
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
