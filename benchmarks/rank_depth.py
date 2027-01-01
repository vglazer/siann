"""Does calibration need to tune rank-based termination's depth? The rule tuned at every depth of
`siann._graph.RANK_DEPTHS` (calibration's default) against depth 10 alone, on siann's graphs at the default out-degree.

cagra-structure's offline study found that at out-degree 64 the tuned depth saves no more distances than depth 10 at
matched recall, while on sparser graphs (out-degree 32) it does; if depth 10 alone matches in time too, calibration
can tune one setting (the patience) instead of four bisections. Per case (--cases): siann's graph at its default
out-degree (`kind="graph"`, recall target 0.95, calibrated on the dataset's queries 0-999, `graph_knn_scan="cpu"`,
which builds the same graph every time, so one build is the whole build variance), `stop="rank"` so that the rank-based
rule is tuned wherever it reaches the target; then calibrated again with depth 10 alone (RANK_DEPTHS patched to (10,)),
each calibration's time measured. On the held-out queries (1,000-9,999; GIST's 1,000-1,999): each setting's recall@10
(the share of the true 10 nearest returned) and distances per query (`graph_stats(stop=...)`), at the calibrated cap.
Timing, interleaved (`timing.interleaved`, --rounds rounds, the order reversed every other round, other queries each
round, the same for every candidate): the fixed width at the calibrated width, the rule at the tuned depth, the rule at
depth 10; batch sizes 1 (300 queries, one call each) and 1,000 (one call), all threads, `path="cpu-graph"`, the rule set
per search (`search(stop=...)`). Each finished case is written to `results/rank_depth.json` at once; a rerun resumes
after the cases written (--force starts over).

    uv run --group bench python rank_depth.py --dir ../data/rank_depth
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
CASES = {"sift": ("sift", "l2"), "glove": ("glove", "cosine"), "nytimes": ("nytimes", "cosine"),
         "gist": ("gist", "l2"), "music100-ip": ("music100", "ip")}
OUT = Path(__file__).resolve().parent / "results" / "rank_depth.json"


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def settings(index) -> dict | None:
    s = index.stop
    if s is None or s.get("patience") is None:
        return None
    return {"patience": int(s["patience"]), "depth": int(s["depth"] or 10)}


def run_case(name: str, a) -> dict:
    dataset, metric = CASES[name]
    xb, xq = load(dataset, 10_000)
    cal, held = xq[:1000], xq[1000:]
    path = a.dir / f"{name}.siann"
    t = time.perf_counter()
    if path.exists():
        index = siann.Index.load(path)
        build_s = None
    else:
        index = siann.Index(xb, metric, recall=TARGET, kind="graph", calibration_queries=cal, stop="rank",
                            graph_knn_scan="cpu")
        build_s = time.perf_counter() - t
        index.save(path)
    print(f"  {name}: built or loaded in {time.perf_counter() - t:.0f} s", flush=True)

    # calibration with every depth, then with depth 10 alone, each timed (alternating, --cal-rounds rounds)
    grid = tuple(siann._graph.RANK_DEPTHS)
    cal_times = {"every depth": [], "depth 10": []}
    found = {}
    for r in range(a.cal_rounds):
        for label in (("every depth", "depth 10") if r % 2 == 0 else ("depth 10", "every depth")):
            siann._graph.RANK_DEPTHS = grid if label == "every depth" else (10,)
            t = time.perf_counter()
            index.calibrate(cal)
            cal_times[label].append(time.perf_counter() - t)
            found[label] = (settings(index), index.stop["ef"], index.stop.get("ef_alone"))
    siann._graph.RANK_DEPTHS = grid
    tuned, d10 = found["every depth"][0], found["depth 10"][0]
    cap, width = found["every depth"][1], found["every depth"][2] or found["every depth"][1]
    print(f"  {name}: tuned {tuned}, depth 10 {d10}, cap {cap}, width {width}", flush=True)

    truth = index.search(held, K, path="cpu-exact").indices
    cands = {"fixed width": ("none", width)}
    if tuned is not None:
        cands["tuned depth"] = (tuned, cap)
    if d10 is not None:
        cands["depth 10"] = (d10, cap)
    held_out = {}
    for c, (stop, ef) in cands.items():
        res = index.search(held, K, ef=ef, path="cpu-graph", stop=stop)
        st = index.graph_stats(held, K, ef=ef, stop=stop)
        held_out[c] = {"recall": recall(res.indices, truth), "distances": float(st.distances.mean()), "ef": ef,
                       "stop": stop}
        print(f"  {name}: {c}: recall {held_out[c]['recall']:.4f}, {held_out[c]['distances']:,.0f} distances", flush=True)

    timing = {}
    for batch, count in ((1, 300), (1000, 1000)):
        def case(stop, ef, batch=batch, count=count):
            def go(r):
                start = (max(r, 0) * count) % max(1, len(held) - count)
                q = held[start:start + count]
                t = time.perf_counter()
                for s in range(0, len(q), batch):
                    index.search(q[s:s + batch], K, ef=ef, path="cpu-graph", stop=stop)
                return len(q) / (time.perf_counter() - t)
            return go
        stats = interleaved({c: case(stop, ef) for c, (stop, ef) in cands.items()}, rounds=a.rounds)
        timing[str(batch)] = {c: {"qps_median": s.median, "qps_low": s.low, "qps_high": s.high} for c, s in stats.items()}
        base = stats["fixed width"].median
        print(f"  {name}: batch {batch}: " + ", ".join(f"{c} {s.median / base:.2f}x" for c, s in stats.items()), flush=True)
    return {"dataset": dataset, "metric": metric, "n": len(xb), "build_seconds": build_s, "cap": cap, "width": width,
            "tuned": tuned, "depth_10": d10,
            "calibration_seconds": {k: float(np.median(v)) for k, v in cal_times.items()},
            "held_out": held_out, "timing": timing}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--cases", nargs="+", default=list(CASES))
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--cal-rounds", type=int, default=2)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    out = {"cases": {}} if a.force or not OUT.exists() else json.loads(OUT.read_text(encoding="utf-8"))
    out |= {"siann": siann_record(), "machine": platform.platform(), "target": TARGET}
    for name in a.cases:
        if name in out["cases"]:
            print(f"{name}: done before", flush=True)
            continue
        out["cases"][name] = run_case(name, a)
        OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
