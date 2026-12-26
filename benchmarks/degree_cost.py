"""What a graph's degree costs to build and keep: siann's graph index with 32 and with 64 links per vector
(`graph_degree=`), built with siann's defaults (recall target 0.95, calibration on test queries 0-999, stop="auto",
the default scan and device) on SIFT1M, GloVe-100 and NYTimes-256 (the datasets graph_degree.py timed the search on):
the whole construction's time and the graph build's share of it, the process's peak physical footprint (macOS,
sampled every 50 ms), the links' bytes, the saved index's size, and the calibrated widths. Each build runs in a
process of its own (memory peaks do not carry over); --rounds rounds, both degrees in each, the order reversed every
other round, so each side has several builds (a build's time varies). Prints a line per build and the medians with
their spread; writes `results/degree_cost_<dataset>.json` when a dataset is done (not overwritten unless --force).
Run on mains power, nothing else heavy running.

    uv run --group bench python degree_cost.py --rounds 3
"""
import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
DATASETS = {"sift": "l2", "glove": "cosine", "nytimes": "cosine"}
DEGREES = (32, 64)


def child(dataset: str, degree: int) -> None:
    """One build, in this process: prints its measurements as one JSON line."""
    import siann

    import numpy as np
    from build_memory import Recorder
    from datasets import load
    xb, xq = load(dataset, 1000)
    xb = np.ascontiguousarray(xb, dtype=np.float32)
    rec = Recorder()
    t = time.perf_counter()
    index = siann.Index(xb, DATASETS[dataset], recall=0.95, kind="graph", calibration_queries=xq[:1000],
                        graph_degree=degree)
    seconds = time.perf_counter() - t
    rec.stop = True
    g = index._ivf.graph
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "i.siann"
        index.save(path)
        size = path.stat().st_size
    links = g.links()
    print(json.dumps({"degree": degree, "seconds": seconds, "graph_seconds": g.build_seconds,
                      "peak_footprint_gib": max(s["footprint"] for _, s in rec.samples),
                      "links_mib": links.nbytes / 2 ** 20, "saved_mib": size / 2 ** 20, "ef": g.ef, "itopk": g.itopk,
                      "rule": index.stop["rule"], "scan": g.knn_scan, "n": len(xb), "d": xb.shape[1]}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--force", action="store_true")
    p.add_argument("--child", nargs=2, metavar=("DATASET", "DEGREE"), help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        child(a.child[0], int(a.child[1]))
        return
    from provenance import siann_label, siann_record
    print(f"# siann {siann_label()}, {platform.platform()}", flush=True)
    for dataset in a.datasets.split(","):
        out = RESULTS / f"degree_cost_{dataset}.json"
        if out.exists() and not a.force:
            print(f"{dataset}: {out.name} exists (--force to redo)", flush=True)
            continue
        builds = {d: [] for d in DEGREES}
        for r in range(a.rounds):
            for degree in (DEGREES if r % 2 == 0 else DEGREES[::-1]):
                run = subprocess.run([sys.executable, __file__, "--child", dataset, str(degree)], capture_output=True,
                                     text=True, encoding="utf-8", check=True, cwd=Path(__file__).resolve().parent)
                m = json.loads(run.stdout.strip().splitlines()[-1])
                builds[degree].append(m)
                print(f"{dataset} round {r + 1}, {degree} links: built in {m['seconds']:.1f} s (graph "
                      f"{m['graph_seconds']:.1f} s), peak {m['peak_footprint_gib']:.2f} GiB, links "
                      f"{m['links_mib']:.0f} MiB, saved {m['saved_mib']:.0f} MiB, ef {m['ef']}, itopk {m['itopk']}, "
                      f"rule {m['rule']}", flush=True)

        def median(d: int, key: str) -> float:
            v = sorted(b[key] for b in builds[d])
            return v[len(v) // 2]

        def spread(d: int, key: str) -> str:
            v = [b[key] for b in builds[d]]
            return f"{min(v):.1f}-{max(v):.1f}"
        for key in ("seconds", "graph_seconds", "peak_footprint_gib", "saved_mib"):
            print(f"{dataset} {key}: " + "; ".join(f"{d} links {median(d, key):.2f} ({spread(d, key)})"
                                                    for d in DEGREES)
                  + f"; 64 / 32 {median(64, key) / median(32, key):.2f}", flush=True)
        out.write_text(json.dumps({**siann_record(), "machine": platform.platform(), "dataset": dataset,
                                   "rounds": a.rounds, "builds": {str(d): v for d, v in builds.items()}}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
