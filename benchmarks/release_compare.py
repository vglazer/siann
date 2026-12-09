"""siann's releases against each other on one machine: each installed from PyPI (or a wheel built here) into its own
virtual environment, an index built from the same vectors in each (kind="auto": IVF and graph, recall target 0.95,
routed as by default), and every CPU path timed pinned, and routing, at 1, 100 and 1,000 queries per search. For a
change to a library or backend under siann (a BLAS, a framework, a build flag), whose loss can hide in one path at
one batch size: OpenBLAS's coarse step ran on one thread from 1.0 to 2.3.0, a third slower in batches of 100 on 4
Linux CPUs.

Run where the release's wheels run, e.g. in the Linux container with the repository at /src:

    python benchmarks/release_compare.py --releases 2.3.0 --wheel /tmp/dist/siann-2.3.1-*.whl --dataset music100

Each environment is made once in --envs and reused (a wheel's is reinstalled each run). Each search is timed as the
median of 5 rounds, the paths interleaved within each round; each environment's index is calibrated on its own,
so each line states its settings (a difference there, rather than in the engine, can explain a difference in
speed). Prints a table per dataset: queries per second per release, and each against the first named."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BATCHES = (1, 100, 1000)
METRICS = {"sift": "l2", "music100": "ip", "glove": "l2", "glove-raw": "ip", "dbpedia": "l2"}
# the CPU paths, for releases without Index.paths
CPU_PATHS = ("cpu-exact", "cpu-split", "cpu-query", "cpu-query-blas", "cpu-list", "cpu-graph")


def worker(dataset: str, queries: int, rounds: int) -> dict:
    """In one environment: build, then time each CPU path and routing; returns what the driver prints."""
    import siann

    import numpy as np
    sys.path.insert(0, str(HERE))
    from datasets import load

    xb, xq0 = load(dataset, queries + 1000)
    calib, xq = xq0[:1000], np.ascontiguousarray(xq0[1000:], dtype=np.float32)
    options = {"kind": "auto", "calibration_queries": calib, "graph_knn_scan": "cpu"}
    t = time.perf_counter()
    while True:
        try:
            index = siann.Index(xb, METRICS[dataset], recall=0.95, **options)
            break
        except TypeError as e:             # an older release without one of the options
            name = next((o for o in options if o in str(e)), None)
            if name is None:
                raise
            del options[name]
    built = time.perf_counter() - t
    plan = [line.strip() for line in str(index.plan).splitlines()
            if line.strip().startswith(("calibrated", "graph index", "routing"))]
    paths = [p for p in getattr(index, "paths", CPU_PATHS) if p.startswith("cpu")]

    def run(path, b):
        q = xq[:max(b, min(len(xq), 200 * b))]
        kw = {} if path is None else {"path": path}
        t = time.perf_counter()
        for s in range(0, len(q), b):
            index.search(q[s:s + b], 10, **kw)
        return len(q) / (time.perf_counter() - t)

    usable = []
    for p in paths:
        try:
            run(p, 1)
            usable.append(p)
        except (TypeError, ValueError):
            pass
    cases = [(p, b) for b in BATCHES for p in [None, *usable]]
    for c in cases:
        run(*c)                                                            # warm each path and batch size
    times = {c: [] for c in cases}
    for _ in range(rounds):
        for c in cases:
            times[c].append(run(*c))
    return {"version": siann.__version__, "built": built, "plan": plan,
            "qps": {f"{p or 'routed'}@{b}": statistics.median(v) for (p, b), v in times.items()}}


def environment(envs: Path, release: str | None, wheel: str | None) -> Path:
    """A virtual environment holding the release (from PyPI) or the wheel, with what the worker needs."""
    name = f"siann-{release}" if release else "wheel"
    env = envs / name
    python = env / "bin" / "python"
    if not python.exists():
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
    if release:
        if subprocess.run([str(python), "-c", f"import siann; assert siann.__version__ == {release!r}"],
                          check=False, capture_output=True).returncode:
            subprocess.run([str(python), "-m", "pip", "install", "-q", f"siann=={release}", "h5py"], check=True)
    else:
        subprocess.run([str(python), "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", wheel],
                       check=True)
        subprocess.run([str(python), "-m", "pip", "install", "-q", wheel, "h5py"], check=True)
    return python


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--releases", nargs="+", default=[], help="versions on PyPI, e.g. 2.3.0 1.0.0")
    ap.add_argument("--wheel", help="a wheel built here, compared as the last")
    ap.add_argument("--dataset", nargs="+", default=["music100"], choices=sorted(METRICS))
    ap.add_argument("--queries", type=int, default=2000, help="timed queries (another 1,000 calibrate)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--envs", type=Path, default=Path("/tmp/release-compare"))
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a.dataset[0], a.queries, a.rounds)))
        return
    if len(a.releases) + bool(a.wheel) < 1:
        ap.error("name at least one release or a wheel")
    a.envs.mkdir(parents=True, exist_ok=True)
    pythons = [environment(a.envs, r, None) for r in a.releases]
    if a.wheel:
        pythons.append(environment(a.envs, None, a.wheel))
    for dataset in a.dataset:
        found = []
        for python in pythons:
            out = subprocess.run([str(python), __file__, "--worker", "--dataset", dataset, "--queries",
                                  str(a.queries), "--rounds", str(a.rounds)],
                                 check=True, capture_output=True, text=True, encoding="utf-8").stdout
            found.append(json.loads(out.strip().splitlines()[-1]))
        print(f"\n{dataset} ({METRICS[dataset]}, recall target 0.95), {a.queries:,} queries, queries per second")
        for f in found:
            print(f"  siann {f['version']}: built in {f['built']:.1f} s")
            for line in f["plan"]:
                print(f"    {line}")
        names = [f["version"] for f in found]
        keys = list(dict.fromkeys(k for f in found for k in f["qps"]))
        print(f"{'path@batch':>22}" + "".join(f"{n:>12}" for n in names)
              + "".join(f"{'/' + names[0]:>10}" for n in names[1:]))
        for key in keys:
            row = [f["qps"].get(key) for f in found]
            line = f"{key:>22}" + "".join(f"{v:>12,.0f}" if v else f"{'-':>12}" for v in row)
            for v in row[1:]:
                line += f"{v / row[0]:>10.2f}" if v and row[0] else f"{'-':>10}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
