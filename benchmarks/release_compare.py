"""siann's releases against each other on one machine: each installed from PyPI (or a wheel built here) into its own
virtual environment, an index built from the same vectors in each (kind="auto": IVF and graph, recall target 0.95,
routed as by default), and every CPU path timed pinned, and routing, at 1, 100 and 1,000 queries per search. For a
change to a library or backend under siann (a BLAS, a framework, a build flag), whose loss can hide in one path at
one batch size: OpenBLAS's coarse step ran on one thread from 1.0 to 2.3.0, a third slower in batches of 100 on 4
Linux CPUs.

Run where the release's wheels run, e.g. in the Linux container with the repository at /src:

    python benchmarks/release_compare.py --releases 2.3.0 --wheel /tmp/dist/siann-2.3.1-*.whl --dataset music100

A change to siann's own exact kernel shows in the cpu-exact rows of sift-l1 and sift-linf (SIFT by L1, and by
L-infinity, indexed for exact search alone) on every platform; by L2 it
shows only on a Mac, below 10 queries, where siann's kernel takes exact search instead of the BLAS.

Each environment is made once in --envs and reused (a wheel's is reinstalled each run). Within a build, every path
and batch size is timed interleaved (timing.interleaved: --rounds rounds, other queries each round); each release's
index is built --builds times, the releases alternating (A B B A ...), since routing and the graph differ from build
to build. Each build is calibrated on its own, so its settings and routes are printed (a difference there, rather
than in the engine, can explain a difference in speed). Prints a table per dataset: queries per second per release
(the median over builds of each build's median), each against the first named, and the spread (the widest range
of any release's rounds and builds, as a share of its median: differences within it are noise), then routing's
check: at each batch size, each release's routed search against the fastest path pinned there (well below 1:
routing chose another path). With --devices all the GPU's paths are timed too, as routing can choose them; with
--batches, sizes between those routing measures (it measures powers of two), where a wrong choice hides."""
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
METRICS = {"sift": "l2", "sift-l1": "l1", "sift-linf": "linf", "music100": "ip", "glove": "l2", "glove-raw": "ip",
           "dbpedia": "l2"}
# a case's vectors, where they are another case's: SIFT by L1 and by L-infinity, which siann's own kernel searches on
# every platform (L2, cosine and inner product go through a BLAS from 1 query on Linux and Windows, from 10 on a Mac)
DATA_OF = {"sift-l1": "sift", "sift-linf": "sift"}
# cases indexed for exact search alone: by L-infinity SIFT's integer coordinates tie so often that neither the IVF
# nor the graph reaches recall 0.95
EXACT = {"sift-linf"}
# the CPU paths, for releases without Index.paths
CPU_PATHS = ("cpu-exact", "cpu-split", "cpu-query", "cpu-query-blas", "cpu-list", "cpu-graph")


def worker(dataset: str, queries: int, rounds: int, only: list[str] | None = None,
           batches: tuple[int, ...] = BATCHES, devices: str = "cpu") -> dict:
    """In one environment: build, then time each CPU path and routing; returns what the driver prints."""
    import siann

    import numpy as np
    sys.path.insert(0, str(HERE))
    from datasets import load
    from timing import interleaved

    xb, xq0 = load(DATA_OF.get(dataset, dataset), queries + 1000)
    calib, xq = xq0[:1000], np.ascontiguousarray(xq0[1000:], dtype=np.float32)
    options = ({} if dataset in EXACT else
               {"recall": 0.95, "kind": "auto", "calibration_queries": calib, "graph_knn_scan": "cpu"})
    t = time.perf_counter()
    while True:
        try:
            index = siann.Index(xb, METRICS[dataset], **options)
            break
        except TypeError as e:             # an older release without one of the options
            name = next((o for o in options if o in str(e)), None)
            if name is None:
                raise
            del options[name]
    built = time.perf_counter() - t
    plan = [line.strip() for line in str(index.plan).splitlines()
            if line.strip().startswith(("calibrated", "graph index", "routing"))]
    paths = [p for p in getattr(index, "paths", CPU_PATHS)
             if (devices == "all" or p.startswith("cpu")) and (not only or p in only)]

    def run(path, b, r=0):
        n = max(b, min(len(xq), 200 * b))
        q = xq[(max(r, 0) * n + np.arange(n)) % len(xq)]                 # other queries each round
        kw = {} if path is None else {"path": path}
        index.search(q[:b], 10, **kw)       # untimed: a routed batch may run on the GPU, slow just after the CPU's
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
    timed = [None, *usable] if not only or "routed" in only else usable
    cases = {f"{p or 'routed'}@{b}": (lambda r, p=p, b=b: run(p, b, r)) for b in batches for p in timed}
    stats = interleaved(cases, rounds)
    return {"version": siann.__version__, "built": built, "plan": plan,
            "qps": {c: s.median for c, s in stats.items()}, "low": {c: s.low for c, s in stats.items()},
            "high": {c: s.high for c, s in stats.items()}}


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
    ap.add_argument("--builds", type=int, default=2, help="builds of each release's index, alternating")
    ap.add_argument("--envs", type=Path, default=Path("/tmp/release-compare"))
    ap.add_argument("--batches", type=int, nargs="+", default=list(BATCHES), help="queries per search")
    ap.add_argument("--devices", choices=["cpu", "all"], default="cpu",
                    help="the paths timed pinned: the CPU's, or every device's (routing's check needs every path "
                         "it can choose)")
    ap.add_argument("--paths", nargs="+", help="time only these (CPU paths, or routed): paths timed in one process "
                    "affect one another (a busy one, such as exact search on every thread, slows the next)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a.dataset[0], a.queries, a.rounds, a.paths, tuple(a.batches), a.devices)))
        return
    if len(a.releases) + bool(a.wheel) < 1:
        ap.error("name at least one release or a wheel")
    a.envs.mkdir(parents=True, exist_ok=True)
    pythons = [environment(a.envs, r, None) for r in a.releases]
    if a.wheel:
        pythons.append(environment(a.envs, None, a.wheel))
    for dataset in a.dataset:
        builds = [[] for _ in pythons]                          # each release's builds, in the order run
        for i in range(a.builds):
            for j in (range(len(pythons)) if i % 2 == 0 else reversed(range(len(pythons)))):
                out = subprocess.run([str(pythons[j]), __file__, "--worker", "--dataset", dataset, "--queries",
                                      str(a.queries), "--rounds", str(a.rounds), "--devices", a.devices,
                                      "--batches", *map(str, a.batches)] + (["--paths", *a.paths] if a.paths else []),
                                     check=True, capture_output=True, text=True, encoding="utf-8").stdout
                builds[j].append(json.loads(out.strip().splitlines()[-1]))
        target = "exact search" if dataset in EXACT else "recall target 0.95"
        print(f"\n{dataset} ({METRICS[dataset]}, {target}), {a.queries:,} queries, queries per second; "
              f"{a.builds} builds each, {a.rounds} rounds each")
        for runs in builds:
            for n, f in enumerate(runs, 1):
                print(f"  siann {f['version']}, build {n}: built in {f['built']:.1f} s")
                for line in f["plan"]:
                    print(f"    {line}")
        names = [runs[0]["version"] for runs in builds]
        keys = list(dict.fromkeys(k for runs in builds for f in runs for k in f["qps"]))
        print(f"{'path@batch':>22}" + "".join(f"{n:>12}" for n in names)
              + "".join(f"{'/' + names[0]:>10}" for n in names[1:]) + f"{'spread':>9}")
        for key in keys:
            row, spread = [], 0.0
            for runs in builds:
                got = [f for f in runs if key in f["qps"]]
                if not got:
                    row.append(None)
                    continue
                med = statistics.median(f["qps"][key] for f in got)
                low, high = min(f["low"][key] for f in got), max(f["high"][key] for f in got)
                row.append(med)
                spread = max(spread, (high - low) / med if med else 0.0)
            line = f"{key:>22}" + "".join(f"{v:>12,.0f}" if v else f"{'-':>12}" for v in row)
            for v in row[1:]:
                line += f"{v / row[0]:>10.2f}" if v and row[0] else f"{'-':>10}"
            print(line + f"{spread:>8.0%}", flush=True)
        # routing's check: routed against the fastest path pinned at each batch size, per release (well below 1:
        # routing chose another path than the fastest measured here)
        print("  routing: routed / the fastest pinned path at each batch size (median over builds)")
        for runs in builds:
            cells = []
            for b in a.batches:
                med = {k.split("@")[0]: statistics.median(f["qps"][k] for f in runs if k in f["qps"])
                       for k in keys if k.endswith(f"@{b}") and any(k in f["qps"] for f in runs)}
                pinned = {p: v for p, v in med.items() if p != "routed"}
                if "routed" in med and pinned:
                    best = max(pinned, key=pinned.get)
                    cells.append(f"{b}: {med['routed'] / pinned[best]:.2f} ({best})")
            print(f"    siann {runs[0]['version']}: " + "; ".join(cells), flush=True)


if __name__ == "__main__":
    main()
