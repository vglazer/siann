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
shows only below the batch size where the BLAS takes exact search over (products::BLAS_FROM: 16 on a Mac, 24
on x86-64, 1 on other processors).

Each environment is made once in --envs and reused (a wheel's is reinstalled each run). Within a build, every path
and batch size is timed interleaved (timing.interleaved: --rounds rounds, other queries each round); each release's
index is built --builds times, the releases alternating (A B B A ...), since routing and the graph differ from build
to build. Each build is calibrated on its own, so its settings and routes are printed (a difference there, rather
than in the engine, can explain a difference in speed). Prints a table per dataset: queries per second per release
(the median over builds of each build's median), each against the first named, and the spread (the widest range
of any release's rounds and builds, as a share of its median: differences within it are noise), then routing's
check: at each batch size and in each build, the pinned rate of the path routing chose against the fastest pinned
rate (well below 1: routing chose another path). With --devices all the GPU's paths are timed too, as routing can
choose them; with --batches, sizes between those routing measures (it measures powers of two), where a wrong choice
hides. With --isolate each build is saved once and each group of paths (routing; the CPU's approximate paths; the
CPU's exact search; the GPU's) timed in a process of its own on the loaded index, the groups interleaved by rounds:
paths timed in one process affect one another (exact search on every core slows what follows it; a GPU call just
after the CPU's runs slower).

Each finished build is kept in --envs/checkpoint.json: a run killed part way resumes from there when run again
with the same settings (--fresh starts over).
"""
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


def build(dataset: str, queries: int, tune: bool = False):
    """The dataset's index as the default builds it, its test queries, and what to print of it."""
    import siann

    import numpy as np
    sys.path.insert(0, str(HERE))
    from datasets import load

    xb, xq0 = load(DATA_OF.get(dataset, dataset), queries + 1000)
    calib, xq = xq0[:1000], np.ascontiguousarray(xq0[1000:], dtype=np.float32)
    options = ({} if dataset in EXACT else
               {"recall": 0.95, "kind": "auto", "calibration_queries": calib, "graph_knn_scan": "cpu"})
    if tune and dataset not in EXACT:
        options["tune"] = True             # routing measured at build (2.5.0 on; before, always): dropped below
                                           # for a release without the option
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
    return index, xq, built, plan


def runner(index, xq):
    """run(path, b, r): queries per second of `path` (None: routed) at b queries per search, on round r's queries."""
    import numpy as np

    def run(path, b, r=0):
        n = max(b, min(len(xq), 200 * b))
        q = xq[(max(r, 0) * n + np.arange(n)) % len(xq)]                 # other queries each round
        kw = {} if path is None else {"path": path}
        index.search(q[:b], 10, **kw)       # untimed: a routed batch may run on the GPU, slow just after the CPU's
        t = time.perf_counter()
        for s in range(0, len(q), b):
            index.search(q[s:s + b], 10, **kw)
        return len(q) / (time.perf_counter() - t)
    return run


def usable(index, run, devices: str, only: list[str] | None) -> list[str]:
    """The paths to time pinned: the index's (the CPU's, or every device's), those named, that it can search by."""
    paths = [p for p in getattr(index, "paths", CPU_PATHS)
             if (devices == "all" or p.startswith("cpu")) and (not only or p in only)]
    out = []
    for p in paths:
        try:
            run(p, 1)
            out.append(p)
        except (TypeError, ValueError):
            pass
    return out


def chosen(index, batches) -> dict:
    """The path routing takes at each batch size, asked of the index (no search run): routing's check compares
    that path's pinned rate with the fastest pinned rate, every path timed alike. Timed itself, routed search mixes
    devices in one process, its GPU batches just after CPU ones, and read up to 25% off either way. Empty where
    the index cannot say (an exact index; a release without the method)."""
    try:
        return {str(b): index._ivf_path(b, None) for b in batches}
    except (AttributeError, TypeError, ValueError):     # no IVF (exact search), or a release without the method
        return {}


def worker(dataset: str, queries: int, rounds: int, only: list[str] | None = None,
           batches: tuple[int, ...] = BATCHES, devices: str = "cpu", tune: bool = False) -> dict:
    """In one environment: build, then time each path and routing in this process; returns what the driver prints."""
    import siann
    sys.path.insert(0, str(HERE))
    from timing import interleaved

    index, xq, built, plan = build(dataset, queries, tune)
    run = runner(index, xq)
    paths = usable(index, run, devices, only)
    timed = [None, *paths] if not only or "routed" in only else paths
    cases = {f"{p or 'routed'}@{b}": (lambda r, p=p, b=b: run(p, b, r)) for b in batches for p in timed}
    stats = interleaved(cases, rounds)
    return {"version": siann.__version__, "built": built, "plan": plan, "chosen": chosen(index, batches),
            "qps": {c: s.median for c, s in stats.items()}, "low": {c: s.low for c, s in stats.items()},
            "high": {c: s.high for c, s in stats.items()}}


def worker_build(dataset: str, queries: int, devices: str, only: list[str] | None, save: str,
                 batches: tuple[int, ...], tune: bool = False) -> dict:
    """--isolate's first step: build, save the index, and say what it is and which paths it can search by."""
    import siann
    index, xq, built, plan = build(dataset, queries, tune)
    paths = usable(index, runner(index, xq), devices, only)
    index.save(save)
    return {"version": siann.__version__, "built": built, "plan": plan, "paths": paths,
            "chosen": chosen(index, batches)}


def worker_round(dataset: str, queries: int, saved: str, cases: list[str], r: int) -> dict:
    """--isolate's timing: the saved index loaded (its routes kept, on the same machine), each case of one group
    timed once on round r's queries, in the given order (reversed in odd rounds)."""
    import siann

    import numpy as np
    sys.path.insert(0, str(HERE))
    from datasets import load
    _, xq0 = load(DATA_OF.get(dataset, dataset), queries + 1000)
    xq = np.ascontiguousarray(xq0[1000:], dtype=np.float32)
    run = runner(siann.Index.load(saved), xq)
    out = {}
    for c in (cases if r % 2 == 0 else cases[::-1]):
        p, b = c.split("@")
        out[c] = run(None if p == "routed" else p, int(b), r)
    return out


def isolated(python: Path, dataset: str, a, saved: Path) -> dict:
    """One build timed with --isolate: built and saved once, then each group of paths (routing; the CPU's
    approximate paths; the CPU's exact search, which keeps every core busy and slows what follows it; the GPU's
    paths) timed in a process of its own on the loaded index, every group in each of --rounds rounds, the order
    reversed every other round, round r's queries alike for every group."""
    def call(*args):
        out = subprocess.run([str(python), __file__, "--dataset", dataset, "--queries", str(a.queries), *args],
                             check=True, capture_output=True, text=True, encoding="utf-8").stdout
        return json.loads(out.strip().splitlines()[-1])
    info = call("--worker-build", str(saved), "--devices", a.devices, "--batches", *map(str, a.batches),
                *(["--tune"] if a.tune else []),
                *(["--paths", *a.paths] if a.paths else []))
    paths = info["paths"]
    names = ([["routed"]] if not a.paths or "routed" in a.paths else []) + [
        [p for p in paths if p.startswith("cpu") and not p.endswith("exact")],
        [p for p in paths if p == "cpu-exact"], [p for p in paths if p.startswith("gpu")]]
    groups = [[f"{p}@{b}" for b in a.batches for p in g] for g in names if g]
    values = {c: [] for g in groups for c in g}
    for r in range(a.rounds):
        for g in (groups if r % 2 == 0 else groups[::-1]):
            for c, v in call("--worker-round", str(saved), "--round", str(r), "--cases", *g).items():
                values[c].append(v)
    saved.unlink(missing_ok=True)
    return {"version": info["version"], "built": info["built"], "plan": info["plan"], "chosen": info["chosen"],
            "qps": {c: statistics.median(v) for c, v in values.items()},
            "low": {c: min(v) for c, v in values.items()}, "high": {c: max(v) for c, v in values.items()}}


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
    ap.add_argument("--isolate", action="store_true",
                    help="each build saved once and each group of paths (routing; the CPU's approximate paths; the "
                         "CPU's exact search; the GPU's) timed in a process of its own, interleaved by rounds")
    ap.add_argument("--tune", action="store_true", help="indexes built with tune=True: routing measured at build "
                    "(siann 2.5.0 on; earlier releases always measured it)")
    ap.add_argument("--fresh", action="store_true",
                    help="discard the checkpoint (--envs/checkpoint.json: each finished build, kept so that a run "
                         "killed part way resumes from there) and start over")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-build", help=argparse.SUPPRESS)
    ap.add_argument("--worker-round", help=argparse.SUPPRESS)
    ap.add_argument("--round", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--cases", nargs="+", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a.dataset[0], a.queries, a.rounds, a.paths, tuple(a.batches), a.devices, a.tune)))
        return
    if a.worker_build:
        print(json.dumps(worker_build(a.dataset[0], a.queries, a.devices, a.paths, a.worker_build,
                                      tuple(a.batches), a.tune)))
        return
    if a.worker_round:
        print(json.dumps(worker_round(a.dataset[0], a.queries, a.worker_round, a.cases, a.round)))
        return
    if len(a.releases) + bool(a.wheel) < 1:
        ap.error("name at least one release or a wheel")
    a.envs.mkdir(parents=True, exist_ok=True)
    pythons = [environment(a.envs, r, None) for r in a.releases]
    labels = list(a.releases)
    if a.wheel:
        pythons.append(environment(a.envs, None, a.wheel))
        w = Path(a.wheel).stat()                            # a rebuilt wheel is another candidate
        labels.append(f"{Path(a.wheel).name}:{w.st_size}:{int(w.st_mtime)}")
    # the checkpoint: each finished build, under its dataset, release and build number, for the run's settings
    checkpoint = a.envs / "checkpoint.json"
    settings = {"queries": a.queries, "rounds": a.rounds, "batches": a.batches, "devices": a.devices,
                "paths": a.paths, "isolate": a.isolate, "tune": a.tune}
    done = {}
    if checkpoint.exists() and not a.fresh:
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("settings") == settings:
            done = saved["builds"]
        else:
            print("the checkpoint was made with other settings: not used", flush=True)

    def keep(key, result):
        done[key] = result
        checkpoint.write_text(json.dumps({"settings": settings, "builds": done}), encoding="utf-8")
    for dataset in a.dataset:
        builds = [[] for _ in pythons]                          # each release's builds, in the order run
        resumed = 0
        for i in range(a.builds):
            for j in (range(len(pythons)) if i % 2 == 0 else reversed(range(len(pythons)))):
                key = f"{dataset}|{labels[j]}|{i}"
                if key in done:
                    builds[j].append(done[key])
                    resumed += 1
                    continue
                if a.isolate:
                    result = isolated(pythons[j], dataset, a, a.envs / f"index-{j}.siann")
                else:
                    out = subprocess.run([str(pythons[j]), __file__, "--worker", "--dataset", dataset, "--queries",
                                          str(a.queries), "--rounds", str(a.rounds), "--devices", a.devices,
                                          "--batches", *map(str, a.batches)]
                                         + (["--paths", *a.paths] if a.paths else []) + (["--tune"] if a.tune else []),
                                         check=True, capture_output=True, text=True, encoding="utf-8").stdout
                    result = json.loads(out.strip().splitlines()[-1])
                result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                builds[j].append(result)
                keep(key, result)
        if resumed:
            stamps = sorted(f["finished"] for runs in builds for f in runs if "finished" in f)
            print(f"\n{dataset}: {resumed} of {a.builds * len(pythons)} builds resumed from the checkpoint "
                  f"(finished {stamps[0]} to {stamps[-1]}): builds timed apart in time compare less closely",
                  flush=True)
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
        # routing's check, per release and build: at each batch size, the pinned rate of the path routing chose
        # against the fastest pinned rate (well below 1: routing chose another path than the fastest measured
        # here); where a build cannot say what it chose, routed search timed against the fastest
        print("  routing: the path routing chose (or routed search, timed: *) / the fastest pinned path, per build")
        for runs in builds:
            for n, f in enumerate(runs, 1):
                cells = []
                for b in a.batches:
                    pinned = {k.split("@")[0]: v for k, v in f["qps"].items() if k.endswith(f"@{b}")
                              and not k.startswith("routed@")}
                    if not pinned:
                        continue
                    best = max(pinned, key=pinned.get)
                    pick = f.get("chosen", {}).get(str(b))
                    if pick in pinned:
                        cells.append(f"{b}: {pinned[pick] / pinned[best]:.2f} ({pick}; fastest {best})"
                                     if pick != best else f"{b}: 1.00 ({pick})")
                    elif f"routed@{b}" in f["qps"]:
                        cells.append(f"{b}: {f['qps'][f'routed@{b}'] / pinned[best]:.2f}* ({best})")
                print(f"    siann {f['version']}, build {n}: " + "; ".join(cells), flush=True)


if __name__ == "__main__":
    main()
