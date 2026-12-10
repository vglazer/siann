"""Routing's defaults (siann::routes::default_table: no timing) scored against the fastest path measured at each batch
size: the rate of the path the defaults choose over the fastest rate, on every measurement of every path pinned that
the results hold. An M3 Max (SIFT1M, Music-100, GloVe-100, DBpedia OpenAI: mac_faiss_*.json, two recall targets, 1,
100 and 9,000 queries; Music-100 and SIFT1M at many batch sizes: routing_2.4.0_mac*.txt), 4 Linux CPUs (Music-100 and
SIFT1M: routing_2.4.0_linux.txt) and a T4 (BENCHMARKS, the IVF and the graph on NVIDIA GPUs). Each case's facts are
the index's (its searches, its dimension, its CPU graph's calibrated width) and the machine's (its GPU backend).

    uv run --group bench python route_defaults.py
"""
import json
import re
from pathlib import Path

from siann._cpu import default_routes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DIM = {"sift": 128, "music100": 100, "glove": 100, "dbpedia": 1536}
BLAS = {"sift": True, "music100": True, "glove": True, "dbpedia": True}      # L2 or inner product (cosine as L2)


def tables(path: Path) -> dict:
    """{dataset: (rates {path: {batch: qps}}, the CPU graph's width)} from release_compare.py's output: the first
    release's column, the width from its first build's plan."""
    out, current = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        head = re.match(r"(\w[\w-]*) \(", line)
        if head and "queries per second" in line:
            current = head.group(1)
            out[current] = ({}, None)
        m = re.search(r"on the CPU, ef (\d+) reaches", line)
        if current and m and out[current][1] is None:
            out[current] = (out[current][0], int(m.group(1)))
        m = re.match(r"\s+(\S+)@(\d+)((?:\s+[\d,]+)+)(?:\s+[\d.]+)*\s+\d+%", line)
        if current and m and m.group(1) != "routed":
            out[current][0].setdefault(m.group(1), {})[int(m.group(2))] = float(m.group(3).split()[0].replace(",", ""))
    return out


def cases() -> list:
    out = []
    for ds in ("sift", "music100", "glove", "dbpedia"):
        for target, unit in json.loads((RESULTS / f"mac_faiss_{ds}.json").read_text(encoding="utf-8")).items():
            rates = {}
            for r in unit["siann"]["rows"]:
                rates.setdefault(r["path"], {})[9000 if r["batch"] == "all" else int(r["batch"])] = r["qps"]
            width = unit["siann"]["ef"] if unit["siann"].get("kind", "graph") == "graph" else None
            out.append(("M3 Max", "mlx", ds, f"recall {target}", rates, width))
    for name, label in (("routing_2.4.0_mac.txt", "M3 Max"), ("routing_2.4.0_mac_dense.txt", "M3 Max"),
                        ("routing_2.4.0_linux.txt", "4 Linux CPUs")):
        for ds, (rates, width) in tables(RESULTS / name).items():
            out.append((label, "mlx" if "Mac" in label or "M3" in label else None, ds, name, rates, width))
    t4 = {"0.95": {"gpu-query": {1: 2133, 100: 147919, 1000: 247573}, "cpu-query": {1: 3605, 100: 14534, 1000: 15102},
                   "gpu-graph": {1: 2375, 100: 124936, 1000: 224418}, "cpu-graph": {1: 12887, 100: 42644, 1000: 46645}},
          "0.99": {"gpu-query": {1: 2150, 100: 93034, 1000: 121359}, "cpu-query": {1: 3138, 100: 8390, 1000: 8279},
                   "gpu-graph": {1: 1453, 100: 84160, 1000: 140474}, "cpu-graph": {1: 7344, 100: 24350, 1000: 26094}}}
    widths = {"0.95": 27, "0.99": 63}                                   # BENCHMARKS: the CPU graph's ef there
    for target, rates in t4.items():
        out.append(("T4", "torch", "sift", f"recall {target}, first 200,000", rates, widths[target]))
    return out


def chosen(table: list, b: int, here: dict) -> str | None:
    """The path a search of b queries takes by the table (the entry of the largest size at or below b, its first
    path measured here)."""
    entry = [paths for size, paths in table if size <= b] or [table[0][1]]
    return next((p for p in entry[-1] if p in here), None)


def main() -> None:
    worst, low = 1.0, []
    for machine, gpu, ds, source, rates, width in cases():
        sizes = sorted({b for r in rates.values() for b in r})
        table = json.loads(default_routes(gpu if any(p.startswith("gpu") for p in rates) else None,
                                          "cpu-graph" in rates, "gpu-graph" in rates, "gpu-list" in rates, DIM[ds],
                                          width, BLAS[ds], sizes))["table"]
        cells = []
        for b in sizes:
            here = {p: r[b] for p, r in rates.items() if b in r}
            best = max(here, key=here.get)
            pick = chosen(table, b, here)
            v = here[pick] / here[best]
            worst = min(worst, v)
            if v < 0.9:
                low.append(f"{v:.2f}: {machine}, {ds}, {source}, {b} queries ({pick}; fastest {best})")
            cells.append(f"{b}: {v:.2f}" + ("" if pick == best else f" ({pick})"))
        print(f"{machine}, {ds}, {source}: " + "; ".join(cells))
    print(f"\nthe defaults' path / the fastest: worst {worst:.2f}; below 0.90:")
    for line in sorted(low):
        print(f"  {line}")


if __name__ == "__main__":
    main()
