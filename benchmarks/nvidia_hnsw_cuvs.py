"""The same SIFT1M vectors, two kinds of graph, one search: NVIDIA cuVS's CAGRA graph (built by cuVS, 64 links per
vector from 128) and FAISS's HNSW graph (M 32: 64 links per vector on its bottom layer, efConstruction 200, built on
the CPU), carried to cuVS by siann (Index.from_hnsw, then to_cagra, on the CPU: the step a FAISS user takes before
borrowing an NVIDIA GPU), both read by cuVS from their files (cagra.load) and searched by cuVS's own search
(single_cta; an HNSW node's empty slots skipped). Each graph's itopk_size is the smallest on a ladder reaching recall
0.95 on 1,000 calibration queries apart from the test queries; recall@10 on the test queries at that width; then
queries per second, every graph timed together (nvidia_graph.compare: timing.interleaved). Each kind of graph is
built twice (a build varies).

Run as steps, each a few minutes and each saving what it made in --work, so that a session cut short keeps them:

    python nvidia_hnsw_cuvs.py data             # SIFT1M and its exact neighbors (on the GPU)
    python nvidia_hnsw_cuvs.py cuvs 1           # cuVS's graph, build 1 (then 2)
    python nvidia_hnsw_cuvs.py faiss 1          # FAISS's HNSW, build 1 (then 2), carried to cuVS by siann
    python nvidia_hnsw_cuvs.py compare          # cuVS's search of every graph saved, calibrated and timed
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import time
from pathlib import Path

import siann

import numpy as np
from nvidia_graph import Deadline, K, compare, load_sift, recall

TARGET = 0.95
CALIBRATION = 1000
QUERIES = 10_000
LADDER = (32, 64, 96, 128, 160, 192, 256, 320, 384, 512)   # cuVS rounds itopk_size up to a multiple of 32


def stamp() -> str:
    return time.strftime("%H:%M:%S UTC", time.gmtime())


def load(path: str):
    """cuVS's reading of a CAGRA file, its vectors included (cagra.load; 26.12's form where the older one fails)."""
    from cuvs.neighbors import cagra
    try:
        return cagra.load(path)
    except TypeError:
        index = cagra.Index()
        cagra.load(index, path, cagra.Dataset())
        return index


def data(work: Path) -> None:
    xb, xq = load_sift()
    t = time.perf_counter()
    exact = siann.Index(xb, "l2", backend="torch")
    truth = exact.search(xq[:QUERIES], K, device="gpu").indices
    np.save(work / "truth.npy", truth)
    print(f"SIFT1M: {len(xb):,} x {xb.shape[1]}, {QUERIES:,} queries' exact neighbors in "
          f"{time.perf_counter() - t:.0f} s ({stamp()})", flush=True)


def cuvs_build(work: Path, b: int) -> None:
    from siann._cuvs import Cagra

    from cuvs.neighbors import cagra
    xb, _ = load_sift()
    t = time.perf_counter()
    built = Cagra.build(xb, "l2", 64, 128)
    seconds = time.perf_counter() - t
    cagra.save(str(work / f"cuvs{b}.cagra"), built.index, include_dataset=True)   # its vectors scaled
    np.save(work / f"cuvs{b}.scale.npy", np.float32(built.scale))
    print(f"cuVS's graph, build {b}: {seconds:.0f} s, 64 links per vector; saved ({stamp()})", flush=True)


def faiss_build(work: Path, b: int) -> None:
    import faiss
    xb, xq = load_sift()
    t = time.perf_counter()
    h = faiss.IndexHNSWFlat(xb.shape[1], 32)
    h.hnsw.efConstruction = 200
    h.add(xb)
    seconds = time.perf_counter() - t
    path = str(work / f"faiss{b}.faiss")
    faiss.write_index(h, path)
    print(f"FAISS's HNSW, build {b}: {seconds:.0f} s on {faiss.omp_get_max_threads()} threads, M 32 "
          f"({stamp()})", flush=True)
    t = time.perf_counter()
    index = siann.Index.from_hnsw(path, "l2", TARGET, device="cpu", calibration_queries=xq[:CALIBRATION],
                                  stop="none")
    from siann._cuvs import cuvs_version, format_for
    wrote = index.to_cagra(work / f"faiss{b}.cagra", version=format_for(cuvs_version()))   # this cuVS's format
    empty = float((np.asarray(index._ivf.graph.links()) < 0).sum(axis=1).mean())    # HNSW leaves slots empty
    print(f"  carried to cuVS by siann (from_hnsw, to_cagra) in {time.perf_counter() - t:.0f} s: format "
          f"{wrote['version']}, {wrote['degree']} slots per vector, upper layers: {wrote['upper_layers']}; "
          f"{empty:.1f} slots empty per vector on average ({stamp()})", flush=True)
    os.remove(path)


def compare_all(work: Path, batches, deadline: Deadline) -> None:
    from siann._cuvs import Cagra, cuvs_version
    _, xq = load_sift()
    truth = np.load(work / "truth.npy")
    cal, test = xq[:CALIBRATION], xq[CALIBRATION:QUERIES]
    cal_truth, test_truth = truth[:CALIBRATION], truth[CALIBRATION:]
    print(f"siann {siann.__version__}; cuVS {cuvs_version()}; {len(test):,} test queries", flush=True)
    graphs = [(f"cuVS's graph #{p.stem[4:]}", p, float(np.load(work / f"{p.stem}.scale.npy")))
              for p in sorted(work.glob("cuvs*.cagra"))]
    graphs += [(f"FAISS's HNSW via siann #{p.stem[5:]}", p, 1.0) for p in sorted(work.glob("faiss*.cagra"))]
    rows = []
    for label, path, scale in graphs:
        g = Cagra(load(str(path)), None, scale, "file")
        seen = []
        width = None
        for w in LADDER:
            r = recall(g.search(cal, K, w), cal_truth)
            seen.append(f"{w} {r:.3f}")
            if r >= TARGET:
                width = w
                break
        if width is None:
            print(f"  {label}: short of {TARGET} at itopk_size {LADDER[-1]} ({', '.join(seen)})", flush=True)
            continue
        found = g.search(test, K, width)
        print(f"  {label}: itopk_size {width} (calibration: {', '.join(seen)}); recall@10 "
              f"{recall(found, test_truth):.4f} ({stamp()})", flush=True)
        rows.append((f"{label}, itopk {width}", lambda qq, g=g, width=width: g.search(qq, K, width), found))
    if not rows:
        return
    cells = compare(rows, test, batches, deadline)
    print("  queries per second (median of the interleaved rounds):", flush=True)
    print("  " + " " * 40 + "".join(f"{b:>12,}" for b in batches), flush=True)
    for label, rates in cells.items():
        print(f"  {label:<40}" + "".join(f"{r:>12,.0f}" for r in rates), flush=True)
    print(f"# done {stamp()}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("data", "cuvs", "faiss", "compare"))
    p.add_argument("build", nargs="?", type=int, default=1, help="which build (cuvs, faiss)")
    p.add_argument("--work", default="hnsw_cuvs", help="where each step saves what it made")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000, 4000])
    p.add_argument("--budget", type=float, default=600, help="seconds for the comparison's timing")
    a = p.parse_args()
    work = Path(a.work)
    work.mkdir(exist_ok=True)
    print(f"# {a.step}{f' {a.build}' if a.step in ('cuvs', 'faiss') else ''}: started {stamp()}", flush=True)
    if a.step == "data":
        data(work)
    elif a.step == "cuvs":
        cuvs_build(work, a.build)
    elif a.step == "faiss":
        faiss_build(work, a.build)
    else:
        compare_all(work, a.batches, Deadline(a.budget))


if __name__ == "__main__":
    main()
