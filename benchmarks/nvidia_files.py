"""siann's graphs carried to cuVS and FAISS, read and searched there (the other libraries' own readers and searches;
siann writes the files itself: index.to_cagra, index.to_hnsw). On an NVIDIA GPU with cuVS, and FAISS where
installed:

- cuVS: a graph siann built (its default degree, 64), written in this cuVS's own format (5 or 6), loaded by
  cuvs.neighbors.cagra.load (the vectors from the file) and searched by cuVS's search: recall@10 against exact
  search at cuVS's widths, the links as loaded against siann's; by L2, inner product and cosine (small Gaussian
  data), and on SIFT's first --n vectors; an index with ids, whose source indices cuVS's search returns; an HNSW
  graph FAISS built, imported by siann and written for cuVS (its layer 0).
- FAISS: siann's graph written by to_hnsw (IndexHNSWCagra) and FAISS's own graph written back, read by
  faiss.read_index and searched by FAISS (its efSearch siann's calibrated width).

Each check runs on its own and prints its outcome or its error; the rest go on. Counts only: no timing.

    python nvidia_files.py --n 200000            # on an NVIDIA GPU with cuVS (Kaggle, Colab)
"""
import argparse
import os
import tempfile
import traceback

import siann

import numpy as np

K = 10


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f[f >= 0]) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


FAILED = []


def check(name: str):
    """Runs a check, printing its error and going on where it fails (the script exits with an error at the end)."""
    def wrap(f):
        try:
            f()
        except Exception:  # noqa: BLE001 (report every failure, keep checking)
            FAILED.append(name)
            print(f"{name}: FAILED", flush=True)
            traceback.print_exc()
    return wrap


def cuvs_search(path: str, q: np.ndarray, width: int, metric: str) -> tuple[np.ndarray, object]:
    """cuVS's own reading and search of a file: cagra.load, then cagra.search ``width`` wide."""
    import cupy as cp
    from cuvs.neighbors import cagra
    try:
        index = cagra.load(path)                   # cuVS before 26.12: the file's index, its vectors included
    except TypeError:                              # 26.12: load(index, filename, out_dataset) fills one given
        index = cagra.Index()
        cagra.load(index, path, cagra.Dataset())
    qs = q / np.linalg.norm(q, axis=1, keepdims=True) if metric == "cosine" else q
    _, found = cagra.search(cagra.SearchParams(itopk_size=int(width)), index,
                            cp.asarray(np.ascontiguousarray(qs, dtype=np.float32)), K)
    out = cp.asnumpy(cp.asarray(found)).astype(np.int64)
    out[(out < 0) | (out >= 0xFFFFFFFF)] = -1
    return out, index


def sift(n: int) -> tuple[np.ndarray, np.ndarray]:
    import h5py
    path = "sift-128-euclidean.hdf5"
    if not os.path.exists(path):
        from nvidia_graph import (  # with the request headers ann-benchmarks wants
            SIFT_URL,
            download,
        )
        download(SIFT_URL, path)
    with h5py.File(path, "r") as f:
        return np.ascontiguousarray(f["train"][:n], dtype=np.float32), np.ascontiguousarray(f["test"][:1300],
                                                                                            dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200_000, help="SIFT's first n vectors")
    a = p.parse_args()
    from siann._cuvs import cuvs_version, format_for
    version = cuvs_version()
    fmt = format_for(version)
    print(f"siann {siann.__version__}; cuVS {version}, its format {fmt}", flush=True)
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(1)
    g = rng.standard_normal((20_000, 32), dtype=np.float32)
    gq = rng.standard_normal((300, 32), dtype=np.float32)

    for metric in ("l2", "ip", "cosine"):
        @check(f"cuVS reads siann's {metric} graph")
        def _():
            index = siann.Index(g, metric, recall=0.95, kind="graph", calibration_queries=gq[:200], device="cpu")
            path = os.path.join(tmp, f"g_{metric}.cagra")
            wrote = index.to_cagra(path, version=fmt)
            truth = siann.Index(g, metric).search(gq[200:], K).indices
            width = max(index._ivf.graph.ef, 32)
            found, loaded = cuvs_search(path, gq[200:], width, metric)
            import cupy as cp
            same = np.array_equal(np.where(index._ivf.graph.links() >= 0, index._ivf.graph.links(), -1),
                                  cp.asnumpy(cp.asarray(loaded.graph)).astype(np.int64).astype(np.int32))
            print(f"cuVS reads siann's {metric} graph (format {wrote['version']}, degree {wrote['degree']}): links "
                  f"{'as siann wrote them' if same else 'DIFFERENT'}; cuVS's search at width {width}: recall@10 "
                  f"{recall(found, truth):.3f}; siann's at its own: "
                  f"{recall(index.search(gq[200:], K, path='cpu-graph').indices, truth):.3f}", flush=True)

    @check("cuVS returns siann's ids as source indices")
    def _():
        ids = 1_000_000 + 7 * np.arange(len(g), dtype=np.int64)
        index = siann.Index(np.empty((0, g.shape[1]), np.float32), "l2", recall=0.95, kind="graph",
                            calibration_queries=gq[:200], device="cpu")
        index.add(g, ids=ids)
        path = os.path.join(tmp, "ids.cagra")
        wrote = index.to_cagra(path, version=fmt)
        found, _ = cuvs_search(path, gq[200:], 64, "l2")
        truth = ids[siann.Index(g, "l2").search(gq[200:], K).indices]
        print(f"cuVS returns siann's ids ({wrote['ids']}): all among the ids {bool(np.isin(found, ids).all())}, "
              f"recall@10 {recall(found, truth):.3f}", flush=True)

    xb, xq = sift(a.n)
    cal, test = xq[:1000], xq[1000:]
    truth = siann.Index(xb, "l2").search(test, K).indices
    built = {}

    @check("cuVS reads siann's SIFT graph")
    def _():
        index = siann.Index(xb, "l2", recall=0.95, kind="graph", calibration_queries=cal)
        built["siann"] = index
        path = os.path.join(tmp, "sift.cagra")
        wrote = index.to_cagra(path, version=fmt)
        line = []
        for width in (32, 64, 128):
            found, _ = cuvs_search(path, test, width, "l2")
            line.append(f"width {width} recall@10 {recall(found, truth):.3f}")
        print(f"cuVS reads siann's SIFT graph ({len(xb):,} x {xb.shape[1]}, degree {wrote['degree']}, "
              f"{os.path.getsize(path) / 2**20:.0f} MiB): " + "; ".join(line), flush=True)

    try:
        import faiss
    except ImportError:
        faiss = None
        print("FAISS not installed: its checks left out", flush=True)
    if faiss is None:
        return

    @check("cuVS reads FAISS's HNSW graph through siann")
    def _():
        h = faiss.IndexHNSWFlat(xb.shape[1], 16)
        h.hnsw.efConstruction = 100
        h.add(xb)
        hpath = os.path.join(tmp, "sift_hnsw.faiss")
        faiss.write_index(h, hpath)
        built["hnsw"] = hpath
        imported = siann.Index.from_hnsw(hpath, "l2", recall=0.95, calibration_queries=cal)
        path = os.path.join(tmp, "from_hnsw.cagra")
        wrote = imported.to_cagra(path, version=fmt)
        found, _ = cuvs_search(path, test, 64, "l2")
        print(f"cuVS reads FAISS's HNSW graph through siann (M 16, layer 0: degree {wrote['degree']}, upper layers "
              f"{wrote['upper_layers']}): width 64 recall@10 {recall(found, truth):.3f}", flush=True)

    @check("FAISS reads siann's graph")
    def _():
        index = built["siann"]
        path = os.path.join(tmp, "sift_siann.faiss")
        wrote = index.to_hnsw(path)
        f = faiss.read_index(path)
        _, found = f.search(test, K)
        seen = faiss.downcast_index(f)
        print(f"FAISS {faiss.__version__} reads siann's graph ({wrote['format']}, efSearch {wrote['ef_search']}) as "
              f"{type(seen).__name__} (base_level_only {getattr(seen, 'base_level_only', 'not visible')}; the "
              f"wrapper has IndexHNSWCagra: {hasattr(faiss, 'IndexHNSWCagra')}): recall@10 {recall(found, truth):.3f}",
              flush=True)

    @check("FAISS reads its own graph written back by siann")
    def _():
        imported = siann.Index.from_hnsw(built["hnsw"], "l2", recall=0.95, calibration_queries=cal)
        path = os.path.join(tmp, "back.faiss")
        wrote = imported.to_hnsw(path)
        f = faiss.read_index(path)
        _, found = f.search(test, K)
        print(f"FAISS reads its own graph written back by siann ({wrote['format']}, efSearch {wrote['ef_search']}): "
              f"recall@10 {recall(found, truth):.3f}", flush=True)


if __name__ == "__main__":
    main()
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) failed: {', '.join(FAILED)}")
