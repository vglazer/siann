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

- cuVS's reading of the vectors' types siann.convert writes (--only convert): one graph's file as float32, then
  converted to float16 and uint8 (SIFT: integers 0-218), and int8 (integers -64 to 63), each loaded and searched by
  cuVS, its recall against the float32 file's.

Each check runs on its own and prints its outcome or its error; the rest go on. Counts only: no timing.

    python nvidia_files.py --n 200000            # on an NVIDIA GPU with cuVS (Kaggle, Colab)
    python nvidia_files.py --only convert        # the vectors' types alone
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
    with open(path, "rb") as f:                    # cuVS searches with queries of the type its vectors are stored as
        kind = f.read(4).rstrip(b"\x00").decode("latin1")
    qtype = {"<f4": np.float32, "<e2": np.float16, "|i1": np.int8, "|u1": np.uint8}[kind]
    _, found = cagra.search(cagra.SearchParams(itopk_size=int(width)), index,
                            cp.asarray(np.ascontiguousarray(qs, dtype=qtype)), K)
    out = cp.asnumpy(cp.asarray(found)).astype(np.int64)
    out[(out < 0) | (out >= 0xFFFFFFFF)] = -1
    return out, index


def convert_types(tmp: str, fmt: int, n: int) -> None:
    """cuVS loads and searches each vector type siann.convert writes: float16 and uint8 from SIFT's first n (its
    coordinates integers 0-218: uint8 exact, float16 exact too), int8 from integers -64 to 63; each against the float32
    file of the same graph, at the same width."""
    from siann._cuvs import read_cagra
    rng = np.random.default_rng(2)
    small = rng.integers(-64, 64, (20_000, 32)).astype(np.float32)
    xb, xq = sift(n)
    for name, x, q, types in (("SIFT", xb, xq[:300], ("float16", "uint8")),
                              ("integers -64 to 63", small, rng.integers(-64, 64, (300, 32)).astype(np.float32),
                               ("int8",))):
        @check(f"cuVS reads siann.convert's {', '.join(types)} ({name})")
        def _(x=x, q=q, types=types, name=name):
            index = siann.Index(x, "l2", recall=0.95, kind="graph", calibration_queries=q[:200], device="cpu")
            base = os.path.join(tmp, f"{types[0]}_f32.cagra")
            index.to_cagra(base, version=fmt)
            truth = siann.Index(x, "l2").search(q[200:], K).indices
            width = max(index._ivf.graph.ef, 32)
            ref, _ = cuvs_search(base, q[200:], width, "l2")
            line = [f"float32 recall@10 {recall(ref, truth):.3f}"]
            for t in types:
                path = os.path.join(tmp, f"{t}.cagra")
                wrote = siann.convert(base, path, dtype=t, version=fmt)
                stored = read_cagra(path)["dtype"]
                found, _ = cuvs_search(path, q[200:], width, "l2")
                same = float(np.mean([np.array_equal(a, b) for a, b in zip(found, ref)]))
                line.append(f"{t} ({wrote['vectors']}, stored {stored!r}): recall@10 {recall(found, truth):.3f}, the "
                            f"float32 file's results on {same:.0%} of queries")
                if recall(found, truth) < recall(ref, truth) - 0.01:
                    raise RuntimeError(f"{t}: recall {recall(found, truth):.3f} against float32's {recall(ref, truth):.3f}")
            print(f"cuVS reads siann.convert's files ({name}, {len(x):,} x {x.shape[1]}, format {fmt}, width "
                  f"{width}): " + "; ".join(line), flush=True)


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
    p.add_argument("--only", choices=("convert",), help="one check alone")
    a = p.parse_args()
    from siann._cuvs import cuvs_version, format_for
    version = cuvs_version()
    fmt = format_for(version)
    print(f"siann {siann.__version__}; cuVS {version}, its format {fmt}", flush=True)
    tmp = tempfile.mkdtemp()
    if a.only == "convert":
        convert_types(tmp, fmt, a.n)
        return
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
