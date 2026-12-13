"""Graphs built by NVIDIA cuVS alone (no siann), saved as cuVS saves them, for siann's import of outside graphs:
SIFT's first --n vectors by L2 with cuVS's default parameters (sift_200k.cagra, the vectors included), and small
Gaussian fixtures for each metric cuVS's CAGRA builds (L2, inner product, cosine where this cuVS has it), each at
cuVS's default degree and at 32, with and without the vectors. Each file is read back here record by record (its
format version, sizes, degree, metric code and how the vectors are stored), and each graph's recall@10 against
cuVS's brute force is printed. Everything is zipped into cuvs_export.zip, to download.

With --glove, only GloVe-100 instead (ann-benchmarks' glove-100-angular, all 1,183,514 vectors, normalized as
siann's datasets.py serves them, so that L2 ranks as cosine): cuVS's graph by L2 with its default parameters, saved
without the vectors (glove_cosine.cagra, about 300 MB; the vectors are the dataset's, normalized), zipped into
cuvs_glove.zip.

    python cuvs_export.py --n 200000            # on an NVIDIA GPU with cuVS (Kaggle, Colab)
    python cuvs_export.py --glove
"""
import argparse
import ast
import os
import struct
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np

TEXMEX_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
SIFT_URL = "http://ann-benchmarks.com/sift-128-euclidean.hdf5"
GLOVE_URL = "http://ann-benchmarks.com/glove-100-angular.hdf5"
K = 10
FIXTURE_N, FIXTURE_D = 2_000, 32
METRICS = ("sqeuclidean", "inner_product", "cosine")


def download(url: str, path: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; benchmark-download)"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r, open(path + ".part", "wb") as f:
        while chunk := r.read(8 << 20):
            f.write(chunk)
    os.replace(path + ".part", path)
    print(f"  downloaded {url} in {time.perf_counter() - t:.0f} s", flush=True)


def fvecs(data: bytes) -> np.ndarray:
    d = int(np.frombuffer(data[:4], dtype=np.int32)[0])
    return np.frombuffer(data, dtype=np.float32).reshape(-1, d + 1)[:, 1:].copy()


def load_sift() -> tuple[np.ndarray, np.ndarray]:
    """SIFT1M's base vectors and queries: the TEXMEX corpus (170 MB), or ann-benchmarks' file where that fails."""
    try:
        import tarfile
        if not os.path.exists("sift.tar.gz"):
            download(TEXMEX_URL, "sift.tar.gz")
        with tarfile.open("sift.tar.gz") as t:
            read = {m.name.split("/")[-1]: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
        return fvecs(read["sift_base.fvecs"]), fvecs(read["sift_query.fvecs"])
    except (urllib.error.URLError, OSError) as e:
        print(f"  TEXMEX failed ({e}); ann-benchmarks' file instead", flush=True)
        import h5py
        if not os.path.exists("sift.hdf5"):
            download(SIFT_URL, "sift.hdf5")
        with h5py.File("sift.hdf5", "r") as f:
            return np.asarray(f["train"], dtype=np.float32), np.asarray(f["test"], dtype=np.float32)


def load_glove() -> tuple[np.ndarray, np.ndarray]:
    """GloVe-100's base vectors and queries from ann-benchmarks (about 460 MB), normalized to unit length as siann's
    datasets.py serves them."""
    import h5py
    if not os.path.exists("glove.hdf5"):
        download(GLOVE_URL, "glove.hdf5")
    with h5py.File("glove.hdf5", "r") as f:
        xb, xq = np.asarray(f["train"], dtype=np.float32), np.asarray(f["test"], dtype=np.float32)
    return (xb / np.linalg.norm(xb, axis=1, keepdims=True)).astype(np.float32), \
        (xq / np.linalg.norm(xq, axis=1, keepdims=True)).astype(np.float32)


def records(path: str) -> list[str]:
    """What a cuVS file holds: its leading type string, then each .npy record's type, shape and (for a scalar)
    value."""
    out = []
    with open(path, "rb") as f:
        prefix = b""
        while not prefix.endswith(b"\x00"):
            c = f.read(1)
            if not c:
                return [f"no zero-terminated type string (first bytes {prefix[:32]!r})"]
            prefix += c
        out.append(f"type string {prefix[:-1].decode('latin1')!r}")
        while magic := f.read(6):
            if magic != b"\x93NUMPY":
                out.append(f"then {magic!r}...: not a .npy record ({os.path.getsize(path) - f.tell() + 6} bytes left)")
                break
            major = f.read(2)[0]
            hlen = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
            head = ast.literal_eval(f.read(hlen).decode("latin1"))
            dt, shape = np.dtype(head["descr"]), tuple(head["shape"])
            count = int(np.prod(shape)) if shape else 1
            data = f.read(count * dt.itemsize)
            if shape:
                out.append(f"record {dt.str} {shape} (fortran {head['fortran_order']})")
            else:
                out.append(f"record {dt.str} scalar = {np.frombuffer(data, dtype=dt)[0]}")
    return out


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=200_000)
    a.add_argument("--queries", type=int, default=1_000)
    a.add_argument("--glove", action="store_true", help="only GloVe-100, normalized, by L2, saved without vectors")
    args = a.parse_args()
    import cupy as cp
    import cuvs
    from cuvs.neighbors import brute_force, cagra

    print(f"cuVS {getattr(cuvs, '__version__', '?')}", flush=True)
    p = cagra.IndexParams()
    print("  IndexParams defaults: " + ", ".join(f"{k} {getattr(p, k, '?')}" for k in
          ("metric", "graph_degree", "intermediate_graph_degree", "build_algo")), flush=True)
    files = []
    keep = []       # each index's vectors on the GPU: cuVS's index refers to them without copying, and saves them

    def build(x: np.ndarray, metric: str, degree: int | None, algo: str | None = None):
        kw = {"metric": metric}
        if degree:
            kw["graph_degree"] = degree
            kw["intermediate_graph_degree"] = 2 * degree
        if algo:
            kw["build_algo"] = algo
        data = cp.asarray(x)
        keep.append(data)                         # freed, its memory would be reused and saved in its place
        return cagra.build(cagra.IndexParams(**kw), data)

    def check(index, x: np.ndarray, q: np.ndarray, metric: str) -> float:
        truth = brute_force.search(brute_force.build(cp.asarray(x), metric=metric), cp.asarray(q), K)[1]
        found = cagra.search(cagra.SearchParams(itopk_size=64), index, cp.asarray(q), K)[1]
        return recall(cp.asnumpy(cp.asarray(found)), cp.asnumpy(cp.asarray(truth)))

    def save(index, name: str, x: np.ndarray | None) -> None:
        """Saves ``index``, with its vectors where ``x`` (what they must equal) is given."""
        cagra.save(name, index, include_dataset=x is not None)
        files.append(name)
        if x is not None:                         # the vectors saved are the vectors given
            with open(name, "rb") as f:
                f.seek(-x.nbytes, 2)
                same = np.array_equal(np.frombuffer(f.read(x.nbytes), dtype=x.dtype).reshape(x.shape), x)
            print(f"  {name}: the vectors saved are the vectors given: {same}", flush=True)
        print(f"  {name}: {os.path.getsize(name):,} bytes", flush=True)
        for line in records(name):
            print("    " + line, flush=True)

    if args.glove:
        print("\nGloVe-100, all vectors, normalized, L2 (ranks as cosine), cuVS's default parameters", flush=True)
        xb, xq = load_glove()
        xq = np.ascontiguousarray(xq[:args.queries])
        t = time.perf_counter()
        index = build(xb, "sqeuclidean", None)
        cp.cuda.Device().synchronize()
        print(f"  {len(xb):,} x {xb.shape[1]} built in {time.perf_counter() - t:.1f} s, degree {index.graph_degree}, "
              f"recall@10 {check(index, xb, xq, 'sqeuclidean'):.3f} on {len(xq):,} queries (width 64)", flush=True)
        save(index, "glove_cosine.cagra", None)
        with zipfile.ZipFile("cuvs_glove.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.write("glove_cosine.cagra")
        print(f"\ncuvs_glove.zip: {os.path.getsize('cuvs_glove.zip') / 1e6:.1f} MB: download it from the notebook's "
              f"output (Kaggle: /kaggle/working)", flush=True)
        return

    print(f"\nfixtures: {FIXTURE_N:,} Gaussian vectors of {FIXTURE_D} dimensions (seed 0), saved as fixture_x.npy",
          flush=True)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((FIXTURE_N, FIXTURE_D), dtype=np.float32)
    q = rng.standard_normal((200, FIXTURE_D), dtype=np.float32)
    np.save("fixture_x.npy", x)
    files.append("fixture_x.npy")
    for metric in METRICS:
        for degree in (None, 32):
            tag = f"{metric}_{'default' if degree is None else degree}"
            try:
                index = build(x, metric, degree)
            except Exception as e:  # noqa: BLE001 (a metric this cuVS does not build: reported)
                print(f"\n  {tag}: not built ({type(e).__name__}: {str(e).splitlines()[0][:160]})", flush=True)
                continue
            print(f"\n  {tag}: degree {index.graph_degree}, recall@10 {check(index, x, q, metric):.3f} "
                  f"(width 64, against cuVS's brute force)", flush=True)
            save(index, f"fixture_{tag}_data.cagra", x)
            save(index, f"fixture_{tag}_nodata.cagra", None)

    print(f"\nSIFT's first {args.n:,} vectors, L2, cuVS's default parameters", flush=True)
    xb, xq = load_sift()
    xb, xq = np.ascontiguousarray(xb[:args.n]), np.ascontiguousarray(xq[:args.queries])
    t = time.perf_counter()
    try:
        index = build(xb, "sqeuclidean", None)
        how = "default build"
    except Exception as e:  # noqa: BLE001 (the default build's IVF-PQ step can overflow on SIFT's raw values)
        print(f"  the default build failed ({type(e).__name__}: {str(e).splitlines()[0][:160]}); nn_descent instead",
              flush=True)
        t = time.perf_counter()
        index = build(xb, "sqeuclidean", None, "nn_descent")
        how = "build_algo nn_descent"
    cp.cuda.Device().synchronize()
    print(f"  built in {time.perf_counter() - t:.1f} s ({how}), degree {index.graph_degree}, recall@10 "
          f"{check(index, xb, xq, 'sqeuclidean'):.3f} on {len(xq):,} queries (width 64)", flush=True)
    name = f"sift_{args.n // 1000}k.cagra"
    save(index, name, xb)

    with zipfile.ZipFile("cuvs_export.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f)
    print(f"\ncuvs_export.zip: {os.path.getsize('cuvs_export.zip') / 1e6:.1f} MB, {len(files)} files: download it from "
          f"the notebook's output (Kaggle: /kaggle/working)", flush=True)


if __name__ == "__main__":
    main()
