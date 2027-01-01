"""CAGRA graphs built by NVIDIA cuVS alone (no siann), with cuVS's default parameters, over exactly the vectors of
the graphs siann built for cagra-structure's study, so that both builders' graphs can be searched by one engine
(siann's `Index.from_cagra`, as FAISS's HNSW graphs are through `from_hnsw`). One dataset a run:

- sift: SIFT1M by L2 (ann-benchmarks' sift-128-euclidean), built on the rows divided by 255 (cuVS's default build
  fails on SIFT's integer coordinates as they are, its IVF-PQ step reporting a self-included ratio of 0%:
  results/cuvs_cagra_t4.txt; a common scale keeps every L2 ranking, so the graph is the same problem's);
- gist: GIST-960 by L2, its 2,000 base vectors drawn with seed 1 held out as queries (998,000 indexed);
- glove: GloVe-100, normalized, by L2 (which ranks as cosine on unit vectors);
- nytimes: NYTimes-256 without its zero vectors, normalized, by L2;
- music100: Music-100 (ip-nsw's files on Yandex Disk) by inner product, and mapped to L2 (a coordinate
  sqrt(M^2 - |x|^2) added to each base vector, M the largest length: cagra-structure's `ip_as_l2`);
- dbpedia: DBpedia OpenAI 1M (Hugging Face's Parquet files, split as `prepare_dbpedia.py` splits them, 990,000
  indexed), normalized, by L2.

The rows are read as cagra-structure's `export_graph.load_raw` reads them, and their SHA-256 (the float32 rows, before
any normalization) must equal `EXPECTED`, computed from the files the study's graphs were built from: a dataset whose
rows differ is refused before anything is built (a graph over other rows would have other node ids). cuVS's CAGRA
builds L2, inner product and cosine only, so the study's L1 and L-infinity graphs have no cuVS counterpart.

Each graph is saved as cuVS saves it (`cagra.save`, without the vectors: they are the dataset's), read back record by
record (`cuvs_export.records`), and checked: recall@10 of cuVS's own search (itopk 64) against cuVS's brute force on
1,000 of the dataset's queries. Written to OUT (/kaggle/working/cuvs_graphs where it exists): `<graph>.cagra` and
`<graph>.json` (the rows' shape and hash, the metric and transform, cuVS's version and parameters, the build's
seconds, the check's recall, the file's size and hash). Downloads go to --data, outside the output. With --searches,
also `<graph>-searches.npz`: cuVS's single-CTA search of the check's queries (saved beside, as searched) at each
itopk of SEARCH_ITOPK, its ids and distances, for a reimplementation of that search to be compared with it query by
query on the same graph file.

    python cuvs_graphs.py sift --data /tmp/cuvs-data        # on an NVIDIA GPU with cuVS (Kaggle)
"""
import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from cuvs_export import download, records

ANN = "http://ann-benchmarks.com/{}.hdf5"
YANDEX = "https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key="
MUSIC = {"database_music100.bin": "https://yadi.sk/d/F85at7Df685hGA",
         "query_music100.bin": "https://yadi.sk/d/pdrfKf1dFkNAQA"}
HF = "https://huggingface.co/datasets/KShivendu/dbpedia-entities-openai-1M/resolve/main/data/"
DBPEDIA_FILES = [
    "train-00000-of-00026-3c7b99d1c7eda36e.parquet", "train-00001-of-00026-2b24035a6390fdcb.parquet",
    "train-00002-of-00026-b05ce48965853dad.parquet", "train-00003-of-00026-d116c3c239aa7895.parquet",
    "train-00004-of-00026-5c2bcfc39e1019cd.parquet", "train-00005-of-00026-b674673d537c6296.parquet",
    "train-00006-of-00026-56ad5cf7824f3ccd.parquet", "train-00007-of-00026-ff1a7a93f5f19199.parquet",
    "train-00008-of-00026-90ec96c23a661926.parquet", "train-00009-of-00026-8bcdf317ec2e082c.parquet",
    "train-00010-of-00026-eb06930da76c47f3.parquet", "train-00011-of-00026-2df07d31f0aa1838.parquet",
    "train-00012-of-00026-f2965048cabd6c86.parquet", "train-00013-of-00026-2036414050f9f044.parquet",
    "train-00014-of-00026-820dc150346715fc.parquet", "train-00015-of-00026-c3b25654a256c528.parquet",
    "train-00016-of-00026-7deff0f4bdb4c24d.parquet", "train-00017-of-00026-ab8aaded21783fd6.parquet",
    "train-00018-of-00026-27b906a8a01de2e0.parquet", "train-00019-of-00026-9f5371122f68f762.parquet",
    "train-00020-of-00026-e6ff711af402609d.parquet", "train-00021-of-00026-34a5d25f74b06b5f.parquet",
    "train-00022-of-00026-61a9e6318ee525b5.parquet", "train-00023-of-00026-2f7b85c21ea5f957.parquet",
    "train-00024-of-00026-c8000d2c489222ab.parquet", "train-00025-of-00026-769064ea76815001.parquet"]
GIST_HELD_OUT = 2000
K = 10
CHECK_QUERIES = 1000
SEARCH_ITOPK = (32, 64, 128, 256)   # --searches: the list sizes cuVS's own search is saved at
MIN_RECALL = 0.5          # cuVS's own search at itopk 64 below this: the build failed (the study's graphs: 0.81-0.97)
# the raw float32 rows of each dataset as the study's graphs index them (shape, SHA-256), from the study's files
EXPECTED = {
    "sift": ((1000000, 128), "ac8e11ed111b09e8"),
    "gist": ((998000, 960), "8cc7f3c42ab9e3ea"),
    "glove": ((1183514, 100), "3cccad7d66dd35ff"),
    "nytimes": ((289761, 256), "8f638830419d22b0"),
    "music100": ((1000000, 100), "eaae6178e54088f2"),
    "dbpedia": ((990000, 1536), "3bbed65ab72f8593"),
}
# the graphs built from each dataset: (name, cuVS's metric, transform)
GRAPHS = {
    "sift": [("sift-l2", "sqeuclidean", "divide by 255")],
    "gist": [("gist-l2", "sqeuclidean", None)],
    "glove": [("glove-cosine", "sqeuclidean", "normalize")],
    "nytimes": [("nytimes-cosine", "sqeuclidean", "normalize")],
    "music100": [("music100-ip", "inner_product", None), ("music100-ip-as-l2", "sqeuclidean", "ip-as-l2")],
    "dbpedia": [("dbpedia-cosine", "sqeuclidean", "normalize")],
}


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} UTC  {text}", flush=True)


def fetch(url: str, path: Path) -> None:
    if not path.exists():
        download(url, str(path))


def yandex(public: str, path: Path) -> None:
    """A file on Yandex Disk by its public link: the API names a direct link, then the file itself."""
    if path.exists():
        return
    req = urllib.request.Request(YANDEX + public, headers={"User-Agent": "Mozilla/5.0 (compatible; benchmark-download)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        href = json.loads(r.read().decode("utf-8"))["href"]
    download(href, str(path))


def load_raw(name: str, data: Path) -> tuple[np.ndarray, np.ndarray]:
    """The base rows and some queries, unnormalized, as cagra-structure's export_graph.load_raw reads them."""
    import h5py
    if name == "music100":
        for f, public in MUSIC.items():
            yandex(public, data / f)
        xb = np.fromfile(data / "database_music100.bin", dtype=np.float32).reshape(-1, 100)
        xq = np.fromfile(data / "query_music100.bin", dtype=np.float32).reshape(-1, 100)[:CHECK_QUERIES]
        return xb, xq
    if name == "dbpedia":
        import prepare_dbpedia  # the study's own split of the Parquet files, reused as is
        out = data / "dbpedia-openai-1000k-angular.hdf5"
        if not out.exists():
            (data / "dbpedia-openai").mkdir(parents=True, exist_ok=True)
            t = time.perf_counter()
            for f in DBPEDIA_FILES:
                fetch(HF + f, data / "dbpedia-openai" / f)
            say(f"DBpedia's 26 Parquet files in {time.perf_counter() - t:.0f} s; splitting them as prepare_dbpedia.py does")
            prepare_dbpedia.DATA = data
            prepare_dbpedia.main()
            for f in DBPEDIA_FILES:                # the Parquet files are not needed again: disk space
                (data / "dbpedia-openai" / f).unlink()
        with h5py.File(out, "r") as f:
            return f["train"][:], f["test"][:CHECK_QUERIES]
    file = {"sift": "sift-128-euclidean", "gist": "gist-960-euclidean", "glove": "glove-100-angular",
            "nytimes": "nytimes-256-angular"}[name]
    fetch(ANN.format(file), data / f"{file}.hdf5")
    with h5py.File(data / f"{file}.hdf5", "r") as f:
        if name == "gist":                         # 2,000 base vectors (seeded) held out as the queries
            xall = f["train"][:]
            out_ = np.sort(np.random.default_rng(1).choice(len(xall), GIST_HELD_OUT, replace=False))
            return np.delete(xall, out_, axis=0), xall[out_][:CHECK_QUERIES]
        xb, xq = f["train"][:], f["test"][:]
    if name == "nytimes":                          # cosine is undefined for its zero vectors: left out of both
        xb, xq = xb[np.linalg.norm(xb, axis=1) > 0], xq[np.linalg.norm(xq, axis=1) > 0]
    return xb, xq[:CHECK_QUERIES]


def ip_as_l2(xb: np.ndarray, xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """cagra-structure's export_graph.ip_as_l2: each base vector gains sqrt(M^2 - |x|^2), each query a 0."""
    sq = np.einsum("ij,ij->i", xb, xb, dtype=np.float64)
    extra = np.sqrt(np.maximum(sq.max() - sq, 0.0)).astype(np.float32)
    return (np.ascontiguousarray(np.hstack([xb, extra[:, None]]), dtype=np.float32),
            np.ascontiguousarray(np.hstack([xq, np.zeros((len(xq), 1), dtype=np.float32)])))


def normalize(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12), dtype=np.float32)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=sorted(GRAPHS))
    p.add_argument("--data", type=Path, default=Path("/tmp/cuvs-data"), help="downloads (outside the output)")
    p.add_argument("--out", type=Path, default=Path("/kaggle/working/cuvs_graphs") if Path("/kaggle/working").exists()
                   else Path("cuvs_graphs"))
    p.add_argument("--searches", action="store_true", help="also save cuVS's single-CTA search of the check's queries")
    a = p.parse_args()
    a.data.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    say(f"{a.dataset}: fetching and reading the rows")
    xb, xq = load_raw(a.dataset, a.data)
    xb, xq = np.ascontiguousarray(xb, dtype=np.float32), np.ascontiguousarray(xq, dtype=np.float32)
    shape, want = EXPECTED[a.dataset]
    got = hashlib.sha256(xb.tobytes()).hexdigest()
    if tuple(xb.shape) != shape or not got.startswith(want):
        raise SystemExit(f"{a.dataset}: rows {xb.shape} {got[:16]}, expected {shape} {want}: not the study's rows, "
                         "nothing built")
    say(f"{a.dataset}: {xb.shape[0]:,} rows of {xb.shape[1]}, the study's (SHA-256 {got[:16]}), "
        f"{time.perf_counter() - start:.0f} s")

    import cupy as cp
    import cuvs
    from cuvs.neighbors import brute_force, cagra
    for name, metric, transform in GRAPHS[a.dataset]:
        t0 = time.perf_counter()
        x, q = xb, xq
        if transform == "normalize":
            x, q = normalize(xb), normalize(xq)
        elif transform == "ip-as-l2":
            x, q = ip_as_l2(xb, xq)
        elif transform == "divide by 255":
            x, q = (np.ascontiguousarray(v / np.float32(255), dtype=np.float32) for v in (xb, xq))
        params = cagra.IndexParams(metric=metric)
        shown = {k: str(getattr(params, k)) for k in ("metric", "graph_degree", "intermediate_graph_degree",
                                                       "build_algo") if hasattr(params, k)}
        say(f"{name}: building with cuVS {cuvs.__version__}'s defaults ({shown}); a few minutes at most, "
            "no progress lines inside cuVS's call")
        data = cp.asarray(x)                       # kept until saved: cuVS's index refers to it without copying
        t1 = time.perf_counter()
        index = cagra.build(params, data)
        cp.cuda.runtime.deviceSynchronize()
        build_s = time.perf_counter() - t1
        say(f"{name}: built in {build_s:.0f} s")
        qd = cp.asarray(q)
        truth = cp.asnumpy(brute_force.search(brute_force.build(data, metric=metric), qd, K)[1])
        found = cp.asnumpy(cagra.search(cagra.SearchParams(itopk_size=64), index, qd, K)[1])
        rec = float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))
        if rec < MIN_RECALL:                       # a broken build (SIFT unscaled: 0.0001), not a graph to keep
            raise SystemExit(f"{name}: recall@10 {rec:.4f} below {MIN_RECALL}: cuVS's build failed; nothing saved")
        path = a.out / f"{name}.cagra"
        cagra.save(str(path), index, include_dataset=False)
        if a.searches:
            saved = {"queries": q}
            for itopk in SEARCH_ITOPK:
                d, i = cagra.search(cagra.SearchParams(itopk_size=itopk, algo="single_cta"), index, qd, K)
                saved[f"ids_{itopk}"], saved[f"distances_{itopk}"] = cp.asnumpy(i), cp.asnumpy(d)
            np.savez(a.out / f"{name}-searches.npz", **saved)
            say(f"{name}: cuVS's single-CTA search saved at itopk {', '.join(map(str, SEARCH_ITOPK))}")
        for line in records(str(path)):
            print(f"  {line}", flush=True)
        manifest = {"graph": name, "dataset": a.dataset, "rows": list(xb.shape), "rows_sha256": got,
                    "metric": metric, "transform": transform, "dimensions": int(x.shape[1]),
                    "cuvs": cuvs.__version__, "params": shown, "build_seconds": build_s,
                    "check": {"queries": len(q), "itopk": 64, "recall_at_10_vs_brute_force": rec},
                    "file": path.name, "file_bytes": path.stat().st_size, "file_sha256": sha256(path),
                    "saved_with_vectors": False}
        (a.out / f"{name}.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        say(f"{name}: recall@10 {rec:.4f} (cuVS's search at itopk 64 against its brute force, {len(q):,} queries); "
            f"saved {path.name}, {path.stat().st_size / 2**20:.0f} MiB; {time.perf_counter() - t0:.0f} s")
        del index, data, qd
        cp.get_default_memory_pool().free_all_blocks()
    os.sync()
    say(f"{a.dataset}: done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
