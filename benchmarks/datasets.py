"""Datasets in ../data: from ann-benchmarks, SIFT1M (sift) and GloVe-100 (glove, cosine distance,
served normalized so that L2 ranks like cosine; glove-raw, the same vectors unnormalized, for inner
product, where their lengths, 0.04 to 18.7, matter); Music-100 (music100, inner product), from
Morozov and Babenko's ip-nsw, in data/music-100/ as raw float32; DBpedia OpenAI 1M (dbpedia,
1,536-dimensional text embeddings, cosine, served normalized), built by prepare_dbpedia.py; and from ann-benchmarks
NYTimes-256 (nytimes, article vectors, cosine, served normalized, its zero vectors left out: cosine is undefined for
them) and GIST-960 (gist, image descriptors, L2; its file has 1,000 test queries, so 2,000 of its base vectors, drawn
with seed 1, are held out as the queries and the rest are the base)."""
import os
from pathlib import Path

import h5py
import numpy as np

FILES = {"sift": "sift-128-euclidean.hdf5", "glove": "glove-100-angular.hdf5",
         "glove-raw": "glove-100-angular.hdf5", "dbpedia": "dbpedia-openai-1000k-angular.hdf5",
         "nytimes": "nytimes-256-angular.hdf5", "gist": "gist-960-euclidean.hdf5"}
GIST_HELD_OUT = 2000   # GIST's base vectors held out as queries (its file has only 1,000 test queries)


DATA = Path(os.environ.get("SIANN_DATA", Path(__file__).resolve().parent.parent / "data"))   # a notebook's downloads


def load(name: str, queries: int) -> tuple[np.ndarray, np.ndarray]:
    if name == "music100":                 # in data/music-100/, or where cuvs_graphs.py downloads them (its --data)
        where = DATA / "music-100" if (DATA / "music-100" / "database_music100.bin").exists() else DATA
        xb = np.fromfile(where / "database_music100.bin", dtype=np.float32).reshape(-1, 100)
        xq = np.fromfile(where / "query_music100.bin", dtype=np.float32).reshape(-1, 100)
        return xb, np.ascontiguousarray(xq[:queries])
    f = h5py.File(DATA / FILES[name], "r")
    if name == "gist":                 # queries held out from the base, seeded
        xall = f["train"][:].astype(np.float32)
        out = np.sort(np.random.default_rng(1).choice(len(xall), GIST_HELD_OUT, replace=False))
        return np.delete(xall, out, axis=0), np.ascontiguousarray(xall[out][:queries])   # at most 2,000
    xb, xq = f["train"][:].astype(np.float32), f["test"][:].astype(np.float32)
    if name == "nytimes":              # cosine is undefined for a zero vector: left out of both
        xb, xq = xb[np.linalg.norm(xb, axis=1) > 0], xq[np.linalg.norm(xq, axis=1) > 0]
    xq = np.ascontiguousarray(xq[:queries])
    if name in ("glove", "dbpedia", "nytimes"):   # cosine: served normalized, so that L2 ranks like cosine
        xb /= np.linalg.norm(xb, axis=1, keepdims=True) + 1e-12
        xq /= np.linalg.norm(xq, axis=1, keepdims=True) + 1e-12
    return xb, xq
