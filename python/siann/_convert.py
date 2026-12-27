"""Converting a graph between FAISS's and cuVS's formats without building an index: read, optionally prune, write."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

FAISS_DEFAULT_EF = 16                                # FAISS's own efSearch default
SUFFIXES = {".cagra": "cagra", ".faiss": "faiss", ".index": "faiss"}
HOLDS = {"faiss": ("float32", "float16"), "cagra": ("float32", "float16", "int8", "uint8")}   # the vectors' types
FLOAT16_MAX = 65504.0


def narrowed(x: np.ndarray, dtype: str, fmt: str) -> tuple[np.ndarray, str]:
    """``x`` (float32) as ``dtype`` for a file of format ``fmt`` ("faiss" or "cagra"), and how it was written:
    float16 rounded (refused where a coordinate exceeds float16's range); int8 and uint8 only where every coordinate is
    an integer in range, so exactly (siann does not quantize: cuVS's own quantizers do)."""
    if dtype not in HOLDS[fmt]:
        name = "FAISS's HNSW files" if fmt == "faiss" else "cuVS's CAGRA files"
        raise ValueError(f"{name} hold {', '.join(HOLDS[fmt])} vectors, not {dtype!r}")
    if dtype == "float32":
        return x, "float32"
    if dtype == "float16":
        if not np.isfinite(x).all() or float(np.abs(x).max(initial=0.0)) > FLOAT16_MAX:
            raise ValueError(f"the vectors exceed float16's range (+-{FLOAT16_MAX:g}): write them as float32")
        out = x.astype(np.float16)
        return out, "float16" + (" (exact)" if np.array_equal(out.astype(np.float32), x) else " (rounded)")
    info = np.iinfo(dtype)
    if not (np.array_equal(x, np.round(x)) and x.min(initial=0) >= info.min and x.max(initial=0) <= info.max):
        raise ValueError(f"{dtype} holds integers from {info.min} to {info.max}, and these vectors are not all such: "
                         "siann writes them only exactly (cuVS's own quantizers quantize)")
    return x.astype(dtype), f"{dtype} (exact)"


def _source_format(source) -> str:
    """"faiss" or "cagra": a FAISS index in memory, or a file by its first bytes (a cuVS CAGRA file starts with its
    vectors' type, then a .npy record; a FAISS file with a four-letter tag)."""
    if not isinstance(source, (str, os.PathLike)):
        return "faiss"
    with open(source, "rb") as f:
        head = f.read(10)
    return "cagra" if head[4:10] == b"\x93NUMPY" else "faiss"


def _target_format(target, to: str | None) -> str:
    if to is not None:
        if to not in ("faiss", "cagra"):
            raise ValueError(f"to must be 'faiss' or 'cagra', not {to!r}")
        return to
    fmt = SUFFIXES.get(Path(target).suffix.lower())
    if fmt is None:
        raise ValueError(f"{Path(target).name}: say which format to write (to='faiss' or to='cagra'), or name the "
                         f"file {', '.join(SUFFIXES)}")
    return fmt


def convert(source, target: str | os.PathLike[str], *, to: str | None = None, graph_degree: int | None = None,
            xb=None, version: int | None = None, ef_search: int | None = None, dtype: str | None = None) -> dict:
    """Converts a graph between FAISS's and cuVS's formats without building a siann index: no recall target, no
    calibration, no queries. ``source`` is a FAISS HNSW file (``faiss.IndexHNSWFlat``, or ``faiss.IndexHNSWCagra``
    at float32 or float16, inside a ``faiss.IndexIDMap`` or not; a FAISS index in memory too, read through FAISS) or a cuVS
    CAGRA file (cuVS 25.08 to 26.12), told apart by their contents. ``target`` is written as FAISS's (``to="faiss"``,
    or a name ending ``.faiss`` or ``.index``) or cuVS's (``to="cagra"``, or ``.cagra``); converting to the same
    format prunes the graph or changes cuVS's format version.

    The links are carried as built, or pruned to ``graph_degree`` (16, 32, 64 or 128, fewer than the graph has) as
    siann's own build prunes its candidates. An HNSW graph's upper layers stay in a FAISS file unless the graph is
    pruned (their links assume FAISS's M); cuVS's format has none, so they are left out there, and a CAGRA graph is
    written for FAISS as an ``IndexHNSWCagra`` searched from layer 0 alone (FAISS 1.9 on). The vectors come from the
    file, or ``xb`` (in the graph's order) where a cuVS file was saved without them, written as ``dtype``: by default
    the source's own type where the target holds it, else float32; "float16" in either format (FAISS's
    ``IndexHNSWCagra`` at Float16, FAISS 1.12 on, its upper layers kept where the graph has them), rounded; "int8" and "uint8" in cuVS's,
    only where every coordinate is an integer in range, so exactly (siann does not quantize). cuVS's file
    takes L2, inner product and cosine, FAISS's L2, inner product, L1 and L-infinity (a cosine graph as inner product
    over the normalized vectors, the original norms not kept). The ids (an ``IndexIDMap``'s, cuVS's source indices)
    travel too: as cuVS's source indices where they fit (format 5 or 6, 0 to 2^32 - 2), else beside the file
    (``target`` + ".ids.npy"). ``version`` is cuVS's format to write (6 by default; ``Index.to_cagra`` names the
    releases); ``ef_search`` FAISS's search width written (by default the FAISS source's own, else FAISS's default,
    16): siann calibrates none, so set it, or search the graph in siann (``Index.from_hnsw``, ``Index.from_cagra``),
    which calibrates its own. Returns what was written: {"source", "format", "metric", "n", "d", "degree",
    "upper_layers", "ids", "vectors", "path", "seconds"}."""
    from ._cuvs import CAGRA_VERSION, VERSIONS, read_cagra, write_cagra
    from ._faiss import hnsw_bytes, read_hnsw
    from ._graph import check_degree
    from ._graph_build import prune_links
    from ._index import _as_matrix, _check_links_fit, _normalized
    t = time.perf_counter()
    fmt = _target_format(target, to)
    if version is not None and fmt != "cagra":
        raise ValueError("version is cuVS's format: it applies to a CAGRA file alone")
    if ef_search is not None and (fmt != "faiss" or int(ef_search) < 1):
        raise ValueError("ef_search is FAISS's search width, a positive number: it applies to a FAISS file alone")
    version = CAGRA_VERSION if version is None else version
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {', '.join(map(str, VERSIONS))} (cuVS's formats), not {version!r}")
    ids = layers = None
    if _source_format(source) == "cagra":
        g = read_cagra(source)
        name = Path(source).name
        what = f"cuVS CAGRA file, format {g['version']}"
        metric, links, ids, x = g["metric"], g["links"], g.get("ids"), g["vectors"]
        source_dtype = np.dtype(g["dtype"]).name
        given = None if xb is None else _as_matrix(xb, "xb")
        if given is not None and given.shape != (g["n"], g["d"]):
            raise ValueError(f"xb is {given.shape[0]:,} x {given.shape[1]}, the graph {g['n']:,} x {g['d']}")
        if x is None:
            if given is None:
                raise ValueError(f"{name} was saved without its vectors: pass them as xb, in the graph's order")
            _check_links_fit(given, links, metric)
            x = given
        elif given is not None and not np.array_equal(given, np.asarray(x, dtype=np.float32)):
            raise ValueError(f"xb differs from the vectors {name} holds")
        source_ef = None
    else:
        if xb is not None:
            raise ValueError("xb is for a cuVS file saved without its vectors: a FAISS file holds them")
        h = read_hnsw(source)
        what = f"FAISS {h['kind']}"
        metric, links, layers, ids, x, source_ef = h["metric"], h["links"], h["layers"], h["ids"], h["x"], h["ef_search"]
        source_dtype = h["dtype"]
    if dtype is None:
        dtype = source_dtype if source_dtype in HOLDS[fmt] else "float32"
    x = np.ascontiguousarray(x, dtype=np.float32)
    had_layers, have = layers is not None, int(links.shape[1])
    if graph_degree is not None:
        asked = check_degree(graph_degree)
        if asked > have:
            raise ValueError(f"graph_degree={asked}: the graph has {have} links per vector; a conversion can prune "
                             "a graph's links, never add to them")
        if asked < have:
            xr = _normalized(x, "the vectors") if metric == "cosine" else x
            links = prune_links(xr, links, "l2" if metric == "cosine" else metric, asked)
            layers = None
    beside = None
    if fmt == "cagra":
        if metric not in ("l2", "ip", "cosine"):
            raise ValueError(f"cuVS's CAGRA files take L2, inner product and cosine, not {metric}")
        upper = "left out" if had_layers else None
        written = None
        if ids is not None:
            ids = np.asarray(ids, dtype=np.int64)
            if version >= 5 and ids.min() >= 0 and ids.max() <= 0xFFFFFFFE:
                written = ids
            else:
                beside = str(target) + ".ids.npy"
        xw, vectors = narrowed(x, dtype, fmt)
        write_cagra(target, links, x.shape[1], metric, np.dtype(xw.dtype).str, version=version, vectors=xw,
                    ids=written)
        if beside is not None:
            np.save(beside, ids)
        out_metric = metric
        fmt_name = f"cuVS CAGRA file, format {version}"
    else:
        if have % 2 and graph_degree is None:
            raise ValueError(f"FAISS's HNSW keeps an even number of links per vector, and this graph has {have}: "
                             "prune it (graph_degree=)")
        out_metric = "ip" if metric == "cosine" else metric
        xw = _normalized(x, "the vectors") if metric == "cosine" else x
        upper = "kept" if layers is not None else "left out" if had_layers else None
        if layers is not None:
            entry = int(layers["entry"])
        else:                                        # a node to start from: the vector nearest the mean
            entry = int(np.argmin(((xw - xw.mean(axis=0)) ** 2).sum(axis=1)))
        width = int(ef_search if ef_search is not None else source_ef if source_ef is not None else FAISS_DEFAULT_EF)
        _, vectors = narrowed(xw, dtype, fmt)
        data = hnsw_bytes(xw, out_metric, links, layers, width, entry,
                          None if ids is None else np.asarray(ids, dtype=np.int64), dtype=dtype)
        with open(target, "wb") as f:
            f.write(data)
        vectors += " (normalized: cosine as inner product)" if metric == "cosine" else ""
        kind = "IndexHNSWCagra" if dtype == "float16" or layers is None else "IndexHNSWFlat"
        fmt_name = f"FAISS {kind} (efSearch {width})"
    return {"source": what, "format": fmt_name, "metric": out_metric, "n": int(x.shape[0]), "d": int(x.shape[1]),
            "degree": int(links.shape[1]), "upper_layers": upper,
            "ids": None if ids is None else f"beside: {beside}" if beside else "kept", "vectors": vectors,
            "path": str(target), "seconds": round(time.perf_counter() - t, 3)}
