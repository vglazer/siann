"""HNSW graphs built by FAISS (``faiss.IndexHNSWFlat``), read for ``siann.Index.from_hnsw``: the vectors, layer 0's
links as the graph siann searches, and the upper layers its search descends to find each query's entry, as HNSW's
own search does. siann reads FAISS's file format itself (as ``faiss.write_index`` writes it), so a file needs no
FAISS; an index object passed in memory is serialized by FAISS first (``faiss.serialize_index``) and read the same
way. FAISS's search is never used.

The format (FAISS's ``impl/index_write.cpp``, unchanged for these fields since FAISS 1.7 and read back by every
FAISS since; little-endian): a four-byte tag ("IHNf" for ``IndexHNSWFlat``), the index header (d int32, ntotal
int64, two unused int64, is_trained uint8, the metric int32, then its float32 argument for metrics past L2), the
HNSW graph (assign_probas float64, cum_nneighbor_per_level int32, levels int32, offsets uint64, neighbors int32,
each a uint64 count and its items; then entry_point, max_level, efConstruction, efSearch and a retired field, int32
each), and the storage: a flat index ("IxF2", "IxFI" or "IxFl", its own header, then a uint64 count of four-byte
words and the float32 vectors), or for an ``IndexHNSWCagra`` at Float16 ("IHc2", its numeric type after its own
fields) a scalar quantizer of type QT_fp16 ("IxSQ": its header, the quantizer's fields, then the codes, two bytes a
coordinate)."""
from __future__ import annotations

import os

import numpy as np

# The tags of FAISS's other HNSW indexes, for a refusal that names what was given.
COMPRESSED = {b"IHNp": "IndexHNSWPQ", b"IHNs": "IndexHNSWSQ", b"IHN2": "IndexHNSW2Level", b"IHNr": "IndexHNSWRaBitQ",
              b"IHfP": "IndexHNSWFlatPanorama"}
HNSW_TAGS = (b"IHNf", b"IH00", b"IHNc", b"IHc2")   # IndexHNSWFlat, IndexHNSW, IndexHNSWCagra (before and with its type)
CAGRA_TAGS = (b"IHNc", b"IHc2")                    # IndexHNSWCagra: FAISS reads IHNc from 1.9.0, IHc2 from 1.12.0
ID_MAPS = (b"IxMp", b"IxM2")                       # IndexIDMap, IndexIDMap2: the same on file
FLOAT32 = 0                                        # FAISS's NumericType: Float32, Float16, UInt8, Int8
NUMERIC = {1: "float16", 2: "uint8", 3: "int8"}
FLAT = (b"IxF2", b"IxFI", b"IxFl")
FLOAT16 = 1                                        # an IndexHNSWCagra at Float16 stores its vectors as FAISS's
SQ_TAG, QT_FP16 = b"IxSQ", 4                       # scalar quantizer of type QT_fp16: each coordinate a float16
METRICS = {0: "ip", 1: "l2", 2: "l1", 3: "linf"}   # FAISS's METRIC_INNER_PRODUCT, METRIC_L2, METRIC_L1, METRIC_Linf


class _Reader:
    """A cursor over FAISS's bytes (a NumPy uint8 array: a memory-mapped file or ``faiss.serialize_index``'s)."""

    def __init__(self, buf: np.ndarray, name: str):
        self.buf, self.at, self.name = buf, 0, name

    def take(self, nbytes: int) -> np.ndarray:
        if self.at + nbytes > len(self.buf):
            raise ValueError(f"{self.name} ends early: not a complete FAISS index file")
        out = self.buf[self.at:self.at + nbytes]
        self.at += nbytes
        return out

    def scalar(self, dtype: str):
        dt = np.dtype(dtype)
        return self.take(dt.itemsize).view(dt)[0].item()

    def tag(self) -> bytes:
        return bytes(self.take(4))

    def vector(self, dtype: str) -> np.ndarray:
        dt = np.dtype(dtype)
        count = self.scalar("<u8")
        return self.take(count * dt.itemsize).view(dt)

    def header(self) -> dict:
        d, ntotal = self.scalar("<i4"), self.scalar("<i8")
        self.take(16 + 1)                          # two unused int64, is_trained
        metric = self.scalar("<i4")
        if metric > 1:
            self.take(4)                           # the metric's argument
        return {"d": d, "ntotal": ntotal, "metric": metric}


def read_hnsw(index) -> dict:
    """A FAISS HNSW index (``faiss.IndexHNSWFlat`` or ``faiss.IndexHNSWCagra`` at float32, either inside a
    ``faiss.IndexIDMap`` or not; or a file ``faiss.write_index`` wrote) as siann needs it: "x" (n, d) float32, "metric"
    ("l2", "ip", "l1" or "linf"), "links" (n, 2M) int32 layer 0's links (-1 for an empty slot), "layers" (siann._graph.Graph.layers:
    "entry", "levels", "widths", "links"; None for an ``IndexHNSWCagra`` searched from layer 0 alone, as FAISS
    searches it), "m" (links per node on the upper layers), "ef_search" (FAISS's own search width), "kind" (FAISS's
    class), "ids" (each row's id from an ``IndexIDMap``; None without one), "name" (what it was read from), "version"
    (FAISS's version for an index passed in memory; None for a file, which does not record the version that wrote
    it)."""
    version = None
    if isinstance(index, (str, os.PathLike)):
        name = os.path.basename(os.fspath(index))
        buf = np.memmap(os.fspath(index), dtype=np.uint8, mode="r")
    else:
        name = "a FAISS index"
        try:
            import faiss
        except ImportError as e:
            raise ImportError("an HNSW index passed in memory is read through FAISS (pip install faiss-cpu); "
                              "a file faiss.write_index wrote needs no FAISS") from e
        buf, version = faiss.serialize_index(index), faiss.__version__
    r = _Reader(buf, name)
    tag = r.tag()
    ids = None
    if tag in ID_MAPS:                             # an IndexIDMap: its header, the index it wraps, then the ids
        r.header()
        h = _read_hnsw_index(r, r.tag(), name)
        ids = np.array(r.vector("<i8"), dtype=np.int64)
        if len(ids) != len(h["x"]) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"{name}: its IndexIDMap does not give each of its {len(h['x']):,} vectors its own id")
    else:
        h = _read_hnsw_index(r, tag, name)
    return h | {"ids": ids, "name": name, "version": version}


def _read_hnsw_index(r: _Reader, tag: bytes, name: str) -> dict:
    """The HNSW index tagged ``tag`` that ``r`` stands at: read_hnsw's dict but for "ids", "name" and "version"."""
    if tag in COMPRESSED:
        raise TypeError(f"{name} is FAISS's {COMPRESSED[tag]}, whose vectors are stored compressed: siann reads an "
                        "HNSW index whose vectors are stored as they are (faiss.IndexHNSWFlat, or IndexHNSWCagra at "
                        "float32)")
    if tag not in HNSW_TAGS:
        raise TypeError(f"{name} is not a FAISS HNSW index (faiss.IndexHNSWFlat): its FAISS tag is "
                        f"{tag.decode('latin-1')!r}")
    head = r.header()
    base_only, numeric = False, FLOAT32
    if tag in CAGRA_TAGS:                          # IndexHNSWCagra: keep_max_size_level0, base_level_only, entry points
        r.take(1)
        base_only = bool(r.scalar("u1"))
        r.scalar("<i4")
        numeric = r.scalar("<i4") if tag == b"IHc2" else FLOAT32
        if numeric not in (FLOAT32, FLOAT16):
            raise TypeError(f"{name} is FAISS's IndexHNSWCagra at {NUMERIC.get(numeric, f'numeric type {numeric}')}, "
                            "whose vectors are stored compressed: siann reads it at float32 and float16")
    metric = METRICS.get(head["metric"])
    if metric is None:
        raise ValueError(f"{name} is built by FAISS metric {head['metric']}: siann reads L2, inner product, L1 and "
                         "L-infinity")
    n = head["ntotal"]
    if n == 0:
        raise ValueError(f"{name} holds no vectors")
    r.vector("<f8")                                # assign_probas
    cum = r.vector("<i4").astype(np.int64)
    levels = r.vector("<i4").astype(np.int64)      # layers per node: its top layer + 1
    offsets = r.vector("<u8").astype(np.int64)
    neighbors = r.vector("<i4")
    entry, _max_level, _ef_construction, ef_search, _retired = (r.scalar("<i4") for _ in range(5))
    if len(levels) != n or len(offsets) != n + 1:
        raise ValueError(f"{name}: its HNSW graph does not match its {n:,} vectors")
    storage = r.tag()
    if storage == b"null":
        raise ValueError(f"{name} was saved without its vectors (FAISS's IO_FLAG_SKIP_STORAGE): siann needs them")
    d = head["d"]
    if numeric == FLOAT16:                         # FAISS's scalar quantizer at QT_fp16: the float16 coordinates
        if storage != SQ_TAG:
            raise TypeError(f"{name}: an IndexHNSWCagra at float16 stores its vectors as FAISS tag "
                            f"{storage.decode('latin-1')!r}, not its scalar quantizer")
        flat = r.header()
        qtype, _rangestat = r.scalar("<i4"), r.scalar("<i4")
        r.scalar("<f4")                            # rangestat_arg
        sq_d, code_size = r.scalar("<u8"), r.scalar("<u8")
        r.vector("<f4")                            # trained: none for QT_fp16
        codes = r.vector("u1")
        if qtype != QT_FP16 or sq_d != d or code_size != 2 * d or flat["ntotal"] != n or len(codes) != n * 2 * d:
            raise ValueError(f"{name}: its float16 vectors do not match its graph")
        x = np.asarray(codes).view("<f2").reshape(n, d).astype(np.float32)
    else:
        if storage not in FLAT:
            raise TypeError(f"{name} stores its vectors as FAISS tag {storage.decode('latin-1')!r}: siann reads an "
                            "HNSW index whose vectors are stored as they are (faiss.IndexHNSWFlat)")
        flat = r.header()
        words = r.scalar("<u8")
        if flat["ntotal"] != n or flat["d"] != d or words != n * d:
            raise ValueError(f"{name}: its stored vectors do not match its graph")
        x = np.array(r.take(4 * words).view("<f4").reshape(n, d), dtype=np.float32)
    width0 = int(cum[1])
    links = np.ascontiguousarray(neighbors[offsets[:n, None] + np.arange(width0)], dtype=np.int32)
    top = int(levels.max()) - 1
    widths = [int(cum[level + 1] - cum[level]) for level in range(1, top + 1)]
    layers = None
    if not base_only:                              # IndexHNSWCagra's base_level_only: layer 0 alone, as FAISS searches
        upper = [neighbors[offsets[i] + width0:offsets[i] + cum[levels[i]]] for i in np.flatnonzero(levels > 1)]
        layers = {"entry": int(entry), "levels": np.ascontiguousarray(levels - 1, dtype=np.uint32), "widths": widths,
                  "links": np.ascontiguousarray(np.concatenate(upper) if upper else np.zeros(0), dtype=np.int64)}
    return {"x": x, "metric": metric, "links": links, "layers": layers, "m": widths[0] if widths else width0 // 2,
            "ef_search": int(ef_search), "kind": "IndexHNSWCagra" if tag in CAGRA_TAGS else "IndexHNSWFlat",
            "dtype": "float16" if numeric == FLOAT16 else "float32"}


ENTRY_POINTS = 256       # IndexHNSWCagra's num_base_level_search_entrypoints, FAISS's default


class _Writer:
    """FAISS's file format written field by field (little-endian), as ``faiss.write_index`` writes it."""

    def __init__(self):
        self.parts: list[bytes] = []

    def put(self, value, dtype: str) -> None:
        self.parts.append(np.asarray(value, dtype=dtype).tobytes())

    def vector(self, a, dtype: str) -> None:
        a = np.ascontiguousarray(a, dtype=dtype)
        self.put(len(a), "<u8")
        self.parts.append(a.tobytes())

    def header(self, d: int, n: int, metric: int) -> None:
        self.put(d, "<i4")
        self.put(n, "<i8")
        self.put([1 << 20, 1 << 20], "<i8")        # two unused int64
        self.put(1, "u1")                          # is_trained
        self.put(metric, "<i4")
        if metric > 1:                             # FAISS writes the metric's argument past L2 (none for L1, L-inf)
            self.put(0.0, "<f4")

    def bytes(self) -> bytes:
        return b"".join(self.parts)


def default_probas(m: int) -> tuple[np.ndarray, list[int]]:
    """FAISS's HNSW level probabilities and cumulative links per level for ``m`` (HNSW::set_default_probas, its
    levelMult 1 / ln m, computed in float32 as FAISS computes them): 2m links on layer 0, m on each above."""
    level_mult = np.float32(1.0 / np.log(m))
    probas, cum, nn = [], [0], 0
    for level in range(64):
        p = np.float32(np.exp(np.float32(-level) / level_mult) * (np.float32(1) - np.exp(np.float32(-1) / level_mult)))
        if p < 1e-9:
            break
        probas.append(float(p))
        nn += 2 * m if level == 0 else m
        cum.append(nn)
    return np.array(probas, dtype=np.float64), cum


def hnsw_bytes(x: np.ndarray, metric: str, links: np.ndarray, layers: dict | None, ef_search: int,
               entry: int, ids: np.ndarray | None = None, dtype: str = "float32") -> bytes:
    """A FAISS file of a graph over ``x`` (n, d) float32 by ``metric`` ("l2", "ip", "l1" or "linf"): with ``layers``
    (siann._graph.Graph.layers: HNSW's upper layers) an ``IndexHNSWFlat`` ("IHNf"), else an ``IndexHNSWCagra``
    ("IHNc", FAISS 1.9 on: float32, ``base_level_only``, ENTRY_POINTS entry points) whose layer 0 is ``links``
    (n, 2m) int32, -1 for an empty slot; ``ef_search`` FAISS's search width, ``entry`` the entry point (HNSW's, or a
    node to start from); inside an ``IndexIDMap`` ("IxMp") where ``ids`` are given. ``dtype`` "float16" writes an
    ``IndexHNSWCagra`` at Float16 ("IHc2", FAISS 1.12 on; its vectors in FAISS's scalar quantizer at QT_fp16, rounded
    to float16; ``base_level_only`` off where ``layers`` are given, so that FAISS searches them as HNSW)."""
    n, d = x.shape
    if dtype not in ("float32", "float16"):
        raise ValueError(f"FAISS's HNSW files hold float32 and float16 vectors (IndexHNSWCagra), not {dtype}")
    half = dtype == "float16"
    degree = links.shape[1]
    if degree % 2:
        raise ValueError(f"FAISS's HNSW keeps 2M links per vector on layer 0, an even number, not {degree}")
    m = degree // 2
    code = {"l2": 1, "ip": 0, "l1": 2, "linf": 3}[metric]   # FAISS's METRIC_L2, _INNER_PRODUCT, _L1, _Linf
    probas, cum = default_probas(m)
    if layers is None:
        levels = np.ones(n, dtype=np.int64)          # layer 0 alone
        upper = np.zeros(0, dtype=np.int64)
    else:
        if list(layers["widths"]) != [m] * len(layers["widths"]):
            raise ValueError(f"the upper layers' links per vector must each be M ({m}): {layers['widths']}")
        levels = np.asarray(layers["levels"], dtype=np.int64) + 1
        upper = np.asarray(layers["links"], dtype=np.int64)
        while len(cum) <= int(levels.max()):        # FAISS's own levels stop at a probability of 1e-9
            cum.append(cum[-1] + m)
            probas = np.append(probas, 0.0)
    per_node = np.asarray(cum, dtype=np.int64)[levels]
    offsets = np.concatenate([[0], np.cumsum(per_node)]).astype(np.uint64)
    neighbors = np.full(int(offsets[-1]), -1, dtype=np.int32)
    starts = offsets[:-1].astype(np.int64)
    neighbors[(starts[:, None] + np.arange(degree)).ravel()] = np.asarray(links, dtype=np.int32).ravel()
    tall = np.flatnonzero(levels > 1)
    if len(tall):
        extra = per_node[tall] - degree               # each tall node's upper lists, in turn
        if int(extra.sum()) != len(upper):
            raise ValueError("the upper layers' links do not match their levels")
        within = np.arange(int(extra.sum())) - np.repeat(np.cumsum(extra) - extra, extra)
        neighbors[np.repeat(starts[tall] + degree, extra) + within] = upper.astype(np.int32)
    w = _Writer()
    if ids is not None:
        w.parts.append(b"IxMp")
        w.header(d, n, code)
    w.parts.append(b"IHc2" if half else b"IHNf" if layers is not None else b"IHNc")
    w.header(d, n, code)
    if half or layers is None:
        w.put(1, "u1")                              # keep_max_size_level0
        w.put(int(layers is None), "u1")            # base_level_only: off where HNSW's upper layers are kept
        w.put(ENTRY_POINTS, "<i4")
        if half:
            w.put(FLOAT16, "<i4")                   # numeric_type
    w.vector(probas, "<f8")
    w.vector(cum, "<i4")
    w.vector(levels, "<i4")
    w.vector(offsets, "<u8")
    w.vector(neighbors, "<i4")
    max_level = int(levels.max()) - 1
    for v in (entry, max_level, 40, ef_search, 1):   # entry point, max level, efConstruction, efSearch, retired field
        w.put(v, "<i4")
    if half:                                        # FAISS's scalar quantizer at QT_fp16
        w.parts.append(SQ_TAG)
        w.header(d, n, code)
        w.put(QT_FP16, "<i4")
        w.put(0, "<i4")                             # rangestat (unused for QT_fp16)
        w.put(0.0, "<f4")                           # rangestat_arg
        w.put(d, "<u8")
        w.put(2 * d, "<u8")                         # code_size
        w.vector(np.zeros(0), "<f4")                # trained: none
        w.vector(np.ascontiguousarray(x, dtype="<f2").view("u1").ravel(), "u1")
    else:
        w.parts.append({"l2": b"IxF2", "ip": b"IxFI"}.get(metric, b"IxFl"))   # FAISS's flat index for L2, IP, any
        w.header(d, n, code)
        w.put(n * d, "<u8")                         # four-byte words
        w.parts.append(np.ascontiguousarray(x, dtype="<f4").tobytes())
    if ids is not None:
        w.vector(ids, "<i8")
    return w.bytes()
