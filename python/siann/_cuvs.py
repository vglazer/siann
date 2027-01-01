"""NVIDIA cuVS as a plug-in: its CAGRA build and search on NVIDIA GPUs, used where it is installed (with CuPy and
PyTorch on CUDA), and its CAGRA file format, read and written here on any machine.

cuVS's CAGRA file, as ``cuvs.neighbors.cagra.save`` writes it (from cuVS's source, cagra_serialize.cuh and
dataset_serialize.hpp; format 5 also checked against files cuVS 26.06 wrote on a T4): the dataset's element type as
a NumPy type string padded to four bytes, then NumPy .npy records: the format (int32: 4 in cuVS 25.08-25.10, 5 in
25.12-26.06, 6 in 26.08-26.12, each cuVS reading its own alone); in format 6 the dataset's kind (uint32); the number
of vectors, the dimension and the graph's degree (uint32 each), the metric (int32), the graph (n x degree, uint32; an
all-ones id is no neighbor, which cuVS's search skips) and what follows: in format 4 whether the vectors do (a
boolean), from format 5 a bitmask (1: the vectors; 2: source indices, each graph row's index in the original data).
The vectors (``include_dataset=True``, cuVS's default): how they are stored (2 for row by row, uncompressed), the
CUDA element type (0 for float32), the number of vectors (int64), the dimension and the row stride (uint32 each),
then the vectors (n x d; format 5 may pad them to the stride). Then the source indices where flagged. ``read_cagra``
reads formats 4 to 6, with or without the vectors; ``write_cagra`` writes any of them, with or without the vectors
and source indices."""
from __future__ import annotations

import ast
import functools
import io
import struct

import numpy as np

CAGRA_VERSION = 6        # the format written by default (cuVS 26.08 to 26.12)
HALF = "<e2"             # RAFT's descriptor for half (kind 'e'), in the file's type string and its records: NumPy's own,
                         # "<f2", is refused by cuVS ("Unsupported dtype", cuVS 26.06 on a T4, 2026-12-31)
CUDA_TYPES = {"<f4": 0, "<f2": 2, "|i1": 3, "|u1": 8}   # cudaDataType: CUDA_R_32F, _16F, _8I, _8U (cuVS's dataset types)
VERSIONS = (4, 5, 6)     # the formats read: 4 (cuVS 25.08-25.10), 5 (25.12-26.06), 6 (26.08-26.12)
METRIC_CODES = {"l2": 0, "cosine": 2, "ip": 6}     # cuVS's DistanceType: L2Expanded, CosineExpanded, InnerProduct
ROW_BY_ROW = 2           # how a file stores its vectors: row by row, uncompressed (other kinds compress them)
METRIC_NAMES = {"l2": "sqeuclidean", "ip": "inner_product"}
# cuVS's search algorithm, pinned: its "auto" chooses by batch size (a multi-CTA search for small batches, a
# single-CTA one for large), and a width calibrated through it did not hold (Gaussian inner product on a T4: width
# 10, calibrated for 0.9 in calls of 16 and 84 queries, reached 0.709 on 200 others in one call); calibration
# needs one search at every batch size (benchmarks/nvidia_cuvs.py times the others)
ALGO = "single_cta"


def _records(f) -> tuple[str, list]:
    prefix = b""
    while not prefix.endswith(b"\x00"):
        c = f.read(1)
        if not c:
            raise ValueError("not a cuVS file: no type string")
        prefix += c
    out = []
    while magic := f.read(6):
        if magic != b"\x93NUMPY":
            raise ValueError("not a cuVS file: a record is not a .npy record")
        major = f.read(2)[0]
        hlen = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
        head = ast.literal_eval(f.read(hlen).decode("latin1"))
        dt, shape = np.dtype("<f2" if head["descr"] == HALF else head["descr"]), head["shape"]
        count = int(np.prod(shape)) if shape else 1
        a = np.frombuffer(f.read(count * dt.itemsize), dtype=dt).reshape(shape)
        out.append(a.item() if not shape else a)
    kind = prefix[:-1].decode("latin1")
    return ("<f2" if kind == HALF else kind), out


def read_cagra(path) -> dict:
    """A cuVS CAGRA file of format 4, 5 or 6: {"links": (n, degree) int32 (-1 for an empty slot), "metric": "l2",
    "cosine" or "ip", "n", "d", "degree", "dtype" (the vectors' NumPy type string), "vectors": (n, d) as stored, or
    None where the file was saved without them, "ids": the graph's source indices (int64) where the file holds them,
    else None, "version": the file's format}."""
    with open(path, "rb") as f:
        dtype, r = _records(f)
    version = r[0] if r else None
    if version not in VERSIONS:
        raise ValueError(f"cuVS CAGRA file of format {version if version is not None else '?'}: siann reads formats "
                         f"{', '.join(map(str, VERSIONS))} (cuVS 25.08 to 26.12)")
    head = 2 if version >= 6 else 1                 # format 6 has the dataset's kind after the version
    if len(r) < head + 6:
        raise ValueError("cuVS CAGRA file: it ends early")
    n, d, degree, metric, graph, flags = r[head:head + 6]
    rest = r[head + 6:]
    names = {v: k for k, v in METRIC_CODES.items()}
    if metric not in names:
        raise ValueError(f"cuVS CAGRA file with metric {metric}: siann reads L2 ({METRIC_CODES['l2']}), cosine "
                         f"({METRIC_CODES['cosine']}) and inner product ({METRIC_CODES['ip']})")
    if not isinstance(graph, np.ndarray) or graph.shape != (n, degree):
        raise ValueError(f"cuVS CAGRA file: its graph is not {n} x {degree}")
    with_data, with_ids = (bool(flags), False) if version == 4 else (bool(flags & 1), bool(flags & 2))
    vectors = ids = None
    if with_data:
        if len(rest) < 6 or rest[0] != ROW_BY_ROW:
            raise ValueError("this cuVS CAGRA file stores its vectors compressed (or in a way siann does not read): "
                             "save it without them (include_dataset=False) and pass the vectors")
        rows, dim, stride, data = rest[2], rest[3], rest[4], rest[5]
        if (rows, dim) != (n, d) or not isinstance(data, np.ndarray) or data.ndim != 2 or data.shape[0] != n \
                or data.shape[1] not in (d, stride):
            raise ValueError(f"cuVS CAGRA file: its vectors are not {n} x {d}")
        vectors = np.ascontiguousarray(data[:, :d])
        rest = rest[6:]
    if with_ids:                                    # source indices: each graph row's index in the original data
        if not rest or not isinstance(rest[0], np.ndarray) or rest[0].shape != (n,):
            raise ValueError(f"cuVS CAGRA file: its source indices are not {n} long")
        ids = np.ascontiguousarray(rest[0], dtype=np.int64)
    links = np.ascontiguousarray(graph, dtype=np.int64)
    links[links >= n] = -1
    return {"links": links.astype(np.int32), "metric": names[metric], "n": int(n), "d": int(d), "dtype": dtype,
            "degree": int(degree), "vectors": vectors, "ids": ids, "version": int(version)}


def format_for(version: str | None) -> int:
    """The CAGRA file format a cuVS release reads (its own alone): 6 from 26.08, 5 from 25.12, 4 before; 6 where
    the release is unknown."""
    try:
        major, minor = (int(p) for p in str(version).split(".")[:2])
    except ValueError:
        return CAGRA_VERSION
    return 6 if (major, minor) >= (26, 8) else 5 if (major, minor) >= (25, 12) else 4


def padded_stride(d: int, itemsize: int) -> int:
    """cuVS's padded row length for ``d`` elements of ``itemsize`` bytes: rows aligned to 16 bytes."""
    per = max(1, 16 // itemsize)
    return -(-d // per) * per


def cagra_bytes(links: np.ndarray, d: int, metric: str, dtype: str = "<f4", version: int = CAGRA_VERSION,
                vectors: np.ndarray | None = None, ids: np.ndarray | None = None) -> bytes:
    """A cuVS CAGRA file of ``version`` (4, 5 or 6; the layout of cuVS's cagra_serialize.cuh, the record types of the
    files cuVS writes) for a graph's ``links`` (n x degree; -1 where a list is short, written as an all-ones id,
    which cuVS's search skips) over ``d``-dimensional vectors stored as ``dtype`` (a NumPy type string, cuVS's dataset
    type): with ``vectors`` (n x d, as float32 rows) where given, and ``ids`` as cuVS's source indices (uint32, from
    format 5) where given."""
    if version not in VERSIONS:
        raise ValueError(f"cuVS CAGRA format {version}: siann writes formats {', '.join(map(str, VERSIONS))}")
    if ids is not None and version < 5:
        raise ValueError("cuVS's format 4 holds no source indices: write format 5 or 6")
    n, degree = links.shape
    graph = np.where(links >= 0, links, np.int64(0xFFFFFFFF)).astype("<u4")
    out = io.BytesIO()
    tag = HALF if np.dtype(dtype) == np.float16 else np.dtype(dtype).str     # as RAFT names the type
    out.write(tag.encode("latin1").ljust(4, b"\x00"))
    records = [np.int32(version)]
    if version >= 6:                               # the dataset's kind: 1, CAGRA's padded layout, as cagra.build keeps it
        records.append(np.uint32(1 if vectors is not None else 0))
    records += [np.uint32(n), np.uint32(d), np.uint32(degree), np.int32(METRIC_CODES[metric]), graph]
    flags = (1 if vectors is not None else 0) | (2 if ids is not None else 0)
    records.append(np.bool_(vectors is not None) if version == 4 else np.uint32(flags))
    if np.dtype(dtype).str not in CUDA_TYPES:
        raise ValueError(f"cuVS's CAGRA files hold float32, float16, int8 and uint8 vectors, not {np.dtype(dtype)}")
    if vectors is not None:
        x = np.ascontiguousarray(vectors, dtype=dtype)
        if x.shape != (n, d):
            raise ValueError(f"the vectors are {x.shape}, the graph {n} x {d}")
        records += [np.uint32(ROW_BY_ROW), np.uint32(CUDA_TYPES[np.dtype(dtype).str]), np.int64(n), np.uint32(d),
                    np.uint32(padded_stride(d, x.itemsize)), x]
    if ids is not None:
        ids = np.asarray(ids)
        if len(ids) != n or ids.min() < 0 or ids.max() > 0xFFFFFFFE:
            raise ValueError("cuVS's source indices are uint32, one per vector: these ids do not fit")
        records.append(ids.astype("<u4"))
    for a in records:
        out.write(_record(np.asarray(a)))
    return out.getvalue()


def _record(a: np.ndarray) -> bytes:
    """A .npy record (format 1.0) as cuVS writes one: its header without NumPy's trailing comma, padded with
    spaces to a multiple of 128 bytes; half named as RAFT names it (HALF)."""
    shape = "(" + ", ".join(str(s) for s in a.shape) + ("," if a.ndim == 1 else "") + ")"
    descr = HALF if a.dtype == np.float16 else a.dtype.str
    head = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}}}"
    pad = -(10 + len(head) + 1) % 128
    head = (head + " " * pad + "\n").encode("latin1")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(head)) + head + np.ascontiguousarray(a).tobytes()


def write_cagra(path, links: np.ndarray, d: int, metric: str, dtype: str = "<f4", version: int = CAGRA_VERSION,
                vectors: np.ndarray | None = None, ids: np.ndarray | None = None) -> None:
    """Writes ``cagra_bytes`` to ``path``: a file ``cuvs.neighbors.cagra.load`` of a cuVS reading ``version`` reads
    (given the vectors after, where the file has none)."""
    with open(path, "wb") as f:
        f.write(cagra_bytes(links, d, metric, dtype, version, vectors, ids))


@functools.cache
def cuvs_version() -> str | None:
    """cuVS's version where it is installed with CuPy and PyTorch finds an NVIDIA GPU, else None."""
    try:
        import cupy  # noqa: F401
        import cuvs
        import torch
        from cuvs.neighbors import cagra  # noqa: F401
        if not torch.cuda.is_available():
            return None
        return getattr(cuvs, "__version__", "?")
    except Exception:  # noqa: BLE001 (not installed, or failing to load)
        return None


def _scaled(x: np.ndarray) -> tuple[np.ndarray, float]:
    """x as float32 scaled to largest magnitude 1 (cuVS's build overflows float16 tables on SIFT's raw values;
    a positive scale keeps every L2 and inner-product order), and the scale."""
    m = float(np.abs(x).max()) if x.size else 0.0
    scale = 1.0 / m if m > 0 else 1.0
    return np.ascontiguousarray(x * np.float32(scale), dtype=np.float32), scale


class Cagra:
    """cuVS's CAGRA over ``x`` by ``metric`` ("l2" or "ip"): built by cuVS (``build``) or from siann's ``links``
    (``from_links``), searched by cuVS's search. It keeps ``data``, the vectors on the GPU: cuVS's index refers
    to arrays already there without copying them, so they must outlive it."""

    def __init__(self, index, data, scale: float, how: str):
        self.index, self.data, self.scale, self.how = index, data, scale, how

    @classmethod
    def build(cls, x: np.ndarray, metric: str, degree: int, intermediate: int) -> Cagra:
        import cupy as cp
        from cuvs.neighbors import cagra
        xs, scale = _scaled(x)
        params = cagra.IndexParams(metric=METRIC_NAMES[metric], graph_degree=degree,
                                   intermediate_graph_degree=intermediate)
        data = cp.asarray(xs)
        index = cagra.build(params, data)
        cp.cuda.Device().synchronize()
        return cls(index, data, scale, "built")

    @classmethod
    def from_links(cls, x: np.ndarray, links: np.ndarray, metric: str) -> Cagra:
        """cuVS's index over siann's graph: through cagra.from_graph where cuVS has it, otherwise its file format
        loaded and given the vectors (update_dataset)."""
        import cupy as cp
        from cuvs.neighbors import cagra
        xs, scale = _scaled(x)
        data = cp.asarray(xs)
        graph = np.where(links >= 0, links, 0).astype(np.uint32)          # a short list repeats vector 0
        if hasattr(cagra, "from_graph"):
            g = cp.asarray(graph)
            index = cagra.from_graph(g, data, metric=METRIC_NAMES[metric])
            return cls(index, (data, g), scale, "from_graph")
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "graph.cuvs")
            write_cagra(path, graph.astype(np.int64), x.shape[1], metric, version=format_for(cuvs_version()))
            index = cagra.load(path)
        index.update_dataset(data)
        return cls(index, data, scale, "load")

    def links(self) -> np.ndarray:
        import cupy as cp
        return np.ascontiguousarray(cp.asnumpy(cp.asarray(self.index.graph)), dtype=np.int64).astype(np.int32)

    def search(self, q: np.ndarray, k: int, width: int, algo: str = ALGO) -> np.ndarray:
        """Each query's k nearest found (int64, -1 where fewer), cuVS's search ``width`` (itopk_size) wide, by
        ``algo`` (ALGO by default)."""
        import cupy as cp
        from cuvs.neighbors import cagra
        qs = cp.asarray(np.ascontiguousarray(q * np.float32(self.scale), dtype=np.float32))
        _, found = cagra.search(cagra.SearchParams(itopk_size=int(width), algo=algo), self.index, qs, int(k))
        out = cp.asnumpy(cp.asarray(found)).astype(np.int64)
        out[(out < 0) | (out >= 0xFFFFFFFF)] = -1
        return out
