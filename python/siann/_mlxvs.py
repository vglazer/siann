"""mlxvs's saved CAGRA graphs (``mlxvs.CagraIndex.save``), read on any machine: a safetensors file (an 8-byte
little-endian length, a JSON header, then the arrays' bytes) holding ``graph`` (n x degree, int32), ``dataset``
(the vectors, float32, float16 or uint8) and, in the header's ``__metadata__``, ``format`` "mlxvs.cagra",
``version`` "1" and ``metric`` ("l2", "inner_product" or "cosine"). Read with NumPy alone: no MLX needed."""
from __future__ import annotations

import json
import struct

import numpy as np

FORMAT = "mlxvs.cagra"
VERSION = "1"
METRICS = {"l2": "l2", "inner_product": "ip", "cosine": "cosine"}      # mlxvs's names, siann's
DTYPES = {"F32": np.float32, "F16": np.float16, "U8": np.uint8, "I32": np.int32}


def is_mlxvs(head: bytes) -> bool:
    """Whether a file's first bytes are a safetensors file's (its header's length, then "{")."""
    return len(head) >= 9 and head[8:9] == b"{"


def read_mlxvs(path) -> dict:
    """An mlxvs CAGRA file, as siann._cuvs.read_cagra returns a cuVS one: {"links": (n, degree) int32 (-1 for an
    empty slot), "metric": "l2", "cosine" or "ip", "n", "d", "degree", "dtype", "vectors": (n, d) as stored}."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 1 << 24:
            raise ValueError("not an mlxvs CAGRA file: its header is too long")
        header = json.loads(f.read(size).decode("utf-8"))
        data = f.read()
    meta = header.pop("__metadata__", {}) or {}
    if meta.get("format") != FORMAT:
        raise ValueError(f"not an mlxvs CAGRA file (format {meta.get('format')!r}, not {FORMAT!r})")
    if meta.get("version") != VERSION:
        raise ValueError(f"mlxvs CAGRA file version {meta.get('version')!r}: siann reads version {VERSION}")
    if meta.get("metric") not in METRICS:
        raise ValueError(f"mlxvs CAGRA file with metric {meta.get('metric')!r}: siann reads "
                         f"{', '.join(METRICS)}")
    arrays = {}
    for name in ("graph", "dataset"):
        if name not in header:
            raise ValueError(f"mlxvs CAGRA file without its {name}")
        spec = header[name]
        if spec["dtype"] not in DTYPES:
            raise ValueError(f"mlxvs CAGRA file: its {name} is {spec['dtype']}, which siann does not read")
        start, stop = spec["data_offsets"]
        a = np.frombuffer(data[start:stop], dtype=np.dtype(DTYPES[spec["dtype"]]).newbyteorder("<"))
        arrays[name] = a.reshape(spec["shape"])
    graph, vectors = arrays["graph"], arrays["dataset"]
    if graph.ndim != 2 or vectors.ndim != 2 or len(graph) != len(vectors):
        raise ValueError("mlxvs CAGRA file: its graph and vectors do not match")
    n, degree = graph.shape
    links = np.ascontiguousarray(graph, dtype=np.int64)
    links[(links < 0) | (links >= n)] = -1
    return {"links": links.astype(np.int32), "metric": METRICS[meta["metric"]], "n": int(n),
            "d": int(vectors.shape[1]), "dtype": np.dtype(vectors.dtype).str, "degree": int(degree),
            "vectors": np.ascontiguousarray(vectors)}
