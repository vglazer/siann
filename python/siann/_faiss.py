"""HNSW graphs built by FAISS (``faiss.IndexHNSWFlat``), read for ``siann.Index.from_hnsw``: the vectors, layer 0's
links as the graph siann searches, and the upper layers its search descends to find each query's entry, as HNSW's
own search does. FAISS is needed only here (an optional dependency); its search is never used."""
from __future__ import annotations

import os

import numpy as np


def faiss_version() -> str:
    import faiss
    return faiss.__version__


def read_hnsw(index) -> dict:
    """A FAISS HNSW index (``faiss.IndexHNSWFlat``, or a file ``faiss.write_index`` wrote) as siann needs it:
    "x" (n, d) float32, "metric" ("l2" or "ip"), "links" (n, 2M) int32 layer 0's links (-1 for an empty slot),
    "layers" (siann._graph.Graph.layers: "entry", "levels", "widths", "links"), "m" (links per node on the upper
    layers), "ef_search" (FAISS's own search width), "name" (what it was read from)."""
    try:
        import faiss
    except ImportError as e:
        raise ImportError("reading an HNSW graph needs FAISS: pip install faiss-cpu") from e
    name = "a FAISS index"
    if isinstance(index, (str, os.PathLike)):
        name = os.path.basename(os.fspath(index))
        index = faiss.read_index(os.fspath(index))
    owner = index                    # owns the C++ index: the downcast proxy below does not, so it must outlive it
    index = faiss.downcast_index(owner)
    if not isinstance(index, faiss.IndexHNSW) or not hasattr(index, "hnsw"):
        raise TypeError(f"{name} is a {type(index).__name__}, not a FAISS HNSW index (faiss.IndexHNSWFlat)")
    storage = faiss.downcast_index(index.storage)
    if not isinstance(storage, faiss.IndexFlat):
        raise TypeError(f"{name} stores its vectors as {type(storage).__name__}: siann reads an HNSW index whose "
                         "vectors are stored as they are (faiss.IndexHNSWFlat)")
    metric = {faiss.METRIC_L2: "l2", faiss.METRIC_INNER_PRODUCT: "ip"}.get(index.metric_type)
    if metric is None:
        raise ValueError(f"{name} is built by FAISS metric {index.metric_type}: siann reads L2 and inner product")
    n = index.ntotal
    if n == 0:
        raise ValueError(f"{name} holds no vectors")
    x = np.ascontiguousarray(storage.reconstruct_n(0, n), dtype=np.float32)
    h = index.hnsw
    levels = faiss.vector_to_array(h.levels).astype(np.int64)            # layers per node: its top layer + 1
    offsets = faiss.vector_to_array(h.offsets).astype(np.int64)
    neighbors = faiss.vector_to_array(h.neighbors).astype(np.int64)
    cum = faiss.vector_to_array(h.cum_nneighbor_per_level).astype(np.int64)
    width0 = int(cum[1])
    links = neighbors[offsets[:n, None] + np.arange(width0)].astype(np.int32)
    top = int(levels.max()) - 1
    widths = [int(cum[level + 1] - cum[level]) for level in range(1, top + 1)]
    upper = [neighbors[offsets[i] + width0:offsets[i] + cum[levels[i]]] for i in np.flatnonzero(levels > 1)]
    layers = {"entry": int(h.entry_point), "levels": np.ascontiguousarray(levels - 1, dtype=np.uint32),
              "widths": widths,
              "links": np.ascontiguousarray(np.concatenate(upper) if upper else np.zeros(0), dtype=np.int64)}
    del owner                        # every array above is a copy
    return {"x": x, "metric": metric, "links": links, "layers": layers, "m": widths[0] if widths else width0 // 2,
            "ef_search": int(h.efSearch), "name": name}
