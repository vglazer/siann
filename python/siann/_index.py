"""siann.Index: nearest-neighbor search over dense vectors, exact or to a recall target (an IVF calibrated to
it), on the GPU (through siann's GPU backend) or the CPU (siann's Rust code, with a BLAS it calls), routed
by batch size; vectors added and removed; saved and loaded; natural scores; and a plan that says what was
chosen and why."""
from __future__ import annotations

import functools
import json
import platform
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import os

    from numpy.typing import ArrayLike

from . import _backends
from ._cpu import DEFAULT_ROUTES, FORMAT, FORMAT_VERSION, NEVER

METRICS = ("l2", "l1", "linf", "cosine", "ip")
DISTANCES = ("l2", "l1", "linf")          # smaller is nearer; cosine and ip are similarities
# Changing an index (benchmarks/drift.py, add_remove.py, grow.py): added vectors wait in a buffer, searched exactly, until it holds
# BUFFER_SHARE of the index or BUFFER_MIN vectors, whichever is more; removed vectors are masked until DEAD_MAX
# are: a search fetches FETCH_EXTRA more and drops them, and searches again, fetching as many more as are
# masked, only the queries left short; an IVF is re-clustered when its largest list against the mean has
# grown REBALANCE times since its last clustering, or the index REGROW times.
BUFFER_SHARE, BUFFER_MIN, DEAD_MAX, FETCH_EXTRA, REBALANCE, REGROW = 0.01, 10_000, 512, 8, 2.0, 2.0


@dataclass(frozen=True)
class SearchResult:
    """The k best neighbors of each query, best first: ``indices`` (int64, -1 where fewer than k
    exist) and ``scores`` (float32: the distance for L2, L1 and L-infinity, the similarity for cosine
    and inner product; infinity, or minus infinity for similarities, where an index is -1)."""
    indices: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class GraphStats:
    """A graph search with its work counted (``Index.graph_stats``): each query's k best neighbors, best first,
    ``indices`` and ``scores`` as ``SearchResult`` has them; per query, ``hops`` (the vectors the search expanded,
    each its links followed once) and ``distances`` (the distances it computed, its entry vectors' included, and
    on an HNSW graph (``Index.from_hnsw``) its descent of the upper layers': each vector's at most once on layer
    0); per neighbor ``found_at``, the hop at which the search first reached it (0 for one of its entry vectors,
    or on an HNSW graph where the descent ended, -1 where ``indices`` is); ``ef``, the width the search ran at; and where asked for
    (``graph_stats(..., expanded=True)``), ``expanded``, the ids of the vectors each query expanded in the order it
    did, one query's after another's (``expanded_by(i)`` gives query i's ``hops[i]``), else None; and where asked
    for (``graph_stats(..., trace=True)``), ``trace``, every vector each query computed the distance of
    (``GraphTrace``), else None. A neighbor found
    at hop h > 0 is linked from ``expanded_by(i)[h - 1]``. The vectors the search saw (computed the distance of) are
    its entries and those linked from the ones it expanded; with exact distances and ``ef`` at least k, a true
    neighbor it saw is never dropped (fewer than k vectors are nearer), so a neighbor it missed is one it never saw,
    and the links from what it saw to that neighbor say how near it came.

    Without an early-termination rule (``stop`` in ``siann.Index``), the search stops only once every vector among
    its ``ef`` best has been expanded, so it makes at least ``ef`` hops wherever it finds that many vectors (a rule
    can stop it sooner, and ``graph_stats`` counts the search with the rule the index keeps): ``hops - ef`` are the vectors it expanded and then dropped for
    nearer ones, what the graph adds to the width. To compare graphs, ``distances`` and ``found_at`` say more
    than ``hops``, which mostly repeats the width."""
    indices: np.ndarray
    scores: np.ndarray
    hops: np.ndarray
    distances: np.ndarray
    found_at: np.ndarray
    ef: int
    expanded: np.ndarray | None = None
    trace: GraphTrace | None = None

    def expanded_by(self, i: int) -> np.ndarray:
        """The ids of the vectors query i expanded, in the order it did (``graph_stats(..., expanded=True)``)."""
        if self.expanded is None:
            raise ValueError("the expanded vectors were not recorded: graph_stats(..., expanded=True)")
        ends = np.cumsum(self.hops, dtype=np.int64)
        return self.expanded[ends[i] - self.hops[i]:ends[i]]


@dataclass(frozen=True)
class GraphTrace:
    """Every vector a graph search computed the distance of, in the order it did (``graph_stats(..., trace=True)``),
    one query's after another's (``count[i]`` for query i): ``seen``, its id; ``distance``, the search's own score,
    smaller nearer (squared L2, L1, L-infinity, the negated inner product; cosine as squared L2 on unit vectors), the
    units its early-termination rules compare; ``hop``, the hop during which it was seen (0 for a starting vector, or
    on an HNSW graph where the descent of the upper layers ended; h for one linked from the h-th vector expanded);
    ``parent``, the id of that vector (-1 for a starting one); ``kept``, whether it entered the search's ``ef`` best
    when seen (it then waited to be expanded, whether or not nearer ones pushed it out later; one turned away never
    did). ``hops[i]`` is query i's hops and ``work[i]`` its distances computed (the descent's included).

    After hop t the search's ``ef`` best are the ``ef`` nearest seen by then (a vector it turned away was worse than
    the ``ef``-th, which only falls), so the trace holds its whole state at every step, and a stopping rule that would
    have stopped it sooner can be replayed from it at any setting: the methods give the state by hop (index t is
    after hop t, 0 before the first expansion). CPU only (the GPU searches are not traced)."""
    seen: np.ndarray
    distance: np.ndarray
    hop: np.ndarray
    parent: np.ndarray
    kept: np.ndarray
    count: np.ndarray
    hops: np.ndarray
    work: np.ndarray

    def seen_by(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Query i's (seen, distance, hop, parent)."""
        ends = np.cumsum(self.count, dtype=np.int64)
        a, b = int(ends[i] - self.count[i]), int(ends[i])
        return self.seen[a:b], self.distance[a:b], self.hop[a:b], self.parent[a:b]

    def kept_by(self, i: int) -> np.ndarray:
        """Query i's ``kept``, in the order of ``seen_by(i)``."""
        ends = np.cumsum(self.count, dtype=np.int64)
        return self.kept[int(ends[i] - self.count[i]):int(ends[i])]

    def stopped_by(self, i: int, expanded: np.ndarray) -> tuple[int, float] | None:
        """The candidate that ended query i's search: the nearest vector that entered its ``ef`` best and was never
        expanded (ties by id), with its distance; None where none was left (the queue ran out). ``expanded`` is the
        query's expanded vectors (``graph_stats(..., expanded=True)``'s ``expanded_by(i)``). A stopping rule that had
        not stopped the search by its end is judged against this one."""
        seen, dist, _, _ = self.seen_by(i)
        left = self.kept_by(i) & ~np.isin(seen, np.asarray(expanded))
        if not left.any():
            return None
        j = np.lexsort((seen[left], dist[left]))[0]
        return int(seen[left][j]), float(dist[left][j])

    def computed(self, i: int) -> np.ndarray:
        """Query i's distances computed by the end of each hop (``hops[i] + 1`` values; an HNSW descent's counted
        from the start)."""
        _, _, hop, _ = self.seen_by(i)
        before = int(self.work[i]) - len(hop)                     # the descent's, beyond the vectors it traced
        return before + np.cumsum(np.bincount(hop, minlength=int(self.hops[i]) + 1))

    def kth(self, i: int, k: int) -> np.ndarray:
        """Query i's k-th nearest distance seen by the end of each hop (inf until k are seen)."""
        import heapq
        _, dist, hop, _ = self.seen_by(i)
        out = np.full(int(self.hops[i]) + 1, np.inf)
        top: list[float] = []                                     # the k nearest, negated: the k-th on top
        j = 0
        for t in range(len(out)):
            while j < len(hop) and hop[j] == t:
                if len(top) < k:
                    heapq.heappush(top, -float(dist[j]))
                elif dist[j] < -top[0]:
                    heapq.heapreplace(top, -float(dist[j]))
                j += 1
            if len(top) == k:
                out[t] = -top[0]
        return out

    def changed(self, i: int, k: int) -> np.ndarray:
        """Whether each hop changed query i's k nearest seen (a vector seen during it entered them); index 0 is the
        starting vectors themselves (True where any was seen)."""
        seen, dist, hop, _ = self.seen_by(i)
        out = np.zeros(int(self.hops[i]) + 1, dtype=bool)
        order = np.lexsort((seen, dist))                           # nearest first, ties by id, as the search orders
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        kept: list[tuple[float, int]] = []                         # the k nearest so far, sorted
        j = 0
        for t in range(len(out)):
            while j < len(hop) and hop[j] == t:
                c = (float(dist[j]), int(rank[j]))
                if len(kept) < k or c < kept[-1]:
                    import bisect
                    bisect.insort(kept, c)
                    del kept[k:]
                    out[t] = True
                j += 1
        return out

    def nearest(self, i: int, hop: int, k: int) -> np.ndarray:
        """The ids of query i's k nearest seen by the end of ``hop``, nearest first (ties by id)."""
        seen, dist, h, _ = self.seen_by(i)
        mask = h <= hop
        order = np.lexsort((seen[mask], dist[mask]))[:k]
        return seen[mask][order]


@dataclass(frozen=True)
class CagraGraph:
    """A CAGRA graph as a file holds it (``read_cagra``): ``links``, each vector's links as built, (n, degree)
    int32, -1 for an empty slot (cuVS's default degree is 64; nothing is pruned); ``metric``, the one it was built
    by ("l2", "ip" or "cosine"); ``dimensions``; and ``vectors``, (n, dimensions) as the file stores them, or None
    where it was saved without them; ``ids``, cuVS's source indices (n,) int64 where the file has them (cuVS's
    searches return them in place of row numbers), else None. For studying a graph built elsewhere as it was built;
    ``Index.from_cagra`` makes an index of it instead, its links kept where their number is one of siann's degrees,
    the source indices as its ids."""
    links: np.ndarray
    metric: str
    dimensions: int
    vectors: np.ndarray | None = None
    ids: np.ndarray | None = None

    @property
    def degree(self) -> int:
        """Links per vector, as built."""
        return int(self.links.shape[1])


def read_cagra(path: str | os.PathLike[str]) -> CagraGraph:
    """Reads a CAGRA graph built elsewhere, as built: a file cuVS saved (``cuvs.neighbors.cagra.save``, with or
    without the vectors), without cuVS. Every link is kept, so a
    graph cuVS built on an NVIDIA GPU can be studied on any machine as cuVS built it; see ``CagraGraph``."""
    from ._cuvs import read_cagra as cuvs_file
    g = cuvs_file(path)
    ids = g.get("ids")
    return CagraGraph(links=g["links"], metric=g["metric"], dimensions=int(g["d"]), vectors=g["vectors"],
                      ids=None if ids is None else np.asarray(ids, dtype=np.int64))


@dataclass(frozen=True)
class Plan:
    """What an index chose and why; ``str(plan)`` explains it."""
    n: int
    d: int
    metric: str
    kind: str
    device: str
    reasons: tuple[str, ...]

    def __str__(self) -> str:
        lines = [f"siann.Index: {self.n:,} vectors, {self.d} dimensions, metric {self.metric}",
                 f"  kind: {self.kind}", f"  device: {self.device}"]
        lines += [f"  {r}" for r in self.reasons]
        return "\n".join(lines)


GPUS = ("auto", "mlx", "torch")


def _mlx_gpu() -> bool:
    """Whether MLX finds a GPU (checked once per process)."""
    return _backends.get("mlx").available()


def _torch_gpu() -> bool:
    """Whether PyTorch is installed and finds a GPU (checked once)."""
    return _backends.get("torch").available()


def _default_gpu() -> str | None:
    """The GPU backend ``backend="auto"`` takes (siann._backends.default)."""
    return _backends.default()


def _gpu_available() -> bool:
    """Whether a GPU backend finds a GPU: Apple's (MLX or PyTorch), an NVIDIA one (PyTorch), or a TPU (PyTorch
    through TorchTPU), which runs exact search alone."""
    return _default_gpu() is not None


def _resolve_gpu(gpu: str) -> str | None:
    """The GPU backend for ``backend=``: "auto" (``_default_gpu``), "mlx" or "torch" (refused if it finds no GPU)."""
    if gpu not in GPUS:
        raise ValueError(f"backend must be one of {', '.join(map(repr, GPUS))}, not {gpu!r}")
    if gpu == "auto":
        return _default_gpu()
    if not _backends.get(gpu).available():
        raise RuntimeError(f"backend={gpu!r}, but {_backends.get(gpu).missing()}")
    return gpu


@functools.cache
def _machine() -> str:
    """This machine, as routing depends on it: the processor's name, its architecture and the OS (not its
    version, so that routes survive an OS update)."""
    name = platform.processor() or "unknown processor"
    if platform.system() == "Darwin":
        try:
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=True, capture_output=True,
                                  text=True, encoding="utf-8").stdout.strip() or name
        except (OSError, subprocess.CalledProcessError):
            pass
    return f"{name} ({platform.machine()}, {platform.system()})"


def _is_sparse(x) -> bool:
    try:
        import scipy.sparse
        return scipy.sparse.issparse(x)
    except ImportError:
        return hasattr(x, "tocsr") and hasattr(x, "nnz")


# from this many dimensions the CPU's graph search reads float16 copies of the rows: half the memory each distance
# reads, converted by the processor's own instruction (siann::half). Single queries / batches of 100 against float32
# rows, M3 Max: DBpedia (1,536) 1.16x / 1.55x; GloVe-100 1.10x / 1.20x; Music-100 1.02x / 0.91x; recall within 0.0005.
HALF_GRAPH_ROWS_FROM = 256


def _graph_rows_choice(x: np.ndarray, storage: str) -> str:
    """What the CPU's graph search reads: float16 copies of the rows from HALF_GRAPH_ROWS_FROM dimensions, where
    every coordinate is within float16's range; else float32 (bytes, where the lists are bytes, whatever this
    says)."""
    if storage == "uint8" or x.shape[1] < HALF_GRAPH_ROWS_FROM or not len(x):
        return "float32"
    return "float16" if float(np.abs(x).max()) <= 65504.0 else "float32"


def _as_matrix(x, name: str) -> np.ndarray:
    if type(x) is np.ndarray and x.dtype == np.float32 and x.ndim == 2 and x.flags.c_contiguous:
        if not np.isfinite(x).all():               # the common case, checked without conversions
            raise ValueError(f"{name} holds infinity or NaN")
        return x
    if _is_sparse(x):
        raise NotImplementedError(f"{name} is a sparse matrix: siann searches dense vectors; "
                                  "pass a NumPy array (x.toarray() for a small one)")
    a = np.asarray(x)
    if not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a):
        raise TypeError(f"{name} must hold real numbers, not {a.dtype}")
    a = np.ascontiguousarray(a, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (rows are vectors), not {a.ndim}-D")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} holds infinity or NaN")
    return a


_COPY_LOCK = threading.Lock()   # a device's copy of the vectors is made once, by whichever search needs it first


def _exact_gpu(x: np.ndarray, layouts: dict, q: np.ndarray, k: int, metric: str, backend: str = "mlx") -> np.ndarray:
    """Exact search of x on the GPU, through ``backend`` (siann._backends); x's copy there is made on first use
    and kept in ``layouts``."""
    b = _backends.get(backend)
    return b.exact(_gpu_layout(x, layouts, metric, backend), q, k, metric, _exact_tile(len(x), backend))


def _gpu_layout(x: np.ndarray, layouts: dict, metric: str, backend: str):
    """x's copy on the GPU (the backend's), made on first use and kept in ``layouts``."""
    with _COPY_LOCK:
        if "gpu" not in layouts:
            layouts["gpu"] = _backends.get(backend).copy(x, metric)
    return layouts["gpu"]


EXACT_BYTES = 6           # its working memory per query and base vector: 6 bytes for L2 on SIFT1M, 4 for L1


def _exact_tile(n: int, backend: str) -> int:
    """Queries per exact GPU call: the backend's max_tile (256 on Apple's GPU, 4,096 on CUDA), or fewer where a tile's
    distances to all n vectors would exceed the memory budget (above about 2.8 million vectors on a machine
    with a 4 GB budget)."""
    from ._memory import budget
    return int(max(1, min(_backends.get(backend).max_tile, budget(backend) // (EXACT_BYTES * max(n, 1)))))


def _exact_core(x: np.ndarray, layouts: dict, metric: str):
    """A core (siann._cpu.Core) over x alone, for exact search on the CPU; made on first use and kept in
    ``layouts``."""
    with _COPY_LOCK:
        if "core" not in layouts:
            from ._cpu import Core
            layouts["core"] = Core(np.ascontiguousarray(x, dtype=np.float32), metric)
    return layouts["core"]


LINKS_FIT_SAMPLE = 1_000


GRAPH_METRIC = {"l2": "an L2 graph", "ip": "an inner-product graph", "cosine": "a cosine graph", "l1": "an L1 graph",
                "linf": "an L-infinity graph"}   # in words


def _check_links_fit(x: np.ndarray, links: np.ndarray, metric: str) -> None:
    """Refuses vectors that do not fit a graph's links: on a sample of rows, each row's linked vectors must be
    nearer to it (by ``metric``) than as many rows drawn at random, for nine rows in ten at least. Vectors in the
    graph's order pass; vectors in another order fit about half the rows."""
    n = len(x)
    rng = np.random.default_rng(0)
    rows = rng.choice(n, min(n, LINKS_FIT_SAMPLE), replace=False)
    xa = _normalized(x, "xb") if metric == "cosine" else x
    near = 0
    for r in rows:
        linked = links[r][links[r] >= 0]
        if len(linked) == 0:
            continue
        v, drawn = xa[r], rng.choice(n, len(linked))
        if metric == "ip":
            near += float(np.mean(xa[linked] @ v)) > float(np.mean(xa[drawn] @ v))
        else:
            near += float(np.mean(((xa[linked] - v) ** 2).sum(1))) < float(np.mean(((xa[drawn] - v) ** 2).sum(1)))
    if near < 0.9 * len(rows):
        raise ValueError(f"xb does not fit the graph: for {len(rows) - near:,} of {len(rows):,} rows sampled, the "
                         f"linked vectors are no nearer than random ones (vectors in another order than the graph's?)")


def _saved_rank_rule(graph: dict) -> dict | None:
    """A saved graph's rank-based rule (siann._graph.terminus_of's dict), or None: a file from siann 3.3 records a
    patience alone, the rank-based rule at depth 10; older files, no rule."""
    from ._graph import RANK_DEPTH
    if graph.get("patience") is None:
        return None
    return {"depth": int(graph.get("depth") or RANK_DEPTH), "patience": int(graph["patience"]),
            "decay": graph.get("decay")}


def _saved_tried(tried: dict | None) -> dict | None:
    """A saved record of what calibration tried, in this release's terms: siann 5.0 names the rules by what they read,
    "distance" and "rank"; 4.x saved them as "abs" and "terminus" (the rank rule's settings under "terminus"), and 3.3
    names the rank rule "pip" and records its patience alone, which here is the rank rule at depth 10."""
    if not tried:
        return tried
    from ._graph import RANK_DEPTH
    rename = {"pip": "rank", "terminus": "rank", "abs": "distance"}

    def entry(v: dict | None) -> dict | None:
        if v is None:
            return v
        if "rank" in v:
            return v
        if "terminus" in v:
            return {**{k: x for k, x in v.items() if k != "terminus"}, "rank": v["terminus"]}
        p = v.get("patience")
        return {"gamma": v.get("gamma"), "recall": v.get("recall"), "work": v.get("work"),
                "rank": None if p is None else {"depth": RANK_DEPTH, "patience": int(p), "decay": None}}
    out = dict(tried)
    out["choice"] = rename.get(tried.get("choice"), tried.get("choice"))
    out["kept"] = rename.get(tried.get("kept"), tried.get("kept"))
    out["tried"] = {rename.get(k, k): entry(v) for k, v in (tried.get("tried") or {}).items()}
    if tried.get("timed"):
        out["timed"] = {rename.get(k, k): v for k, v in tried["timed"].items()}
    return out


def _normalized(a: np.ndarray, name: str) -> np.ndarray:
    from ._cpu import normalize
    out, zeros = normalize(np.ascontiguousarray(a, dtype=np.float32))
    if zeros:
        raise ValueError(f"cosine is undefined for a zero vector, and {name} holds {zeros}")
    return out


def _changing(method):
    """Runs a method that changes the index under its lock: one change at a time, and none during a search's
    snapshot."""
    @functools.wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


def _check_knn_scan(scan: str, metric: str, builder: str) -> None:
    """Refuses a graph_knn_scan= that is not a scan, cannot run for the metric, or comes with a plug-in's build."""
    from ._graph_build import KNN_SCANS
    if scan != "auto" and scan not in KNN_SCANS:
        raise ValueError(f"graph_knn_scan must be 'auto', {', '.join(map(repr, KNN_SCANS))}, not {scan!r}")
    if scan == "cpu-blas" and metric not in ("l2", "cosine", "ip"):
        raise ValueError("graph_knn_scan='cpu-blas' is for L2, cosine and inner product")
    if scan != "auto" and builder not in ("auto", "siann"):
        raise ValueError(f"graph_knn_scan={scan!r} chooses a scan for siann's builder, not {builder!r}'s")


def _check_device(device: str) -> None:
    if device not in ("auto", "gpu", "cpu"):
        raise ValueError(f"device must be 'auto', 'gpu' or 'cpu', not {device!r}")


class Index:
    """An index over base vectors ``xb`` (n, d), searched by ``metric``: "l2", "l1", "linf", "cosine"
    or "ip" (inner product). The index holds ``xb`` itself where it is a C-contiguous float32 array, not a copy,
    and makes it read-only, since siann's engine reads it in place and a change to it would change the index unseen;
    pass a copy to keep an array writable.

    Without ``recall``, search is exact: the results are the true k nearest neighbors. With a target such as
    ``recall=0.95``, siann builds an IVF and a graph (``kind="auto"``; any metric) and calibrates how many lists
    each query probes (nprobe) and how wide a graph search runs so that a sample of the index's own vectors
    reaches that recall@10; each batch size is routed by siann's defaults (``tune`` below); a graph that cannot
    reach the target is dropped (with ``kind="graph"``, an error), and where exact search beats the IVF on the
    calibration sample it is kept alone. ``require_recall=False`` (with
    ``kind="graph"`` only) keeps a graph that cannot reach the target instead, searched at its widest width;
    ``index.graph_recall`` then gives the recall@10 it reached on the calibration sample (``["cpu"]``), which the saved
    index keeps too. ``kind="exact"``, ``"ivf"`` (no graph) or ``"graph"`` (every
    batch through the graph) overrides the choice, ``nlist`` the number of lists and ``storage`` ("float32" or
    "uint8") the lists' type, and ``search(..., nprobe=)`` sends a search through the IVF at that
    nprobe. The target holds for queries like the
    calibration sample: pass ``calibration_queries`` (representative queries, up to 1,000 used) when the
    queries differ from the base vectors, as they often do. ``device`` is "auto" (where a GPU is
    available, each search goes to the GPU or the CPU by its batch size: exact search by siann's threshold for
    the metric, or the one ``index.tune()`` measured; otherwise the CPU), "gpu" or "cpu".
    ``backend`` is the framework siann's GPU work runs through, whenever a search or a build uses the GPU: "auto"
    (MLX where it finds a GPU, otherwise PyTorch), "mlx" or "torch" (PyTorch on Apple's GPU, on an NVIDIA GPU, or on
    a Google Cloud TPU through TorchTPU, where only exact search by L2, cosine or inner product,
    k up to 128, runs on the TPU and everything else on the CPU); the CPU always runs siann's Rust code. Each device's copy of the vectors is built the first time a search needs it; an index too
    large for the GPU's memory stays on the CPU. ``index.plan`` says what was chosen and why.

    Plug-ins: ``graph_builder`` ("auto", "siann" or "cuvs") chooses what builds the graph, and
    ``graph_search`` ("siann" or "cuvs") what searches it on the GPU. "siann" is siann's own code (its
    builder; its search in Metal on Apple's GPU and in Triton on NVIDIA GPUs). "cuvs" (NVIDIA's cuVS, on PyTorch
    on an NVIDIA GPU) is the plug-in, for L2, cosine and inner product, refused where it cannot run. ``graph_builder="auto"``, the default, builds with siann's builder, whatever is installed,
    so that the same call gives the same graph everywhere (a plug-in builds faster where named); ``graph_search`` is siann's search unless it names the
    plug-in's, which is then calibrated to the target and routed as siann's would be. Graphs built elsewhere
    become indexes through ``Index.from_cagra`` (cuVS's CAGRA graphs) and ``Index.from_hnsw`` (FAISS's
    HNSW graphs).

    ``graph_knn_scan`` chooses how siann's builder finds each vector's nearest: "auto" (siann's default: the GPU's
    scan on NVIDIA and, from 768 dimensions, on an Apple GPU through MLX; else the CPU's through BLAS for L2, cosine
    and inner product, the CPU's own otherwise; the fastest, timed, with ``tune=True``), "cpu", "cpu-blas" (L2, cosine and inner product) or "gpu". The scans find
    nearly the same neighbors, not always the same (BLAS rounds distances differently; the GPU reads float16
    lists); naming one, or the default, repeats a build exactly on the same machine. A scan other than "auto" means
    siann's builder. The plan and the saved index record the scan used.

    ``graph_degree``: the links per vector of a graph siann builds (or a plug-in builds for it), each vector's pruned
    from twice as many nearest: 16, 32, 64 (the default, as cuVS's) or 128. More links cost memory and build time and
    make each step dearer, but a search needs fewer steps: against 32, 64 searched 1.1-1.3 times as fast at the same
    recall on SIFT1M, GloVe-100 and NYTimes-256 on the CPU (1.5 times on GloVe on Apple's GPU), and built in 0.95-1.47
    times the time, with 0-18% more peak memory and 11-49% larger saved files (``degree_cost.py``); on an NVIDIA T4,
    1.09-1.15 times as fast in small batches, level at 1,000 queries and 0.96-0.97 times at 4,000, built in about twice
    the time (``nvidia_degree_rules.py``). siann's GPU searches (Metal, Triton) take each degree.

    ``entries``: where a graph search starts. "spread" (the default): the vector nearest the mean and others spread
    evenly through the rows, the same for every query (on the CPU 16 or 256 of them, as calibration finds enough;
    on the GPU as many as the search's width). "cuvs": the nodes NVIDIA cuVS's CAGRA search starts every query from,
    for comparisons with cuVS from the same starts: for a search w wide, node i of round32(w) + degree (w rounded up
    to a multiple of 32, as cuVS rounds its list) is xorshift64(i ^ 0x128394) mod n, cuVS's default seeding with one
    node expanded per step, repeats left out; the nearest w of them begin the search. Saved with the index. An HNSW
    graph's searches start where the descent of its upper layers ends, and take neither.

    ``tune``: with a recall target, construction calibrates (the search widths that meet the target: counted on the
    calibration queries, not timed) and routes each batch size by siann's defaults: single queries and small
    batches to the CPU, large batches to the GPU, through the graph wherever there is one (the rules:
    ``siann::routes::default_table`` in the Rust crate). They are broadly right and the same on every build;
    near the boundaries, or where a machine favors another path, they can be slower than measured routes.
    ``tune=True`` measures the routes while building, and ``index.tune()`` does so on a built index, at any time
    (after added vectors too). Unmeasured, builds repeat exactly and take no time to route.

    ``stop``: with a graph, how its CPU search may end before the width says (early termination): "auto" (the
    default: calibration tries distance-based termination, which stops once the next candidate lies well beyond the
    10th nearest found, and keeps it where it saves at least a tenth of the distances, a quarter where the search reads
    bytes, whose distances are cheap; where it saves less, or cannot apply (the inner product), it tries rank-based
    termination, which stops once a number of expansions in a row (its patience) have put nothing among the nearest
    found down to some rank (its depth), and keeps whichever saves more where that clears the same bar; each tuned on
    the calibration sample to reach the target; otherwise neither), "distance", "rank" or "both" (that rule, or both
    together, kept wherever it reaches the target), "none", or the rules' settings, kept as given whatever recall they
    reach (``{"gamma": 0.2}`` for distance-based termination, ``{"patience": 30}`` for rank-based termination at depth
    10, ``{"patience": 15, "depth": 32}`` deeper, or both rules' keys; ``"tau"``, ``"beta"`` and ``"epsilon"`` beside a
    patience give decaying rank weights, which calibration never tries: they did no better than the depth in the CAGRA
    study). The published rules are settings of these two (IMPLEMENTATION, "The graph search"): Adaptive Beam Search,
    NGT's and ParlayANN's of the distance-based, Patience in Proximity, KBest's and Terminus's of the rank-based.
    Distance-based termination needs distances, so with the inner product only rank-based termination is tried (and a
    gamma is refused). A kept rule makes the width a cap of 1.5 times the
    calibrated one. With ``tune`` (and ``index.tune()``), "auto" times each rule that reaches the target against the
    width alone on this machine and keeps one only where it is measurably faster, rather than by the distances it
    saves. ``index.plan`` says what was tried and kept, ``index.stop`` gives it as settings, and the saved index
    keeps it; ``search(..., stop=...)`` and ``graph_stats(..., stop=...)`` set another for one search. A rule is
    tuned on the
    calibration sample, so on other queries its recall varies about the target as the width's does.

    ``xb`` may be empty, of shape (0, d), for an index grown by ``add``: added vectors are searched exactly,
    and with a recall target, the choice between an IVF and exact search is made at the first merge and
    made again each time the index has doubled, while exact search stays the faster.
    """

    _require_recall = True     # see require_recall; loaded and imported indexes take these defaults
    _knn_scan = "auto"         # see graph_knn_scan
    _tune = False              # see tune
    _stop_choice = "auto"      # see stop
    _graph_degree = 64         # see graph_degree
    _entries = "spread"        # see entries
    _graph_reached = None      # a kept graph's recall@10, below the target (require_recall=False)
    _graph_reached_all = None  # and each of its searches' ({"cpu": ..., "gpu-siann": ..., ...})

    def __init__(self, xb: ArrayLike, metric: str = "l2", recall: float | None = None, *, device: str = "auto",
                 backend: str = "auto", kind: str = "auto", nlist: int | None = None,
                 storage: str = "auto", calibration_queries: ArrayLike | None = None, graph_builder: str = "auto",
                 graph_search: str = "siann", require_recall: bool = True, graph_knn_scan: str = "auto",
                 tune: bool = False, stop: str | dict = "auto", graph_degree: int = 64,
                 entries: str = "spread") -> None:
        gpu = backend
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {', '.join(METRICS)}, not {metric!r}")
        if recall is not None and not 0 < recall <= 1:
            raise ValueError(f"recall must be a target between 0 and 1, not {recall!r}")
        if kind not in ("auto", "exact", "ivf", "graph"):
            raise ValueError(f"kind must be 'auto', 'exact', 'ivf' or 'graph', not {kind!r}")
        if kind in ("ivf", "graph") and recall is None:
            raise ValueError(f"kind={kind!r} needs a recall target, such as recall=0.95")
        if not require_recall and kind != "graph":
            raise ValueError("require_recall=False keeps a graph that falls short of the target: it needs kind='graph'")
        if storage not in ("auto", "float32", "uint8"):
            raise ValueError(f"storage must be 'auto', 'float32' or 'uint8', not {storage!r}")
        if entries not in ("spread", "cuvs"):
            raise ValueError(f"entries must be 'spread' or 'cuvs', not {entries!r}")
        _check_knn_scan(graph_knn_scan, metric, graph_builder)
        _check_device(device)
        x = _as_matrix(xb, "xb")
        if x.shape[1] == 0:
            raise ValueError("xb's vectors have no dimensions")
        imported_ids = (getattr(self, "_imported", None) or {}).get("ids")      # an imported graph's ids, if any
        gpu = self._setup(_normalized(x, "xb") if metric == "cosine" else x, metric, recall, device, gpu, kind,
                          nlist, storage, ids=imported_ids)
        self._set_plugins(graph_builder, graph_search)
        from ._graph import check_degree, check_stop
        stop = check_stop(stop, metric)
        graph_degree = check_degree(graph_degree)
        self._require_recall = bool(require_recall)
        self._knn_scan = graph_knn_scan
        self._tune = bool(tune)
        self._stop_choice = stop
        self._graph_degree = getattr(self, "_imported", None) and self._imported.get("degree") or graph_degree
        self._entries = entries
        if calibration_queries is not None:
            self._cal_given = self._checked_queries(calibration_queries)
        reasons = []
        if recall is None or kind == "exact":
            reasons.append("exact search (no recall target): the results are the true nearest neighbors"
                           if recall is None else "exact search (kind='exact' given)")
        elif len(self._x) == 0:
            reasons.append(self._empty_line())
        else:
            reasons += self._build_ivf(recall, kind, nlist, storage, gpu, self._cal_given)
            self._tested_n = len(self._x)
        self._build_reasons = tuple(reasons)
        self._finish_plan(list(reasons), device, gpu)

    @property
    def stop(self) -> dict | None:
        """The graph search's early termination, as calibration kept it (None without a graph): ``"choice"``, what
        ``stop`` asked for at the build ("auto", "distance", "rank", "both", "none" or the settings given);
        ``"rule"``, what the search applies ("distance", "rank", "both", or "none");
        ``"gamma"`` (distance-based termination's: a search stops before a candidate more than 1 + gamma times as far as the
        10th nearest found), ``"patience"`` and ``"depth"`` (rank-based termination's: after that many expansions in a row that
        changed nothing among the nearest found down to that rank), and ``"decay"`` (decaying rank weights,
        ``{"tau", "beta", "epsilon"}``, where given), None where off; ``"ef"``, the CPU search's width, a cap
        where a rule is kept; ``"ef_alone"``, the width calibration found reaching the target without a rule (None
        where the index does not record it); and ``"gpu"``, the same for siann's GPU search (Metal or Triton), tuned
        there at its own width with settings of its own (it starts from as many vectors as its width), with its
        ``"width"``, which is also its width without a rule (its rules are tuned at that width), or None where the GPU
        does not apply the rules. ``search(..., stop=...)`` and ``graph_stats(..., stop=...)`` set another for one
        search, at the width the index searches: ``stop="none"`` alone answers what the rule changes at that width
        (on the CPU, the cap, wider than the target needs without a rule); for the search as calibrated without a
        rule, at the target's recall, pass ``ef=index.stop["ef_alone"]`` too."""
        g = None if self._ivf is None else self._ivf.graph
        if g is None:
            return None
        gamma = None
        if g.distance_rule is not None:
            gamma = float(np.sqrt(g.distance_rule) - 1 if self._ivf.metric == "l2" else g.distance_rule - 1)
        t = g.rank_rule
        rule = {(True, True): "both", (True, False): "distance", (False, True): "rank", (False, False): "none"}[
            (g.distance_rule is not None, t is not None)]
        choice = self._stop_choice
        tried = getattr(self, "_stop_tried", None)
        alone = int(tried["width"]) if tried else (int(g.ef) if rule == "none" else None)
        gpu = None
        if g.rules_on_gpu and g.itopk is not None:
            gs, gt = g.gpu_distance_rule, g.gpu_rank_rule
            gpu = {"rule": {(True, True): "both", (True, False): "distance", (False, True): "rank",
                            (False, False): "none"}[(gs is not None, gt is not None)],
                   "gamma": None if gs is None else float(np.sqrt(gs) - 1 if self._ivf.metric == "l2" else gs - 1),
                   "patience": None if gt is None else gt["patience"], "depth": None if gt is None else gt["depth"],
                   "decay": None if gt is None or gt.get("decay") is None else dict(gt["decay"]), "width": g.itopk}
        return {"choice": dict(choice) if isinstance(choice, dict) else choice, "rule": rule, "gamma": gamma,
                "patience": None if t is None else t["patience"], "depth": None if t is None else t["depth"],
                "decay": None if t is None or t.get("decay") is None else dict(t["decay"]), "ef": g.ef,
                "ef_alone": alone, "gpu": gpu}

    @property
    def graph_recall(self) -> dict[str, float] | None:
        """For a graph kept with ``require_recall=False``, the recall@10 its searches reached at their widest on
        the calibration sample, below the target: "cpu", the search the index uses, and "gpu" where the GPU's
        graph search ran. The GPU's starts from as many vectors as its width, the CPU's from 256, so it can reach
        more on data whose clusters the graph does not link; short of the target, it is not used. None for any
        other index."""
        return None if self._graph_reached_all is None else dict(self._graph_reached_all)

    def _set_graph_reached(self, reached_gpu, reached_cpu: float) -> None:
        """Records a kept graph's recall@10 at its widest search, on the CPU and by the GPU's search."""
        self._graph_reached = reached_cpu
        self._graph_reached_all = {"cpu": reached_cpu}
        if reached_gpu:
            self._graph_reached_all["gpu"] = next(iter(reached_gpu.values()))

    def _set_plugins(self, builder: str, search: str) -> None:
        """graph_builder= and graph_search=, checked (siann._graph.check_choices)."""
        from ._graph import check_choices
        check_choices(builder, search, self.metric, self._gpu)
        self._graph_builder, self._graph_search = builder, search

    def _load_plugins(self, builder: str, search: str) -> list[str]:
        """graph_builder= and graph_search= as saved; one that names a plug-in that cannot run here becomes siann's
        own code, so that a file loads on any machine (a search saved as "auto", before 3.0.0: siann's). Returns
        the plan's lines on it."""
        from ._graph import RETIRED, check_choices
        search = "siann" if search == "auto" else search
        lines = []
        for name, value in (("graph_builder", builder), ("graph_search", search)):
            if value in RETIRED:                    # a plug-in siann no longer has: its own code instead
                lines.append(f"{name}={value!r} as saved, but siann {RETIRED[value]} removed the {value} plug-in: "
                             "siann's own code here")
                if name == "graph_builder":
                    builder = "auto"
                else:
                    search = "siann"
                continue
            try:
                check_choices(value if name == "graph_builder" else "auto",
                              value if name == "graph_search" else "siann", self.metric, self._gpu)
            except RuntimeError as e:
                lines.append(f"{str(e).split(', but ')[0]} as saved, but {str(e).split(', but ', 1)[1]}: "
                             "siann's own code here")
                if name == "graph_builder":
                    builder = "auto"
                else:
                    search = "siann"
        self._graph_builder, self._graph_search = builder, search
        return lines

    def _setup(self, x: np.ndarray, metric: str, recall, device: str, gpu: str, kind: str, nlist,
               storage: str, ids=None, clustered=(None, None)) -> bool:
        """The state an index starts from, built or loaded: ``x`` its vectors (normalized for cosine), the
        options it was built with, the GPU backend resolved and checked (refused with ``device="gpu"`` where
        there is no GPU, or the index would not fit on it), nothing searched or changed yet. Returns whether
        searches may use the GPU."""
        self._cpu_choices: dict = {}   # the CPU's choices tune measured (siann._cpu_choices)
        self._lock = threading.RLock()                     # held by changes; searches take a snapshot under it
        self._gpu, self._gpu_arg = _resolve_gpu(gpu), gpu
        if device == "gpu" and self._gpu is None:
            raise RuntimeError("device='gpu', but no GPU is available")
        self.metric = metric
        self._kernel_metric = "ip" if metric == "cosine" else metric      # cosine: inner product on unit vectors
        self._x = x
        self._too_big = self._gpu_too_big()
        if self._too_big and device == "gpu":
            raise RuntimeError(f"device='gpu', but {self._too_big}")
        usable = self._gpu is not None and not self._too_big
        self._device_arg = device
        self._device = device if device != "auto" else ("auto" if usable else "cpu")
        self._layouts: dict[str, object] = {}
        self.recall = recall
        self._ivf = self._nprobe = self._storage = None
        self._routes = {}
        self._cal_q = self._cal_ids = self._cal_given = None
        self._kind_arg, self._nlist_arg, self._storage_arg = kind, nlist, storage
        self._init_changes(len(x), ids, *clustered)
        self._tested_n = 0                                 # the size at the last choice between the IVF and exact
        return usable

    def _init_changes(self, n: int, ids=None, clustered_n=None, clustered_imbalance=None) -> None:
        """No vector added or removed yet: ids are row numbers unless given."""
        self._ids = ids                                    # each row's id; None: the row number
        self._next_id = int(ids.max()) + 1 if ids is not None and len(ids) else n
        self._buf = None                                   # added vectors not yet merged: x, ids, lists
        self._buf_store = None                             # the buffer's arrays, with room to grow (views: _buf)
        self._buf_layouts: dict[str, object] = {}
        self._dead = None                                  # rows removed, masked until compacted
        self._ndead = 0                                    # how many (the mask's sum, kept: it is searched often)
        self._added = self._removed = self._merges = self._reclusters = 0
        self._last_merge = self._last_recluster = None
        self._clustered = (clustered_n, clustered_imbalance)

    def _gpu_too_big(self) -> str | None:
        """Why the index cannot go on the GPU, where its copy there (float32, as exact search holds it) would
        exceed half the GPU's recommended working set; None where it fits or there is no GPU."""
        if self._gpu is None:
            return None
        from ._memory import fits, gb, working_set
        nbytes = self._x.nbytes
        if fits(nbytes, self._gpu):
            return None
        return (f"the index is too large for the GPU: its copy there would take {gb(nbytes)}, more than half the "
                f"{gb(working_set(self._gpu))} the GPU can use")

    def _checked_queries(self, queries) -> np.ndarray:
        cq = _as_matrix(queries, "calibration_queries")
        if cq.shape[1] != self.d or len(cq) == 0:
            raise ValueError(f"calibration_queries must be a non-empty (m, {self.d}) array")
        return cq

    def _empty_line(self) -> str:
        what = "an IVF is built" if self._kind_arg == "ivf" else "the choice between an IVF and exact search is made"
        return (f"empty: added vectors are searched exactly; {what} at the first merge, when "
                f"{BUFFER_MIN:,} have been added")

    def _choose_again(self) -> None:
        """At a merge of an exact index with a recall target: builds the IVF and keeps it if it is faster than
        exact search (as at a build), once the index is no longer empty or has doubled since the last choice."""
        n = len(self._x)
        if (self.recall is None or self._kind_arg == "exact" or n == 0
                or (self._tested_n and n < REGROW * self._tested_n)):
            return
        before = self._tested_n
        nlist = self._nlist_arg if self._nlist_arg and self._nlist_arg <= n else None
        lines = self._build_ivf(self.recall, self._kind_arg, nlist, self._storage_arg, self._gpu is not None,
                                self._cal_given, grown=True)
        self._tested_n = n
        if not before:
            head = (f"grown from empty: at the merge at {n:,} vectors, "
                    + ("an IVF built (kind='ivf' given)" if self._kind_arg == "ivf" else
                       "the choice between an IVF and exact search made"))
        else:
            head = (f"grown: the choice between an IVF and exact search made again at the merge at {n:,} vectors "
                    f"(last made at {before:,})")
        self._build_reasons = (head,) + tuple(lines)

    @_changing
    def calibrate(self, queries: ArrayLike) -> int | None:
        """Calibrates on ``queries`` (m, d), representative queries (up to 1,000 used), kept for every later
        calibration. An IVF recalibrates nprobe for its recall target now, and a graph its search widths and
        early-termination rules (as at the build, ``stop`` as given there), re-measures routing and returns the
        new nprobe; an exact index keeps them for its next choice between an IVF and exact search, and returns
        None."""
        if self.recall is None:
            raise ValueError("calibrate needs an index built with a recall target, such as recall=0.95")
        self._cal_given = self._checked_queries(queries)
        if self._ivf is None:
            self._refresh_plan()
            return None
        from ._ivf import CALIBRATION_K
        dev = "gpu" if self._build_device() != "cpu" else "cpu"
        q, ids, k1, source = self._calibration_sample(self._cal_given)
        self._cal_q, self._cal_ids = q, ids
        self._nprobe, reached, _, _ = self._calibrate(self._ivf, q, ids, k1, self.recall, dev)
        graph_lines = None
        if self._ivf.graph is not None:                 # as a merge does: kept even where it now falls short
            _, graph_lines = self._settle_graph(self._ivf.graph, k1, dev, kept=True)
        routing = self._route()
        line = (f"calibrated: nprobe {self._nprobe} reaches recall@{CALIBRATION_K} {reached:.3f} "
                f"(target {self.recall}) on {source}, given to index.calibrate()")
        lines = []
        for r in self._build_reasons:
            if graph_lines is not None and r.startswith(self._GRAPH_LINES):
                lines += graph_lines                    # the graph's lines, as calibration found them
                graph_lines = []
            else:
                lines.append(line if r.startswith("calibrated: ") else routing if r.startswith("routing ") else r)
        self._build_reasons = tuple(lines)
        self._refresh_plan()
        return self._nprobe

    def _finish_plan(self, reasons: list[str], device: str, gpu: bool) -> None:
        """The plan: the build's reasons, then the device's."""
        metric = self.metric
        if self._too_big:
            reasons.append(f"GPU found, but {self._too_big}: every search on the CPU")
        elif device != "auto":
            reasons.append(f"device={device!r} given")
        elif gpu and not _backends.get(self._gpu).approximate:      # a TPU: exact search alone
            can = self._exact_on_gpu()
            reasons.append("TPU found: " + (
                "approximate searches on the CPU (the TPU runs exact search alone)" if self._ivf is not None else
                f"exact search on the TPU from {self._exact_gpu_from():,} "
                f"{'query' if self._exact_gpu_from() == 1 else 'queries'} per batch" if can and
                self._exact_gpu_from() is not None else
                f"exact search on the CPU (the TPU's kernel is for L2, cosine and inner product, not {self.metric})"
                if not can else "exact search on the CPU"))
        elif gpu and self._ivf is not None:
            reasons.append("GPU found: approximate searches routed as above")
        elif gpu:
            from ._cpu_choices import describe_exact
            measured = "exact_gpu_from" in self._cpu_choices
            reasons.append(f"GPU found: exact search {describe_exact(self._exact_gpu_from())} ("
                           + ("measured by index.tune()" if measured else
                              "siann's default for the metric, measured on an Apple M3 Max with about a million "
                              "vectors; index.tune() measures this machine") + ")")
        else:
            reasons.append("no GPU found: every search on the CPU")
        if self._ivf is None:
            from ._cpu import blas_available
            blas = "Accelerate" if platform.system() == "Darwin" else "OpenBLAS"
            cpu_path = ("siann's Rust kernel" if self._kernel_metric in ("l1", "linf") or not blas_available()
                        else f"siann's Rust code, its products by a BLAS matrix multiply ({blas})")
            reasons.append(f"on the CPU: {cpu_path}")
        if self._gpu is not None:
            reasons.append(f"backend: {_backends.get(self._gpu).label}"
                           + (f" (backend={self._gpu_arg!r} given)" if self._gpu_arg != "auto" else ""))
        if (self._gpu == "torch" and not self._too_big and self._device != "cpu" and self._ivf is not None
                and self._ivf.graph is not None and _backends.get("torch").device() == "cuda"):
            from ._graph import nvidia_plan_line
            reasons.append(nvidia_plan_line(self._ivf.graph.nvidia_kernel))
        if self._gpu is not None and not self._too_big and self._device != "cpu":
            from ._memory import budget, gb, working_set
            ws = working_set(self._gpu)
            reasons.append(f"memory: {gb(self._x.nbytes)} of vectors, copied to the GPU when a search first needs "
                           f"them; each GPU call works within {gb(budget(self._gpu))}"
                           + (f" (the GPU can use {gb(ws)})" if ws else ""))
        routes = {**DEFAULT_ROUTES, **self._routes}
        firsts = {paths[0] for _, paths in routes.get("table") or []}
        if self._ivf is not None and self._ivf.graph is not None and (
                any(p.endswith("graph") for p in firsts) if routes.get("table") else
                routes["cpu_ivf_from"] > 1 or (self._device != "cpu" and routes["graph_from"] < 10 ** 9)):
            reasons.append("neighbors depend on the path: each path (the graph on the CPU or the GPU, the IVF) is "
                           "calibrated to the recall target on its own, and they find different neighbors")
        if metric == "cosine":
            reasons.append("cosine: vectors normalized to unit length and ranked by inner product")
        self.plan = Plan(self.n, self.d, metric, self.kind, self._device, tuple(reasons))

    def _change_lines(self) -> list[str]:
        """The plan's lines on what changed since the index was built or loaded."""
        lines = []
        if self._added or self._removed:
            line = f"changed since built: {self._added:,} added, {self._removed:,} removed"
            if self._buf is not None:
                line += (f"; {len(self._buf['x']):,} in a buffer searched exactly, merged into the "
                         f"{'lists' if self._ivf is not None else 'index'} at {self._buffer_limit():,}")
            if self._dead is not None:
                line += f"; {self._ndead:,} removed rows masked, compacted past {DEAD_MAX}"
            lines.append(line)
        if self._last_merge:
            lines.append(f"merged {self._merges} time(s); at the last, {self._last_merge}")
        if self._last_recluster:
            lines.append(f"re-clustered {self._reclusters} time(s); the last {self._last_recluster}")
        return lines

    def _refresh_plan(self) -> None:
        self._finish_plan(list(self._build_reasons) + self._change_lines(), self._device_arg, self._gpu is not None)

    def _build_ivf(self, recall: float, kind: str, nlist: int | None, storage: str, gpu: bool,
                   calibration_queries=None, grown: bool = False) -> list[str]:
        """Builds the IVF, calibrates nprobe and, with kind "auto", keeps it only if it is faster than exact
        search on the calibration sample. Returns the plan's lines. ``grown``: at a merge, where storage="uint8"
        given for vectors that are not all bytes falls back to float."""
        from ._ivf import CALIBRATION_K, IVF, default_nlist, default_storage
        n = self.n
        ivf_metric = "l2" if self.metric == "cosine" else self.metric      # cosine: L2 on unit vectors
        nlist = int(nlist) if nlist else default_nlist(n)
        if not 1 <= nlist <= n:
            raise ValueError(f"nlist must be between 1 and the number of vectors ({n:,}), not {nlist}")
        st = default_storage(self._x) if storage == "auto" else storage
        if st == "uint8" and default_storage(self._x) != "uint8":
            if not grown:
                raise ValueError("storage='uint8' needs every coordinate to be an integer from 0 to 255")
            st = "float32"
        self._storage = st
        lines = []
        build_device = self._build_device()
        ivf = IVF(self._x, ivf_metric, nlist, "uint8" if st == "uint8" else "float", build_device, gpu=self._gpu)
        ivf.serve_as = (self.metric, self._ids)
        ivf.cpu_choices = self._cpu_choices
        lines.append(f"approximate search: an IVF of {ivf.nlist:,} lists"
                     + (" (about 4 sqrt(n))" if not nlist or nlist == default_nlist(n) else "")
                     + f", built in {ivf.build_seconds:.1f} s (siann's k-means, 10 iterations)")
        lines.append(self._storage_line(st, build_device))
        dev = "gpu" if build_device != "cpu" else "cpu"   # where the IVF is timed
        q, ids, k1, source = self._calibration_sample(calibration_queries)
        nprobe, reached, exact_seconds, ivf_seconds = self._calibrate(ivf, q, ids, k1, recall, dev)
        lines.append(f"calibrated: nprobe {nprobe} reaches recall@{CALIBRATION_K} {reached:.3f} (target {recall}) "
                     f"on {source}")
        sample = f"{len(q):,} calibration queries on the {dev.upper()}"
        lines.append(f"IVF chosen: {ivf_seconds * 1e3:.1f} ms for {sample}, against {exact_seconds * 1e3:.1f} ms "
                     "for exact search" + (f" (kind={kind!r} given)" if kind in ("ivf", "graph") else ""))
        self._ivf, self._nprobe = ivf, nprobe
        self._cal_q, self._cal_ids = q, ids
        sizes = ivf.built.sizes()
        self._clustered = (len(self._x), float(sizes.max() / sizes.mean()))
        lines += self._build_graph(kind, k1, dev)
        lines.append(self._route())
        r = self._routes
        exact_everywhere = (all(paths[0].endswith("exact") for _, paths in r["table"]) if r.get("table") else
                            r.get("exact_from", NEVER) <= 1 and str(r.get("single", "-exact")).endswith("exact"))
        if kind == "auto" and exact_everywhere:
            had_graph = self._ivf.graph is not None
            self._ivf = self._nprobe = None                      # exact search wins at every batch size measured
            self._routes, self._clustered = {}, (None, None)
            lines.append("kept exact search: faster than the IVF" + (" and the graph" if had_graph else "")
                         + " at every batch size measured, with recall 1.0")
        return lines

    def _graph_line(self, g, reached_gpu, reached_cpu: float, built_by: str | None = None) -> str:
        made = built_by or f"built in {g.build_seconds:.1f} s by {g.builder}" + (
            f" (each vector's nearest by the {g.knn_scan} scan)" if g.knn_scan else "")
        if g.extends:
            made += (f", extended by siann at {g.extends} merge{'s' if g.extends > 1 else ''} "
                     f"({g.extend_seconds:.1f} s the last)")
        gpu = ""
        if reached_gpu:
            ruled = self._gpu_stop_words(g)
            gpu = "on the GPU, " + ", ".join(f"{g.search_label(s)} width {g.itopk}{ruled if s == 'siann' else ''} "
                                             f"reaches recall@10 {r:.3f}" for s, r in reached_gpu.items()) + "; "
        rows = ", over float16 copies of the rows" if g.cpu_rows == "float16" and self._storage != "uint8" else ""
        tried = getattr(self, "_stop_tried", None)
        if tried and tried["choice"] == "given":                 # the rules' settings as given: what they reach
            reached_cpu = tried["tried"]["given"]["recall"]
        if g.layers is None:
            what = f"CAGRA ({g.degree} links per vector)"
            start = ("from cuVS's starting nodes (round32(ef) + the degree)" if g.entries == "cuvs"
                     else f"from about {g.entries} entry vectors")
        else:
            layers = len(g.layers["widths"])
            what = f"HNSW ({g.links().shape[1]} links per vector on layer 0, searched by siann)"
            start = (f"from where HNSW's greedy descent of its {layers} upper layer{'s' if layers != 1 else ''} ends"
                     + (" (the GPU's search: layer 0 from spread starting nodes)" if g.siann_gpu else ""))
        line = (f"graph index: {what}, {made}; {gpu}on the CPU{rows}, ef {g.ef} reaches "
                f"{reached_cpu:.3f} (target {self.recall}, on the same sample) {start}")
        return line + self._stop_words(g)

    def _gpu_stop_words(self, g) -> str:
        """The plan's words for the GPU search's early termination, where calibration kept a rule for it."""
        rules = g.kept_rules()
        tried = getattr(self, "_stop_tried_gpu", None)
        if rules is None:
            return ""
        factor, rank_rule = rules
        parts = []
        if factor is not None:
            gamma = float(np.sqrt(factor) - 1 if self._ivf.metric == "l2" else factor - 1)
            parts.append(f"distance-based termination (gamma {gamma:.3f})")
        if rank_rule is not None:
            parts.append(f"rank-based termination (depth {rank_rule[0]}, patience {rank_rule[1]})")
        saved = ""
        if tried and tried.get("kept"):
            saved = f": {1 - tried['tried'][tried['kept']]['work'] / tried['fixed_work']:.0%} fewer distances"
        return f" (a cap; {' and '.join(parts)}, tuned for it{saved})"

    def _stop_words(self, g) -> str:
        """The plan's words for the CPU search's early termination: the rules kept, or what each saved where none was
        kept, or nothing."""
        from ._graph import STOP_GAIN
        tried = getattr(self, "_stop_tried", None)
        names = {"distance": "distance-based termination", "rank": "rank-based termination",
                 "both": "distance- and rank-based termination together"}

        def saved_words(work: float, fixed: float) -> str:
            saved = round(1 - work / fixed, 2)                   # rounded as printed, so that -0.4% reads as none
            return (f"saved {saved:.0%} of the distances" if saved > 0 else "saved none of the distances"
                    if saved == 0 else f"computed {-saved:.0%} more distances")

        t = g.rank_rule
        if g.distance_rule is not None or t is not None:
            parts = []
            if g.distance_rule is not None:
                parts.append(f"once its next candidate is beyond {g.distance_rule:.4f} times the 10th found's score "
                             "(the k-th for k above 10)")
            if t is not None:
                w = t.get("decay")
                change = (f"changed nothing among the {t['depth']} nearest found (the k nearest for k above {t['depth']})"
                          if w is None else f"scored at most {w['epsilon']:g} by decaying rank weights (tau "
                          f"{w['tau']:g}, beta {w['beta']:g})")
                parts.append(f"after {t['patience']} expansion{'s' if t['patience'] != 1 else ''} in a row that {change}")
            rules = " and ".join(n for n, on in (("distance-based termination", g.distance_rule is not None),
                                                 ("rank-based termination", t is not None)) if on)
            words = f", {rules}: stopping a search " + ", or ".join(parts)
            if tried and tried.get("kept"):
                kept = tried["tried"][tried["kept"]]
                given = " as given (stop=)" if tried["choice"] == "given" else ""
                speed = ""
                if tried.get("timed"):
                    speed = f", {tried['timed'][tried['kept']] / tried['timed']['none']:.2f} times its speed on " \
                            "this machine"
                words += f"{given} ({1 - kept['work'] / tried['fixed_work']:.0%} fewer distances than the width " \
                         f"alone{speed}; ef {g.ef} a cap)"
            return words
        if not tried:
            return ""
        timed = tried.get("timed") or {}

        def speed_words(k: str) -> str:
            return f", {timed[k] / timed['none']:.2f} times the width alone's speed" if k in timed else ""
        results = [f"{names[k]} {saved_words(v['work'], tried['fixed_work'])}{speed_words(k)}" if v is not None
                   else f"{names[k]} did not reach the target within ef {tried['cap']}"
                   for k, v in tried["tried"].items()]
        if not results:
            return ""
        if tried["choice"] == "auto":
            gain = tried.get("gain", STOP_GAIN)              # files from before the threshold by rows: 25%
            rule = "kept only where measurably faster on this machine" if timed else f"kept from {gain:.0%} saved"
            return f"; early termination tried, none used ({'; '.join(results)}; {rule})"
        return f"; {names[tried['choice']]} (stop={tried['choice']!r}) not used: {'; '.join(results)}"

    def _calibrate_graph(self, g, k1: int, dev: str):
        """The graph's search widths for the target: on the GPU, by the search that runs there (siann's, or the
        plug-in's that graph_search= names), and on the CPU. Returns their recalls: {search: recall} on the GPU
        (None where it cannot search it), and the CPU's."""
        from ._cpu import GRAPH_ENTRIES
        g.entries = "cuvs" if self._entries == "cuvs" and g.layers is None else GRAPH_ENTRIES
        g.gpu_distance_rule = g.gpu_rank_rule = None           # the GPU's width alone first, as the CPU's
        reached_gpu = None
        if g.on_gpu and self._approx_gpu() and dev == "gpu":
            g.itopk, r, _, _ = self._calibrate(self._ivf, self._cal_q, self._cal_ids, k1, self.recall, "gpu",
                                               graph="gpu")
            reached_gpu = {g.gpu_search: r}
        g.distance_rule = g.rank_rule = None                   # the width alone: a rule kept before (a recalibration, a merge)
        from . import _graph
        gpu_only = not _graph.CALIBRATE_CPU and reached_gpu is not None   # a benchmark timing the GPU alone
        if gpu_only:
            g.ef, reached_cpu = g.itopk, reached_gpu[g.gpu_search]
            self._stop_tried = None
        else:
            g.ef, reached_cpu, _, _ = self._calibrate(self._ivf, self._cal_q, self._cal_ids, k1, self.recall, dev,
                                                      graph="cpu")
        if not gpu_only and reached_cpu >= self.recall:
            if g.layers is None and g.entries != "cuvs":     # HNSW's descent picks each search's one entry
                reached_cpu = self._fewer_entries(g, k1, dev, reached_cpu)
            reached_cpu = self._stopping_rules(g, k1, reached_cpu)
        self._stop_tried_gpu = None
        if reached_gpu is not None and g.rules_on_gpu and reached_gpu[g.gpu_search] >= self.recall:
            reached_gpu = {g.gpu_search: self._gpu_stopping_rules(g, k1, reached_gpu[g.gpu_search])}
        return reached_gpu, reached_cpu

    def _stopping_rules(self, g, k1: int, reached: float) -> float:
        """The CPU search's early-termination rules, calibrated on the calibration sample (STOP_CAP, STOP_GAIN,
        STOP_GAIN_FLOAT, PATIENCE_MAX, RANK_DEPTHS in siann._graph): the width becomes a cap of STOP_CAP times the
        calibrated one, and each rule the ``stop`` choice allows is tuned to the smallest setting that reaches the
        target: the distance-based rule's gamma (bisection; not for the inner product, whose scores are not distances),
        the rank-based rule's patience (bisection over expansions) at each depth of RANK_DEPTHS, shallowest first, each
        within the patience the last found (a deeper depth never needs a longer one), the depth computing fewest
        distances kept, and with stop="both" both together (gamma tuned with rank-based termination at that depth and twice its
        patience). With stop="auto", distance-based termination is tried where there are distances, and rank-based termination only where
        it does not save stop_gain(rows) of the distances (or cannot apply: the inner product); each alone (together
        they never saved more); the option of fewest distances per calibration query is kept where it saves at least
        stop_gain(rows) of them (more where the search reads bytes, whose distances are cheap); a named rule is kept
        wherever it reaches the target. Records what was tried (self._stop_tried) for the plan. Returns the recall reached."""
        from ._graph import STOP_METRICS, stop_gain
        self._stop_tried = None
        choice = self._stop_choice
        if choice == "none":
            return reached
        core = self._ivf.core

        def search(ef: int, factor: float | None, rank_rule: dict | None):
            g.distance_rule, g.rank_rule = factor, rank_rule
            found = g.search_cpu(self._cal_q, k1, ef)            # rows, as calibration counts them
            dists = core("graph").graph_stats(self._cal_q, k1, ef)[3]       # the distances each query computed
            g.distance_rule = g.rank_rule = None
            return found, float(np.mean(dists))

        rows = "bytes" if self._storage == "uint8" else g.cpu_rows
        self._stop_tried = self._tune_rules(search, g.ef, reached, k1, stop_gain(rows),
                                            g.metric in STOP_METRICS or self._ivf.metric in STOP_METRICS)
        if self._tune and self._stop_tried["choice"] == "auto" and any(self._stop_tried["tried"].values()):
            return self._time_stop(g, self._cal_q, k1)
        return self._apply_stop(g)

    def _gpu_stopping_rules(self, g, k1: int, reached: float) -> float:
        """The early-termination rules of siann's search on the GPU (Metal, Triton), tuned there as the CPU's are on the CPU
        (_tune_rules: the same choices, the GPU's own settings, at its own width: GPU_STOP_CAP): the GPU's search
        starts from as many vectors as its width, so the settings that pay can differ from the CPU's. Its work is
        counted as its starting vectors plus its expansions times the degree, which the Metal and the Triton search
        share exactly (each expands as the CPU's does), not the distances each kernel computes (Metal's table of
        computed vectors saves some recomputing, Triton has none): so every GPU keeps the same rules for the same data.
        Records what was tried (self._stop_tried_gpu); returns the recall reached."""
        from . import _graph
        from ._graph import STOP_METRICS, rank_rule_core, stop_gain
        self._stop_tried_gpu = None
        g.gpu_distance_rule = g.gpu_rank_rule = None
        if self._stop_choice == "none" or not g.rules_on_gpu:
            return reached

        def search(ef: int, factor: float | None, rank_rule: dict | None):
            found, work = g.search_work(self._cal_q, k1, ef, (factor, rank_rule_core(rank_rule)))
            return found, float(g.gpu_starts(ef) + work[:, 0].mean() * g.degree)

        tried = self._tune_rules(search, g.itopk, reached, k1, stop_gain("bytes" if self._storage == "uint8" else
                                                                          "float16"),
                                 g.metric in STOP_METRICS or self._ivf.metric in STOP_METRICS, _graph.GPU_STOP_CAP)
        self._stop_tried_gpu = tried
        name = tried["kept"]
        if name is None:
            return reached
        kept = tried["tried"][name]
        gamma = kept["gamma"]
        g.gpu_distance_rule = None if gamma is None else float((1 + gamma) ** 2 if tried["square"] else 1 + gamma)
        g.gpu_rank_rule = kept["rank"]
        g.itopk = tried["cap"]
        return tried["width_recall"] if name == "given" else kept["recall"]

    def _tune_rules(self, search, width: int, reached: float, k1: int, gain: float, distances: bool,
                    cap_scale: float | None = None) -> dict:
        """The tuning behind _stopping_rules, for a search ``search(ef, factor, rank_rule) -> (rows found on the
        calibration sample, mean distances per query)`` calibrated alone to ``width`` (recall ``reached``): the
        width a cap of ``cap_scale`` (STOP_CAP by default) times it, each rule the ``stop`` choice allows tuned and the kept one chosen as
        _stopping_rules says. A setting reaches the target only where the whole calibration sample does and each half
        of it (its even and its odd queries) holds it, or what the width alone reaches there at the cap where that is
        lower, within a half's standard error (`reaches`), so that the target holds on queries calibration did not
        see. Returns what was tried (the form
        self._stop_tried takes)."""
        from ._cpu import without_own
        from ._graph import MAX_EF, PATIENCE_MAX, RANK_DEPTHS, STOP_CAP, rank_rule_of
        from ._ivf import CALIBRATION_K, recall_of
        choice = self._stop_choice
        given = choice if isinstance(choice, dict) else None
        if given is not None:
            choice = "given"
        if choice in ("distance", "both") and not distances:
            choice = "rank"                                 # the inner product: the rank-based rule alone
        q, ids = self._cal_q, self._cal_ids
        exact = self._ivf.core().rows(np.ascontiguousarray(q, dtype=np.float32), int(k1), "cpu-exact")
        truth = exact if ids is None else without_own(np.ascontiguousarray(exact, dtype=np.int64),
                                                      np.ascontiguousarray(ids, dtype=np.int64), CALIBRATION_K)
        larger = self.metric in ("cosine", "ip")
        tscores = self._scores(q, truth)
        kth = tscores.min(axis=1) if larger else tscores.max(axis=1)
        square = self._ivf.metric == "l2"                   # squared L2 scores: the factor is (1 + gamma)^2

        def factor(gamma: float) -> float:
            return float((1 + gamma) ** 2 if square else 1 + gamma)

        def evaluate(ef: int, gamma: float | None, rank_rule: dict | None):
            """Recall on the whole sample, on each half (its even and its odd queries), and the work."""
            found, work = search(ef, None if gamma is None else factor(gamma), rank_rule)
            if ids is not None:
                found = without_own(np.ascontiguousarray(found, dtype=np.int64),
                                    np.ascontiguousarray(ids, dtype=np.int64), CALIBRATION_K)
            sc = self._scores(q, found)
            halves = [recall_of(found[h::2], kth[h::2], sc[h::2], larger) for h in (0, 1)]
            return recall_of(found, kth, sc, larger), halves, work

        def run(ef: int, gamma: float | None, rank_rule: dict | None) -> tuple[float, float]:
            r, _, work = evaluate(ef, gamma, rank_rule)
            return r, work

        floor = []

        def reaches(ef: int, gamma: float | None, rank_rule: dict | None) -> bool:
            """Whether a setting reaches the target on the whole sample and holds it on each half (its even and its
            odd queries): there, the target or what the width alone reaches at the cap, whichever is lower, within
            one standard error of a half's recall (sqrt(t (1 - t) / (n k)): about 0.003 for halves of 500 queries at
            0.95), so that a half's sampling noise alone does not reject a setting. A setting tuned to the edge of
            one sample's estimate lands below the target on other queries (held out, 0.005-0.008 below at 0.95); one
            that holds on both halves holds on queries neither saw, and is never asked to beat the width alone on a
            half."""
            if not floor:
                _, base, _ = evaluate(cap, None, None)
                se = float(np.sqrt(self.recall * (1 - self.recall) / (max(1, len(q) // 2) * CALIBRATION_K)))
                floor.extend(min(self.recall, b) - se for b in base)
            whole, halves, _ = evaluate(ef, gamma, rank_rule)
            return whole >= self.recall and all(h >= f for h, f in zip(halves, floor, strict=True))

        def steps(depth: int, patience: int) -> dict:
            return {"depth": int(depth), "patience": int(patience), "decay": None}

        _, fixed_work = run(width, None, None)
        cap = min(MAX_EF, max(width, int(np.ceil((STOP_CAP if cap_scale is None else cap_scale) * width))))
        def tune_gamma(rank_rule: dict | None):
            lo, hi = 0.0, 1.0
            if not reaches(cap, hi, rank_rule):
                return None
            for _ in range(16):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if reaches(cap, mid, rank_rule) else (mid, hi)
            r, w = run(cap, hi, rank_rule)
            return {"gamma": hi, "rank": rank_rule, "recall": r, "work": w}

        def tune_patience(depth: int, hi: int | None = None):
            """The smallest patience reaching the target at ``depth`` by bisection, within ``hi`` where it is known to
            reach it (a shallower depth's: a deeper depth counts at least as many expansions as progress, so its
            searches stop no sooner, and that patience reaches the target too), else within PATIENCE_MAX."""
            lo = 1
            if hi is None:
                hi = PATIENCE_MAX
                if not reaches(cap, None, steps(depth, hi)):
                    return None
            while lo < hi:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if reaches(cap, None, steps(depth, mid)) else (mid + 1, hi)
            r, w = run(cap, None, steps(depth, hi))
            return {"gamma": None, "rank": steps(depth, hi), "recall": r, "work": w}

        def tune_rank_rule():
            found, hi = [], None
            for d in sorted(RANK_DEPTHS):           # shallow first: each depth's bisection within the last's
                t = tune_patience(d, hi)
                if t is not None:
                    found.append(t)
                    hi = t["rank"]["patience"]
            return min(found, key=lambda t: t["work"]) if found else None

        tried = {}
        if given is not None:                       # the settings as given, kept whatever they reach
            rank_rule = rank_rule_of(given)
            r, w = run(cap, given.get("gamma"), rank_rule)
            tried["given"] = {"gamma": given.get("gamma"), "rank": rank_rule, "recall": r, "work": w}
        if distances and choice in ("auto", "distance", "both"):
            tried["distance"] = tune_gamma(None)
        # "auto" tries rank-based termination only where distance-based termination does not pay (or cannot apply): it never did better
        # where distance-based termination paid, and tuning it there only costs calibration time
        abs_pays = tried.get("distance") is not None and tried["distance"]["work"] <= (1 - gain) * fixed_work
        if choice in ("rank", "both") or (choice == "auto" and not abs_pays):
            tried["rank"] = tune_rank_rule()
        if distances and choice == "both" and tried.get("rank"):    # named only: together never paid more
            t = tried["rank"]["rank"]
            tried["both"] = tune_gamma(steps(t["depth"], min(PATIENCE_MAX, 2 * t["patience"])))
        reaching = {k: v for k, v in tried.items() if v is not None}
        if choice == "auto":
            name = min(reaching, key=lambda k: reaching[k]["work"]) if reaching else None
            if name is not None and reaching[name]["work"] > (1 - gain) * fixed_work:
                name = None
        else:
            name = choice if choice in reaching else None
        tried = {k: None if v is None else {"gamma": v["gamma"], "rank": v["rank"],
                                            "recall": float(v["recall"]), "work": float(v["work"])}
                 for k, v in tried.items()}                                 # plain numbers: saved as JSON
        return {"choice": choice, "width": int(width), "width_recall": float(reached), "cap": int(cap),
                "square": bool(square), "fixed_work": float(fixed_work), "tried": tried, "kept": name, "gain": gain}

    def _apply_stop(self, g) -> float:
        """Sets the graph's CPU search to the option self._stop_tried keeps (the width alone where it keeps none);
        returns its recall on the calibration sample. With settings given (stop={...}), the width's recall, for
        the target's checks: the plan states what the settings reach."""
        tried = self._stop_tried
        name = tried["kept"]
        if name is None:
            g.distance_rule = g.rank_rule = None
            g.ef = tried["width"]
            return tried["width_recall"]
        kept = tried["tried"][name]
        gamma = kept["gamma"]
        g.distance_rule = None if gamma is None else float((1 + gamma) ** 2 if tried["square"] else 1 + gamma)
        g.rank_rule = kept["rank"]
        g.ef = tried["cap"]
        return tried["width_recall"] if name == "given" else kept["recall"]

    def _time_stop(self, g, q: np.ndarray, k1: int) -> float:
        """With tune: each option calibration tuned that reaches the target (stop="auto" only), and the width alone,
        timed on this machine on the queries ``q`` (interleaved, STOP_ROUNDS rounds, the whole batch each); a rule
        kept only where it is measurably faster than the width alone (siann._timing.fastest), the fastest such.
        Their bookkeeping costs time, and how much differs by machine and dimension, so the count of distances
        saved (STOP_GAIN) is only the default's guess. Records the rates (queries per second) in
        self._stop_tried["timed"]; returns the kept option's recall on the calibration sample."""
        from ._graph import STOP_ROUNDS, STOP_SECONDS
        from ._timing import block, fastest, interleaved
        tried = self._stop_tried
        names = ["none", *(k for k, v in tried["tried"].items() if v is not None)]
        q = np.ascontiguousarray(q, dtype=np.float32)

        def set_option(name: str):
            tried["kept"] = None if name == "none" else name
            self._apply_stop(g)

        def run(name: str, r: int):
            set_option(name)
            return block(lambda i: g.search_cpu(q, k1), len(q), 1, STOP_SECONDS, 100)

        try:
            timed = interleaved([names], run, STOP_ROUNDS, warm=lambda name: (set_option(name), g.search_cpu(q, k1)))
            best = fastest(timed, "none")
        except BaseException:
            set_option("none")
            raise
        tried["timed"] = {n: t.rate for n, t in timed.items()}
        tried["kept"] = None if best == "none" else best
        return self._apply_stop(g)

    def _retime_stop(self, q: np.ndarray | None) -> None:
        """tune() on a built graph index with stop="auto": its early-termination options timed again on this
        machine (_time_stop), on ``q`` or the calibration sample, and the plan's graph line restated."""
        import re
        g = self._ivf.graph if self._ivf is not None else None
        tried = getattr(self, "_stop_tried", None)
        if g is None or not tried or tried["choice"] != "auto" or not any(tried["tried"].values()):
            return
        old = self._stop_words(g)
        from ._ivf import CALIBRATION_K
        reached = self._time_stop(g, self._cal_q if q is None else q, CALIBRATION_K)
        new = self._stop_words(g)

        def restated(line: str) -> str:
            if not line.startswith("graph index: ") or not line.endswith(old):
                return line
            line = line[:len(line) - len(old)] if old else line
            line = re.sub(r"ef \d+ reaches \d\.\d{3} \(target", f"ef {g.ef} reaches {reached:.3f} (target", line)
            return line + new
        self._build_reasons = tuple(restated(r) for r in self._build_reasons)

    def _fewer_entries(self, g, k1: int, dev: str, reached: float) -> float:
        """The CPU search calibrated again from fewer entry vectors (GRAPH_FEW_ENTRIES), kept where it reaches the
        target with at least FEW_ENTRIES_GAIN fewer distances per calibration query than from the default number
        (a graph of separate clusters keeps them: from fewer, most clusters have none). Returns the recall reached."""
        from ._cpu import GRAPH_ENTRIES, GRAPH_FEW_ENTRIES
        from ._graph import FEW_ENTRIES_GAIN

        def work(ef: int) -> float:
            return float(np.mean(self._ivf.core("graph").graph_stats(self._cal_q, k1, ef)[3]))
        many_ef, many_work = g.ef, work(g.ef)
        g.entries = GRAPH_FEW_ENTRIES
        few_ef, few_reached, _, _ = self._calibrate(self._ivf, self._cal_q, self._cal_ids, k1, self.recall, dev,
                                                    graph="cpu")
        if few_reached >= self.recall and work(few_ef) <= (1 - FEW_ENTRIES_GAIN) * many_work:
            g.ef = few_ef
            return few_reached
        g.entries, g.ef = GRAPH_ENTRIES, many_ef
        return reached

    def _build_graph(self, kind: str, k1: int, dev: str) -> list[str]:
        """With kind "auto" or "graph": a CAGRA graph alongside the IVF's lists, its search width calibrated to the
        target on the calibration sample, for the batch sizes routing finds it faster. Returns the plan's lines."""
        from ._graph import Graph, why_not
        if kind not in ("auto", "graph"):
            return []
        on_gpu = self._gpu if self._approx_gpu() else None
        reason = why_not(self._ivf.metric)
        if reason:
            if kind == "graph":
                raise RuntimeError(f"kind='graph', but {reason.removeprefix('no graph index: ')}")
            return [reason] if self._ivf.metric in ("l2", "ip") else []
        imported, self._imported = getattr(self, "_imported", None), None     # from_cagra's links, used once
        g = Graph(self._x, self._ivf.metric, self._storage, ivf=self._ivf, gpu=on_gpu, rows=self._graph_rows(),
                  builder=self._graph_builder, searcher=self._graph_search, knn_scan=self._scan_arg(),
                  links=None if imported is None else imported["links"], degree=self._graph_degree)
        if imported is not None:
            g.builder, g.build_seconds = imported["builder"], imported["seconds"]
            g.layers = imported.get("layers")
        g.cpu_rows = _graph_rows_choice(self._x, self._storage)
        self._ivf.graph = g
        keep_short = kind == "graph" and not self._require_recall     # kept at its widest search if it falls short
        reached_cpu, lines = self._settle_graph(g, k1, dev, None if imported is None else imported["made"],
                                                kept=keep_short)
        if reached_cpu < self.recall and not keep_short:
            self._ivf.graph = None
            if kind == "graph":
                raise RuntimeError(f"kind='graph', but the graph's widest search reached recall {reached_cpu:.3f}, "
                                   f"below the target {self.recall}")
            return [f"no graph index: its widest search reached recall@10 {reached_cpu:.3f}, below the target"]
        return lines

    # The plan's lines on the graph, which _settle_graph writes: replaced together when a merge recalibrates it.
    _GRAPH_LINES = ("graph index: CAGRA", "graph index: HNSW", "a graph index kept below the target", "the graph's GPU search left out",
                   "the graph's GPU search width calibrated here")

    def _settle_graph(self, g, k1: int, dev: str, made: str | None = None, kept: bool = False):
        """The graph's searches made ready, at its build and at every merge alike: their widths calibrated to the
        target (_calibrate_graph), the GPU searches short of it left out (_leave_out_short), and with ``kept`` (a
        graph whose CPU search falls short, kept all the same) its recalls recorded (graph_recall), else
        cleared. Returns the CPU search's recall and the plan's lines on the graph."""
        reached_gpu, reached_cpu = self._calibrate_graph(g, k1, dev)
        kept = kept and reached_cpu < self.recall
        short = self._leave_out_short(g, reached_gpu)
        usable = {s: r for s, r in (reached_gpu or {}).items() if s not in g.short}
        lines = [self._graph_line(g, usable, reached_cpu, made), *short]
        if kept:
            self._set_graph_reached(reached_gpu, reached_cpu)
            lines.insert(0, self._kept_line(reached_cpu))
        else:
            self._graph_reached = self._graph_reached_all = None
        return reached_cpu, lines

    @staticmethod
    def _kept_line(reached_cpu: float) -> str:
        return (f"a graph index kept below the target (require_recall=False): its widest CPU search reached "
                f"recall@10 {reached_cpu:.3f}")

    def _leave_out_short(self, g, reached_gpu) -> list[str]:
        """Leaves out the graph's GPU search where its widest search (MAX_ITOPK) fell short of the target, keeping
        the CPU's; returns the plan's lines on it."""
        short = {s: r for s, r in (reached_gpu or {}).items() if r < self.recall}
        if not short:
            return []
        labels = {s: g.search_label(s) for s in short}
        g.short |= set(short)
        if not g.on_gpu:
            g.itopk = None
        return [f"the graph's GPU search left out ({labels[s]}): its widest search reached recall@10 {r:.3f}, "
                f"below the target" for s, r in short.items()]

    def _gpu_usable(self) -> bool:
        """Whether searches may run on the GPU: there is one, the index fits it and device="cpu" was not given."""
        return self._gpu is not None and not self._too_big and self._device != "cpu"

    def _approx_gpu(self) -> bool:
        """Whether approximate searches and builds (the IVF's lists, graphs) may run on the GPU: it is usable, and
        not a TPU, which runs exact search alone (siann.tpu)."""
        return self._gpu_usable() and _backends.get(self._gpu).approximate

    def _exact_on_gpu(self, k: int = 10) -> bool:
        """Whether exact search for k neighbors can run on this GPU (a TPU: L2, cosine and inner product, k up to
        128)."""
        return self._gpu is not None and _backends.get(self._gpu).exact_supports(self._kernel_metric, k)

    def _graph_rows(self):
        """Where the graph's Triton search finds the rows on the GPU: exact search's copy (made on first use)."""
        if self._gpu != "torch":
            return None
        x, layouts, metric = self._x, self._layouts, self._kernel_metric
        return lambda: _gpu_layout(x, layouts, metric, "torch")["x"]

    def _build_device(self) -> str:
        """Where building runs (k-means, list assignment): "mlx", "torch" or "cpu"."""
        if self._gpu is None or self._device == "cpu" or not _backends.get(self._gpu).approximate:
            return "cpu"
        return "torch" if self._gpu == "torch" else "mlx"

    @staticmethod
    def _storage_line(st: str, build_device: str) -> str:
        if st == "uint8":
            return "lists stored as bytes (every coordinate an integer 0-255: lossless)"
        return ("lists stored as float16 on the GPU (recall moves by at most about 0.001) and float32 on the CPU"
                if build_device != "cpu" else "lists stored as float32")

    def _calibration_sample(self, calibration_queries=None):
        """The calibration sample: up to 1,000 of the given queries, or of the index's own vectors (each one's
        own match then left out). Returns (queries, their ids or None, k to search, the plan's words)."""
        from ._ivf import CALIBRATION_K, CALIBRATION_SAMPLE
        rng = np.random.default_rng(0)
        n = len(self._x)
        if calibration_queries is not None:
            cq = self._checked_queries(calibration_queries)
            cq = cq[np.sort(rng.choice(len(cq), size=min(len(cq), CALIBRATION_SAMPLE), replace=False))]
            q = _normalized(cq, "calibration_queries") if self.metric == "cosine" else cq
            return q, None, min(CALIBRATION_K, n), f"{len(q):,} of the given calibration queries"
        ids = np.sort(rng.choice(n, size=min(n, CALIBRATION_SAMPLE), replace=False))
        source = (f"{len(ids):,} of its own vectors (the target holds for queries like them; pass "
                  "calibration_queries= for others)")
        return self._x[ids], ids, min(CALIBRATION_K + 1, n), source

    def _calibrate(self, ivf, q: np.ndarray, ids, k1: int, recall: float, dev: str, graph: str | None = None):
        """nprobe for the target on the sample, its recall, and exact search's and the IVF's time on it; with
        ``graph`` ("gpu" or "cpu"), the graph's search width on that device instead of nprobe."""
        from ._graph import MAX_EF, MAX_ITOPK
        from ._ivf import CALIBRATION_K, calibrate
        if dev == "gpu":
            exact_search = self._search_gpu
        else:          # the core of the IVF being calibrated, which may not be the index's yet: _core() would make
            def exact_search(q, k):                       # a second one over the same vectors, kept for nothing
                return ivf.core().rows(np.ascontiguousarray(q, dtype=np.float32), int(k), "cpu-exact")
        exact = exact_search(q, k1)                                       # the truth, and a warm-up
        t = time.perf_counter()
        exact_search(q, k1)
        exact_seconds = time.perf_counter() - t
        if ids is not None:                                               # leave the vector itself out
            from ._cpu import without_own
            truth = without_own(np.ascontiguousarray(exact, dtype=np.int64), np.ascontiguousarray(ids, dtype=np.int64),
                                CALIBRATION_K)
        else:
            truth = exact
        larger = self.metric in ("cosine", "ip")
        tscores = self._scores(q, truth)
        kth = tscores.min(axis=1) if larger else tscores.max(axis=1)
        if graph == "gpu":
            def search(p):
                return ivf.graph.search(q, k1, max(p, k1))
            bound = MAX_ITOPK
        elif graph == "cpu":
            def search(p):
                return ivf.graph.search_cpu(q, k1, max(p, k1))
            bound = MAX_EF
        else:
            path = "gpu-list" if dev == "gpu" else "cpu-list"

            def search(p):
                return ivf.search(q, k1, p, path)
            bound = ivf.nlist
        value, reached = calibrate(search, lambda f: self._scores(q, f), kth, ids, recall, bound, larger)
        if graph:
            value = max(value, k1)
        search(value)                                                     # warm the path before timing it
        t = time.perf_counter()
        search(value)
        return value, reached, exact_seconds, time.perf_counter() - t

    def _route(self, queries: np.ndarray | None = None) -> str:
        """Sets the IVF's routes: by siann's defaults, or (tuned) measured on ``queries`` or the
        calibration sample; returns the plan's line."""
        from ._ivf import ROUTE_BATCHES, describe_routes, measure_routes
        on_gpu = self._gpu is not None and self._device != "cpu" and _backends.get(self._gpu).approximate
        if not self._tune:
            self._cpu_choices.clear()
            return self._default_routes(on_gpu)
        cpu_line = self._measure_cpu_choices(queries if queries is not None else self._cal_q)
        # the calibration queries (or those given to tune), topped up with distinct base vectors to the largest
        # batch timed
        given = queries is not None
        q, n = (queries if given else self._cal_q), self.n
        want = min(n, max(ROUTE_BATCHES))
        rng = np.random.default_rng(1)
        extra = self._x[np.sort(rng.choice(n, size=max(0, want - len(q)), replace=False))]
        t = time.perf_counter()
        # on PyTorch, two rounds, each path's best rate kept: its GPU was measured slow in the first round of some
        # builds, and a transient slowdown can only understate a path
        exact = None
        if self._kind_arg == "auto":                        # exact search as one more route, per batch size
            from ._ivf import CALIBRATION_K
            exact = {"cpu-exact": lambda qq: self._core().search(qq, CALIBRATION_K, "cpu-exact", None)}
            if on_gpu and not self._too_big:            # finished as Index.search finishes it (below)
                exact["gpu-exact"] = lambda qq: self._core().finish(
                    np.ascontiguousarray(qq, dtype=np.float32),
                    np.ascontiguousarray(self._search_gpu(qq, CALIBRATION_K), dtype=np.int64), CALIBRATION_K)
        # timed on the given calibration queries alone where there are some (measure_routes' real): base vectors
        # as queries can rank the paths otherwise
        from ._ivf import CALIBRATION_K

        def finish(qq, rows):                               # a GPU path's search finished as Index.search does
            return self._core().finish(np.ascontiguousarray(qq, dtype=np.float32),
                                       np.ascontiguousarray(rows, dtype=np.int64), CALIBRATION_K)
        start = [(b, paths) for b, paths in self._default_table(on_gpu)["table"]]
        self._routes, _ = measure_routes(self._ivf, np.concatenate([q, extra])[:want], self._nprobe, on_gpu,
                                         rounds=2 if self._gpu == "torch" else 1, exact=exact,
                                         real=len(q) if given or self._cal_ids is None else None, finish=finish,
                                         start=start)
        self._graph_only_routes()
        freed = self._release_unrouted()
        return (f"routing measured in {time.perf_counter() - t:.1f} s: {describe_routes(self._routes, on_gpu)}"
                + self._freed_words(freed) + f"; {cpu_line}")

    def _cpu_choice_words(self) -> str:
        """The CPU's choices tune measured, in the plan's words."""
        from ._cpu_choices import NEVER
        words = []
        if "split" in self._cpu_choices:
            t, p = self._cpu_choices["split"]
            words.append(f"a single query split over {t} threads in {p} pieces")
        if "blas_from" in self._cpu_choices:
            b = self._cpu_choices["blas_from"]
            words.append("exact search through the BLAS " + ("never" if b >= NEVER else f"from {b:,} queries"))
        if "exact_gpu_from" in self._cpu_choices:
            from ._cpu_choices import describe_exact
            words.append(f"exact search {describe_exact(self._cpu_choices['exact_gpu_from'])}")
        return "; ".join(words)

    def _measure_cpu_choices(self, q: np.ndarray | None) -> str:
        """Times the CPU's choices on this machine (siann._cpu_choices: a split single query's threads and
        pieces, where there is an IVF; the batch size exact search goes through the BLAS from, where one is linked
        and the metric uses it) on ``q``, or base vectors where there are fewer than 64; returns the plan's
        words."""
        from ._cpu import blas_available, cpu_defaults
        from ._cpu_choices import measure_blas_from, measure_split
        from ._ivf import CALIBRATION_K
        t = time.perf_counter()
        if q is None or len(q) < 64:
            rng = np.random.default_rng(2)
            q = self._x[np.sort(rng.choice(self.n, size=min(self.n, 64), replace=False))]
        q = np.ascontiguousarray(q, dtype=np.float32)
        k = min(CALIBRATION_K, self.n)
        self._cpu_choices.clear()
        threads, pieces, blas_from = cpu_defaults()
        if self._ivf is not None:
            (threads, pieces), _ = measure_split(self._ivf.core("ivf"), q, k, self._nprobe)
            self._cpu_choices["split"] = [threads, pieces]
        blas = blas_available() and self.metric in ("l2", "ip", "cosine")
        if blas:
            blas_from, _ = measure_blas_from(self._core(), q, k)
            self._cpu_choices["blas_from"] = int(blas_from)
        if self._ivf is None and self._gpu_usable() and self._device == "auto" and self._exact_on_gpu():
            from ._cpu_choices import EXACT_BATCHES, measure_exact_gpu_from
            from ._ivf import clear_gpu_cache
            want = max(EXACT_BATCHES)
            if len(q) < want:                        # topped up with base vectors to the largest batch timed
                rng = np.random.default_rng(3)
                q = np.concatenate([q, self._x[rng.choice(self.n, size=min(self.n, want - len(q)), replace=False)]])
            self._cpu_choices["exact_gpu_from"] = measure_exact_gpu_from(
                lambda qq, kk, dev: self.search(qq, kk, device=dev), self.metric, q, k,
                lambda: clear_gpu_cache(self._gpu))
        words = self._cpu_choice_words()
        return f"the CPU measured in {time.perf_counter() - t:.1f} s: {words}" if words else \
            "the CPU: nothing to measure"

    def _scan_arg(self) -> str:
        """The scan for the graph build: as named, or under "auto" siann's default, timed when tuning."""
        return "timed" if self._knn_scan == "auto" and self._tune else self._knn_scan

    def _freed_words(self, freed: list[str]) -> str:
        return (f"; freed the GPU copies no batch size routes to ({', '.join(freed)}), made again if a search "
                "asks for them" if freed else "")

    def _default_routes(self, on_gpu: bool) -> str:
        """Sets the IVF's routes by siann's defaults (siann::routes::default_routes: no timing); returns the plan's
        line."""
        from ._ivf import describe_routes
        self._routes = self._default_table(on_gpu)
        self._graph_only_routes()
        freed = self._release_unrouted()
        return (f"routing: siann's defaults, not measured (index.tune() measures them on this machine): "
                f"{describe_routes(self._routes, on_gpu)}" + self._freed_words(freed))

    def _default_table(self, on_gpu: bool) -> dict:
        """siann's default routes for this index on this machine (siann::routes::default_routes: no timing)."""
        from ._cpu import default_routes
        from ._ivf import ROUTE_BATCHES
        g, gpu = self._ivf.graph, self._gpu if on_gpu and not self._too_big else None
        gpu_list = gpu is not None and hasattr(self._ivf.gpu(), "search_list_major")
        return json.loads(default_routes(
            gpu, g is not None, bool(gpu and g is not None and g.on_gpu), gpu_list, self.d,
            int(g.ef) if g is not None and g.ef else None, self._ivf.metric in ("l2", "ip"), list(ROUTE_BATCHES)))

    def _graph_only_routes(self) -> None:
        """kind="graph": every batch through the graph, on either device; the table keeps the graph's paths. Where
        the GPU cannot search the graph (no GPU, or its search left out below the target), every batch goes to the
        graph on the CPU, not to the GPU's IVF."""
        if self._kind_arg != "graph" or self._ivf.graph is None:
            return
        from ._cpu import NEVER
        self._routes["cpu_ivf_from"] = NEVER
        for key in ("single", "exact_from"):
            self._routes.pop(key, None)
        if self._ivf.graph.on_gpu and self._approx_gpu():
            self._routes["graph_from"] = 1
            table = [[b, [p for p in paths if p.endswith("graph")]] for b, paths in self._routes.get("table") or []]
            self._routes["table"] = [entry for entry in table if entry[1]]
            if not self._routes["table"]:
                self._routes.pop("table")
        else:
            self._routes.update(cpu_below=NEVER, graph_from=NEVER, table=[[1, ["cpu-graph"]]])

    def tune(self, queries: ArrayLike | None = None) -> None:
        """Measures how to search on this machine, on ``queries`` if given (representative ones; up to 1,000
        used), else the calibration sample: the CPU's choices (the threads and pieces a single query split over
        threads takes, and the batch size from which exact search goes through the BLAS; siann's defaults suit
        the machines they were measured on, an M3 Max and 4 Linux ARM CPUs), then routing, every path timed at
        batch sizes from 1 to 4,096, each batch size routed to the fastest. With a graph and ``stop="auto"``, the
        early-termination rules calibration tuned are timed against the width alone, and one kept only where it is
        measurably faster (see ``stop``). On an NVIDIA GPU with CuPy, siann's CUDA graph search is timed against its
        Triton search (the default) and kept only where it is measurably faster: the same neighbors. An exact index measures the BLAS's
        batch size and, with a GPU, the batch size from which its searches run there. The index stays
        tuned: growth and ``calibrate`` measure again, and a saved index keeps what was measured, on any machine
        it is loaded on (tune there to measure that machine). Calibration (the search widths for the recall
        target) is unchanged."""
        if self._ivf is None:                  # exact search: the CPU's kernel or the BLAS, the CPU or the GPU
            q = None if queries is None else self._checked_queries(queries)[:1000]
            self._tune = True
            line = self._measure_cpu_choices(q)
            self._build_reasons = tuple(r for r in self._build_reasons if not r.startswith("the CPU"))
            self._build_reasons += (line,)
            self._refresh_plan()
            return
        q = None if queries is None else self._calibration_sample(self._checked_queries(queries))[0]
        self._tune = True
        self._retime_stop(q)
        self._tune_nvidia_kernel(q)
        routing = self._route(q)
        self._build_reasons = tuple(routing if r.startswith("routing") else r for r in self._build_reasons)
        self._refresh_plan()

    def _tune_nvidia_kernel(self, q: np.ndarray | None) -> None:
        """With tune, a graph index on an NVIDIA GPU with CuPy installed: siann's CUDA and Triton graph searches timed on
        this machine at the GPU's calibrated width, with the rules calibration kept, on the queries ``q`` (interleaved,
        STOP_ROUNDS rounds, the whole batch each); the CUDA search kept (graph.nvidia_kernel) only where it is measurably
        faster (siann._timing.fastest), the Triton search otherwise. Both return the same neighbors. Nothing is timed
        where the CUDA search cannot run (no CuPy, not CUDA, a width too wide for its shared memory)."""
        g = None if self._ivf is None else self._ivf.graph
        if g is None or g.itopk is None or not self._approx_gpu() or self._gpu != "torch":
            return
        from . import _backends, cuda_graph
        from ._graph import STOP_ROUNDS, STOP_SECONDS, _cupy
        if _backends.get("torch").device() != "cuda" or not _cupy() or not cuda_graph.fits(g.itopk, self.d):
            g.nvidia_kernel = None
            return
        from ._ivf import CALIBRATION_K
        from ._timing import block, fastest, interleaved
        q = self._cal_q if q is None else q
        q = np.ascontiguousarray(q, dtype=np.float32)
        kernels = {"triton": None, "cuda": "cuda"}

        def run(name: str, r: int):
            g.nvidia_kernel = kernels[name]
            return block(lambda i: g.search(q, CALIBRATION_K), len(q), 1, STOP_SECONDS, 100)

        def warm(name: str):
            g.nvidia_kernel = kernels[name]
            g.search(q, CALIBRATION_K)                     # compiles the kernel: not timed
        try:
            timed = interleaved([list(kernels)], run, STOP_ROUNDS, warm=warm)
        finally:
            g.nvidia_kernel = None
        g.nvidia_kernel = kernels[fastest(timed, "triton")]

    def _release_unrouted(self) -> list[str]:
        """Frees the GPU copies of the vectors that no batch size routes a search to: routing made and timed every
        path, and a large index's copies on the GPU are gigabytes each (DBpedia's exact-search copy: 5.7 GB).
        Each is made again, on first use, if a search asks for its path (device= or path=). Returns what was
        freed, in the plan's words."""
        if self._ivf is None or self._gpu is None:
            return []
        used = {self._ivf_path(1 << i, None) for i in range(21)}       # every batch size, 1 to a million
        graph = self._ivf.graph
        freed = []
        # siann's graph search on PyTorch reads exact search's copy of the rows (_graph_rows)
        rows_shared = self._gpu == "torch" and graph is not None and "gpu-graph" in used
        if "gpu-exact" not in used and not rows_shared and self._layouts.pop("gpu", None) is not None:
            freed.append("exact search's")
        if not used & {"gpu-query", "gpu-list"} and self._ivf._gpu is not None:
            self._ivf._gpu = None
            freed.append("the IVF's lists")
        if graph is not None and "gpu-graph" not in used and graph._dev is not None:
            graph._dev = None
            freed.append("the graph's rows")
        if freed:
            from ._ivf import clear_gpu_cache
            clear_gpu_cache(self._gpu)                   # else MLX's cache keeps the freed buffers, up to its cap
        return freed

    @_changing
    def to_hnsw(self, path: str | os.PathLike[str], *, dtype: str = "float32") -> dict:
        """Writes the index's graph to ``path`` as a FAISS file (``faiss.read_index`` reads it; siann's
        ``Index.from_hnsw`` too): a graph siann built or imported from a CAGRA file as FAISS's ``IndexHNSWCagra``
        (FAISS 1.9 on; layer 0 alone, ``base_level_only``, M half the graph's degree), a graph imported from FAISS's
        HNSW with its upper layers as an ``IndexHNSWFlat``; the vectors as float32 rows (``dtype`` below) in the index's order; by L2,
        inner product (cosine as inner product over the normalized vectors, the original norms not kept), L1 or
        L-infinity; FAISS's
        ``efSearch`` siann's calibrated width; inside an ``IndexIDMap`` where the index has ids. Added or removed
        vectors are merged first. The search settings beyond the width (the early-termination rules, the routes) do not
        travel: FAISS has none. ``dtype`` "float16" writes an ``IndexHNSWCagra`` at Float16 (FAISS 1.12 on; the
        vectors rounded; HNSW's upper layers kept). Returns what was written: {"format", "metric",
        "ef_search", "ids", "vectors", "path"}.
        """
        from ._convert import narrowed
        from ._faiss import hnsw_bytes
        if self._ivf is None or self._ivf.graph is None:
            raise ValueError("to_hnsw writes a graph index's graph, and this index has none")
        with self._lock:
            if self._buf is not None or self._dead is not None:
                self._merge("an export to FAISS's format")
                self._refresh_plan()
            g, x, ids = self._ivf.graph, np.asarray(self._x, dtype=np.float32), self._ids
        tried = getattr(self, "_stop_tried", None)
        width = int(tried["width"] if tried else g.ef)
        if g.layers is not None:
            entry = int(g.layers["entry"])
        else:                                         # siann's first start: the vector nearest the mean
            entry = int(np.argmin(((x - x.mean(axis=0)) ** 2).sum(axis=1)))
        metric = "ip" if self.metric == "cosine" else self.metric
        _, written = narrowed(x, dtype, "faiss")
        data = hnsw_bytes(x, metric, g.links(), g.layers, width, entry,
                          None if ids is None else np.asarray(ids, dtype=np.int64), dtype=dtype)
        with open(path, "wb") as f:
            f.write(data)
        return {"format": "IndexHNSWFlat" if g.layers is not None and dtype == "float32" else "IndexHNSWCagra",
                "metric": metric,
                "ef_search": width, "ids": ids is not None, "vectors": written + (
                    " (normalized: cosine as inner product)" if self.metric == "cosine" else ""), "path": str(path)}

    def to_cagra(self, path: str | os.PathLike[str], *, version: int = 6, dtype: str = "float32") -> dict:
        """Writes the index's graph to ``path`` as a cuVS CAGRA file (``cuvs.neighbors.cagra.load`` reads it;
        siann's ``Index.from_cagra`` too), of cuVS's format ``version``: 6 (cuVS 26.08 to 26.12), 5 (25.12 to 26.06)
        or 4 (25.08 to 25.10), each cuVS reading its own alone. The graph as it is (any degree; an empty slot as the
        all-ones id cuVS's search skips; an HNSW graph's upper layers left out, CAGRA having none), the vectors as
        float32 rows (``dtype`` below) in the index's order, by L2, inner product or cosine (over the normalized vectors, the original
        norms not kept). The index's ids, where it has them, as cuVS's source indices (formats 5 and 6, ids from 0 to
        2^32 - 2), which cuVS's searches return; otherwise beside the file (``path`` + ".ids.npy"). Added or removed
        vectors are merged first. The search settings (the calibrated widths, the early-termination rules, the routes)
        do not travel: cuVS's file holds none. ``dtype`` writes the vectors as cuVS's "float16" (rounded), or "int8"
        or "uint8" where every coordinate is an integer in range (exactly; siann does not quantize). Returns what was
        written: {"version", "metric", "degree", "vectors", "ids", "upper_layers", "path"}."""
        from ._convert import narrowed
        from ._cuvs import VERSIONS, write_cagra
        if self._ivf is None or self._ivf.graph is None:
            raise ValueError("to_cagra writes a graph index's graph, and this index has none")
        if self.metric not in ("l2", "ip", "cosine"):
            raise ValueError(f"cuVS's CAGRA files take L2, inner product and cosine, not {self.metric}")
        if version not in VERSIONS:
            raise ValueError(f"version must be one of {', '.join(map(str, VERSIONS))} (cuVS's formats), not {version!r}")
        with self._lock:
            if self._buf is not None or self._dead is not None:
                self._merge("an export to cuVS's format")
                self._refresh_plan()
            g, x, ids = self._ivf.graph, np.asarray(self._x, dtype=np.float32), self._ids
        links = g.links()
        written_ids = None
        beside = None
        if ids is not None:
            ids = np.asarray(ids, dtype=np.int64)
            if version >= 5 and ids.min() >= 0 and ids.max() <= 0xFFFFFFFE:
                written_ids = ids
            else:
                beside = str(path) + ".ids.npy"
        xw, written = narrowed(x, dtype, "cagra")
        write_cagra(path, links, x.shape[1], self.metric, np.dtype(xw.dtype).str, version=version, vectors=xw,
                    ids=written_ids)
        if beside is not None:
            np.save(beside, ids)
        return {"version": version, "metric": self.metric, "degree": int(links.shape[1]),
                "vectors": written + (" (normalized)" if self.metric == "cosine" else ""),
                "ids": None if ids is None else "source indices" if written_ids is not None else f"beside: {beside}",
                "upper_layers": "left out" if g.layers is not None else None, "path": str(path)}

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes the index to ``path`` (a NumPy ``.npz`` file, written at exactly that path): the base
        vectors, the IVF's centroids and lists, the calibration and its sample, the routes and
        the plan. ``siann.Index.load(path)`` reads it back on any machine. Added vectors still in the buffer
        are merged, and removed ones compacted, first."""
        from . import __version__
        if self._buf is not None or self._dead is not None:
            self._merge("the index was saved")
            self._refresh_plan()
        meta = {"format": FORMAT, "format_version": FORMAT_VERSION, "siann": __version__,
                "saved": time.strftime("%Y-%m-%d"), "machine": _machine(), "metric": self.metric,
                "recall": self.recall, "kind": "ivf" if self._ivf is not None else "exact", "nprobe": self._nprobe, "storage": self._storage,
                "ivf_metric": self._ivf.metric if self._ivf else None, "routes": self._routes,
                "build_reasons": list(self._build_reasons),
                "calibration": None if self._ivf is None else ("own" if self._cal_ids is not None else "given"),
                "clustered": list(self._clustered), "next_id": self._next_id,
                "build_args": {"kind": self._kind_arg, "nlist": self._nlist_arg, "storage": self._storage_arg,
                               "require_recall": self._require_recall, "graph_knn_scan": self._knn_scan,
                               "tune": self._tune, "stop": self._stop_choice,
                               "graph_builder": self._graph_builder, "graph_search": self._graph_search,
                               "graph_degree": self._graph_degree, "entries": self._entries},
                "tested_n": self._tested_n, "cpu_choices": dict(self._cpu_choices)}
        graph = self._ivf.graph if self._ivf is not None else None
        if graph is not None:
            meta["graph"] = {"itopk": graph.itopk, "ef": graph.ef, "degree": int(graph.links().shape[1]),
                             "builder": graph.builder, "plugin": graph.plugin,
                             "gpu_search": graph.gpu_search if graph.itopk is not None else None,
                             "short": sorted(graph.short),
                             "rows": graph.cpu_rows, "reached_recall": self._graph_reached,
                             "reached_recalls": self._graph_reached_all,
                             "knn_scan": graph.knn_scan, "entries": graph.entries, "stop": graph.distance_rule,
                             "gpu_stop": graph.gpu_distance_rule, "gpu_terminus": graph.gpu_rank_rule,
                             "nvidia_kernel": graph.nvidia_kernel,
                             "stop_tried_gpu": getattr(self, "_stop_tried_gpu", None),
                             "patience": None if graph.rank_rule is None else graph.rank_rule["patience"],
                             "depth": None if graph.rank_rule is None else graph.rank_rule["depth"],
                             "decay": None if graph.rank_rule is None else graph.rank_rule.get("decay"),
                             "stop_tried": getattr(self, "_stop_tried", None),
                             "hnsw": None if graph.layers is None else {"entry": int(graph.layers["entry"]),
                                                                        "widths": list(graph.layers["widths"])}}
        bytes_ok = self._storage == "uint8"                 # every coordinate an integer 0-255: stored as bytes
        arrays = {"meta": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
                  "x": self._x.astype(np.uint8) if bytes_ok else self._x}
        if self._ids is not None:
            arrays["ids"] = self._ids
        if self._ivf is not None:
            arrays["centroids"] = self._ivf.built.centroids
            arrays["assign"] = self._ivf.built.assign.astype(np.int32)
            arrays["calibration_queries"] = self._cal_q
            if self._cal_ids is not None:
                arrays["calibration_ids"] = self._cal_ids.astype(np.int64)
            if graph is not None:
                arrays["graph"] = graph.links()
                if graph.layers is not None:                  # HNSW's upper layers
                    arrays["hnsw_levels"] = graph.layers["levels"].astype(np.int64)
                    arrays["hnsw_links"] = graph.layers["links"].astype(np.int64)
        elif self._cal_given is not None:
            arrays["calibration_queries"] = self._cal_given
        # written by Rust (siann::npz::write), as np.savez would write it, so that the format has one definition
        from ._cpu import write_npz
        write_npz(Path(path), [(name, a.dtype.str, list(a.shape), np.ascontiguousarray(a).reshape(-1).view(np.uint8))
                               for name, a in arrays.items()])

    @classmethod
    def from_cagra(cls, path: str | os.PathLike[str], metric: str, recall: float, *, xb: ArrayLike | None = None,
                   device: str = "auto", backend: str = "auto", storage: str = "auto",
                   calibration_queries: ArrayLike | None = None, graph_search: str = "siann", stop: str | dict = "auto",
                   tune: bool = False, graph_degree: int | None = None, require_recall: bool = True,
                   entries: str = "spread") -> Index:
        """An index over a CAGRA graph built elsewhere: a file cuVS saved (``cuvs.neighbors.cagra.save``, cuVS 25.08 to
        26.12, with or without the vectors; its source indices, where it has them, become the index's ids), built by L2,
        inner product or cosine.

        The index is a graph index (``kind="graph"``) like one siann builds: siann's IVF beside the graph, both
        calibrated to ``recall`` on ``calibration_queries`` (or the vectors themselves), routed by siann's defaults
        (``index.tune()`` measures them), searched on the CPU and the GPU, saved and served from Rust as any index. The graph keeps its links as built
        where their number is one of siann's degrees (16, 32, 64, 128; cuVS builds 64), else is pruned to the largest
        of those below it, as siann's own build prunes its candidates; ``graph_degree`` prunes it to fewer instead
        (32, say, which searched as fast on SIFT at the same recall), and is refused above the links kept. A graph rebuilt later (after removals) takes the
        degree kept; one with fewer than 16 links is padded with empty slots on the GPU, to siann's degrees, which change
        nothing found. The plan says where the graph came
        from.

        ``metric`` must suit the graph: "l2" from an L2 graph, "ip" from an inner-product one, "cosine" from any of
        the three. The vectors come from the file where it has them, else ``xb``; given both, they must be equal.
        Vectors passed without the file's to compare are checked against the graph (each vector's links must be
        far nearer than other vectors), so that vectors in another order are refused. Vectors added later are linked
        into the graph by siann's extend, as for any graph; the other arguments (``stop``, ``tune``,
        ``require_recall`` and ``entries``, cuVS's own starting nodes among its choices, among them) are as for
        ``siann.Index``."""
        from ._cuvs import read_cagra
        from ._graph import DEGREES, check_degree
        from ._graph_build import prune_links
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {', '.join(METRICS)}, not {metric!r}")
        t = time.perf_counter()
        g = read_cagra(path)
        serves = {"l2": ("l2", "cosine"), "ip": ("ip", "cosine"), "cosine": ("cosine",)}[g["metric"]]
        if metric not in serves:
            raise ValueError(f"{Path(path).name} holds {GRAPH_METRIC[g['metric']]}: it serves "
                             f"{' or '.join(repr(m) for m in serves)}, not {metric!r}")
        x = None if xb is None else _as_matrix(xb, "xb")
        if x is not None and x.shape != (g["n"], g["d"]):
            raise ValueError(f"xb is {x.shape[0]:,} x {x.shape[1]}, the graph {g['n']:,} x {g['d']}")
        if g["vectors"] is not None:
            stored = np.ascontiguousarray(g["vectors"], dtype=np.float32)
            if x is not None and not np.array_equal(x, stored):
                rows = np.flatnonzero((x != stored).any(axis=1))
                raise ValueError(f"xb differs from the vectors {Path(path).name} holds, in {len(rows):,} "
                                 f"row{'s' if len(rows) > 1 else ''} (the first: {rows[0]})")
            x = stored
        elif x is None:
            raise ValueError(f"{Path(path).name} was saved without its vectors: pass them as xb, in the graph's order")
        else:
            _check_links_fit(x, g["links"], metric)
        xr = _normalized(x, "xb") if metric == "cosine" else x
        links, what = g["links"], f"{g['degree']} links per vector"
        if g.get("ids") is not None:
            what += ", its ids from cuVS's source indices"
        kept = max((d for d in DEGREES if d <= g["degree"]), default=g["degree"])      # fewer than 16: as built
        if graph_degree is not None:
            asked = check_degree(graph_degree)
            if asked > kept:
                raise ValueError(f"graph_degree={asked}: {Path(path).name}'s graph has {g['degree']} links per vector"
                                 + (f", of which siann keeps {kept}" if kept != g["degree"] else "")
                                 + "; an import can prune a graph's links, never add to them")
            kept = asked
        if g["degree"] != kept:
            links = prune_links(xr, links, "ip" if metric == "ip" else "l2", kept)
            what += f", pruned to {kept} by siann"
        seconds = time.perf_counter() - t
        index = cls.__new__(cls)
        index._imported = {"links": links, "seconds": seconds, "degree": kept, "ids": g.get("ids"),
                           "builder": f"another library ({GRAPH_METRIC[g['metric']]} imported from {Path(path).name})",
                           "made": f"imported from {Path(path).name} ({GRAPH_METRIC[g['metric']]}, {what}) in {seconds:.1f} s"}
        index.__init__(x, metric, recall, device=device, backend=backend, kind="graph",
                       storage=storage, calibration_queries=calibration_queries, graph_builder="siann",
                       graph_search=graph_search, stop=stop, tune=tune, require_recall=require_recall,
                       entries=entries)
        return index

    @classmethod
    def from_hnsw(cls, index, metric: str, recall: float, *, device: str = "auto", backend: str = "auto",
                  storage: str = "auto", calibration_queries: ArrayLike | None = None, stop: str | dict = "auto",
                  tune: bool = False, graph_degree: int | None = None, require_recall: bool = True) -> Index:
        """An index over an HNSW graph FAISS built: a file ``faiss.write_index`` wrote, read by siann itself (no
        FAISS needed), or an index in memory (read through FAISS), by L2, inner product, L1 or L-infinity: a ``faiss.IndexHNSWFlat``,
        or a ``faiss.IndexHNSWCagra`` at float32 or float16 (read as float32, exactly; searched from its layer 0
        alone where FAISS's ``base_level_only`` says so, from siann's spread starting nodes), either inside a ``faiss.IndexIDMap`` (its ids become the
        index's) or not.

        siann searches the graph as HNSW does: each query descends the upper layers greedily from HNSW's entry
        point, and siann's best-first search runs on layer 0 from where the descent ends, with layer 0's links as
        FAISS built them (2M per vector, nothing pruned). Its width is calibrated to ``recall`` on
        ``calibration_queries`` (or the vectors themselves), the early-termination rules tried as ``stop`` says, as
        for any graph index; siann's IVF is built beside it. FAISS's own search is not used. siann's GPU search
        searches layer 0 alone, from spread starting nodes, as a CAGRA graph (the upper layers matter little there),
        its links padded to one of the GPU's degrees, its width calibrated on its own. Saved, loaded and served from Rust as any index; vectors added later are
        linked into layer 0 by siann's extend, and a rebuild (after removals, or a re-clustering) replaces it by a
        CAGRA graph siann builds. ``stop``, ``tune`` and ``require_recall`` are as for ``siann.Index``. ``metric`` must suit the graph: "l2" from an L2 graph, "ip" from an
        inner-product one, "cosine" from either (the vectors normalized: sensible where they were built so), "l1" and
        "linf" from an L1 and an L-infinity graph.
        ``graph_degree`` (16, 32 or 64, fewer than layer 0's 2M) prunes layer 0's links as siann's own build prunes
        its candidates, as ``Index.from_cagra`` prunes cuVS's: the upper layers, whose links assume M, are then left
        out, and the graph is searched as a CAGRA graph (from spread starting nodes), as it would be written for cuVS
        (``to_cagra``)."""
        from ._faiss import read_hnsw
        from ._graph import check_degree
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {', '.join(METRICS)}, not {metric!r}")
        t = time.perf_counter()
        h = read_hnsw(index)
        serves = {"l2": ("l2", "cosine"), "ip": ("ip", "cosine"), "l1": ("l1",), "linf": ("linf",)}[h["metric"]]
        if metric not in serves:
            raise ValueError(f"{h['name']} holds {GRAPH_METRIC[h['metric']]}: it serves "
                             f"{' or '.join(repr(m) for m in serves)}, not {metric!r}")
        seconds = time.perf_counter() - t
        faiss = f"FAISS {h['version']}" if h["version"] else "FAISS"
        ids = "" if h["ids"] is None else ", its ids from an IndexIDMap"
        if h["layers"] is None:                     # IndexHNSWCagra searched from layer 0 alone, as FAISS searches it
            shape = f"{faiss}'s IndexHNSWCagra, {GRAPH_METRIC[h['metric']]}, layer 0 alone"
        else:
            layers = len(h["layers"]["widths"])
            shape = (f"{faiss}'s HNSW, {GRAPH_METRIC[h['metric']]}, M {h['m']}, {layers} upper "
                     f"layer{'s' if layers != 1 else ''}")
        links, layers, degree = h["links"], h["layers"], None
        if graph_degree is not None:
            from ._graph_build import prune_links
            asked, have = check_degree(graph_degree), int(h["links"].shape[1])
            if asked > have:
                raise ValueError(f"graph_degree={asked}: {h['name']}'s layer 0 has {have} links per vector; an import "
                                 "can prune a graph's links, never add to them")
            if asked < have:
                xr = _normalized(h["x"], "the vectors") if metric == "cosine" else h["x"]
                links = prune_links(xr, links, "l2" if metric == "cosine" else metric, asked)
                layers, degree = None, asked
                shape += f", layer 0 pruned to {asked} by siann, the upper layers left out"
                seconds = time.perf_counter() - t
        made = f"imported from {h['name']} ({shape}{ids}) in {seconds:.1f} s"
        out = cls.__new__(cls)
        out._imported = {"links": links, "seconds": seconds, "layers": layers, "made": made, "degree": degree,
                         "ids": h["ids"],
                         "builder": f"{faiss} (HNSW, {GRAPH_METRIC[h['metric']]}, imported from "
                                    f"{h['name']})"}
        out.__init__(h["x"], metric, recall, device=device, backend=backend, kind="graph", storage=storage,
                     calibration_queries=calibration_queries, graph_builder="siann", stop=stop, tune=tune,
                     require_recall=require_recall)
        return out

    @classmethod
    def load(cls, path: str | os.PathLike[str], *, device: str = "auto", backend: str = "auto",
) -> Index:
        """An index saved by ``index.save(path)``, as it was saved, on any machine: what depends on the data (its
        lists, graph, calibrated widths, its choice between the IVF and exact search) and what depends on the
        machine (its routes and the CPU's choices, which decide which path a search takes and how fast it runs:
        never what exact search finds, though a GPU's approximate path can return other neighbors than the CPU's at
        the same recall target) alike. The plan says on which machine they were decided; where it is not this one,
        ``index.tune()`` measures this machine."""
        gpu = backend
        from ._ivf import IVF
        from .ivf_build import lists_from_assign
        _check_device(device)
        try:
            data = np.load(path, allow_pickle=False)
            meta = json.loads(bytes(data["meta"]).decode("utf-8"))
        except (ValueError, KeyError, OSError, json.JSONDecodeError) as e:
            raise ValueError(f"{path} is not a saved siann index ({e})") from None
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path} is not a saved siann index")
        if meta["format_version"] > FORMAT_VERSION:
            raise ValueError(f"{path} was saved by siann {meta['siann']} in format {meta['format_version']}; "
                             f"this siann reads format {FORMAT_VERSION} and earlier: upgrade siann")
        same = meta["machine"] == _machine()
        redo = False
        args = meta.get("build_args") or {}                   # format 2 and earlier: inferred from the plan
        given_exact = any(r.startswith("exact search (kind='exact'") for r in meta["build_reasons"])
        self = cls.__new__(cls)
        self._require_recall = bool(args.get("require_recall", True))
        self._knn_scan = args.get("graph_knn_scan", "auto")
        self._tune = bool(args.get("tune", not meta["routes"].get("defaults", False)))
        self._stop_choice = args.get("stop", "auto")                  # files from before the choice: auto
        # the degree rebuilds take: as given at the build (files from before the choice: the graph's own, else 32)
        self._graph_degree = int(args.get("graph_degree") or (meta.get("graph") or {}).get("degree") or 32)   # older files: 32
        self._entries = args.get("entries", "spread")
        gpu = self._setup(np.ascontiguousarray(data["x"], dtype=np.float32), meta["metric"], meta["recall"], device,
                          gpu,
                          args.get("kind") or ("exact" if given_exact else "auto"), args.get("nlist"),
                          args.get("storage") or "auto",
                          ids=np.asarray(data["ids"], dtype=np.int64) if "ids" in data else None,
                          clustered=tuple(meta.get("clustered") or (None, None)))
        if self._tune:                                 # as saved, as its routes are
            self._cpu_choices.update(meta.get("cpu_choices") or {})
        old = (meta.get("profile") or {}).get("cpu_below", {})      # files before 3.0.0: exact search's threshold
        if meta["metric"] in old and old[meta["metric"]] != self._exact_gpu_from():
            self._cpu_choices.setdefault("exact_gpu_from", old[meta["metric"]])
        plugin_reasons = self._load_plugins(args.get("graph_builder", "auto"), args.get("graph_search", "siann"))
        self._storage, self._nprobe, self._routes = meta["storage"], meta["nprobe"], dict(meta["routes"])
        if meta["kind"] != "ivf" and "calibration_queries" in data:
            self._cal_given = np.ascontiguousarray(data["calibration_queries"], dtype=np.float32)
        self._next_id = max(self._next_id, int(meta.get("next_id") or 0))
        tested = meta.get("tested_n")
        self._tested_n = len(self._x) if tested is None else int(tested)
        elsewhere = f" (on {meta['machine']}; index.tune() measures this machine)"
        reasons = [r + " (timed on the machine that saved it, and kept, so that results do not change)"
                   if not same and r.startswith(("IVF chosen", "kept exact search")) else
                   r + elsewhere if not same and r.startswith("the CPU measured") else r
                   for r in meta["build_reasons"] if not r.startswith("routing ")]
        reasons += plugin_reasons
        where = "this machine" if same else meta["machine"]
        reasons.insert(0, f"loaded from {Path(path).name}, saved by siann {meta['siann']} on {meta['saved']} "
                          f"on {where}")
        if meta["kind"] == "ivf":
            built = lists_from_assign(data["centroids"], data["assign"])
            self._ivf = IVF(self._x, meta["ivf_metric"], len(built.centroids),
                            "uint8" if self._storage == "uint8" else "float", "cpu", built=built, gpu=self._gpu)
            self._ivf.serve_as = (self.metric, self._ids)
            self._ivf.cpu_choices = self._cpu_choices
            self._cal_q = np.ascontiguousarray(data["calibration_queries"], dtype=np.float32)
            self._cal_ids = data.get("calibration_ids")
            if self._cal_ids is None and meta.get("calibration") == "given":
                self._cal_given = self._cal_q
            if self._clustered[1] is None:             # format 1: the balance as loaded
                sizes = built.sizes()
                self._clustered = (len(self._x), float(sizes.max() / sizes.mean()))
            if meta.get("graph"):
                from ._graph import Graph
                on_gpu = self._gpu if gpu and self._approx_gpu() else None
                hnsw = meta["graph"].get("hnsw")
                g = Graph(self._x, meta["ivf_metric"], self._storage, links=data["graph"], gpu=on_gpu,
                          rows=self._graph_rows(), builder=self._graph_builder, searcher=self._graph_search)
                g.short = set(meta["graph"].get("short", ()))
                if hnsw:
                    g.layers = {"entry": int(hnsw["entry"]), "widths": [int(w) for w in hnsw["widths"]],
                                "levels": np.ascontiguousarray(data["hnsw_levels"], dtype=np.uint32),
                                "links": np.ascontiguousarray(data["hnsw_links"], dtype=np.int64)}
                g.cpu_rows = meta["graph"].get("rows", "float32")
                saved_by = {"triton": "siann", None: None}.get(meta["graph"].get("gpu_search"),
                                                              meta["graph"].get("gpu_search"))
                if "gpu_search" not in meta["graph"] and meta["graph"].get("itopk") is not None:
                    saved_by = "mlxvs"                      # files from before siann's own GPU search
                widths = {saved_by: meta["graph"].get("itopk")}
                if meta["graph"].get("itopk_plugin") is not None:      # files from when both searched
                    widths[meta["graph"].get("plugin", "mlxvs")] = meta["graph"]["itopk_plugin"]
                g.itopk, g.ef = widths.get(g.gpu_search), meta["graph"].get("ef")
                g.builder, g.knn_scan = meta["graph"].get("builder"), meta["graph"].get("knn_scan")
                g.entries = meta["graph"].get("entries", g.entries)    # files from before the choice: the default
                g.distance_rule = meta["graph"].get("stop")                     # files from before the rule: off
                g.gpu_distance_rule = meta["graph"].get("gpu_stop")             # before 4.0.0: the GPU without rules
                g.gpu_rank_rule = meta["graph"].get("gpu_terminus")
                g.nvidia_kernel = meta["graph"].get("nvidia_kernel")           # before 5.0.0: not tuned (Triton)
                self._stop_tried_gpu = _saved_tried(meta["graph"].get("stop_tried_gpu"))
                g.rank_rule = _saved_rank_rule(meta["graph"])
                self._stop_tried = _saved_tried(meta["graph"].get("stop_tried"))   # what calibration tried
                self._ivf.graph = g
                self._graph_reached = meta["graph"].get("reached_recall")
                saved = meta["graph"].get("reached_recalls")      # "gpu-siann" or "gpu-mlxvs" before 3.0.0: "gpu"
                if saved is None and self._graph_reached is not None:         # files from before the GPU's
                    saved = {"cpu": self._graph_reached}
                self._graph_reached_all = None if saved is None else {
                    ("gpu" if k.startswith("gpu") else k): v for k, v in saved.items()}
                from ._ivf import CALIBRATION_K
                k1 = (CALIBRATION_K + 1) if self._cal_ids is not None else min(CALIBRATION_K, len(self._x))
                if g.ef is None:                            # a file from before the CPU graph search
                    g.ef, _, _, _ = self._calibrate(self._ivf, self._cal_q, self._cal_ids, k1, self.recall,
                                                    "gpu" if gpu and self._device != "cpu" else "cpu", graph="cpu")
                if on_gpu is None:
                    reasons.append("the graph index searched on the CPU only")
                if g.on_gpu and g.itopk is None:
                    # no width saved for this search (another machine's, or none): calibrated here, and the
                    # rules tuned where this GPU's search applies them, as at the build
                    using = g.gpu_search
                    g.gpu_distance_rule = g.gpu_rank_rule = None
                    w, reached, _, _ = self._calibrate(self._ivf, self._cal_q, self._cal_ids, k1, self.recall,
                                                       "gpu", graph="gpu")
                    g.itopk = w
                    if reached < self.recall:
                        reasons += self._leave_out_short(g, {using: reached})
                    else:
                        reached = self._gpu_stopping_rules(g, k1, reached)
                        rule = " with the early-termination rule tuned here" if g.kept_rules() is not None else ""
                        reasons.append(f"the graph's GPU search width calibrated here ({g.search_label(using)}): "
                                       f"{g.itopk}{rule} reaches recall@{CALIBRATION_K} {reached:.3f}")
                    redo = True                             # a new path: routing done again
            if redo:                        # a path the saved routes could not cover
                line = self._route()            # measured where the index is tuned, siann's defaults where not
                reasons.append(line + " (redone as the index loaded: a path the saved routes did not cover)")
            else:
                from ._ivf import describe_routes
                saved = ("siann's defaults" if self._routes.get("defaults") else
                         "measured on " + ("this machine" if same else meta["machine"]))
                reasons.append(f"routing as saved, {saved}: "
                               f"{describe_routes(self._routes, gpu and self._device != 'cpu')}"
                               + (f"; the CPU: {self._cpu_choice_words()}" if self._cpu_choices else "")
                               + ("" if same or self._routes.get("defaults") else
                                  "; index.tune() measures this machine"))
        self._build_reasons = tuple(r for r in reasons if not r.startswith("loaded from"))
        self._finish_plan(reasons, device, gpu)
        return self

    def _ivf_path(self, batch: int, device: str | None, approximate: bool = False, ivf_only: bool = False) -> str:
        """The path a batch takes: by the device (given, or chosen by the routes) and the batch size; exact
        search where measured faster ("cpu-exact", "gpu-exact"), unless ``approximate``; the IVF's scans alone
        where ``ivf_only`` (an nprobe given). Decided in Rust (siann::routes::Routes::path), as the crate's serving
        API takes it."""
        # kept in a holder the index shares with its search snapshots (_snapshot), so that it is made once per
        # routes, not once per search (a JSON round trip: about 10 us, as long as a small search)
        holder = self.__dict__.setdefault("_routes_rs", [None, None])
        cached = holder[0]
        if cached is None or cached[0] is not self._routes:
            from ._cpu import Routes
            cached = (self._routes, Routes(json.dumps(self._routes)))
            holder[0] = cached
        graph = None if ivf_only else self._ivf.graph
        return cached[1].path(batch, device or (self._device if self._device != "auto" else None), approximate or ivf_only,
                              self._gpu is not None and not self._too_big, graph is not None,
                              graph is not None and graph.on_gpu, False)

    @property
    def kind(self) -> str:
        """"exact", "ivf" or "graph" (an IVF with a graph beside it): what the index searches with."""
        if self._ivf is None:
            return "exact"
        return "graph" if self._ivf.graph is not None else "ivf"

    @property
    def nprobe(self) -> int | None:
        """The calibrated number of lists each query probes (None for exact search)."""
        return self._nprobe

    @property
    def n(self) -> int:
        """The number of vectors searched: those built from and added, less those removed."""
        return len(self._x) - self._ndead + (len(self._buf["x"]) if self._buf is not None else 0)

    @property
    def d(self) -> int:
        """The number of dimensions of each vector."""
        return self._x.shape[1]

    def route(self, batch: int) -> str:
        """The device ("gpu" or "cpu") a search of ``batch`` queries goes to."""
        if self._ivf is not None:
            return self._ivf_path(batch, None).split("-")[0]
        if self._device != "auto":
            return self._device
        t = self._exact_gpu_from()
        return "cpu" if t is None or batch < t or not self._exact_on_gpu() else "gpu"

    def _exact_gpu_from(self) -> int | None:
        """The batch size from which exact search runs on the GPU (None: always the CPU): measured by
        ``index.tune()``, else siann's default for the metric."""
        from ._cpu_choices import EXACT_GPU_FROM
        return self._cpu_choices.get("exact_gpu_from", EXACT_GPU_FROM[self.metric])

    def __repr__(self) -> str:
        return f"siann.Index({self.n:,} vectors, {self.d} dimensions, metric={self.metric!r}, device={self._device!r})"

    def search(self, xq: ArrayLike, k: int = 10, *, device: str | None = None, nprobe: int | None = None,
               ef: int | None = None, path: str | None = None, stop: str | dict | None = None) -> SearchResult:
        """The k nearest base vectors to each query in ``xq`` (m, d), or to a single query (d,),
        returned as a batch of one. ``device`` ("gpu" or "cpu") overrides the index's device; ``nprobe``
        overrides the calibrated number of lists an IVF search probes (the search then takes one of the IVF's
        scans), and ``ef`` the calibrated width of a graph search (the search then takes the graph, on the device
        the batch routes to); ``path`` overrides the path routing
        chooses for the batch: one of ``index.paths``, such as "cpu-graph" (the graph on the CPU) or "gpu-list"
        (the IVF on the GPU, list-major), each searching at its calibrated width. A graph search on the CPU applies
        the early-termination rule the index keeps (``stop`` in ``siann.Index``; ``index.stop`` says which), at any
        width, which it then caps; ``stop`` sets this search's instead: "none" (the width alone) or the rules'
        settings (``{"gamma": ...}``, ``{"patience": ..., "depth": ...}`` or both, as for ``siann.Index``), the search then taking
        the graph on the CPU, or on the GPU where ``device="gpu"`` or ``path="gpu-graph"`` asks (siann's Metal or
        Triton search, which applies the rules too, by default with the settings calibration tuned for it). Searches may run from several threads at once, and
        alongside changes: each searches the index as it was when it began (with ``stop``, added or removed vectors
        are merged first, as ``graph_stats`` merges them)."""
        rules = self._search_rules(stop)
        with self._lock:
            if rules is not None and (self._buf is not None or self._dead is not None):
                self._merge("a search set its own early termination")
                self._refresh_plan()
            view = self._snapshot()
        return view._search(xq, k, device, nprobe, path, ef, rules)

    def _search_rules(self, stop) -> tuple | None:
        """``search``'s and ``graph_stats``'s ``stop``, checked, as the core takes it: None (the index's own), or
        (distance-based termination's factor on scores, rank-based termination's (depth, patience, weights)), either None
        for off."""
        if stop is None:
            return None
        from ._graph import check_stop, rank_rule_core, rank_rule_of
        if self._ivf is None or self._ivf.graph is None:
            raise ValueError("stop sets a graph search's early termination, and this index has no graph")
        given = check_stop(stop, self.metric)
        if isinstance(given, str):
            if given != "none":
                raise ValueError(f"a search's stop is 'none' or the rules' settings ({{'gamma': ...}}, "
                                 f"{{'patience': ...}}): {given!r} chooses among rules at the build")
            return (None, None)
        gamma = given.get("gamma")
        factor = None if gamma is None else float((1 + gamma) ** 2 if self._ivf.metric == "l2" else 1 + gamma)
        return (factor, rank_rule_core(rank_rule_of(given)))

    def graph_stats(self, xq: ArrayLike, k: int = 10, *, ef: int | None = None,
                    expanded: bool = False, stop: str | dict | None = None, trace: bool = False) -> GraphStats:
        """The graph's search on the CPU, as ``search(xq, k, path="cpu-graph", ef=ef)`` runs it and with the same
        neighbors, its work counted for each query: the hops it took, the distances it computed, and the hop at
        which it reached each neighbor, and the width it ran at (``GraphStats``). ``ef`` is the search's width, the
        calibrated one by default (and at least k). ``expanded`` also records the vectors each query expanded
        (``GraphStats.expanded``): a vector id for each hop. The search applies the early-termination rule the
        index keeps, at any width, which it then caps; ``stop`` sets this one's instead, as for ``search``: "none"
        or the rules' settings, so that one graph can be studied under any rule without a rebuild. ``trace`` also
        records every vector each query computed the distance of, with its distance, hop and parent
        (``GraphStats.trace``, a ``GraphTrace``): the search's whole state at every step, from which a stopping rule
        can be replayed at any setting (run it without a rule, ``stop="none"``, at a generous width). For studying how
        hard a graph is to search; the
        counting costs a little, so ``search`` does not count. Vectors added or removed since the last merge are merged first, as ``save`` does, so that the
        graph searched is the whole index."""
        with self._lock:
            if self._buf is not None or self._dead is not None:
                self._merge("graph statistics were asked for")
                self._refresh_plan()
            view = self._snapshot()
        return view._graph_stats(xq, k, ef, expanded, stop, trace)

    def _graph_stats(self, xq, k: int, ef: int | None, expanded: bool = False, stop=None,
                     trace: bool = False) -> GraphStats:
        q = np.asarray(xq)
        if q.ndim == 1:
            q = q[None, :]
        q = _as_matrix(q, "xq")
        if q.shape[1] != self.d:
            raise ValueError(f"xq has {q.shape[1]} dimensions, the index {self.d}")
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k must be a positive integer, not {k!r}")
        if ef is not None and (not isinstance(ef, (int, np.integer)) or ef < 1):
            raise ValueError(f"ef must be a positive integer, not {ef!r}")
        graph = None if self._ivf is None else self._ivf.graph
        if graph is None:
            raise ValueError(f"graph_stats counts a graph's search, and this index has none (its kind: {self.kind})")
        width = int(ef or graph.ef or 64)
        rules = self._search_rules(stop)
        ids, scores, hops, distances, found_at, steps, traced = self._ivf.core("graph").graph_stats(
            q, int(k), width, bool(expanded), rules, bool(trace))
        tr = None
        if traced is not None:
            seen, dist, hop, parent, kept, count = traced
            tr = GraphTrace(seen, dist, hop, parent, kept, count, hops, distances)
        return GraphStats(ids, scores, hops, distances, found_at, ef=max(width, min(int(k), self.n)),
                          expanded=steps, trace=tr)

    @property
    def paths(self) -> tuple[str, ...]:
        """The paths this index can search by, each a device and a method, for ``search(path=...)``:
        "cpu-exact" and "gpu-exact" (exact search); for an IVF "cpu-split" (single queries split over 4
        threads), "cpu-query" (query-major), "cpu-query-blas" (query-major, the lists found through BLAS),
        "cpu-list" (list-major), "gpu-query" and "gpu-list"; for a graph "cpu-graph" and "gpu-graph" (by siann's
        search, or the plug-in's graph_search= names). ``index.plan`` says which routing chooses for each batch."""
        gpu = self._gpu is not None and not self._too_big
        approx = gpu and _backends.get(self._gpu).approximate           # a TPU: exact search alone
        out = ["cpu-exact"] + (["gpu-exact"] if gpu and self._exact_on_gpu() else [])
        if self._ivf is not None:
            out += ["cpu-split", "cpu-query", "cpu-query-blas", "cpu-list"] + (["gpu-query", "gpu-list"] if approx
                                                                              else [])
            graph = self._ivf.graph
            if graph is not None:
                out.append("cpu-graph")
                if approx and graph.on_gpu:
                    out.append("gpu-graph")
        return tuple(out)

    def _snapshot(self) -> Index:
        """A shallow copy: the index's state at this moment. Changes replace the arrays and objects they change
        rather than writing into them, so the copy stays as it was while searched."""
        self.__dict__.setdefault("_routes_rs", [None, None])        # shared with the view (_ivf_path)
        view = object.__new__(Index)
        view.__dict__.update(self.__dict__)
        return view

    def _search(self, xq, k: int, device: str | None, nprobe: int | None, path: str | None = None,
                ef: int | None = None, rules: tuple | None = None) -> SearchResult:
        q = np.asarray(xq)
        if q.ndim == 1:
            q = q[None, :]
        q = _as_matrix(q, "xq")
        if q.shape[1] != self.d:
            raise ValueError(f"xq has {q.shape[1]} dimensions, the index {self.d}")
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k must be a positive integer, not {k!r}")
        if nprobe is not None and (not isinstance(nprobe, (int, np.integer)) or nprobe < 1):
            raise ValueError(f"nprobe must be a positive integer, not {nprobe!r}")
        if device not in (None, "gpu", "cpu"):
            raise ValueError(f"device must be 'gpu' or 'cpu', not {device!r}")
        if ef is not None:
            if not isinstance(ef, (int, np.integer)) or ef < 1:
                raise ValueError(f"ef must be a positive integer, not {ef!r}")
            if nprobe is not None:
                raise ValueError("nprobe is the IVF's width and ef the graph's: give one")
            if path is not None and not path.endswith("graph"):
                raise ValueError(f"ef applies to the graph's paths, not {path!r}")
            if self._ivf is None or self._ivf.graph is None:
                raise ValueError("ef is a graph search's width, and this index has no graph")
        if rules is not None:                       # the rules: the CPU's graph search, and siann's GPU search
            if nprobe is not None:
                raise ValueError("stop applies to the graph's search, nprobe to the IVF's: give one")
            on_gpu = self._ivf.graph.rules_on_gpu and "gpu-graph" in self.paths
            if path == "gpu-graph" or (path is None and device == "gpu"):
                if not on_gpu:
                    raise ValueError("stop applies to the graph's search on the CPU (path='cpu-graph') and to siann's "
                                     "on the GPU, the searches with the early-termination rules")
                path = "gpu-graph"
            elif path not in (None, "cpu-graph"):
                raise ValueError(f"stop applies to the graph's searches, not {path!r}")
            else:
                path = "cpu-graph"
        if path is not None:
            if path not in self.paths:
                raise ValueError(f"path {path!r} is not one of this index's paths: {', '.join(self.paths)}")
            if device is not None and device != path.split("-")[0]:
                raise ValueError(f"device={device!r} contradicts path={path!r}")
            if nprobe is not None and path not in ("cpu-split", "cpu-query", "cpu-query-blas", "cpu-list",
                                                   "gpu-query", "gpu-list"):
                raise ValueError(f"nprobe applies to the IVF's paths, not {path!r}")
            device = path.split("-")[0]
            if self._ivf is None:          # an exact index: the device decides
                path = None
        elif ef is not None:                       # the graph, on the device the batch routes to
            dev = self._ivf_path(len(q), device).split("-")[0]
            path = f"{dev}-graph" if f"{dev}-graph" in self.paths else "cpu-graph"
        else:
            path = (self._ivf_path(len(q), device, approximate=nprobe is not None, ivf_only=nprobe is not None)
                    if self._ivf is not None else None)
        dev = device or (path.split("-")[0] if path else self.route(len(q)))
        if dev not in ("gpu", "cpu"):
            raise ValueError(f"device must be 'gpu' or 'cpu', not {dev!r}")
        if dev == "gpu" and self._gpu is None:
            raise RuntimeError("device='gpu', but no GPU is available")
        if dev == "gpu" and self._too_big:
            raise RuntimeError(f"device='gpu', but {self._too_big}")
        cpu_path = path or "cpu-exact"
        if dev == "cpu" and cpu_path.startswith("cpu-") and self._buf is None and self._dead is None and len(q) \
                and self.n:
            # the whole search in one call to the core, as a Rust service searches (siann::Index::search_with):
            # cosine's normalizing, the path's rows, the finish (exact scores, best first, ids, padding)
            if cpu_path == "cpu-exact":
                core, width = self._core(), None
            elif cpu_path == "cpu-graph":
                core, width = self._ivf.core("graph"), int(ef or self._ivf.graph.ef or 64)
            else:
                core, width = self._ivf.core("ivf"), int(nprobe or self._nprobe)
            return SearchResult(*core.search(q, int(k), cpu_path, width, rules))
        if self.metric == "cosine":
            q = _normalized(q, "xq")
        kk = min(int(k), self.n)
        if len(q) == 0 or kk == 0:
            idx, sc = np.empty((len(q), kk), dtype=np.int64), np.empty((len(q), kk), dtype=np.float32)
        elif self._buf is not None or self._dead is not None:
            idx, sc = self._search_changed(q, kk, path, dev, nprobe, ef)
        else:
            if self._ivf is not None and not path.endswith("exact"):
                idx = self._ivf.search(q, kk, int(nprobe or self._nprobe), path, width=ef, rules=rules)
            else:
                idx = (self._search_gpu if dev == "gpu" else self._search_cpu)(q, kk)
            # finished by the core, as a Rust service's search is: best first by the exact scores, ties by row,
            # the index's ids, padded to k
            idx, sc = self._core().finish(np.ascontiguousarray(q, dtype=np.float32),
                                          np.ascontiguousarray(idx, dtype=np.int64), int(k))
            return SearchResult(idx, sc)
        if kk < k:
            pad = (len(q), k - kk)
            idx = np.concatenate([idx, np.full(pad, -1, dtype=np.int64)], axis=1)
            sc = np.concatenate([sc, np.full(pad, self._worst(), dtype=np.float32)], axis=1)
        return SearchResult(idx, sc)

    def _worst(self) -> float:
        return -np.inf if self.metric in ("cosine", "ip") else np.inf

    def _search_changed(self, q: np.ndarray, kk: int, path, dev: str, nprobe, ef=None):
        """Search with added vectors in the buffer or removed ones masked: the main vectors (FETCH_EXTRA more
        than k, the masked dropped), the buffer exactly, the two merged by score in Rust; queries that lost more
        than FETCH_EXTRA to masked rows are searched again, fetching as many more as are masked."""
        from ._cpu import merge_results
        q = np.ascontiguousarray(q, dtype=np.float32)
        nm, nd = len(self._x), self._ndead

        def main_rows(qq, fetch):
            if nm - nd <= 0:
                return np.full((len(qq), 0), -1, dtype=np.int64)
            if self._ivf is not None and not path.endswith("exact"):
                return self._ivf.search(qq, fetch, int(nprobe or self._nprobe), path, width=ef)
            return (self._search_gpu if dev == "gpu" else self._search_cpu)(qq, fetch)

        buf = self._buf
        if buf is not None:
            # on the CPU whatever the main search's device: for buffers of 1,000-10,000 vectors, faster than
            # the GPU at nearly every batch size measured (`add_remove.py`)
            brows = _exact_core(buf["x"], self._buf_layouts, self.metric).rows(q, min(kk, len(buf["x"])), "cpu-exact")

        def merged(qq, rows, br):
            extra = {} if buf is None else {"xb": buf["x"], "brows": np.ascontiguousarray(br), "bids": buf["ids"]}
            return merge_results(self._x, qq, np.ascontiguousarray(rows, dtype=np.int64), kk, self._kernel_metric,
                                 dead=self._dead, ids=self._ids, **extra)

        fetch = min(kk + min(nd, FETCH_EXTRA), nm)
        ids, s, hits = merged(q, main_rows(q, fetch), None if buf is None else brows)
        if nd > FETCH_EXTRA:
            short = np.flatnonzero(hits > fetch - kk)
            if len(short):
                qs = np.ascontiguousarray(q[short])
                ids[short], s[short], _ = merged(qs, main_rows(qs, min(kk + nd, nm)),
                                                 None if buf is None else brows[short])
        return ids, s

    def _row_ids(self) -> np.ndarray:
        return np.arange(len(self._x), dtype=np.int64) if self._ids is None else self._ids

    def _buffer_limit(self) -> int:
        return max(int(BUFFER_SHARE * len(self._x)), BUFFER_MIN)

    @_changing
    def add(self, x: ArrayLike, ids: ArrayLike | None = None) -> np.ndarray:
        """Adds vectors ``x`` (m, d), or one (d,), and returns their ids: ``ids`` if given (int64, distinct,
        none already in the index), otherwise continuing from the largest so far. Searches return these ids.
        The vectors are searched exactly until enough of them are added, then merged into the index; an
        IVF finds each one's list now, recalibrates nprobe at each merge, and re-clusters when its lists fall
        out of balance or the index has doubled since its last clustering. ``index.plan`` says what changed."""
        a = np.asarray(x)
        a = _as_matrix(a[None, :] if a.ndim == 1 else a, "x")
        if a.shape[1] != self.d:
            raise ValueError(f"x has {a.shape[1]} dimensions, the index {self.d}")
        if self.metric == "cosine":
            a = _normalized(a, "x")
        if ids is None:
            new = np.arange(self._next_id, self._next_id + len(a), dtype=np.int64)
        else:
            new = np.asarray(ids)
            if new.ndim != 1 or len(new) != len(a) or not np.issubdtype(new.dtype, np.integer):
                raise ValueError(f"ids must be {len(a)} integers, one per vector")
            new = np.ascontiguousarray(new, dtype=np.int64)
            from ._cpu import ids_in, unique_ids
            if len(unique_ids(new)) != len(new):
                raise ValueError("ids must be distinct")
            # every id so far is below _next_id, so only lower ids need checking against the index's
            taken = new[ids_in(new, self._live_ids())] if len(new) and new.min() < self._next_id else new[:0]
            if len(taken):
                raise ValueError(f"ids already in the index: {', '.join(map(str, taken[:5]))}"
                                 + (", ..." if len(taken) > 5 else ""))
        if len(a) == 0:
            return new
        assign = self._ivf.nearest_lists(a, self._build_device()) if self._ivf is not None else None
        self._buf_append(a, new, assign)
        self._next_id = max(self._next_id, int(new.max()) + 1)
        self._added += len(a)
        if len(self._buf["x"]) >= self._buffer_limit():
            self._merge(f"the buffer reached {self._buffer_limit():,} vectors")
        self._refresh_plan()
        return new

    def _buf_append(self, a: np.ndarray, new: np.ndarray, assign) -> None:
        """Appends to the buffer, into arrays with room to grow (doubling), so that adding one vector at a time
        does not copy the buffer each time."""
        nb = 0 if self._buf is None else len(self._buf["x"])
        need = nb + len(a)
        st = self._buf_store
        if st is None or need > len(st["x"]):
            cap = max(need, 2 * (len(st["x"]) if st is not None else 0), 256)
            grown = {"x": np.empty((cap, self.d), dtype=np.float32), "ids": np.empty(cap, dtype=np.int64),
                     "assign": None if assign is None else np.empty(cap, dtype=np.int64)}
            if nb:
                for key in ("x", "ids", "assign"):
                    if grown[key] is not None:
                        grown[key][:nb] = self._buf[key]
            st = self._buf_store = grown
        st["x"][nb:need], st["ids"][nb:need] = a, new
        if assign is not None:
            st["assign"][nb:need] = assign
        self._buf = {key: None if st[key] is None else st[key][:need] for key in ("x", "ids", "assign")}
        self._buf_layouts = {}

    def _live_ids(self) -> np.ndarray:
        main = self._row_ids() if self._dead is None else self._row_ids()[~self._dead]
        return np.ascontiguousarray(main if self._buf is None else np.concatenate([main, self._buf["ids"]]),
                                    dtype=np.int64)

    @_changing
    def remove(self, ids: ArrayLike) -> int:
        """Removes the vectors with these ids, and returns how many were removed. An id not in the index is
        refused, and nothing is removed then. Removed vectors are masked and never returned; past a few, the
        index is compacted."""
        from ._cpu import ids_in, unique_ids
        gone = unique_ids(np.ascontiguousarray(np.asarray(ids, dtype=np.int64).ravel()))
        missing = gone[~ids_in(gone, self._live_ids())]
        if len(missing):
            raise KeyError(f"not in the index: {', '.join(map(str, missing[:5]))}" + (", ..." if len(missing) > 5 else ""))
        main = ids_in(self._row_ids(), gone)
        if main.any():
            self._dead = main if self._dead is None else (self._dead | main)
            self._ndead = int(self._dead.sum())
        if self._buf is not None:
            keep = ~ids_in(np.ascontiguousarray(self._buf["ids"]), gone)
            b = self._buf
            self._buf = None if not keep.any() else {
                "x": b["x"][keep], "ids": b["ids"][keep], "assign": None if b["assign"] is None else b["assign"][keep]}
            self._buf_store = None
            self._buf_layouts = {}
        self._removed += len(gone)
        if self._ndead > DEAD_MAX:
            self._merge(f"more than {DEAD_MAX} removed vectors were masked")
        self._refresh_plan()
        return len(gone)

    @_changing
    def recluster(self) -> None:
        """Merges added vectors, compacts removed ones and, for an IVF, rebuilds its lists from scratch
        (k-means on every vector, the default number of lists for its size), then recalibrates nprobe and
        re-measures routing. siann does this by itself when the lists fall out of balance."""
        self._merge("index.recluster() was called", force=True)
        self._refresh_plan()

    def _merge(self, why: str, force: bool = False) -> None:
        """Folds the buffer into the index and drops removed rows; for an IVF, re-clusters if due (or forced)
        and recalibrates nprobe."""
        live = np.ones(len(self._x), dtype=bool) if self._dead is None else ~self._dead
        had_dead = self._dead is not None
        b = self._buf
        x = self._x[live] if b is None else np.concatenate([self._x[live], b["x"]])
        ids = self._row_ids()[live] if b is None else np.concatenate([self._row_ids()[live], b["ids"]])
        assign = None
        if self._ivf is not None:
            assign = self._ivf.built.assign[live]
            if b is not None:
                assign = np.concatenate([assign, b["assign"]])
        self._x = np.ascontiguousarray(x, dtype=np.float32)
        from ._cpu import ids_are_rows
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        self._ids = None if ids_are_rows(ids) else ids
        self._buf, self._buf_store, self._dead, self._ndead = None, None, None, 0
        self._layouts, self._buf_layouts = {}, {}
        self._merges += 1
        if not self._too_big:
            self._too_big = self._gpu_too_big()
            if self._too_big:                          # grown past what the GPU can hold: on the CPU from now
                self._device = "cpu"
        if self._ivf is not None and len(self._x) == 0:
            self._to_empty()
        if self._ivf is None:
            self._last_merge = why
            self._choose_again()
            return
        from ._ivf import IVF, default_nlist, default_storage
        from .ivf_build import build_lists, lists_from_assign
        if self._storage == "uint8" and default_storage(self._x) != "uint8":
            self._storage = "float32"                  # an added vector is not bytes: the lists become float
        storage = "uint8" if self._storage == "uint8" else "float"
        build_dev = self._build_device()
        dev = "gpu" if build_dev != "cpu" else "cpu"    # where the IVF is timed
        built = lists_from_assign(self._ivf.built.centroids, assign.astype(np.int64))
        sizes = built.sizes()
        imbalance = float(sizes.max() / sizes.mean())
        n0, imb0 = self._clustered
        n0, imb0 = n0 or len(self._x), imb0 or imbalance
        reason = None
        if force:
            reason = why
        elif imbalance >= REBALANCE * imb0:
            reason = f"as its largest list reached {imbalance:.1f} times the mean, against {imb0:.1f} when clustered"
        elif len(self._x) >= REGROW * n0:
            reason = f"as the index grew to {len(self._x):,} vectors from {n0:,} when clustered"
        bytes_lost = storage != "uint8" and any(r.startswith("lists stored as bytes") for r in self._build_reasons)
        if reason:
            nlist = default_nlist(len(self._x))
            t = time.perf_counter()
            built = build_lists(self._x, nlist, self._ivf.metric, device=build_dev)
            seconds = time.perf_counter() - t
            sizes = built.sizes()
            self._clustered = (len(self._x), float(sizes.max() / sizes.mean()))
            self._reclusters += 1
            self._last_recluster = f"{reason}: {nlist:,} lists in {seconds:.1f} s"
        old_graph = self._ivf.graph
        self._ivf = IVF(self._x, self._ivf.metric, built.nlist, storage, build_dev, built=built, gpu=self._gpu)
        self._ivf.serve_as = (self.metric, self._ids)
        self._ivf.cpu_choices = self._cpu_choices
        if self._cal_ids is not None:                  # calibrated on its own vectors: a fresh sample of them
            self._cal_q, self._cal_ids, k1, _ = self._calibration_sample()
        else:
            k1 = min(10, len(self._x))
        self._nprobe, reached, _, _ = self._calibrate(self._ivf, self._cal_q, self._cal_ids, k1, self.recall, dev)
        if old_graph is not None:
            from ._graph import Graph
            on_gpu = self._gpu if self._approx_gpu() else None
            if reason or had_dead or b is None:
                # rows gone or moved, or the lists re-clustered (the index doubled, or its lists grew lopsided): a
                # new graph, which also bounds how far graphs extended merge after merge drift from a rebuilt one
                g = Graph(self._x, self._ivf.metric, self._storage, ivf=self._ivf, gpu=on_gpu,
                          rows=self._graph_rows(), builder=self._graph_builder, searcher=self._graph_search,
                          knn_scan=self._scan_arg(), degree=self._graph_degree)
            else:                                                       # new rows linked in by siann's extend
                g = old_graph.grown(self._x, self._storage, on_gpu, self._graph_rows())
            g.cpu_rows = _graph_rows_choice(self._x, self._storage)
            self._ivf.graph = g
            # as at the build; a graph whose CPU search now falls short is kept (an add neither raises nor drops
            # it) and reported as kept below the target
            _, graph_lines = self._settle_graph(g, k1, dev, kept=True)
            # the GPU searches usable changed (one fell short, or reaches the target again): measure the routes
            searches_changed = old_graph.on_gpu != g.on_gpu
        else:
            graph_lines, searches_changed = None, False
        self._last_merge = f"{why}; nprobe recalibrated"
        routing = self._route() if reason or searches_changed else None

        def now(line: str) -> str:
            """A build line, as the index is now."""
            if reason and line.startswith("approximate search: an IVF of "):
                return (f"approximate search: an IVF of {built.nlist:,} lists (about 4 sqrt(n)), re-clustered in "
                        f"{seconds:.1f} s (siann's k-means, 10 iterations)")
            if line.startswith("calibrated: nprobe ") and " on " in line:
                return (f"calibrated: nprobe {self._nprobe} reaches recall@10 {reached:.3f} (target {self.recall}) "
                        f"on {line.split(' on ', 1)[1]}")
            if bytes_lost and line.startswith("lists stored as bytes"):
                return self._storage_line("float", build_dev) + " (added vectors are not all bytes)"
            if routing and line.startswith("routing "):
                return routing
            return line
        lines = []
        for r in self._build_reasons:
            if graph_lines is not None and r.startswith(self._GRAPH_LINES):
                lines += graph_lines                               # the graph's lines, as the merge found them
                graph_lines = []
            else:
                lines.append(now(r))
        self._build_reasons = tuple(lines)

    def _to_empty(self) -> None:
        """Every vector removed from an IVF: back to an empty index, the choice made again once it grows."""
        if self._cal_ids is None and self._cal_q is not None:
            self._cal_given = self._cal_q
        self._ivf = self._nprobe = self._cal_q = self._cal_ids = None
        self._routes, self._clustered, self._tested_n = {}, (None, None), 0
        self._graph_reached = self._graph_reached_all = None
        self._build_reasons = (self._empty_line(),)

    def _search_gpu(self, q: np.ndarray, k: int) -> np.ndarray:
        if not self._exact_on_gpu(k):                    # a TPU's exact search: L2 and inner product, k up to 128
            return self._search_cpu(q, k)
        return _exact_gpu(self._x, self._layouts, q, k, self._kernel_metric, self._gpu or "mlx")

    def _search_cpu(self, q: np.ndarray, k: int) -> np.ndarray:
        """Exact search on the CPU, through the core: siann's Rust kernel, and for L2 and inner product the BLAS
        siann's Rust code links (Accelerate on macOS, its own OpenBLAS in the Linux and Windows wheels)."""
        return self._core().rows(np.ascontiguousarray(q, dtype=np.float32), int(k), "cpu-exact")

    def _core(self):
        """siann's CPU core (siann._cpu.Core): the IVF's where the index has one, else one over the vectors alone,
        made on first use. It finishes every search, and runs every CPU search."""
        if self._ivf is not None:
            return self._ivf.core()
        with _COPY_LOCK:
            if "core" not in self._layouts:
                from ._cpu import Core
                from ._memory import lend
                self._layouts["core"] = Core(lend(self._x), self.metric,
                                             None if self._ids is None else np.ascontiguousarray(self._ids,
                                                                                                 dtype=np.int64))
                self._layouts["core_state"] = {}
            from ._ivf import apply_choices
            apply_choices(self._layouts["core"], self._cpu_choices, self._layouts["core_state"])
            return self._layouts["core"]

    def _scores(self, q: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Each returned neighbor's natural score, computed from the vectors in float32 (in Rust, for every
        path alike); infinity, or minus infinity for similarities, where an index is -1."""
        from ._cpu import scores
        return scores(self._x, np.ascontiguousarray(q, dtype=np.float32), np.ascontiguousarray(idx, dtype=np.int64),
                      self._kernel_metric)
