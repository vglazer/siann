"""siann's own CAGRA graph build, on any machine: each vector's KNN_K nearest found by siann's IVF searching the
base vectors themselves (on the GPU where there is one, on the CPU otherwise), then CAGRA's optimization in safe
Rust (siann._cpu.optimize_graph: links reordered by their detours, the best kept, the second half of each list
given to reverse links). Ranks, not distances, decide the optimization, so any of siann's metrics can be built
this way, L1 and L-infinity included."""
from __future__ import annotations

import time

import numpy as np

KNN_K = 64                 # candidates per vector in the k-nearest-neighbor graph, as CAGRA's intermediate degree
# lists each vector's search probes: a rough graph holding 78% of the true 64 nearest prunes to one about as good
# as at 64 probes (SIFT1M, benchmarks/graph_build.py), in under half the time
KNN_NPROBE = 16
# graph_knn_scan=: the scans that can find each vector's nearest, by name. They find nearly the same neighbors, not
# always the same: BLAS rounds distances differently (ties at the k-th decided otherwise), and the GPU reads float16
# lists where the CPU reads float32. "auto" times them, so the graph can differ with the machine's load; naming one
# makes a build repeat exactly on the same machine.
KNN_SCANS = {"cpu": "cpu-query", "cpu-blas": "cpu-query-blas", "gpu": "gpu-query"}
SCAN_NAMES = {path: name for name, path in KNN_SCANS.items()}


def knn_graph(x: np.ndarray, metric: str, k: int = KNN_K, nprobe: int = KNN_NPROBE, device: str = "auto",
              gpu: str | None = "mlx", ivf=None, scan: str = "auto") -> tuple[np.ndarray, dict]:
    """Each row's ``k`` nearest other rows (n, k) int64, nearest first, -1 where fewer were found, by an IVF
    over ``x`` (``ivf``, or one built here) searching ``x`` itself; ``metric`` is the IVF's ("l1", "l2", "linf",
    "ip"; cosine as "l2" on unit vectors). ``scan`` is one of KNN_SCANS' names, "auto" (``default_scan``) or
    "timed" (the fastest, timed here: ``fastest_path``).
    Returns the graph and the seconds each part took, with the scan used ("scan", one of KNN_SCANS' names)."""
    from ._ivf import IVF, default_nlist, default_storage
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = len(x)
    on_gpu = device == "gpu" or (device == "auto" and gpu is not None and _gpu_available())
    times = {}
    t = time.perf_counter()
    if ivf is None:
        storage = "uint8" if default_storage(x) == "uint8" else "float"
        ivf = IVF(x, metric, default_nlist(n), storage, "gpu" if on_gpu and gpu == "mlx" else
                  ("torch" if on_gpu else "cpu"), gpu=gpu)
    times["IVF"] = time.perf_counter() - t
    kk, probes = min(k + 1, n), min(nprobe, ivf.nlist)
    if scan == "timed":
        path = fastest_path(ivf, x, kk, probes, on_gpu)
    elif scan == "auto":
        path = default_scan(ivf.metric, on_gpu, gpu, x.shape[1])
    else:
        path = KNN_SCANS[scan]
        if path == "gpu-query" and not on_gpu:
            raise ValueError("graph_knn_scan='gpu', but the graph is built where no GPU is in use")
        if path == "cpu-query-blas" and ivf.metric not in ("l2", "ip"):
            raise ValueError("graph_knn_scan='cpu-blas' is for L2, cosine and inner product")
    t = time.perf_counter()
    found = ivf.search(x, kk, probes, path)
    times["search"], times["scan"] = time.perf_counter() - t, SCAN_NAMES[path]
    from ._cpu import without_own
    out = np.asarray(without_own(np.ascontiguousarray(found, dtype=np.int64),
                                 np.arange(n, dtype=np.int64), min(k, n - 1)), dtype=np.int64)
    return out, times


SAMPLE = 4096             # rows each candidate scan is timed on in each round, before the whole search
SCAN_ROUNDS = 3           # rounds the candidate scans are timed in


GPU_SCAN_FROM = 768      # dimensions from which an Apple GPU's scan (MLX) is the default: a coarse cut, not a measured optimum


def default_scan(metric: str, on_gpu: bool, gpu: str | None, d: int) -> str:
    """The scan for each row's k nearest without timing (graph_knn_scan="auto", the default): the GPU's on NVIDIA
    (a T4's Triton scan, 10.9 times exact search there) and, from GPU_SCAN_FROM dimensions, on an Apple GPU through
    MLX; else the CPU's through BLAS for L2 and inner product, the CPU's own otherwise. The scan's distances grow
    with the dimension and its selection of the nearest does not, so the GPU overtakes the CPU as the dimension
    grows: on an M3 Max (200,000 clustered vectors, interleaved) the GPU's scan ran at 0.36 of the CPU's through
    BLAS at 128 dimensions, 1.10 at 512 and 2.26 at 1,536, and built DBpedia's graph (1,536 dimensions) 3.3 times as
    fast. The cut sits above that crossover, for Macs whose GPU is smaller beside their CPU. Timed on the CPU
    (knn_scans.py, the whole of each collection), the CPU's through BLAS led on 4 Linux CPUs (SIFT1M 1.86x,
    Music-100 1.37x the scan without) and on SIFT1M on an M3 Max, and trailed the scan without by 5% on Music-100
    there. PyTorch on a Mac (MPS) keeps the CPU's scans: its GPU scan has not been timed against them."""
    if on_gpu and gpu == "torch":
        from ._backends import get
        if get("torch").device() != "mps":           # NVIDIA (or its path emulated: SIANN_TORCH_DEVICE=cpu)
            return "gpu-query"
    elif on_gpu and gpu == "mlx" and d >= GPU_SCAN_FROM:
        return "gpu-query"
    return "cpu-query-blas" if metric in ("l2", "ip") else "cpu-query"


def fastest_path(ivf, x: np.ndarray, k: int, nprobe: int, on_gpu: bool) -> str:
    """The scan that finds each row's k nearest fastest here, timed on samples: at k = 64 the query-major scans
    beat the list-major ones on every machine measured, and which device and coarse step wins differs (each
    scan over all of the collection, vectors per second, knn_scans.py: SIFT1M on an M3 Max 150,700 through
    BLAS, 123,800 without, 42,400 on its GPU; Music-100 there 85,400 without BLAS, 81,500 through it; SIFT1M on
    4 Linux CPUs 59,400 through BLAS, 31,900 without). Timed
    interleaved (siann._timing): SCAN_ROUNDS rounds, each on its own SAMPLE rows, alike for every scan, the order
    reversed every other round, the GPU's first; each scan's search of the round's rows after a warm-up call. The
    default (the GPU's scan where one is in use, else the CPU's without BLAS) is kept unless another is MARGIN
    faster (siann::routes::ranked)."""
    from ._ivf import clear_gpu_cache
    from ._timing import block, fastest, interleaved
    paths = ["cpu-query"] + (["cpu-query-blas"] if ivf.metric in ("l2", "ip") else []) + (["gpu-query"] if on_gpu else [])
    default = paths[-1] if on_gpu else paths[0]
    if len(x) <= 4 * SAMPLE or len(paths) == 1:
        return default
    rows = np.random.default_rng(0).choice(len(x), (SCAN_ROUNDS + 1) * SAMPLE, replace=False)
    q = [x[rows[r * SAMPLE:(r + 1) * SAMPLE]] for r in range(SCAN_ROUNDS + 1)]
    warm = q[SCAN_ROUNDS][:256]

    def run(p, r):
        return block(lambda i: ivf.search(q[r], k, nprobe, p), SAMPLE, 1, 0.0, 1)

    groups = [[p for p in paths if p.startswith("gpu")], [p for p in paths if not p.startswith("gpu")]]
    timed = interleaved(groups, run, SCAN_ROUNDS, warm=lambda p: ivf.search(warm, k, nprobe, p),
                        before=lambda p: clear_gpu_cache(ivf.gpu_backend) if p.startswith("gpu") else None)
    return fastest(timed, default)


def build_links(x: np.ndarray, metric: str, degree: int = 32, k: int = KNN_K, nprobe: int = KNN_NPROBE,
                device: str = "auto", gpu: str | None = "mlx", ivf=None, scan: str = "auto") -> tuple[np.ndarray, dict]:
    """A CAGRA graph's links over ``x`` (n, ``degree``) int32: the k-nearest-neighbor graph, then CAGRA's
    optimization; ``scan`` as for knn_graph. Returns the links and the seconds each part took ("IVF", "search",
    "optimize"), with the scan used ("scan")."""
    from ._cpu import optimize_graph
    knn, times = knn_graph(x, metric, k, nprobe, device, gpu, ivf, scan)
    t = time.perf_counter()
    links = optimize_graph(np.ascontiguousarray(knn, dtype=np.int64), degree)
    times["optimize"] = time.perf_counter() - t
    return np.ascontiguousarray(links, dtype=np.int32), times


def prune_links(x: np.ndarray, links: np.ndarray, metric: str, degree: int = 32) -> np.ndarray:
    """A graph built elsewhere, its ``links`` (n, m) over ``x`` (-1 for an empty slot; cuVS builds m = 64), pruned
    to ``degree`` links per vector as siann's own build prunes its candidates: each list ordered nearest first by
    ``metric`` (the IVF's: "l1", "l2", "linf" or "ip"; cosine as "l2" on unit vectors), the vector itself dropped,
    then CAGRA's optimization (links reordered by their detours, the best kept, the second half of each list given
    to reverse links). Returns (n, ``degree``) int32."""
    from ._cpu import optimize_graph, rank, without_own
    x = np.ascontiguousarray(x, dtype=np.float32)
    ids = np.ascontiguousarray(links, dtype=np.int64)
    n, m = ids.shape
    ranked, _ = rank(x, x, ids, metric)
    knn = np.asarray(without_own(np.ascontiguousarray(ranked, dtype=np.int64), np.arange(n, dtype=np.int64), m),
                     dtype=np.int64).reshape(n, m)
    return np.ascontiguousarray(optimize_graph(knn, degree), dtype=np.int32)


EXTEND_EF = 128           # the graph search's width when finding added vectors' candidates


def extend_links(x: np.ndarray, links: np.ndarray, metric: str, k: int = KNN_K) -> np.ndarray:
    """A graph extended to vectors added after it was built, without rebuilding it: ``x`` holds the graph's n
    vectors followed by the new ones, ``links`` (n, degree) are the graph's, ``metric`` the IVF's ("l1", "l2",
    "linf" or "ip"; cosine as "l2" on unit vectors). Each new vector's candidates are its ``k`` nearest found by
    searching the graph (siann's Rust search, ``EXTEND_EF`` wide) and its nearest among the other new vectors
    (exact), ranked nearest first; its links are chosen from them by detours, as siann's build chooses them
    (siann._cpu.extend_graph). Each graph vector a new one links to keeps the first half of its links (its
    pruned forward links) and gets, in the second half, the nearest of its reverse links and the new vectors that
    link to it. Returns (n + new, degree) int32; ``links`` is left as it was."""
    from ._cpu import extend_graph, graph_candidates, rank, without_own
    x = np.ascontiguousarray(x, dtype=np.float32)
    links = np.ascontiguousarray(links, dtype=np.int64)
    n, degree = links.shape
    m = len(x) - n
    if m <= 0:
        return links.astype(np.int32)
    new = np.ascontiguousarray(x[n:])
    found = graph_candidates(x[:n], links, metric, new, min(k, n), max(EXTEND_EF, k))     # -1: fewer found
    inner = _exact_knn(new, metric, min(k + 1, m)) + n                # each among the new ones, itself included
    both = np.ascontiguousarray(np.concatenate([found, np.where(inner >= n, inner, -1)], axis=1))
    ranked, _ = rank(x, new, both, metric)
    cand = np.asarray(without_own(np.ascontiguousarray(ranked, dtype=np.int64), np.arange(n, n + m, dtype=np.int64),
                                  k), dtype=np.int64).reshape(m, k)
    added = np.asarray(extend_graph(links, np.ascontiguousarray(cand)), dtype=np.int64)

    # the new vectors linked into the graph vectors they link to: each one's second half, nearest first
    protect = degree // 2
    src = np.repeat(np.arange(n, n + m, dtype=np.int64), degree)
    dst = added.ravel()
    keep = (dst >= 0) & (dst < n)
    src, dst = src[keep], dst[keep]
    out = links.copy()
    if len(dst):
        order = np.lexsort((src, dst))
        src, dst = src[order], dst[order]
        rows, starts, counts = np.unique(dst, return_index=True, return_counts=True)
        width = (degree - protect) + int(counts.max())
        ids = np.full((len(rows), width), -1, dtype=np.int64)
        ids[:, :degree - protect] = links[rows, protect:]
        col = np.arange(len(dst)) - np.repeat(starts, counts)
        ids[np.repeat(np.arange(len(rows)), counts), (degree - protect) + col] = src
        ranked, _ = rank(x, np.ascontiguousarray(x[rows]), np.ascontiguousarray(ids), metric)
        out[rows, protect:] = np.asarray(ranked, dtype=np.int64)[:, :degree - protect]
    grown = np.concatenate([out, added])
    _relink_unreached(grown, links, protect)
    return grown.astype(np.int32)


def _relink_unreached(grown: np.ndarray, before: np.ndarray, protect: int) -> None:
    """Links back (in place) every vector of ``grown`` that no link reaches any more: a graph vector whose last
    link in was replaced by nearer new vectors goes back into the list of the first vector that linked to it
    ``before``, a new vector into the list of the first vector it links to; either way into the second half's
    last slot whose vector other links still reach, so that no other vector is cut off."""
    n = len(before)
    indeg = np.bincount(grown[grown >= 0], minlength=len(grown))
    for v in np.flatnonzero(indeg == 0):
        if v < n:
            holders = np.flatnonzero((before == v).any(axis=1))
        else:
            holders = grown[v][grown[v] >= 0][:1]
        for a in holders:
            for j in range(grown.shape[1] - 1, protect - 1, -1):
                w = grown[a, j]
                if w == v:
                    break
                if w < 0 or indeg[w] > 1:
                    if w >= 0:
                        indeg[w] -= 1
                    grown[a, j], indeg[v] = v, 1
                    break
            if indeg[v]:
                break


def _exact_knn(x: np.ndarray, metric: str, k: int) -> np.ndarray:
    """Each row's k nearest rows of x (itself included), exactly, by siann's CPU exact search."""
    from ._index import Index
    return np.asarray(Index(x, metric, device="cpu").search(x, k).indices, dtype=np.int64)


def _gpu_available() -> bool:
    from ._index import _gpu_available as available
    return available()
