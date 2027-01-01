"""The IVF behind siann.Index when a recall target is given: lists built once (siann.ivf_build), each
device's copy made on first use, nprobe calibrated to the target on sample queries (the given calibration
queries, or the index's own vectors), and each search routed by its batch size along routes timed on them."""
from __future__ import annotations

import json
import threading
import time

import numpy as np

from ._cpu import (
    GRAPH_CUVS_ENTRIES as CUVS_ENTRIES,  # the entry count for cuVS's starting nodes
)
from ._cpu import NEVER  # a threshold no batch reaches (siann::routes)

CALIBRATION_SAMPLE = 1000
CALIBRATION_K = 10
# For L2, cosine and inner product, the CPU's coarse step for a batch can go through BLAS: one matrix
# multiply of the batch against the centroids, whose products Rust ranks as its own coarse step ranks
# distances, with the same results. The list-major scan always takes it; the query-major one takes it as
# the path "cpu-query-blas", from the batch size routing measures it faster (route cpu_blas_from), as that
# depends on the machine: on 4 threads it pays from about 32 queries, on 16 hardly at all
# (benchmarks/coarse_blas.py). For L1 and L-infinity each query finds its lists in Rust.
FEW_ON_CPU = 32          # adding fewer vectors finds their lists on the CPU: faster than a GPU call for a few
# A GPU search's working memory grows with its batch: the coarse step's distances to every centroid, and the
# list-major scan's candidates, 16 lanes of k per probed list. So a batch is searched in equal chunks sized to
# keep that within siann._memory's budget per call; each query's result depends on it alone.


def default_nlist(n: int) -> int:
    """About 4 sqrt(n) lists (4,000 for a million vectors, as every measurement used), with at least 39
    vectors per list (k-means needs enough to place each centroid) and at least one list."""
    return int(max(1, min(round(4 * np.sqrt(n)), n // 39)))


def default_storage(x: np.ndarray) -> str:
    """uint8 where every coordinate is an integer from 0 to 255 (lossless), else float."""
    from ._cpu import is_bytes
    return "uint8" if is_bytes(np.ascontiguousarray(x, dtype=np.float32)) else "float"


class IVF:
    """The lists and each device's copy of them. ``metric`` is the IVF's: "l1", "l2", "linf" or "ip"
    (cosine arrives as "l2" on unit vectors)."""

    def __init__(self, x: np.ndarray, metric: str, nlist: int, storage: str, device_for_build: str,
                 built=None, gpu: str | None = "mlx"):
        """Builds the lists, or takes them from ``built`` (a ``siann.ivf_build.Lists``, as when loading).
        ``device_for_build`` is "mlx", "torch" or "cpu"; ``gpu`` the GPU backend that searches ("mlx",
        "torch")."""
        self.gpu_backend = gpu or "mlx"
        from .ivf_build import build_lists
        self.x, self.metric, self.storage = x, metric, storage
        t = time.perf_counter()
        self.built = built if built is not None else build_lists(x, nlist, metric, device=device_for_build)
        self.build_seconds = time.perf_counter() - t
        self._gpu = self._coarse = None
        self._graph = None                             # a CAGRA graph (siann._graph), if built
        self._lock = threading.Lock()                  # each device's copy is made once, by the first search to need it
        self._centroid_core = None                     # the centroids in siann's exact kernel, for nearest_lists
        self._core = None                              # siann's CPU core (siann._cpu.Core), made on first use
        self.serve_as = (metric, None)                 # the core's metric and ids: the index's (siann.Index sets them)
        self.cpu_choices: dict = {}                    # the CPU's choices tune() measured (siann.Index shares its own)

    @property
    def graph(self):
        """The graph (siann._graph.Graph) or None. Set, it searches on the CPU through this IVF's core."""
        return self._graph

    @graph.setter
    def graph(self, g) -> None:
        self._graph = g
        if g is not None:
            g._core = lambda: self.core("graph")

    def core(self, need: str = ""):
        """siann's CPU core over these vectors (siann._cpu.Core: the crate's siann::Index, with the index's metric
        and ids), made on first use; its IVF added when a search first needs it (``need`` "ivf"), and the graph
        likewise ("graph"). Every CPU search runs through it, and every search is finished by it."""
        with self._lock:
            st = self._core
            if st is None:
                from ._cpu import Core
                metric, ids = self.serve_as
                from ._memory import lend
                st = self._core = {"core": Core(lend(self.x), metric,
                                                None if ids is None else np.ascontiguousarray(ids, dtype=np.int64)),
                                   "lists": False, "graph": None}
            c = st["core"]
            if need in ("ivf", "graph") and not st["lists"]:
                c.set_ivf(self.centroids(), np.ascontiguousarray(self.built.assign, dtype=np.int64), self.metric,
                          self.storage == "uint8", 1)
                st["lists"] = True
            apply_choices(c, self.cpu_choices, st)
            g = self._graph
            if need == "graph" and g is not None and st["graph"] != (g, g.cpu_rows, g.entries):
                c.set_graph(np.ascontiguousarray(g.links(), dtype=np.int64), g.ef or 64, g.cpu_rows == "float16",
                            CUVS_ENTRIES if g.entries == "cuvs" else g.entries)
                if g.layers is not None:                       # HNSW's upper layers: a descent to each entry
                    c.set_graph_layers(g.layers["entry"], g.layers["levels"], g.layers["widths"],
                                       g.layers["links"])
                st["graph"], st["stop"], st["terminus"] = (g, g.cpu_rows, g.entries), None, None
            if g is not None and st["graph"] is not None and st["graph"][0] is g and st.get("stop") != g.distance_rule:
                c.set_graph_distance_rule(g.distance_rule)
                st["stop"] = g.distance_rule
            if g is not None and st["graph"] is not None and st["graph"][0] is g and st.get("terminus") != g.rank_rule:
                from ._graph import rank_rule_core
                c.set_graph_rank_rule(rank_rule_core(g.rank_rule))
                st["terminus"] = None if g.rank_rule is None else dict(g.rank_rule)
            return c

    @property
    def nlist(self) -> int:
        return self.built.nlist

    def gpu(self):
        if self._gpu is None:
            with self._lock:
                if self._gpu is None:
                    self._gpu = self._make_gpu()
        return self._gpu

    def _make_gpu(self):
        from . import _backends
        lists = "uint8" if self.storage == "uint8" else "float16"      # float16 for GPU batches
        return _backends.get(self.gpu_backend).ivf(self.x, self.built, self.metric, lists)

    def nearest_lists(self, x: np.ndarray, device: str) -> np.ndarray:
        """Each vector's list: its nearest centroid by the metric the lists were assigned by. Below
        FEW_ON_CPU vectors, or without a GPU, siann's Rust exact kernel on the centroids (kept), faster for a
        few than a GPU call; otherwise the GPU's exact kernels."""
        from .ivf_build import assign_metric, nearest
        metric = assign_metric(self.metric)
        if device != "cpu" and len(x) >= FEW_ON_CPU:
            return nearest(x, self.built.centroids, metric, device)
        if self._centroid_core is None:
            from ._cpu import Core
            self._centroid_core = Core(self.centroids(), metric)
        # siann's own exact kernel ("rust"), whatever the batch: its nearest are the lists' own, near-ties included
        return self._centroid_core.rows(np.ascontiguousarray(x, dtype=np.float32), 1, "cpu-exact", 0, "rust")[:, 0]

    def centroids(self) -> np.ndarray:
        """The centroids as C-contiguous float32, for the coarse step's matrix multiply."""
        if self._coarse is None:
            self._coarse = np.ascontiguousarray(self.built.centroids, dtype=np.float32)
        return self._coarse

    def search(self, q: np.ndarray, k: int, nprobe: int, path: str, coarse: str = "auto",
               width: int | None = None, rules: tuple | None = None) -> np.ndarray:
        """The k nearest by one path: "gpu-query", "gpu-list", "cpu-query", "cpu-query-blas" (its coarse
        step through BLAS), "cpu-list" or "cpu-split" (one query at a time, spread over threads); -1 where
        fewer than k were found. ``coarse`` ("auto", "blas" or "rust") overrides how the CPU's batch paths
        find each query's lists ("auto": as the path says; the list-major scan through BLAS). ``width``: a graph
        path's search width (its calibrated one where None); ``rules``: the GPU graph search's early termination
        (Graph.search). All return the same neighbors."""
        nprobe = min(nprobe, self.nlist)
        if path == "gpu-graph":
            return self.graph.search(q, k, width, rules=rules)
        if path == "cpu-graph":
            return self.graph.search_cpu(q, k, width)
        if path in ("gpu-query", "gpu-list"):
            g = self.gpu()
            scan = g.search if path == "gpu-query" else getattr(g, "search_list_major", g.search)
            from ._memory import budget
            from ._pace import paced
            chunks = -(-len(q) // gpu_chunk(k, nprobe, self.nlist, budget(self.gpu_backend)))
            step = -(-len(q) // chunks)                                 # equal chunks: none left small
            n, d = self.x.shape
            per_query = nprobe * max(1, n // self.nlist) * d             # the probed lists' coordinates
            return np.concatenate(paced((self.gpu_backend, path, self.metric), len(q), per_query, step,
                                        lambda a, b: np.asarray(scan(q[a:b], k, nprobe), dtype=np.int64),
                                        width=nprobe))
        # the coarse step through the BLAS siann's Rust code links, where the path says so (siann::Index::rows)
        return self.core("ivf").rows(np.ascontiguousarray(q, dtype=np.float32), k, path, nprobe, coarse)


def gpu_chunk(k: int, nprobe: int, nlist: int, budget: int) -> int:
    """Queries per GPU call: ``budget`` bytes over a query's working memory, its distances to the centroids (with the
    probe selection's copies) and its candidates in the list-major scan (a value and an index, 16 lanes of k
    per probed list, held twice as they are selected), in multiples of 1,024: on SIFT1M (4,000 lists, nprobe
    46), within 10% of the memory MLX reports (`memory.py`)."""
    per_query = 12 * nlist + 16 * 16 * k * nprobe
    return max(1024, budget // per_query // 1024 * 1024)


def recall_of(found: np.ndarray, truth_scores_kth: np.ndarray, found_scores: np.ndarray, larger_better: bool) -> float:
    """The share of found neighbors at least as near as the true k-th nearest (ties count as found)."""
    from ._cpu import recall_of as rust_recall
    return rust_recall(np.ascontiguousarray(found, dtype=np.int64), np.ascontiguousarray(found_scores, dtype=np.float32),
                       np.ascontiguousarray(truth_scores_kth, dtype=np.float32), larger_better)


def calibrate(search, scores, truth_kth: np.ndarray, sample_ids: np.ndarray, target: float, nlist: int,
              larger_better: bool, k: int = CALIBRATION_K):
    """The smallest nprobe at which ``search(nprobe)`` reaches ``target`` recall@k on the sample: nprobe
    doubles until the target is reached, then a bisection narrows it. With ``sample_ids`` (the sample is
    the index's own vectors), the search returns k + 1 neighbors and each vector itself is left out.
    Returns (nprobe, recall at it)."""
    def recall_at(nprobe):
        found = search(nprobe)
        if sample_ids is not None:                                       # leave the vector itself out
            from ._cpu import without_own
            found = without_own(np.ascontiguousarray(found, dtype=np.int64), np.ascontiguousarray(sample_ids, dtype=np.int64), k)
        return recall_of(found, truth_kth, scores(found), larger_better)

    hi, r_hi = 1, recall_at(1)
    lo = 0
    while r_hi < target and hi < nlist:
        lo, hi = hi, min(2 * hi, nlist)
        r_hi = recall_at(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        r_mid = recall_at(mid)
        if r_mid >= target:
            hi, r_hi = mid, r_mid
        else:
            lo = mid
    return hi, r_hi


ROUTE_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
CPU_GIVE_UP = 0.3        # seconds: a CPU call this slow at one batch size is not timed at larger ones
MIN_TIMED = 0.02         # seconds each path is timed for at each batch size (at most MAX_CALLS calls)
MAX_CALLS = 100          # distinct batches each path is timed on: a graph's cost varies from query to query
CALL_GAP = 50e-6         # seconds between timed CPU calls, outside their time: a caller's own work between searches
SINGLE_ROUNDS = 5        # rounds the CPU's paths are timed in, interleaved, at one query (MAX_CALLS calls each)




def crossover_with_margin(a: dict[int, float], b: dict[int, float], default: int) -> int:
    """The batch size from which path b is taken over path a, where by default b is taken from ``default`` up
    (siann::routes::crossover_with_margin: b wins at a measured batch from ``default`` up unless a is MARGIN times
    faster, and below it only if b is MARGIN times faster)."""
    from ._cpu import crossover_with_margin as rust
    return rust(list(a.items()), [(x, b[x]) for x in a], default)


def rate_list(rates: dict) -> list:
    """The rates {(path, batch): rate} as Rust takes them: (path, batch, rate), in the order measured."""
    return [(p, b, r) for (p, b), r in rates.items()]


def pause(seconds: float) -> None:
    """Busy for ``seconds``, as a caller's own work between searches is."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def measure_routes(ivf: IVF, q: np.ndarray, nprobe: int, gpu: bool, k: int = CALIBRATION_K,
                   rounds: int = 1, exact: dict | None = None, real: int | None = None,
                   finish=None, start: list | None = None) -> tuple[dict, dict]:
    """Where this IVF's searches should run, measured: each path timed by itself (the median call after a
    warm-up) at batch sizes doubling from 1 to 4,096 queries of ``q``. The CPU is no
    longer timed once the GPU has beaten it at two sizes in a row, or once one of its calls takes 0.3 s.
    Returns the thresholds (``cpu_below``: from which batch size the GPU's best scan beats the CPU's at every
    larger size measured; ``gpu_list_from`` and ``cpu_list_from``: from which the list-major scan beats the
    query-major one; ``cpu_blas_from``, for L2, cosine and inner product: from which the CPU's query-major
    scan does its coarse step through BLAS), each departing from ``DEFAULT_ROUTES`` only where the other path is at least 10%
    faster (about the timings' run-to-run spread), and the rates, as {(path, batch): rate}. Where the IVF has a
    graph, its GPU search is timed with the GPU's scans (``graph_from``: the batch size from which it beats both)
    and its CPU search with the CPU's (``cpu_ivf_from``: from which the CPU's IVF beats it). Single queries are
    decided on their own (``single``: the path measured fastest at one query, where it is at least 10% faster
    than the one the thresholds give it): the crossovers are one threshold each, and a path that wins at one
    query, as the IVF split over 4 threads often does, can lose at every batch from 2 up. With ``exact``
    ({"cpu-exact": search, "gpu-exact": search}, each taking a batch of queries), exact search is timed beside
    them, and routed to (``exact_from``) from the batch size where it beats the approximate path routed there
    at every larger size measured: it meets any recall target. The routes also hold ``table``: at each batch
    size measured, the paths measured there, fastest first (the default path first unless another is 10%
    faster; at one query the CPU's graph, where there is one); a search takes the entry of the largest measured batch size at or below its own, and in it the first
    path it may use. The table is what siann routes by; the thresholds remain for profiles and for files saved
    without a table. A GPU IVF without a list-major scan (NVIDIA's: one scan) is timed by its query-major one.
    ``real``: the first rows of ``q`` that are the user's own queries (the rest, base vectors topping them up to
    the largest batch); every batch is then drawn from those alone, repeated for a batch larger than they are. Base
    vectors as queries rank the paths otherwise: on Music-100 they slow the CPU graph by about a third and leave the
    GPU's scans as fast, which routed 128-181 queries to the GPU on a Mac, and they favor the list-major scan, which
    routed 1,024 queries and up to it on 4 Linux CPUs, 0.73-0.77 times the scan through BLAS (release_compare.py's
    routing check). ``finish``: what a search does after a GPU path's search (``finish(queries, rows)``: the
    core's finishing on the CPU, exact scores, best first, ids), timed with it, as the CPU's paths are timed
    through the core's search, which finishes too: timed without it the GPU's paths ran 15% faster than searched
    (Music-100's IVF on a Mac's GPU at 128 queries: 179,000 per second against 155,000). ``start``: routing's
    defaults' table ([[batch, [paths]], ...]), which the measured table leaves only where another path is 10%
    faster (siann::routes::route_table_from)."""

    def time_paths(b, paths):
        """Each path's rate at batch b and its slowest call. Each path is timed by itself (but the CPU's at one
        query, below), its calls back to
        back as in a stream of searches (between calls on the other device, a GPU call can run 40% slower):
        a warm-up call, then calls until there are at least 5 (3 from 64 queries) taking MIN_TIMED in all (at
        most MAX_CALLS calls); the rate is from their mean, what a stream of searches gets (the median ignored the
        few slow queries of a graph search, whose cost varies by query: Music-100's graph timed at 27,000/s on 4
        Linux CPUs against 13,600/s searched, though not wholly for that reason; dips are retimed instead, below).
        Each call takes the next ``b`` queries (the same
        sequence for every path): repeating one batch keeps its rows in the caches, which flattered the graph at
        one query (Music-100 on 4 Linux CPUs: the graph routed at 12,600/s against the IVF's 15,700). After each
        CPU call, a pause of CALL_GAP, untimed, as a caller's own work between searches gives: threads left idle
        that long go to sleep, and a path that wakes several of them for one query pays for it (the IVF split
        over 4 threads on 4 Linux CPUs: 17,800 single queries per second back to back, 9,200 through
        Index.search, against 17,000 on one thread)."""
        # the rows timed: the first ``real`` (the user's own queries) where given, else all of q; a batch larger
        # than they are repeats them
        pool = min(real, len(q)) if real else len(q)
        if b <= pool:
            span = pool - b + 1
            batches = [q[(i * b) % span:(i * b) % span + b] for i in range(MAX_CALLS + 1)]
        else:
            batches = [q[(i * b + np.arange(b)) % pool] for i in range(MAX_CALLS + 1)]
        rates, slowest = {}, {}

        def runner(path):
            if exact and path in exact:
                return exact[path]
            if path.startswith("cpu"):
                # as Index.search runs it: one call to the core, which also finishes the results; timed through
                # IVF.search instead, the IVF's paths skipped work the graph's did not (Music-100 on 4 Linux CPUs:
                # query-major 17,200 single queries a second against 16,300 searched, the graph 17,200 both ways)
                core = ivf.core("graph" if path == "cpu-graph" else "ivf")
                width = int(ivf.graph.ef or 64) if path == "cpu-graph" else int(nprobe)
                return lambda x: core.search(x, k, path, width)
            if finish is not None:
                return lambda x: finish(x, ivf.search(x, k, nprobe, path))
            return lambda x: ivf.search(x, k, nprobe, path)

        if b == 1:
            # single queries: the CPU's approximate paths come within about 10% of one another, and 100 queries
            # timed path after path left routing's choice to chance (Music-100 on 4 Linux CPUs: an IVF path chosen
            # in 3 builds of 4, searched at about 16,500/s, against the graph's 17,600-19,000). They are timed
            # interleaved instead, in SINGLE_ROUNDS rounds of MAX_CALLS queries (other queries each round), the
            # order reversed every other round; exact search, far slower, as before
            cpu = [p for p in paths if not p.startswith("gpu") and not p.endswith("exact")]
            if len(cpu) > 1:
                paths = [p for p in paths if p not in cpu]
                times = {p: [] for p in cpu}
                for p in cpu:
                    runner(p)(batches[-1])
                for r in range(SINGLE_ROUNDS):
                    calls = [q[(r * MAX_CALLS + i) % pool][None] for i in range(MAX_CALLS)]
                    for p in (cpu if r % 2 == 0 else cpu[::-1]):
                        run = runner(p)
                        for x in calls:
                            start = time.perf_counter()
                            run(x)
                            times[p].append(time.perf_counter() - start)
                            pause(CALL_GAP)
                for p in cpu:
                    rates[p], slowest[p] = len(times[p]) / sum(times[p]), max(times[p])
        for path in paths:
            run = runner(path)
            if path.startswith("gpu"):
                clear_gpu_cache(ivf.gpu_backend)   # each GPU path from the same state: another's buffers slow it
            run(batches[-1])
            times = []
            while len(times) < (5 if b < 64 else 3) or (sum(times) < MIN_TIMED and len(times) < MAX_CALLS):
                start = time.perf_counter()
                run(batches[len(times)])
                times.append(time.perf_counter() - start)
                if not path.startswith("gpu"):
                    pause(CALL_GAP)
            rates[path], slowest[path] = b * len(times) / sum(times), max(times)
        return rates, slowest

    batches = [b for b in ROUTE_BATCHES if b <= len(q)]
    list_major = gpu and hasattr(ivf.gpu(), "search_list_major")
    gpu_paths = ("gpu-query",) + (("gpu-list",) if list_major else ()) + (
        ("gpu-graph",) if gpu and ivf.graph is not None and ivf.graph.on_gpu else ())
    cpu_graph = ("cpu-graph",) if ivf.graph is not None else ()
    gpu_exact = ("gpu-exact",) if exact and gpu and "gpu-exact" in exact else ()
    if gpu:
        # a warm-up pass over every batch size: a fresh index's first GPU calls at a size run up to 30% slower
        # than later ones even after a call at that size
        for b in batches:
            for path in gpu_paths:
                ivf.search(q[:b], k, nprobe, path)
            if gpu_exact:
                exact["gpu-exact"](q[:b])
    rates = {}
    blas = ("cpu-query-blas",) if ivf.metric in ("l2", "ip") else ()
    for _ in range(rounds):
        cpu_on, gpu_wins, cpu_exact = True, 0, ("cpu-exact",) if exact and "cpu-exact" in exact else ()
        exact_gpu_wins = 0
        for b in batches:
            # one query: split over 4 threads, or on one thread (faster on 4 CPUs: Music-100, 15.7k against 9.6k/s)
            paths = ((("cpu-split", "cpu-query") + blas if b == 1 else ("cpu-query",) + blas + ("cpu-list",))
                     + cpu_graph) if cpu_on else ()
            # the GPU's paths first: after the CPU's, a GPU left idle runs its next calls slower
            measured, slowest = time_paths(b, (gpu_paths if gpu else ()) + gpu_exact + paths + cpu_exact)
            if cpu_exact:                     # as the CPU's IVF: no longer timed once the GPU has clearly won
                exact_gpu_wins = exact_gpu_wins + 1 if gpu_exact and measured["gpu-exact"] > measured["cpu-exact"] else 0
                if slowest["cpu-exact"] > CPU_GIVE_UP or exact_gpu_wins >= 2:
                    cpu_exact = ()
            for path, r in measured.items():                      # over rounds, each path's best rate
                rates[(path, b)] = max(r, rates.get((path, b), 0.0))
            if cpu_on:
                if gpu:
                    cpu_best = max(measured[p] for p in paths)
                    gpu_best = max(measured[p] for p in gpu_paths)
                    gpu_wins = gpu_wins + 1 if gpu_best > cpu_best else 0
                cpu_on = gpu_wins < 2 and max(slowest[p] for p in paths) < CPU_GIVE_UP
    # a second look at dips: a rate well below the one its neighbors (half and double the batch) imply is
    # retimed, the better reading kept (a transient slowdown can only understate a path); GPU paths first
    from ._cpu import route_dips, routes_from_rates
    for path, b in route_dips(rate_list(rates)):
        again, _ = time_paths(b, (path,))
        rates[(path, b)] = max(rates[(path, b)], again[path])
    # the routes from the rates, decided in Rust (siann::routes::from_rates), as the crate takes them
    routes = json.loads(routes_from_rates(rate_list(rates), batches, gpu, start))
    return routes, rates


def apply_choices(core, choices: dict, state: dict) -> None:
    """Sets the CPU's choices ``index.tune()`` measured on ``core`` (siann._cpu.Core), or siann's defaults where
    it measured none, if they differ from those last set (``state["choices"]``); the split once the core has its
    IVF."""
    from ._cpu import cpu_defaults
    threads, pieces, blas_from = cpu_defaults()
    want = (tuple(choices.get("split", (threads, pieces))), int(choices.get("blas_from", blas_from)))
    if state.get("choices") != (want, state.get("lists", False)):
        core.set_cpu_choices(split=want[0], blas_from=want[1])
        state["choices"] = (want, state.get("lists", False))


PATH_WORDS = {"cpu-split": "the CPU, split over threads", "cpu-query": "the CPU, query-major",
              "cpu-query-blas": "the CPU, query-major (coarse step through BLAS)", "cpu-list": "the CPU, list-major",
              "cpu-graph": "the CPU, through the graph", "cpu-exact": "the CPU, by exact search",
              "gpu-query": "the GPU, query-major", "gpu-list": "the GPU, list-major",
              "gpu-graph": "the GPU, through the graph", "gpu-exact": "the GPU, by exact search"}


def describe_table(table: list) -> str:
    """The table's first choices, as ranges of batch sizes."""
    parts, i = [], 0
    while i < len(table):
        j = i
        while j + 1 < len(table) and table[j + 1][1][0] == table[i][1][0]:
            j += 1
        lo = table[i][0]
        span = (f"{lo:,} and up" if j + 1 == len(table) else
                f"{lo:,}" if table[j + 1][0] - 1 == lo else f"{lo:,}-{table[j + 1][0] - 1:,}")
        parts.append(f"{span}: {PATH_WORDS.get(table[i][1][0], table[i][1][0])}")
        i = j + 1
    return "queries per search " + "; ".join(parts)


SINGLE_WORDS = {"cpu-split": "on the CPU, split over threads", "cpu-graph": "on the CPU, through the graph",
                "cpu-exact": "on the CPU, by exact search", "gpu-exact": "on the GPU, by exact search",
                "gpu-query": "on the GPU, query-major", "gpu-list": "on the GPU, list-major",
                "gpu-graph": "on the GPU, through the graph"}


def clear_gpu_cache(backend: str | None) -> None:
    """Empties the GPU backend's buffer cache. Timing a GPU path just after another left the cache full of
    other sizes ran up to 2x slower at some batch sizes (exact search after the IVF's scans, on GloVe-100)."""
    import contextlib

    from . import _backends
    with contextlib.suppress(Exception):                # no GPU backend loaded: nothing to clear
        _backends.get(backend).clear_cache()


def describe_routes(routes: dict, gpu: bool) -> str:
    """The routes, in words."""
    c, gl, cl = routes["cpu_below"], routes["gpu_list_from"], routes["cpu_list_from"]
    cb = routes.get("cpu_blas_from", NEVER)
    gg = routes.get("graph_from", NEVER)
    ci = routes.get("cpu_ivf_from", 1)
    notes = ([] if cb >= NEVER or cb >= min(cl, c) else [f"coarse step through BLAS from {cb:,}"]) + \
        ([] if cl >= NEVER else [f"list-major from {cl:,}"])
    if ci > 1:
        notes.insert(0, "through the graph" + ("" if ci >= min(c, NEVER) else f" below {ci:,} queries"))
    cpu_list = f" ({'; '.join(notes)})" if notes else ""
    single = "through the graph" if ci > 1 else "split over threads"
    if routes.get("table"):
        return describe_table(routes["table"])
    measured = routes.get("single")
    ef = routes.get("exact_from", NEVER)
    if ef < NEVER:                                      # exact search from some batch size on: said last
        rest = describe_routes({k: v for k, v in routes.items() if k != "exact_from"}, gpu)
        return f"{rest}; exact search from {ef:,} queries (faster there, recall 1.0)"
    if measured:                                        # decided on its own: said last, as the exception
        rest = describe_routes({k: v for k, v in routes.items() if k != "single"}, gpu)
        for said in (f"single queries on the CPU, {single}; ", f"; single queries {single}"):
            rest = rest.replace(said, "")                   # the thresholds' own word on single queries
        return f"{rest}; single queries {SINGLE_WORDS.get(measured, measured)} (measured fastest)"
    if not gpu or c >= NEVER:
        return f"on the CPU{cpu_list}; single queries {single}"
    parts = [f"single queries on the CPU, {single}"] if c <= 2 else \
        [f"below {c:,} queries on the CPU{cpu_list}"]
    if gg <= c:
        parts.append("larger batches on the GPU through the graph")
        return "; ".join(parts)
    if gl >= NEVER:
        parts.append("larger batches on the GPU, query-major")
    elif gl <= c:
        parts.append("larger batches on the GPU, list-major")
    else:
        parts.append(f"on the GPU query-major up to {gl - 1:,} queries, list-major from {gl:,}")
    if gg < NEVER:
        parts.append(f"through the graph from {gg:,}")
    return "; ".join(parts)
