"""A graph index: a CAGRA graph (NVIDIA cuVS's graph, 64 links per vector by default, ``graph_degree=``), built by
siann's own builder (siann._graph_build: on any machine, by default) or, where ``graph_builder=`` names it, by the
GPU backend's plug-in (cuVS on NVIDIA GPUs, mlxvs on MLX, for its faster builds), or imported, searched on the GPU by siann's own beam search
(siann.graph_metal on Apple's GPU, siann.triton_graph on NVIDIA GPUs) or, where ``graph_search=`` names it, by
the plug-in's, and on the CPU by siann's own graph search (through the IVF's core, siann._cpu.Core) anywhere.
An IVF index keeps one alongside its lists. The search widths (on the GPU, ``itopk``; on the CPU, ``ef``) are
calibrated to the recall target as nprobe is. A saved index keeps the graph."""
from __future__ import annotations

import functools
import threading
import time

import numpy as np

from ._backends import to_torch

DEGREE = 64              # links per vector by default (graph_degree=), each pruned from twice as many candidates
INTERMEDIATE = 128       # the candidates at the default degree (2 * DEGREE), as cuVS's and mlxvs's builds take them
# graph_degree=: powers of two, which every search of siann's takes (Triton's lanes; Apple's Metal search, 32 links a
# round), up to the CPU search's 128
DEGREES = (16, 32, 64, 128)


def check_degree(degree) -> int:
    """Index(graph_degree=...) checked: one of DEGREES."""
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or int(degree) not in DEGREES:
        raise ValueError(f"graph_degree must be one of {', '.join(map(str, DEGREES))}, not {degree!r}")
    return int(degree)
MAX_ITOPK = 1024         # the widest GPU search calibration tries
MAX_EF = 1024            # the widest CPU search
# The CPU search's entry vectors: siann's default number, and the fewer calibration tries, kept only where they reach
# the target and save at least FEW_ENTRIES_GAIN of the distances (on a graph that is one connected mass; on one of
# separate clusters, fewer would leave most clusters without an entry vector)
FEW_ENTRIES_GAIN = 0.1
# The CPU search's Adaptive Beam Search (siann::graph::Stop; Al-Jazzazi et al.): stop before a candidate more than (1 + gamma) times as far as
# the k-th nearest found, the width then a cap of STOP_CAP times the calibrated one; with stop="auto" (untuned) kept
# only where it reaches the target with at least STOP_GAIN fewer distances per calibration query than the width alone
# where the search reads bytes, STOP_GAIN_FLOAT where it reads float16 or float32 rows. Its bookkeeping costs about
# the same per step whatever a distance costs, so cheap distances need the larger saving: 13% fewer ran 1.00-1.02
# times as fast on SIFT1M's bytes, 1.05-1.08 times on its float32 rows, 1.11-1.17 times on GIST-960's
# (benchmarks/stop_gain.py)
STOP_GAIN = 0.25
STOP_GAIN_FLOAT = 0.10


def stop_gain(rows: str) -> float:
    """The share of distances a rule must save to be kept untuned, by what the CPU search reads ("bytes", "float16"
    or "float32")."""
    return STOP_GAIN if rows == "bytes" else STOP_GAIN_FLOAT
STOP_CAP = 1.5
# The GPU search's cap where a rule is kept, as a multiple of its width alone: 1, its own width. A GPU kernel's cost
# per expansion grows with the width, so a wider cap can cost more than the rule saves (GloVe-100 at 64 links: a cap
# of 1.5 ran 0.70-0.82x on a T4, 0.70-1.49x on an M3 Max by batch size); at its own width a rule only ends searches
# earlier at the same cost per step (1.00-1.17x on the M3 Max, at the width alone's recall; metal_rules_timing.py)
GPU_STOP_CAP = 1.0
# With tune, the rules calibration tuned are timed against the width alone instead (Index._time_stop): STOP_ROUNDS
# rounds, interleaved, the calibration batch searched for at least STOP_SECONDS in each
STOP_ROUNDS = 5
STOP_SECONDS = 0.05
STOP_METRICS = ("l2", "l1", "linf")              # the IVF's metrics with distances (cosine arrives as L2)
# The CPU search's Terminus (Lu, Cidon and Freedman, MLSys 2026; siann::graph::Terminus): stop after p expansions in
# a row without progress, an expansion making progress where a node it reached entered the `depth` nearest found
# (a step weight; Patience in Proximity, Teofili and Lin, is depth 10), counted per expansion (as good as per candidate
# visited or better on the CAGRA study's graphs: GloVe 0.825 of the fixed width's distances against 0.969); any score,
# the inner product's included. Calibration tunes the depth on TERMINUS_DEPTHS and, at each, p the smallest up to
# PATIENCE_MAX that reaches the target (a deeper depth saved 11-18% more than depth 10 on GloVe-100 and NYTimes-256 in
# the CAGRA study, nothing elsewhere; Terminus's decaying weights did no better than the step, so they are used only
# where given: tau, beta, epsilon)
PATIENCE_MAX = 4096
TERMINUS_DEPTH = 10
TERMINUS_DEPTHS = (10, 16, 32, 64)
STOP_CHOICES = ("auto", "none", "abs", "terminus", "both")   # Index(stop=...): the rules calibration may choose among
STOP_KEYS = ("gamma", "patience", "depth", "tau", "beta", "epsilon")


def terminus_of(given: dict) -> dict | None:
    """Terminus's rule from checked stop= settings (check_stop): {"depth", "patience", "decay"} or None."""
    if "patience" not in given:
        return None
    decay = None
    if "tau" in given:
        decay = {k: given[k] for k in ("tau", "beta", "epsilon")}
    return {"depth": given.get("depth", TERMINUS_DEPTH), "patience": given["patience"], "decay": decay}


def terminus_core(t: dict | None) -> tuple | None:
    """Terminus's rule as the core takes it: (depth, patience, (tau, beta, epsilon) or None), or None."""
    if t is None:
        return None
    w = t.get("decay")
    return (int(t["depth"]), int(t["patience"]),
            None if w is None else (float(w["tau"]), float(w["beta"]), float(w["epsilon"])))


def check_stop(stop, metric: str):
    """Index(stop=...) checked: one of STOP_CHOICES, or the rules' settings given: Adaptive Beam Search's "gamma", at
    least 0, and Terminus's "patience" (expansions, at least 1) with its "depth" (at least 1; 10 if not given) and,
    for its decaying weights, "tau", "beta" (positive) and "epsilon" (at least 0), all three together; either rule
    or both; returned as a new dict. Adaptive Beam Search needs distances: no gamma with the inner product."""
    if isinstance(stop, str):
        if stop not in STOP_CHOICES:
            raise ValueError(f"stop must be one of {', '.join(STOP_CHOICES)} or the rules' settings, not {stop!r}")
        return stop
    if not isinstance(stop, dict) or not stop or set(stop) - set(STOP_KEYS):
        raise ValueError(f"stop must be one of {', '.join(STOP_CHOICES)} or a dict of the rules' settings "
                         f"({', '.join(repr(k) for k in STOP_KEYS)}), not {stop!r}")
    given = {}
    if "gamma" in stop:
        gamma = stop["gamma"]
        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not 0 <= gamma < float("inf"):
            raise ValueError(f"stop's gamma must be a number of at least 0, not {gamma!r}")
        if metric == "ip":
            raise ValueError("stop's gamma sets Adaptive Beam Search, which needs distances: not with the inner product")
        given["gamma"] = float(gamma)
    if "patience" in stop:
        p = stop["patience"]
        if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or p < 1:
            raise ValueError(f"stop's patience must be a whole number of at least 1, not {p!r}")
        given["patience"] = int(p)
    if "depth" in stop:
        dep = stop["depth"]
        if isinstance(dep, bool) or not isinstance(dep, (int, np.integer)) or dep < 1:
            raise ValueError(f"stop's depth must be a whole number of at least 1, not {dep!r}")
        given["depth"] = int(dep)
    weights = [k for k in ("tau", "beta", "epsilon") if k in stop]
    if weights and len(weights) != 3:
        raise ValueError("stop's tau, beta and epsilon set Terminus's decaying weights: give all three")
    for k in weights:
        v = stop[k]
        low_ok = (lambda v: v >= 0) if k == "epsilon" else (lambda v: v > 0)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (low_ok(v) and v < float("inf")):
            raise ValueError(f"stop's {k} must be a finite number {'of at least 0' if k == 'epsilon' else 'above 0'}"
                             f", not {v!r}")
        given[k] = float(v)
    if ("depth" in given or weights) and "patience" not in given:
        raise ValueError("stop's depth, tau, beta and epsilon belong to Terminus, which needs a patience")
    return given
METRICS = {"l2": "l2", "ip": "inner_product"}     # mlxvs's (and CAGRA's): cosine arrives as L2 on unit vectors
ALL_METRICS = ("l1", "l2", "linf", "ip")         # siann's own builder and searches: any of siann's metrics
BUILDERS = ("auto", "siann", "cuvs", "mlxvs")    # graph_builder=
SEARCHES = ("siann", "cuvs", "mlxvs")            # graph_search=: the one search on the GPU
PLUGIN_NAMES = {"cuvs": "cuVS", "mlxvs": "mlxvs"}


@functools.cache
def mlxvs_version() -> str | None:
    """mlxvs's version where it is installed and usable (it needs MLX's GPU), else None."""
    try:
        import mlx.core as mx
        import mlxvs
        if not mx.metal.is_available():
            return None
        return getattr(mlxvs, "__version__", "?")
    except Exception:  # noqa: BLE001 (not installed, or failing to load: no graph)
        return None


def why_not(metric: str, gpu_backend: str | None = None) -> str | None:
    """Why this index cannot have a graph, or None where it can (any machine can build one, for any metric)."""
    if metric not in ALL_METRICS:
        return f"no graph index for {metric}"
    return None


def mlxvs_missing(metric: str, gpu_backend: str | None) -> str | None:
    """Why mlxvs cannot build or search this index's graph, or None where it can: it needs MLX's GPU and one of
    its metrics (``metric`` is the graph's: L2, or inner product; cosine arrives as L2)."""
    if mlxvs_version() is None:
        return "mlxvs is not installed, or finds no GPU (pip install siann[mlxvs], on Apple silicon)"
    if gpu_backend != "mlx":
        return "mlxvs runs on MLX" + ("" if gpu_backend is None else ", not on PyTorch") + " (backend='mlx')"
    if metric not in METRICS:
        return f"mlxvs has no {metric} graph (L2, cosine and inner product only)"
    return None


def cuvs_missing(metric: str, gpu_backend: str | None) -> str | None:
    """Why cuVS cannot build or search this index's graph, or None where it can: it needs CuPy, PyTorch on an
    NVIDIA GPU and one of its CAGRA metrics."""
    from ._cuvs import cuvs_version
    if cuvs_version() is None:
        return ("cuVS is not installed, or finds no NVIDIA GPU (pip install cuvs-cu12 cupy-cuda12x "
                "--extra-index-url=https://pypi.nvidia.com, or the -cu13 packages)")
    if not triton_search(gpu_backend):
        return "cuVS runs on NVIDIA GPUs through PyTorch (backend='torch')"
    if metric not in METRICS:
        return f"cuVS's CAGRA has no {metric} graph (L2, cosine and inner product only)"
    return None


def plugin_for(gpu_backend: str | None) -> str | None:
    """The plug-in for the GPU backend: cuVS on PyTorch on an NVIDIA GPU, mlxvs on MLX, else none."""
    if gpu_backend == "mlx":
        return "mlxvs"
    return "cuvs" if triton_search(gpu_backend) else None


def plugin_missing(plugin: str, metric: str, gpu_backend: str | None) -> str | None:
    """Why ``plugin`` ("mlxvs" or "cuvs") cannot run for this graph, or None where it can."""
    return (mlxvs_missing if plugin == "mlxvs" else cuvs_missing)(metric, gpu_backend)


def check_choices(builder: str, search: str, metric: str, gpu_backend: str | None) -> None:
    """Refuses a graph_builder= that is not one of BUILDERS or a graph_search= not one of SEARCHES, or either
    naming a plug-in where it cannot run."""
    for name, value, allowed in (("graph_builder", builder, BUILDERS), ("graph_search", search, SEARCHES)):
        if value not in allowed:
            raise ValueError(f"{name} must be {', '.join(map(repr, allowed[:-1]))} or {allowed[-1]!r}, "
                             f"not {value!r}")
        if value in PLUGIN_NAMES:
            reason = plugin_missing(value, "l2" if metric == "cosine" else metric, gpu_backend)
            if reason:
                raise RuntimeError(f"{name}={value!r}, but {reason}")


def triton_search(gpu_backend: str | None) -> bool:
    """Whether siann's GPU graph search is its Triton kernel here: PyTorch's backend on an NVIDIA GPU (or on
    PyTorch's CPU device under Triton's interpreter, as tests run it)."""
    if gpu_backend != "torch":
        return False
    from . import _backends
    return _backends.get("torch").nvidia


class Graph:
    """A CAGRA graph over ``x`` (the IVF's vectors), searched by ``metric`` (any of ALL_METRICS), its rows stored
    as bytes where the IVF's lists are, else as float16 on the GPU and float32 on the CPU. Built (unless ``links``
    (n, degree) are given, as when loading, or ``cagra``, an mlxvs index already built) by the GPU backend's
    plug-in (``plugin``: cuVS on NVIDIA GPUs, mlxvs on MLX) where ``builder`` names it, otherwise ("auto" or
    "siann") by siann's own builder, which reuses ``ivf`` (the index's IVF over
    ``x``) for each vector's nearest, on ``gpu`` where given, else on the CPU; ``self.builder`` says which.
    ``gpu`` is also the backend that searches it on the GPU, by siann's search unless ``searcher`` names the
    plug-in. On PyTorch on an NVIDIA GPU
    siann's Triton search reads the rows ``rows()`` gives (exact search's copy of x, shared)."""

    def __init__(self, x: np.ndarray, metric: str, storage: str, links: np.ndarray | None = None, cagra=None,
                 ivf=None, gpu: str | None = None, rows=None, builder: str = "auto", searcher: str = "siann",
                 knn_scan: str = "auto", degree: int = DEGREE):
        self.x, self.metric, self.storage = x, metric, storage
        self.gpu, self._rows, self.builder_choice, self.searcher = gpu, rows, builder, searcher
        self._dev = None                               # siann's GPU search: the rows, links and entries there
        self.dtype = "uint8" if storage == "uint8" else "float16"
        self.itopk = self.ef = None                    # the GPU's and the CPU's calibrated search widths
        from ._cpu import GRAPH_ENTRIES
        self.entries = GRAPH_ENTRIES                   # how many entry vectors the CPU's search starts from
        self.stop = None                               # the CPU search's Adaptive Beam Search, its factor on scores (None: off)
        self.terminus = None                           # the CPU search's Terminus (terminus_of's dict; None: off)
        self.gpu_stop = None                           # siann's GPU search's own, tuned on the GPU (Apple's): its factor
        self.gpu_terminus = None                       # and its Terminus (None: off)
        # HNSW's upper layers, for a graph imported from FAISS (Index.from_hnsw; None for a CAGRA graph): "entry",
        # "levels" (each node's top layer, uint32), "widths" (links per node on layers 1 up), "links" (int64, every
        # node's upper lists in turn); the CPU search starts where HNSW's greedy descent of them ends
        self.layers = None
        self.short: set[str] = set()                   # GPU searches whose widest falls short of the recall target
        # what the CPU's search reads: the rows as float32, or float16 copies (half the memory per distance); bytes
        # where the IVF stores bytes, whatever this says
        self.cpu_rows = "float32"
        self.plugin = plugin_for(gpu)
        self._cuvs = None                              # cuVS's index (siann._cuvs.Cagra), built or from the links
        self._links = None if links is None else np.ascontiguousarray(links, dtype=np.int32)
        # links per vector: as given (loaded, imported, grown), else as built, each pruned from twice as many
        self.degree = int(links.shape[1]) if links is not None else int(degree)
        self._cagra = cagra
        self._core = None                              # the IVF's core, once the graph belongs to an IVF
        self._lock = threading.Lock()
        self.build_seconds = 0.0
        self.extends, self.extend_seconds = 0, 0.0          # merges siann's extend linked new rows in at
        self.builder = f"mlxvs {mlxvs_version()}" if cagra is not None else None
        self.knn_scan = None                           # siann's build: the scan that found each vector's nearest
        if cagra is None and links is None:
            t = time.perf_counter()
            # a plug-in builds only where named: by default siann's builder, the same graph whatever is installed
            by_plugin = self.plugin is not None and builder == self.plugin
            if by_plugin and self.plugin == "mlxvs":
                import mlxvs
                self._cagra = mlxvs.CagraIndex.build(x, graph_degree=self.degree, metric=METRICS[metric],
                                                     intermediate_graph_degree=2 * self.degree, dtype=self.dtype)
                self.builder = f"mlxvs {mlxvs_version()}"
            elif by_plugin:
                from ._cuvs import Cagra, cuvs_version
                self._cuvs = Cagra.build(x, metric, self.degree, 2 * self.degree)
                self._links = self._cuvs.links()
                self.builder = f"cuVS {cuvs_version()}"
            else:
                from ._graph_build import build_links
                self._links, times = build_links(x, metric, self.degree, 2 * self.degree, device="gpu" if gpu else "cpu",
                                                 gpu=gpu, ivf=ivf, scan=knn_scan)
                self.builder, self.knn_scan = "siann", times["scan"]
            self.build_seconds = time.perf_counter() - t

    @property
    def siann_gpu(self) -> bool:
        """Whether siann's own search runs on the GPU here: any GPU backend, any metric, a graph of up to the largest
        of DEGREES links (Metal and Triton take each of them; another number, such as HNSW's 24 at M 12, padded on the
        device to the next with empty slots, which change nothing found). An HNSW graph is searched there on layer 0
        alone, from spread starting nodes, its upper layers left to the CPU's search."""
        return (self.gpu is not None and self.searcher == "siann" and "siann" not in self.short
                and self.degree <= max(DEGREES))

    def gpu_links(self) -> np.ndarray:
        """The links siann's GPU search reads: padded with empty slots (-1) to the next of DEGREES."""
        links = self.links()
        width = min(d for d in DEGREES if d >= links.shape[1])
        if width == links.shape[1]:
            return links
        return np.concatenate([links, np.full((len(links), width - links.shape[1]), -1, dtype=links.dtype)], axis=1)

    @property
    def plugin_gpu(self) -> bool:
        """Whether the plug-in's search runs on the GPU here."""
        return (self.plugin is not None and self.searcher == self.plugin and self.plugin not in self.short
                and plugin_missing(self.plugin, self.metric, self.gpu) is None)

    @property
    def on_gpu(self) -> bool:
        """Whether the GPU can search it."""
        return self.siann_gpu or self.plugin_gpu

    @property
    def rules_on_gpu(self) -> bool:
        """Whether siann's GPU search here applies the early-termination rules: its Metal search (Apple's GPU) and
        its Triton search (NVIDIA's), not a plug-in's."""
        return self.siann_gpu and self.gpu_search == "siann"

    def kept_rules(self) -> tuple | None:
        """The rules the GPU search applies by default, as the core takes them (Adaptive Beam Search's factor,
        Terminus's (depth, patience, weights)): those calibration tuned on the GPU, where its search applies them."""
        if not self.rules_on_gpu or (self.gpu_stop is None and self.gpu_terminus is None):
            return None
        return (self.gpu_stop, terminus_core(self.gpu_terminus))

    def search_work(self, q: np.ndarray, k: int, width: int, rules: tuple | None) -> tuple[np.ndarray, np.ndarray]:
        """siann's search on the GPU in one call, with ``rules`` (as Graph.search takes them; None for none): each
        query's k nearest rows found and its work, (nq, 2) int64: expansions and distances computed."""
        from . import graph_metal
        dev = self._on_device()
        if triton_search(self.gpu):
            from . import triton_graph
            ent, count = self._triton_entries(dev, width)
            return triton_graph.search(dev["x"], dev["links"], ent, q, k, width, self.metric, count, rules=rules,
                                       work=True)
        ent, count = self._metal_entries(dev, width)
        if self.gpu == "mlx":
            return graph_metal.mlx_search(dev["x"], dev["links"], ent, q, k, width, self.metric, count=count,
                                          rules=rules, work=True)
        return graph_metal.torch_search(dev["x"], dev["links"], ent, q, k, width, self.metric, self.dtype,
                                        count=count, rules=rules, work=True)

    def gpu_starts(self, width: int) -> int:
        """How many vectors siann's GPU search starts from at ``width``: as many as the width (spread; fewer where n is
        smaller), or cuVS's starting nodes for it."""
        if self.entries == "cuvs":
            from ._cpu import graph_cuvs_entries
            return len(graph_cuvs_entries(len(self.x), width, self.degree))
        return min(width, len(self.x))

    def _triton_entries(self, dev: dict, width: int):
        """The Triton search's entries for ``width`` on the device (kept), and their count where cuVS's starts are
        more than the width (None: the width)."""
        from . import triton_graph
        cuvs = self.entries == "cuvs"
        ent = dev["entries"].get((width, cuvs))
        if ent is None:
            ent = dev["entries"][(width, cuvs)] = (
                triton_graph.cuvs_entries(len(self.x), width, self.degree, dev["x"].device) if cuvs
                else triton_graph.entries(len(self.x), width, dev["x"].device))
        return ent, (int(ent.shape[0]) if cuvs else None)

    def _metal_entries(self, dev: dict, width: int):
        """The Metal search's entries for ``width`` on the device (kept), and their count where cuVS's starts
        are more than the width (None: the width)."""
        from . import graph_metal
        cuvs = self.entries == "cuvs"
        ent = dev["entries"].get((width, cuvs))
        if ent is None:
            e = graph_metal.cuvs_entries(len(self.x), width, self.degree) if cuvs else graph_metal.entries(len(self.x),
                                                                                                         width)
            if self.gpu == "mlx":
                import mlx.core as mx
                ent = mx.array(e)
            else:
                ent = to_torch(e, "mps")
            dev["entries"][(width, cuvs)] = ent
        return ent, (int(ent.shape[0]) if cuvs else None)

    @property
    def gpu_search(self) -> str:
        """What searches it on the GPU by default (the "gpu-graph" route): "siann", or the plug-in."""
        return "siann" if self.siann_gpu else self.plugin

    def search_label(self, using: str) -> str:
        """A GPU search, in the plan's words."""
        return self.gpu_label if using == "siann" else f"{PLUGIN_NAMES[using]}'s search"

    @property
    def gpu_label(self) -> str:
        """siann's GPU search, in the plan's words."""
        return "siann's Triton search" if triton_search(self.gpu) else "siann's Metal search"


    def links(self) -> np.ndarray:
        """The graph's links, (n, degree) int32 (DEGREE for siann's own; as built for an imported one; -1 for an
        empty slot): what a saved index keeps."""
        if self._links is None:
            self._links = np.asarray(self._cagra._graph, dtype=np.int32)
        return self._links

    def _gpu(self):
        if self._cagra is None:
            with self._lock:
                if self._cagra is None:
                    import mlx.core as mx
                    import mlxvs
                    x = self.x.astype(np.uint8) if self.dtype == "uint8" else self.x
                    rows = mx.contiguous(mx.array(x).astype(getattr(mx, self.dtype)))
                    self._cagra = mlxvs.CagraIndex(rows, mx.array(self.links()), METRICS[self.metric])
        return self._cagra

    def _on_device(self):
        """siann's GPU search's arrays: the rows (exact search's copy on CUDA where given, else bytes or float16),
        the links, and the entry vectors by width."""
        if self._dev is None:
            with self._lock:
                if self._dev is None:
                    x = self.x.astype(np.uint8) if self.dtype == "uint8" else self.x.astype(np.float16)
                    if self.gpu == "mlx":
                        import mlx.core as mx
                        dev = {"x": mx.array(x), "links": mx.array(self.gpu_links())}
                        mx.eval(dev["x"], dev["links"])
                    else:

                        from . import _backends
                        device = _backends.get("torch").device()
                        if triton_search(self.gpu) and self._rows is not None:
                            rows = self._rows()
                        else:
                            rows = _backends.to_torch(np.ascontiguousarray(x), device)
                        dev = {"x": rows, "links": to_torch(self.gpu_links(), device)}
                    dev["entries"] = {}
                    self._dev = dev
        return self._dev

    def _search_siann(self, q: np.ndarray, k: int, width: int, rules: tuple | None = None) -> np.ndarray:
        """Through siann's GPU search (Metal on Apple's GPU, Triton on NVIDIA GPUs), in calls sized by time
        (siann._pace)."""
        from ._pace import paced
        dev = self._on_device()
        d = self.x.shape[1]
        per_query = width * self.degree * d                           # roughly: each expansion's distances
        if triton_search(self.gpu):
            from . import triton_graph
            ent, count = self._triton_entries(dev, width)

            def call(a, b):
                return triton_graph.search(dev["x"], dev["links"], ent, q[a:b], k, width, self.metric, count,
                                           rules=rules)
        else:
            from . import graph_metal
            ent, count = self._metal_entries(dev, width)
            if self.gpu == "mlx":
                def call(a, b):
                    return graph_metal.mlx_search(dev["x"], dev["links"], ent, q[a:b], k, width, self.metric,
                                                  count=count, rules=rules)
            else:
                def call(a, b):
                    return graph_metal.torch_search(dev["x"], dev["links"], ent, q[a:b], k, width, self.metric,
                                                    self.dtype, count=count, rules=rules)
        return np.concatenate(paced((self.gpu, "graph", self.metric), len(q), per_query, 1 << 16, call,
                                    width=width))

    def search(self, q: np.ndarray, k: int, itopk: int | None = None, using: str | None = None,
               rules: tuple | None = None) -> np.ndarray:
        """The k nearest rows of x to each query on the GPU (int64, -1 where fewer than k were found), by
        ``using`` ("siann", "cuvs" or "mlxvs"; ``gpu_search`` by default), searching ``itopk`` candidates wide
        (that search's calibrated width by default). ``rules``: siann's Metal search's early-termination rules, as
        the core takes them ((None, None) for none); by default the CPU's where the GPU's width was calibrated with
        them (``kept_rules``)."""
        using = using or self.gpu_search
        width = itopk or self.itopk or 64
        width = max(int(width), k)
        if using == "siann":                     # Metal: past threadgroup memory, its device-memory form
            if rules is None:
                rules = self.kept_rules()
            elif rules == (None, None):
                rules = None
            return self._search_siann(q, k, width, rules)
        if using == "cuvs":
            return self._search_cuvs(q, k, width)
        import mlx.core as mx

        from ._memory import budget
        step = max(1024, budget("mlx") // (64 * width + 4 * self.degree * width) // 1024 * 1024)
        cagra = self._gpu()
        out = []
        for s in range(0, len(q), step):
            ids, _ = cagra.search(mx.array(q[s:s + step]), k, itopk_size=width)
            mx.eval(ids)
            out.append(np.asarray(ids, dtype=np.int64))
        return np.concatenate(out) if len(out) > 1 else out[0]

    def _search_cuvs(self, q: np.ndarray, k: int, width: int) -> np.ndarray:
        """Through cuVS's search: of cuVS's own index where cuVS built the graph, otherwise of one made from the
        links (siann._cuvs.Cagra.from_links), in calls sized by time."""
        from ._pace import paced
        if self._cuvs is None:
            with self._lock:
                if self._cuvs is None:
                    from ._cuvs import Cagra
                    self._cuvs = Cagra.from_links(self.x, self.links(), self.metric)
        cuvs = self._cuvs
        per_query = width * self.degree * self.x.shape[1]
        return np.concatenate(paced(("cuvs", "graph", self.metric), len(q), per_query, 1 << 16,
                                    lambda a, b: cuvs.search(q[a:b], k, width), width=width))

    def search_cpu(self, q: np.ndarray, k: int, ef: int | None = None) -> np.ndarray:
        """The k nearest rows of x to each query on the CPU, by siann's own graph search with ``ef`` candidates
        (the calibrated number by default); -1 where fewer than k were found. Through the IVF's core where the graph
        belongs to one (siann._ivf.IVF.graph), as every CPU search runs."""
        width = max(int(ef or self.ef or 64), k)
        if self._core is None:
            raise RuntimeError("a graph searches on the CPU through its IVF's core: set it as an IVF's graph first")
        return self._core().rows(np.ascontiguousarray(q, dtype=np.float32), k, "cpu-graph", width)

    def grown(self, x: np.ndarray, storage: str, gpu: str | None, rows=None) -> Graph:
        """A new graph over ``x``, which is this graph's vectors followed by new ones, the new ones linked in by
        siann's extend (siann._graph_build.extend_links) without a rebuild, whoever built this graph; this one is
        left as it was, for searches still using it. ``storage`` is the index's now (bytes become float where an
        added vector is not bytes), ``gpu`` the GPU backend that searches it now (None once the index outgrew the GPU),
        ``rows`` as for a new Graph."""
        from ._graph_build import extend_links
        t = time.perf_counter()
        links = extend_links(x, self.links(), self.metric)
        g = Graph(x, self.metric, storage, links=links, gpu=gpu, rows=rows, builder=self.builder_choice,
                  searcher=self.searcher)
        g.builder, g.build_seconds, g.knn_scan = self.builder, self.build_seconds, self.knn_scan
        g.extends, g.extend_seconds = self.extends + 1, time.perf_counter() - t
        g.itopk, g.ef, g.entries, g.stop, g.terminus = self.itopk, self.ef, self.entries, self.stop, self.terminus
        g.gpu_stop, g.gpu_terminus = self.gpu_stop, self.gpu_terminus
        if self.layers is not None:                       # the new rows on layer 0 alone
            levels = np.zeros(len(x), dtype=np.uint32)
            levels[:len(self.layers["levels"])] = self.layers["levels"]
            g.layers = {**self.layers, "levels": levels}
        return g

