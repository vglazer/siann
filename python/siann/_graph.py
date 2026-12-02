"""A graph index: a CAGRA graph (NVIDIA cuVS's graph, 32 links per vector), built by siann's own builder
(siann._graph_build: on any machine) or by the GPU backend's plug-in (mlxvs on MLX, cuVS on NVIDIA GPUs: by
default where it is installed, for its faster builds), searched on the GPU by siann's own beam search
(siann.graph_metal on Apple's GPU, siann.triton_graph on NVIDIA GPUs) and, where the plug-in is installed, by its
search too, each calibrated to the target and routed to the batch sizes it is measured faster at; on the CPU by
siann's own graph search (siann._cpu.GraphIndex) anywhere. ``graph_builder=`` and ``graph_search=`` choose either explicitly. An IVF index
keeps one alongside its lists and routes to it the batch sizes it measured faster. The search widths (on the GPU,
``itopk``; on the CPU, ``ef``) are calibrated to the recall target as nprobe is. A saved index keeps the graph."""
from __future__ import annotations

import functools
import threading
import time

import numpy as np

DEGREE = 32              # links per vector, pruned from INTERMEDIATE, as in mlxvs's and cuVS's defaults
INTERMEDIATE = 64
MAX_ITOPK = 1024         # the widest GPU search calibration tries
MAX_EF = 1024            # the widest CPU search
METRICS = {"l2": "l2", "ip": "inner_product"}     # mlxvs's (and CAGRA's): cosine arrives as L2 on unit vectors
ALL_METRICS = ("l1", "l2", "linf", "ip")         # siann's own builder and searches: any of siann's metrics
CHOICES = ("auto", "siann", "mlxvs", "cuvs")     # graph_builder= and graph_search=
PLUGIN_NAMES = {"mlxvs": "mlxvs", "cuvs": "cuVS"}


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
    """The plug-in for the GPU backend: mlxvs on MLX, cuVS on PyTorch on an NVIDIA GPU, else none."""
    if gpu_backend == "mlx":
        return "mlxvs"
    return "cuvs" if triton_search(gpu_backend) else None


def plugin_missing(plugin: str, metric: str, gpu_backend: str | None) -> str | None:
    """Why ``plugin`` ("mlxvs" or "cuvs") cannot run for this graph, or None where it can."""
    return (mlxvs_missing if plugin == "mlxvs" else cuvs_missing)(metric, gpu_backend)


def check_choices(builder: str, search: str, metric: str, gpu_backend: str | None) -> None:
    """Refuses a graph_builder= or graph_search= that is not one of CHOICES, or that names a plug-in where it
    cannot run."""
    for name, value in (("graph_builder", builder), ("graph_search", search)):
        if value not in CHOICES:
            raise ValueError(f"{name} must be 'auto', 'siann', 'mlxvs' or 'cuvs', not {value!r}")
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
    return _backends.get("torch").device() not in (None, "mps")


class Graph:
    """A CAGRA graph over ``x`` (the IVF's vectors), searched by ``metric`` (any of ALL_METRICS), its rows stored
    as bytes where the IVF's lists are, else as float16 on the GPU and float32 on the CPU. Built (unless ``links``
    (n, DEGREE) are given, as when loading, or ``cagra``, an mlxvs index already built) by the GPU backend's
    plug-in (``plugin``: mlxvs on MLX, cuVS on NVIDIA GPUs) where ``builder`` names it, or is "auto" and the
    plug-in can (plugin_missing), otherwise by siann's own builder, which reuses ``ivf`` (the index's IVF over
    ``x``) for each vector's nearest, on ``gpu`` where given, else on the CPU; ``self.builder`` says which.
    ``gpu`` is also the backend that searches it on the GPU, by siann's search unless ``searcher`` names the
    plug-in, and by the plug-in's too where ``searcher`` is "auto" and it can. On PyTorch on an NVIDIA GPU
    siann's Triton search reads the rows ``rows()`` gives (exact search's copy of x, shared)."""

    def __init__(self, x: np.ndarray, metric: str, storage: str, links: np.ndarray | None = None, cagra=None,
                 ivf=None, gpu: str | None = None, rows=None, builder: str = "auto", searcher: str = "auto"):
        self.x, self.metric, self.storage = x, metric, storage
        self.gpu, self._rows, self.builder_choice, self.searcher = gpu, rows, builder, searcher
        self._dev = None                               # siann's GPU search: the rows, links and entries there
        self.dtype = "uint8" if storage == "uint8" else "float16"
        self.itopk = self.ef = None                    # the GPU's and the CPU's calibrated search widths
        self.itopk_plugin = None                       # the plug-in's, where both search on the GPU
        self.short: set[str] = set()                   # GPU searches whose widest falls short of the recall target
        # what the CPU's search reads: the rows as float32, or float16 copies (half the memory per distance); bytes
        # where the IVF stores bytes, whatever this says
        self.cpu_rows = "float32"
        self.plugin = plugin_for(gpu)
        self._cuvs = None                              # cuVS's index (siann._cuvs.Cagra), built or from the links
        self._links = None if links is None else np.ascontiguousarray(links, dtype=np.int32)
        self._cagra, self._cpu = cagra, None
        self._core = None                              # the IVF's core, once the graph belongs to an IVF
        self._lock = threading.Lock()
        self.build_seconds = 0.0
        self.extends, self.extend_seconds = 0, 0.0          # merges siann's extend linked new rows in at
        self.builder = f"mlxvs {mlxvs_version()}" if cagra is not None else None
        if cagra is None and links is None:
            t = time.perf_counter()
            by_plugin = self.plugin is not None and (builder == self.plugin or (
                builder == "auto" and plugin_missing(self.plugin, metric, gpu) is None))
            if by_plugin and self.plugin == "mlxvs":
                import mlxvs
                self._cagra = mlxvs.CagraIndex.build(x, graph_degree=DEGREE, metric=METRICS[metric],
                                                     intermediate_graph_degree=INTERMEDIATE, dtype=self.dtype)
                self.builder = f"mlxvs {mlxvs_version()}"
            elif by_plugin:
                from ._cuvs import Cagra, cuvs_version
                self._cuvs = Cagra.build(x, metric, DEGREE, INTERMEDIATE)
                self._links = self._cuvs.links()
                self.builder = f"cuVS {cuvs_version()}"
            else:
                from ._graph_build import build_links
                self._links, _ = build_links(x, metric, DEGREE, INTERMEDIATE, device="gpu" if gpu else "cpu",
                                             gpu=gpu, ivf=ivf)
                self.builder = "siann"
            self.build_seconds = time.perf_counter() - t

    @property
    def siann_gpu(self) -> bool:
        """Whether siann's own search runs on the GPU here: any GPU backend, any metric."""
        return self.gpu is not None and self.searcher in ("auto", "siann") and "siann" not in self.short

    @property
    def plugin_gpu(self) -> bool:
        """Whether the plug-in's search runs on the GPU here."""
        return (self.plugin is not None and self.searcher in ("auto", self.plugin) and self.plugin not in self.short
                and plugin_missing(self.plugin, self.metric, self.gpu) is None)

    @property
    def on_gpu(self) -> bool:
        """Whether the GPU can search it."""
        return self.siann_gpu or self.plugin_gpu

    @property
    def gpu_search(self) -> str:
        """What searches it on the GPU by default (the "gpu-graph" route): "siann", or the plug-in."""
        return "siann" if self.siann_gpu else self.plugin

    @property
    def both(self) -> bool:
        """Whether siann's and the plug-in's searches both run on the GPU (the plug-in's as the
        "gpu-plugin-graph" route)."""
        return self.siann_gpu and self.plugin_gpu

    def search_label(self, using: str) -> str:
        """A GPU search, in the plan's words."""
        return self.gpu_label if using == "siann" else f"{PLUGIN_NAMES[using]}'s search"

    @property
    def gpu_label(self) -> str:
        """siann's GPU search, in the plan's words."""
        return "siann's Triton search" if triton_search(self.gpu) else "siann's Metal search"

    @property
    def extendable(self) -> bool:
        """Whether new rows can be linked in without a rebuild: through mlxvs, where it may build."""
        return (self.plugin == "mlxvs" and self.builder_choice in ("auto", "mlxvs")
                and mlxvs_missing(self.metric, self.gpu) is None)

    def links(self) -> np.ndarray:
        """The graph's links, (n, DEGREE) int32: what a saved index keeps."""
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

    def _cpu_index(self):
        if self._cpu is None:
            with self._lock:
                if self._cpu is None:
                    from ._cpu import GraphIndex
                    links = np.ascontiguousarray(self.links(), dtype=np.int64)
                    d = self.x.shape[1]
                    if self.storage == "uint8":
                        self._cpu = GraphIndex(self.x, links, d, self.metric,
                                               np.ascontiguousarray(self.x.astype(np.uint8)), "uint8")
                    elif self.cpu_rows == "float16":
                        self._cpu = GraphIndex(self.x, links, d, self.metric, None, "float16")
                    else:
                        self._cpu = GraphIndex(self.x, links, d, self.metric)
        return self._cpu

    def _on_device(self):
        """siann's GPU search's arrays: the rows (exact search's copy on CUDA where given, else bytes or float16),
        the links, and the entry vectors by width."""
        if self._dev is None:
            with self._lock:
                if self._dev is None:
                    x = self.x.astype(np.uint8) if self.dtype == "uint8" else self.x.astype(np.float16)
                    if self.gpu == "mlx":
                        import mlx.core as mx
                        dev = {"x": mx.array(x), "links": mx.array(self.links())}
                        mx.eval(dev["x"], dev["links"])
                    else:
                        import torch

                        from . import _backends
                        device = _backends.get("torch").device()
                        if triton_search(self.gpu) and self._rows is not None:
                            rows = self._rows()
                        else:
                            rows = torch.from_numpy(np.ascontiguousarray(x)).to(device)
                        dev = {"x": rows, "links": torch.from_numpy(self.links()).to(device)}
                    dev["entries"] = {}
                    self._dev = dev
        return self._dev

    def _search_siann(self, q: np.ndarray, k: int, width: int) -> np.ndarray:
        """Through siann's GPU search (Metal on Apple's GPU, Triton on NVIDIA GPUs), in calls sized by time
        (siann._pace)."""
        from ._pace import paced
        dev = self._on_device()
        n, d = self.x.shape
        per_query = width * DEGREE * d                                # roughly: each expansion's distances
        if triton_search(self.gpu):
            from . import triton_graph
            ent = dev["entries"].get(width)
            if ent is None:
                ent = dev["entries"][width] = triton_graph.entries(n, width, dev["x"].device)

            def call(a, b):
                return triton_graph.search(dev["x"], dev["links"], ent, q[a:b], k, width, self.metric)
        else:
            from . import graph_metal
            ent = dev["entries"].get(width)
            if ent is None:
                e = graph_metal.entries(n, width)
                if self.gpu == "mlx":
                    import mlx.core as mx
                    ent = mx.array(e)
                else:
                    import torch
                    ent = torch.from_numpy(e).to("mps")
                dev["entries"][width] = ent
            if self.gpu == "mlx":
                def call(a, b):
                    return graph_metal.mlx_search(dev["x"], dev["links"], ent, q[a:b], k, width, self.metric)
            else:
                def call(a, b):
                    return graph_metal.torch_search(dev["x"], dev["links"], ent, q[a:b], k, width, self.metric,
                                                    self.dtype)
        return np.concatenate(paced((self.gpu, "graph", self.metric), len(q), per_query, 1 << 16, call))

    def search(self, q: np.ndarray, k: int, itopk: int | None = None, using: str | None = None) -> np.ndarray:
        """The k nearest rows of x to each query on the GPU (int64, -1 where fewer than k were found), by
        ``using`` ("siann", "mlxvs" or "cuvs"; ``gpu_search`` by default), searching ``itopk`` candidates wide
        (that search's calibrated width by default)."""
        using = using or self.gpu_search
        width = itopk or (self.itopk_plugin if using != "siann" and self.both else self.itopk) or 64
        width = max(int(width), k)
        if using == "siann":
            from .graph_metal import max_width
            return self._search_siann(q, k, min(width, max_width(q.shape[1])) if not triton_search(self.gpu) else width)
        if using == "cuvs":
            return self._search_cuvs(q, k, width)
        import mlx.core as mx

        from ._memory import budget
        step = max(1024, budget("mlx") // (64 * width + 4 * DEGREE * width) // 1024 * 1024)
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
        per_query = width * DEGREE * self.x.shape[1]
        return np.concatenate(paced(("cuvs", "graph", self.metric), len(q), per_query, 1 << 16,
                                    lambda a, b: cuvs.search(q[a:b], k, width)))

    def search_cpu(self, q: np.ndarray, k: int, ef: int | None = None) -> np.ndarray:
        """The k nearest rows of x to each query on the CPU, by siann's own graph search with ``ef`` candidates
        (the calibrated number by default); -1 where fewer than k were found. Through the IVF's core where the graph
        belongs to one (siann._ivf.IVF.graph), as every CPU search runs."""
        width = max(int(ef or self.ef or 64), k)
        if self._core is not None:
            return self._core().rows(np.ascontiguousarray(q, dtype=np.float32), k, "cpu-graph", width)
        found = np.asarray(self._cpu_index().search(np.ascontiguousarray(q, dtype=np.float32), k, width),
                           dtype=np.int64).reshape(len(q), k)
        found[found >= len(self.x)] = -1
        return found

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
        g.builder, g.build_seconds = self.builder, self.build_seconds
        g.extends, g.extend_seconds = self.extends + 1, time.perf_counter() - t
        g.itopk, g.ef, g.itopk_plugin = self.itopk, self.ef, self.itopk_plugin
        return g

    def extended(self, x: np.ndarray, rows: np.ndarray) -> Graph:
        """A new graph over ``x``, which is this graph's vectors followed by ``rows``, the rows linked in by mlxvs
        without a rebuild; this one is left as it was, for searches still using it."""
        import mlxvs
        old = self._gpu()
        copy = mlxvs.CagraIndex(old._dataset, old._graph, METRICS[self.metric])
        copy.extend(rows.astype(np.uint8) if self.dtype == "uint8" else rows)
        g = Graph(x, self.metric, self.storage, cagra=copy, gpu=self.gpu, rows=None, builder=self.builder_choice,
                  searcher=self.searcher)
        g.itopk, g.ef, g.itopk_plugin = self.itopk, self.ef, self.itopk_plugin
        return g
