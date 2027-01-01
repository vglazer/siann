"""siann: fast nearest-neighbor search on any CPU and on Apple and NVIDIA GPUs (and exact search on TPUs), with few dependencies.

``siann.Index(xb, metric)`` builds an index over dense base vectors and ``index.search(xq, k)`` returns each
query's k nearest, exactly; ``siann.Index(xb, metric, recall=0.95)`` builds an IVF and a CAGRA graph instead,
where they are faster, calibrated to that recall (``calibration_queries=`` at the build, or ``index.calibrate``
later, calibrates on representative queries). Each batch size runs where siann's defaults send it, or where
``index.tune()`` measured it fastest: on the CPU (siann's Rust code, with a BLAS it calls) or on the GPU (siann's Metal kernels through MLX or
PyTorch's MPS backend on Apple's GPU, its Triton kernels through PyTorch on NVIDIA GPUs; ``backend=`` chooses the
framework). cuVS is an optional plug-in for building and searching graphs (``graph_builder=``,
``graph_search=``), and ``siann.read_cagra`` reads a CAGRA graph cuVS built, as built, on any machine; ``siann.convert`` carries a graph between
FAISS's and cuVS's formats.
``index.add``, ``index.remove`` and ``index.recluster`` change an index, which may start empty; ``index.save`` and
``siann.Index.load`` keep it, on any machine; ``index.plan`` says what was chosen and why.
"""
from importlib.metadata import version as _version

from . import (
           _build,  # noqa: F401  (first: checks the processor before the Rust extension loads)
           _threads,  # noqa: F401  (then: siann's threads sized, before any search)
)
from ._convert import convert
from ._index import (
           METRICS,
           CagraGraph,
           GraphStats,
           GraphTrace,
           Index,
           Plan,
           SearchResult,
           read_cagra,
)
from ._index import _gpu_available as gpu_available

__version__ = _version("siann")
__all__ = [
           "METRICS",
           "CagraGraph",
           "GraphStats",
           "GraphTrace",
           "Index",
           "Plan",
           "SearchResult",
           "__version__",
           "convert",
           "gpu_available",
           "read_cagra",
]
