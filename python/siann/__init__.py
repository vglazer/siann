"""siann: fast nearest-neighbor search on any CPU and on Apple and NVIDIA GPUs, with few dependencies.

``siann.Index(xb, metric)`` builds an index over dense base vectors and ``index.search(xq, k)`` returns each
query's k nearest, exactly; ``siann.Index(xb, metric, recall=0.95)`` builds an IVF and a CAGRA graph instead,
where they are faster, calibrated to that recall (``calibration_queries=`` at the build, or ``index.calibrate``
later, calibrates on representative queries). Each search runs where it was measured fastest for its batch size:
on the CPU (siann's Rust code, with a BLAS it calls) or on the GPU (siann's Metal kernels through MLX or
PyTorch's MPS backend on Apple's GPU, its Triton kernels through PyTorch on NVIDIA GPUs; ``backend=`` chooses the
framework). cuVS and mlxvs are optional plug-ins for building and searching graphs (``graph_builder=``,
``graph_search=``). ``index.add``, ``index.remove`` and ``index.recluster`` change an index, which may start
empty; ``index.save`` and ``siann.Index.load`` keep it, on any machine; ``index.plan`` says what was chosen and
why. ``siann.tune`` measures a profile of where exact search runs on your hardware.
"""
from importlib.metadata import version as _version

from . import (
           _build,  # noqa: F401  (first: checks the processor before the Rust extension loads)
           _threads,  # noqa: F401  (then: siann's threads sized, before any search)
)
from ._index import METRICS, GraphStats, Index, Plan, SearchResult
from ._index import _gpu_available as gpu_available
from ._profile import DEFAULT as DEFAULT_PROFILE
from ._profile import Profile, tune, use_profile

__version__ = _version("siann")
__all__ = [
           "DEFAULT_PROFILE",
           "METRICS",
           "GraphStats",
           "Index",
           "Plan",
           "Profile",
           "SearchResult",
           "__version__",
           "gpu_available",
           "tune",
           "use_profile",
]
