"""The GPU backends: each gives siann's GPU searches the same few operations, so that the code above them does not
depend on which runs them. "mlx" is MLX on Apple silicon; "torch" is PyTorch on Apple's GPU (MPS), siann's
Metal kernels through torch.mps.compile_shader. Each backend finds the same distances as exact search on the
CPU; among vectors tied at the k-th distance it may return any, and siann.Index orders what it returns by exact
score and index (python/tests/test_backends.py and benchmarks/check_kernels.py check them against NumPy).

Operations: whether the backend finds a GPU, its name in the plan, the GPU's recommended working set and the memory
free now (for the memory budget), emptying its buffer cache, a device copy of a collection and exact search on it (k nearest,
int64 indices), each row's nearest centroid (for building the IVF), and the GPU IVF over a built
set of lists."""
from __future__ import annotations

import functools

import numpy as np


class Backend:
    """One GPU backend. Subclasses fill in each operation; ``name`` is the ``backend=`` value that selects it."""

    name = ""
    build_device = ""            # what siann.ivf_build calls this backend's device ("mlx", "torch")
    max_tile = 256               # queries per exact-search call at most (fewer by the memory budget and siann._pace)

    def available(self) -> bool:
        """Whether this backend is installed and finds a GPU (checked once per process)."""
        raise NotImplementedError

    @property
    def label(self) -> str:
        """The backend's name in the plan."""
        raise NotImplementedError

    def missing(self) -> str:
        """What to say when ``gpu=`` names this backend and it finds no GPU."""
        return f"{self.label} finds no GPU"

    def working_set(self) -> int | None:
        """The GPU's recommended working set in bytes, or None where the backend does not report one."""
        return None

    def free(self) -> int | None:
        """GPU memory free for siann's next call, in bytes, read now; None where the backend does not report it
        (Apple's GPU shares the machine's memory, so its working set is the bound there)."""
        return None

    def clear_cache(self) -> None:
        """Empties the backend's cache of freed buffers."""

    def copy(self, x: np.ndarray, metric: str):
        """A device copy of the rows of x, with what exact search by ``metric`` needs beside them."""
        raise NotImplementedError

    def exact(self, copy, q: np.ndarray, k: int, metric: str, tile: int) -> np.ndarray:
        """Each query's k nearest rows of the copied collection (int64; any of those tied at the k-th distance),
        at most ``tile`` queries per GPU call."""
        raise NotImplementedError

    def nearest(self, x: np.ndarray, c: np.ndarray, metric: str, tile: int) -> np.ndarray:
        """Each row of x's nearest row of c (int64), exactly."""
        copy = self.copy(np.ascontiguousarray(c, dtype=np.float32), metric)
        return np.concatenate([self.exact(copy, x[s:s + tile], 1, metric, tile)[:, 0]
                               for s in range(0, len(x), tile)]).astype(np.int64)

    def ivf(self, x: np.ndarray, built, metric: str, lists: str):
        """The GPU IVF over the lists ``built`` (siann.ivf_build), stored as ``lists`` ("float16" or "uint8")."""
        raise NotImplementedError

    @property
    def approximate(self) -> bool:
        """Whether this device runs siann's approximate searches and builds (the IVF, graphs): every GPU but a
        TPU, which runs exact search alone (siann.tpu)."""
        return True

    def exact_supports(self, metric: str, k: int) -> bool:
        """Whether exact search by ``metric`` (siann's kernel metric: cosine as "ip") for k neighbors runs here."""
        return True


class MLX(Backend):
    name, build_device = "mlx", "mlx"

    @functools.cache  # noqa: B019 (one instance per process)
    def available(self) -> bool:
        try:
            import mlx.core as mx
            return bool(mx.metal.is_available())
        except Exception:  # noqa: BLE001 (any failure to load or query MLX means no usable GPU)
            return False

    @property
    def label(self) -> str:
        return "MLX"

    def working_set(self) -> int | None:
        try:
            import mlx.core as mx
            info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            return int(info["max_recommended_working_set_size"])
        except Exception:  # noqa: BLE001 (no GPU, or an MLX without the call: no limit known)
            return None

    def clear_cache(self) -> None:
        import mlx.core as mx
        mx.clear_cache()

    def copy(self, x, metric):
        import mlx.core as mx

        from ._memory import cap_mlx_cache
        cap_mlx_cache()
        a = mx.array(x)
        mx.eval(a)
        return a

    def exact(self, copy, q, k, metric, tile):
        from .exact_mlx import mlx_knn
        return np.asarray(mlx_knn(copy, q, k, metric, tile=tile), dtype=np.int64)

    def nearest(self, x, c, metric, tile):
        import mlx.core as mx

        from .exact_mlx import knn
        cm = mx.array(c)
        cn = mx.sum(cm * cm, axis=1) if metric == "l2" else None
        out = []
        for s in range(0, len(x), tile):
            r = knn(mx.array(x[s:s + tile]), cm, cn, 1, metric)
            mx.eval(r)
            out.append(np.array(r)[:, 0])
        return np.concatenate(out).astype(np.int64)

    def ivf(self, x, built, metric, lists):
        from ._memory import cap_mlx_cache
        from .ivf_mlx import GpuIVF
        cap_mlx_cache()
        return GpuIVF(x, built.nlist, metric, lists, built=built)


class Torch(Backend):
    """PyTorch on Apple's GPU (MPS: siann's Metal kernels) or on an NVIDIA GPU (CUDA: cuBLAS and siann's Triton
    kernels, siann.triton_kernels; the IVF by siann.ivf_triton, graphs by siann.triton_graph), whichever PyTorch
    finds, Apple's first. ``SIANN_TORCH_DEVICE`` (for tests) names the device, "cpu"
    included, where the CUDA code runs under Triton's interpreter (TRITON_INTERPRET=1)."""
    name, build_device = "torch", "torch"

    @functools.cache  # noqa: B019 (one instance per process)
    def device(self) -> str | None:
        """"mps", "cuda", "tpu" (TorchTPU: siann.tpu), or None where PyTorch is missing or finds none
        of them (checked once per process)."""
        import os
        forced = os.environ.get("SIANN_TORCH_DEVICE")
        try:
            import torch
            if forced:
                return forced
            if torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
            from . import tpu
            return "tpu" if tpu.available() else None
        except Exception:  # noqa: BLE001 (any failure to load or query PyTorch means no usable GPU)
            return None

    def available(self) -> bool:
        return self.device() is not None

    @property
    def nvidia(self) -> bool:
        """Whether siann's NVIDIA code serves this device (cuBLAS and its Triton kernels): CUDA, or PyTorch's CPU
        device under Triton's interpreter, as tests run it (SIANN_TORCH_DEVICE=cpu). Every device-specific choice
        asks this rather than "not MPS", so that another device is never taken for NVIDIA."""
        return self.device() in ("cuda", "cpu")

    @property
    def approximate(self) -> bool:
        return self.device() != "tpu"

    def exact_supports(self, metric: str, k: int) -> bool:
        if self.device() == "tpu":
            from . import tpu
            return tpu.supports(metric, k)
        return True

    @property
    def max_tile(self) -> int:
        """On CUDA a call takes as many queries as the budget allows (up to 4,096): each call pays its copies,
        launches and final merge, a fifth of a T4's time for 1,000 queries in calls of 256."""
        return 256 if self.device() == "mps" else 4096

    @property
    def label(self) -> str:
        return {"mps": "PyTorch (MPS)", "cuda": "PyTorch (CUDA)", "tpu": "PyTorch (TPU)"}.get(
            self.device(), f"PyTorch ({self.device()})")

    def missing(self) -> str:
        return "PyTorch finds no GPU (is PyTorch installed? pip install siann[torch])"

    def working_set(self) -> int | None:
        try:
            import torch
            if self.device() == "mps":
                return int(torch.mps.recommended_max_memory())
            if self.device() == "tpu":
                return int(torch.tpu.get_device_properties(0).hbm_bytes_per_chip)
            return int(torch.cuda.mem_get_info()[1]) if self.device() == "cuda" else None
        except Exception:  # noqa: BLE001 (no limit known)
            return None

    def free(self) -> int | None:
        """On CUDA, what the driver reports free plus what PyTorch's allocator holds unused (its own cache, which
        siann's next call can reuse): another process on the same GPU then gets smaller calls, not an
        out-of-memory error."""
        if self.device() != "cuda":
            return None
        try:
            import torch
            return int(torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        except Exception:  # noqa: BLE001 (no reading: the working set bounds it)
            return None

    def clear_cache(self) -> None:
        import torch
        if self.device() == "mps":
            torch.mps.empty_cache()
        elif self.device() == "cuda":
            torch.cuda.empty_cache()

    def copy(self, x, metric):
        if self.device() == "tpu":
            from . import tpu
            return tpu.copy(x, metric)
        if self.nvidia:
            from .triton_kernels import copy
            return copy(x, metric, self.device())
        xt = to_torch(x, "mps")
        return xt, ((xt * xt).sum(1) if metric == "l2" else None)

    def exact(self, copy, q, k, metric, tile):
        if self.device() == "tpu":
            from . import tpu
            return tpu.knn(copy, q, k)
        if self.nvidia:
            from ._pace import paced
            from .triton_kernels import knn
            work = copy["n"] * copy["x"].shape[1]
            return np.concatenate(paced(("torch cuda exact", metric), len(q), work, tile,
                                        lambda a, b: knn(copy, q[a:b], k, metric)))
        from .torch_kernels import torch_knn
        xt, norms = copy
        return torch_knn(xt, norms, q, k, metric, tile=tile)

    def nearest(self, x, c, metric, tile):
        if self.nvidia or self.device() == "tpu":
            return super().nearest(x, c, metric, tile)

        from .torch_kernels import torch_knn
        ct = to_torch(np.ascontiguousarray(c, dtype=np.float32), "mps")
        norms = (ct * ct).sum(1) if metric == "l2" else None
        return np.concatenate([torch_knn(ct, norms, x[s:s + tile], 1, metric, tile=tile)[:, 0]
                               for s in range(0, len(x), tile)])

    def ivf(self, x, built, metric, lists):
        if self.device() == "tpu":
            raise RuntimeError("a TPU runs exact search alone: the IVF searches on the CPU")
        if self.nvidia:
            from .ivf_triton import CudaIVF
            return CudaIVF(x, built, metric, lists, device=self.device())
        from .ivf_torch import TorchIVF
        return TorchIVF(x, built.centroids, metric, built=built, lists=lists)


BACKENDS = {b.name: b for b in (MLX(), Torch())}


def to_torch(a: np.ndarray, device: str):
    """``a`` as a PyTorch tensor on ``device``. The index's own vectors are read-only (siann._memory.lend), which
    torch.from_numpy warns of, since a tensor sharing them could be written; siann only reads them, and copies
    them to the GPU, so the warning is silenced here alone."""
    import warnings

    import torch
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        t = torch.from_numpy(a)
    return t.to(device)


def get(name: str | None) -> Backend:
    """The backend ``name`` ("mlx" or "torch"; None: "mlx")."""
    return BACKENDS[name or "mlx"]


def default() -> str | None:
    """The backend ``backend="auto"`` takes: MLX where it finds a GPU, otherwise PyTorch, otherwise none. PyTorch is
    only imported when MLX finds no GPU."""
    return next((b.name for b in BACKENDS.values() if b.available()), None)
