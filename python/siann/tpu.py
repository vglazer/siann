"""Exact search on a Google TPU, from PyTorch: siann's Pallas kernel (siann.pallas_kernels), called
through TorchTPU's ``torch.tpu.pallas.jax_op``, which runs a JAX function on PyTorch tensors on the device "tpu".

``copy`` puts the base on the TPU once, padded to the kernel's base block, with each row's term of the score (L2
its squared norm, inner product zero; cosine arrives as inner product over unit vectors). ``knn`` pads each batch of
queries to one of ``BUCKETS`` (larger batches go in calls of the largest), so that a new batch size never compiles
the kernel again: a compile takes 0.3-1.5 s, a search of 1,000 queries over a million vectors about 18 ms. The
kernel computes at full float32 precision and finds exact search's neighbors (ties by index). L1, L-infinity and
k above ``pallas_kernels.KP`` have no TPU kernel: they are refused here, and the index searches them on the CPU.

The device, the wrapper and Pallas's interpreter are module names (``DEVICE``, ``jax_op``, ``INTERPRET``) so that
tests run all of this on PyTorch's CPU device, without a TPU.
"""
from __future__ import annotations

import functools

import numpy as np

DEVICE = "tpu"
BUCKETS = (128, 1024, 4096)          # queries per call, padded up to the nearest: each size compiles once
INTERPRET = False                    # Pallas's interpreter (tests, on PyTorch's CPU device)
METRICS = ("l2", "ip")


def jax_op(name: str, fn):
    """TorchTPU's wrapper: ``fn`` (a JAX function, its arguments annotated) as an operation on PyTorch tensors."""
    import torch
    return torch.tpu.pallas.jax_op(name, fn)


def available() -> bool:
    """Whether PyTorch finds a TPU through TorchTPU (and JAX, which runs the kernel, is installed)."""
    try:
        import importlib.util

        import torch
        if importlib.util.find_spec("jax") is None:
            return False
        try:
            import torch_tpu  # noqa: F401 (registers the device "tpu" where autoloading does not)
        except ImportError:
            pass
        torch.ones(1, device="tpu")
        return hasattr(torch, "tpu") and hasattr(torch.tpu, "pallas")
    except Exception:  # noqa: BLE001 (no TorchTPU, no TPU, or one it cannot use)
        return False


def supports(metric: str, k: int) -> bool:
    """Whether the TPU's kernel searches by ``metric`` (siann's kernel metric: cosine as "ip") for k neighbors."""
    from .pallas_kernels import KP
    return metric in METRICS and 1 <= k <= KP


def copy(x: np.ndarray, metric: str) -> dict:
    """The base on the TPU, padded to the kernel's base block, with each row's term of the score."""
    import torch

    from .pallas_kernels import pad_base
    xp, norms = pad_base(np.ascontiguousarray(x, dtype=np.float32), metric)
    return {"x": torch.from_numpy(xp).to(DEVICE), "norms": torch.from_numpy(norms).to(DEVICE), "n": len(x),
            "metric": metric, "d": x.shape[1]}


@functools.cache
def _op(k: int, interpret: bool):
    """The kernel for k neighbors as a PyTorch operation (one per k: k fixes the kernel's shape)."""
    import jax

    from .pallas_kernels import knn

    def run(x, norms, q):
        return knn(x, norms, q, k, interpret=interpret)
    # TorchTPU's jax_op reads the annotations and evaluates any that are strings in the module's globals, where jax
    # is not (it is imported here, being optional): give them as the objects themselves, not as this module's
    # string annotations (from __future__ import annotations).
    run.__annotations__ = {"x": jax.Array, "norms": jax.Array, "q": jax.Array, "return": jax.Array}
    return jax_op(f"siann::tpu_knn_k{k}", run)


def bucket(n: int) -> int:
    """The padded size of a call of n queries: the smallest bucket that holds them."""
    return next(b for b in BUCKETS if n <= b)


def knn(copy: dict, q: np.ndarray, k: int) -> np.ndarray:
    """Each query's k nearest rows of the copied base (int64, nearest first, ties by index)."""
    import torch
    if not supports(copy["metric"], k):
        raise ValueError(f"the TPU's exact search is for L2 and inner product, k up to 128: not "
                         f"{copy['metric']!r} with k = {k}")
    q = np.ascontiguousarray(q, dtype=np.float32)
    op = _op(min(k, copy["n"]), INTERPRET)
    out = []
    for s in range(0, len(q), BUCKETS[-1]):
        part = q[s:s + BUCKETS[-1]]
        padded = np.zeros((bucket(len(part)), q.shape[1]), dtype=np.float32)
        padded[:len(part)] = part
        found = op(copy["x"], copy["norms"], torch.from_numpy(padded).to(DEVICE))
        out.append(found.cpu().numpy()[:len(part)].astype(np.int64))
    rows = np.concatenate(out) if out else np.zeros((0, k), dtype=np.int64)
    if rows.shape[1] < k:                                    # fewer vectors than k: -1 for the rest
        rows = np.concatenate([rows, np.full((len(rows), k - rows.shape[1]), -1, dtype=np.int64)], axis=1)
    return rows
