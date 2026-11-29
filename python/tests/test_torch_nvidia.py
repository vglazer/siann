"""siann.Index through PyTorch's NVIDIA path (gpu="torch" on CUDA): exact search on the GPU, every metric,
identical to the CPU's; fewer vectors than k; an IVF index built through the backend and searched on the CPU,
where the backend has no GPU IVF. Runs where that path is active: on an NVIDIA GPU, or on PyTorch's CPU device
under Triton's interpreter (SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1, as CI runs it)."""
import siann
from siann import _backends

import numpy as np
import pytest

torch_backend = _backends.get("torch")
pytestmark = pytest.mark.skipif(not torch_backend.available() or torch_backend.device() == "mps",
                                reason="PyTorch's NVIDIA path is not active (no CUDA, no SIANN_TORCH_DEVICE)")


@pytest.mark.parametrize("metric", siann.METRICS)
def test_exact_on_the_gpu_matches_the_cpu(metric):
    rng = np.random.default_rng(5)
    xb = rng.standard_normal((5000, 24), dtype=np.float32)
    xq = rng.standard_normal((70, 24), dtype=np.float32)
    index = siann.Index(xb, metric, gpu="torch")
    gpu, cpu = index.search(xq, 10, device="gpu"), index.search(xq, 10, device="cpu")
    assert np.array_equal(gpu.indices, cpu.indices)
    assert np.allclose(gpu.scores, cpu.scores, rtol=1e-5)


def test_fewer_than_k():
    rng = np.random.default_rng(6)
    res = siann.Index(rng.standard_normal((3, 8), dtype=np.float32), "l1", gpu="torch").search(
        rng.standard_normal((2, 8), dtype=np.float32), 5, device="gpu")
    assert (res.indices[:, 3:] == -1).all() and sorted(res.indices[0, :3]) == [0, 1, 2]


def test_the_ivf_searches_on_the_cpu():
    rng = np.random.default_rng(7)
    xb = rng.standard_normal((8000, 16), dtype=np.float32)
    xq = rng.standard_normal((200, 16), dtype=np.float32)
    index = siann.Index(xb, "l2", gpu="torch", recall=0.9, calibration_queries=xq, kind="ivf")
    assert all(index._ivf_path(b, None).startswith("cpu") for b in (1, 64, 4096))
    assert "the IVF and the graph on the CPU" in str(index.plan)
    truth = siann.Index(xb, "l2").search(xq, 10).indices
    found = index.search(xq, 10).indices
    assert np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth, strict=True)]) >= 0.85


@pytest.mark.parametrize("k", [1, 10, 33])
def test_selection_kernel_orders_by_distance_then_column(k):
    from siann.triton_kernels import select_k

    import torch
    rng = np.random.default_rng(k)
    d = rng.integers(-3, 4, (45, 3000)).astype(np.float32)        # negative values, and ties everywhere
    d[:, :5] = -0.0                                                 # signed zeros tie with +0.0
    got = select_k(torch.from_numpy(d).to(torch_backend.device()), k).cpu().numpy()
    want = np.stack([np.lexsort((np.arange(d.shape[1]), row + 0.0))[:k] for row in d])
    assert np.array_equal(got, want)
