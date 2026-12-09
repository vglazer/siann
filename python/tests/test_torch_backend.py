"""backend="torch": siann.Index on PyTorch's MPS backend, the same results as on MLX. Skipped where PyTorch is not
installed or finds no Apple GPU (as in CI); the GPU tests run locally before each release."""
import subprocess
import sys

import siann
from siann import _index

import numpy as np
import pytest

torch_only = pytest.mark.skipif(not _index._torch_gpu(), reason="PyTorch with an Apple GPU (MPS) not available")
both = pytest.mark.skipif(not (_index._torch_gpu() and _index._mlx_gpu()), reason="needs MLX and PyTorch on MPS")


def clustered(n, d, seed):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((max(20, n // 400), d), dtype=np.float32)
    return c[rng.integers(0, len(c), n)] + 0.3 * rng.standard_normal((n, d), dtype=np.float32)


def same_up_to_ties(a, b, sa, sb):
    """The same neighbors in every row, or neighbors whose scores tie."""
    np.testing.assert_allclose(sa, sb, rtol=1e-5, atol=1e-5)
    assert (a == b).mean() > 0.99


def test_refuses_an_unknown_backend():
    with pytest.raises(ValueError, match="backend must be one of"):
        siann.Index(clustered(100, 4, 0), "l2", backend="cuda")


@both
@pytest.mark.parametrize("metric", siann.METRICS)
def test_exact_search_matches_mlx(metric):
    x, q = clustered(20_000, 16, 1), clustered(200, 16, 2)
    for b in (1, 200):
        t = siann.Index(x, metric, backend="torch").search(q[:b], 10, device="gpu")
        m = siann.Index(x, metric, backend="mlx").search(q[:b], 10, device="gpu")
        same_up_to_ties(t.indices, m.indices, t.scores, m.scores)


@both
@pytest.mark.parametrize("metric", ["l2", "l1", "linf", "cosine", "ip"])
def test_the_ivf_on_the_same_lists_matches_mlx(tmp_path, metric):
    x = clustered(30_000, 24, 3)
    q = x[:300] + 0.05
    built = siann.Index(x, metric, recall=0.9, kind="ivf", backend="mlx")
    built.save(tmp_path / "i.siann")
    on_torch = siann.Index.load(tmp_path / "i.siann", backend="torch")
    for b in (1, 300):
        t, m = on_torch.search(q[:b], 10, device="gpu"), built.search(q[:b], 10, device="gpu")
        np.testing.assert_allclose(t.scores, m.scores, rtol=1e-3, atol=1e-3)       # MLX ranks in float16
    big = on_torch._ivf.search(q, 10, on_torch.nprobe, "gpu-list")
    assert (big == on_torch._ivf.search(q, 10, on_torch.nprobe, "gpu-query")).mean() > 0.99


@torch_only
def test_builds_searches_and_changes_without_mlx():
    code = """
import sys
import numpy as np
import siann
x = np.random.default_rng(0).standard_normal((20000, 16), dtype=np.float32)
index = siann.Index(x, "l2", recall=0.9, kind="ivf", backend="torch")
index.search(x[:100], 10, device="gpu")
index.add(x[:50] + 0.1)
index.remove([3])
assert "backend: PyTorch" in str(index.plan)
assert "mlx" not in sys.modules and "mlx.core" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@torch_only
def test_recall_on_torch(tmp_path):
    x = clustered(30_000, 24, 4)
    q = x[:300] + 0.05
    truth = siann.Index(x, "l2").search(q, 10, device="cpu").indices
    index = siann.Index(x, "l2", recall=0.9, kind="ivf", backend="torch")
    found = index.search(q, 10, device="gpu").indices
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, truth)]) >= 0.85
    index.save(tmp_path / "t.siann")
    again = siann.Index.load(tmp_path / "t.siann", backend="torch").search(q, 10, device="gpu").indices
    np.testing.assert_array_equal(again, found)


def test_gpu_was_renamed_backend():
    x = clustered(100, 4, 0)
    for call in (lambda: siann.Index(x, "l2", gpu="torch"), lambda: siann.tune(x, gpu="torch"),
                 lambda: siann.Index.load("index.siann", gpu="torch")):
        with pytest.raises(TypeError, match="takes backend=.*called gpu= before siann 1.0"):
            call()


@both
@pytest.mark.parametrize("metric", siann.METRICS)
def test_exact_search_breaks_ties_by_row_as_the_cpu(metric):
    """Of vectors tied at the k-th distance, the GPU keeps those of the lower rows, as the CPU does: every vector
    here appears seven times, so ties straddle the k-th place in nearly every row (before the fix, 485-500 of 500
    rows differed)."""
    rng = np.random.default_rng(0)
    base = np.rint(rng.standard_normal((3000, 8)) * 2).astype(np.float32)
    x = np.ascontiguousarray(np.repeat(base, 7, axis=0)[rng.permutation(21_000)])
    q = np.rint(rng.standard_normal((300, 8)) * 2).astype(np.float32)
    cpu = siann.Index(x, metric, device="cpu").search(q, 10, path="cpu-exact")
    for backend in ("mlx", "torch"):
        gpu = siann.Index(x, metric, backend=backend).search(q, 10, path="gpu-exact")
        np.testing.assert_array_equal(gpu.indices, cpu.indices)


@both
def test_the_ivf_on_the_gpu_breaks_ties_by_row_as_the_cpu():
    """The GPU IVF's scans (query-major and list-major, MLX and PyTorch) keep, of vectors tied in distance, those
    of the lower rows, as the CPU's IVF does (before the fix, 470-493 of 500 rows differed on these data)."""
    rng = np.random.default_rng(0)
    base = np.rint(rng.standard_normal((3000, 8)) * 2).astype(np.float32)
    x = np.ascontiguousarray(np.repeat(base, 7, axis=0)[rng.permutation(21_000)])
    q = np.rint(rng.standard_normal((300, 8)) * 2).astype(np.float32)
    for backend in ("mlx", "torch"):
        index = siann.Index(x, "l2", recall=0.9, kind="ivf", calibration_queries=q[:200], backend=backend)
        cpu = index.search(q, 10, path="cpu-query").indices
        for path in ("gpu-query", "gpu-list"):
            np.testing.assert_array_equal(index.search(q, 10, path=path).indices, cpu)



READ_ONLY = """
import warnings
import numpy as np
import siann
import siann.ivf_build
rng = np.random.default_rng(3)
xb, xq = rng.standard_normal((5000, 16), dtype=np.float32), rng.standard_normal((200, 16), dtype=np.float32)
xb.flags.writeable = xq.flags.writeable = False
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    if STEP == "k-means":                 # its step: the index's own vectors as queries
        siann.ivf_build.nearest(xb, xb[:50], "l2", device="torch")
    else:
        extra = {} if STEP == "exact" else {"recall": 0.9, "kind": STEP, "calibration_queries": xq}
        siann.Index(xb, "l2", backend="torch", **extra).search(xq, 10, device="gpu")
print(sum("not writable" in str(w.message) for w in seen))
"""


@torch_only
@pytest.mark.parametrize("step", ["k-means", "exact", "ivf", "graph"])
def test_read_only_vectors_and_queries_raise_no_warning(step):
    """PyTorch warns when given a read-only array (the index's own vectors are read-only, and queries may be):
    siann only reads them, so its builds and searches on MPS raise no such warning. Each step in a process of its
    own, as PyTorch shows the warning once a process, and a conversion that silences it uses up that once."""
    out = subprocess.run([sys.executable, "-c", f"STEP = {step!r}" + READ_ONLY], capture_output=True, text=True,
                         encoding="utf-8", check=True)
    assert out.stdout.split()[-1] == "0", out.stdout + out.stderr
    assert "not writable" not in out.stderr
