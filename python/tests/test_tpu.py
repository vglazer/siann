"""siann's TPU path (siann.tpu) without a TPU: PyTorch's CPU device in place of "tpu", and a stand-in for TorchTPU's
jax_op that runs the same JAX function on the tensors' values, the kernel through Pallas's interpreter. Checks the
padding to fixed call sizes, the chunking of large batches, and the results against exact search in NumPy.
Skipped where JAX or PyTorch is not installed."""
import numpy as np
import pytest

# CI turns EncodingWarning into an error; JAX raises one itself when it first compiles, not the code under test
pytestmark = pytest.mark.filterwarnings("ignore::EncodingWarning")

pytest.importorskip("jax")
torch = pytest.importorskip("torch")

from siann import tpu


@pytest.fixture
def cpu_tpu(monkeypatch):
    """siann.tpu on PyTorch's CPU device, jax_op stood in for, the kernel interpreted; records each call's size."""
    import jax.numpy as jnp
    calls = []

    def stand_in(name, fn):
        def op(x, norms, q):
            calls.append(q.shape[0])
            return torch.from_numpy(np.array(fn(jnp.asarray(x.numpy()), jnp.asarray(norms.numpy()),
                                                  jnp.asarray(q.numpy()))))
        return op
    monkeypatch.setattr(tpu, "DEVICE", "cpu")
    monkeypatch.setattr(tpu, "INTERPRET", True)
    monkeypatch.setattr(tpu, "jax_op", stand_in)
    tpu._op.cache_clear()
    yield calls
    tpu._op.cache_clear()


def exact(x, q, k, metric):
    s = q.astype(np.float64) @ x.astype(np.float64).T
    d = (x.astype(np.float64) ** 2).sum(1)[None, :] - 2 * s if metric == "l2" else -s
    return np.stack([np.lexsort((np.arange(len(x)), row))[:k] for row in d])


def test_the_kernel_function_s_annotations_resolve_as_torchtpu_reads_them(monkeypatch):
    """TorchTPU's jax_op evaluates the function's annotations with inspect.signature(..., eval_str=True) in the
    module's globals; string annotations naming jax, imported lazily, failed there on a real TPU (NameError)."""
    import inspect

    import jax
    seen = []
    monkeypatch.setattr(tpu, "jax_op", lambda name, fn: seen.append(fn) or fn)
    tpu._op.cache_clear()
    try:
        tpu._op(10, True)
    finally:
        tpu._op.cache_clear()
    sig = inspect.signature(inspect.unwrap(seen[0]), eval_str=True)
    assert all(p.annotation is jax.Array for p in sig.parameters.values())
    assert sig.return_annotation is jax.Array


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_exact_search_on_the_tpu_path_matches_numpy(cpu_tpu, metric):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2500, 16), dtype=np.float32)
    q = rng.standard_normal((300, 16), dtype=np.float32)
    got = tpu.knn(tpu.copy(x, metric), q, 10)
    assert got.dtype == np.int64 and got.shape == (300, 10)
    assert np.array_equal(got, exact(x, q, 10, metric))
    assert cpu_tpu == [1024]                                        # 300 queries padded to the bucket of 1,024


def test_large_batches_go_in_calls_of_the_largest_bucket(cpu_tpu, monkeypatch):
    monkeypatch.setattr(tpu, "BUCKETS", (128, 256))
    rng = np.random.default_rng(2)
    x = rng.standard_normal((500, 8), dtype=np.float32)
    q = rng.standard_normal((600, 8), dtype=np.float32)
    got = tpu.knn(tpu.copy(x, "l2"), q, 5)
    assert cpu_tpu == [256, 256, 128]                               # 256 + 256 + 88 padded to 128
    assert np.array_equal(got, exact(x, q, 5, "l2"))


def test_fewer_vectors_than_k(cpu_tpu):
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    got = tpu.knn(tpu.copy(x, "l2"), np.zeros((1, 4), np.float32), 5)
    assert got.tolist() == [[0, 1, 2, -1, -1]]


def test_what_the_kernel_cannot_do_is_refused(cpu_tpu):
    assert tpu.supports("l2", 10) and tpu.supports("ip", 128)
    assert not tpu.supports("l1", 10) and not tpu.supports("l2", 129)
    with pytest.raises(ValueError, match="L2 and inner product"):
        tpu.copy(np.zeros((4, 4), np.float32), "linf")
    with pytest.raises(ValueError, match="k up to 128"):
        tpu.knn(tpu.copy(np.zeros((4, 4), np.float32), "l2"), np.zeros((1, 4), np.float32), 200)


@pytest.fixture
def tpu_index(cpu_tpu, monkeypatch):
    """siann.Index with backend="torch" seeing a TPU: PyTorch's backend reports the device "tpu", whose searches run
    as in cpu_tpu."""
    from siann import _backends
    torch_backend = _backends.get("torch")
    monkeypatch.setattr(torch_backend, "device", lambda: "tpu")
    return cpu_tpu


def test_an_exact_index_searches_on_the_tpu(tpu_index):
    import siann
    rng = np.random.default_rng(3)
    x = rng.standard_normal((3000, 16), dtype=np.float32)
    q = rng.standard_normal((200, 16), dtype=np.float32)
    for metric in ("l2", "cosine", "ip"):
        index = siann.Index(x, metric, backend="torch")
        assert "TPU found: exact search on the TPU" in str(index.plan)
        tpu_index.clear()
        got = index.search(q, 10, device="gpu")
        assert tpu_index, metric                                     # the TPU path ran
        want = index.search(q, 10, path="cpu-exact")
        assert np.array_equal(got.indices, want.indices), metric
        tpu_index.clear()
        index.search(q, 200, device="gpu")                           # k above 128: on the CPU
        assert not tpu_index


def test_what_the_tpu_cannot_search_stays_on_the_cpu(tpu_index):
    import siann
    rng = np.random.default_rng(4)
    x = rng.standard_normal((3000, 16), dtype=np.float32)
    q = rng.standard_normal((300, 16), dtype=np.float32)
    l1 = siann.Index(x, "l1", backend="torch")
    assert "the TPU's kernel is for L2, cosine and inner product, not l1" in str(l1.plan)
    assert l1.route(10_000) == "cpu"
    tpu_index.clear()
    assert np.array_equal(l1.search(q, 10, device="gpu").indices, l1.search(q, 10, path="cpu-exact").indices)
    assert not tpu_index
    ivf = siann.Index(x, "l2", backend="torch", recall=0.9, kind="ivf", calibration_queries=q)
    assert "approximate searches on the CPU (the TPU runs exact search alone)" in str(ivf.plan)
    assert [p for p in ivf.paths if p.startswith("gpu")] == ["gpu-exact"]  # exact search alone on the TPU
    assert ivf.route(1) == "cpu" and ivf.route(4096) == "cpu"
