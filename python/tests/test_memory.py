"""GPU memory: an index too large for the GPU stays on the CPU (and says so), searches split to stay within the
budget (which follows the memory free on NVIDIA) return exactly what one call returns, MLX's cache cap leaves a lower cap of the program's own, and the engine
reads the index's vectors in place."""
import siann
from siann import _backends, _index, _ivf, _memory

import numpy as np
import pytest

gpu_only = pytest.mark.skipif(not siann.gpu_available(), reason="no GPU available")
mlx_only = pytest.mark.skipif(not _backends.get("mlx").available(), reason="no Apple GPU (MLX)")


def clustered(n, d, seed):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((40, d), dtype=np.float32)
    return c[rng.integers(0, 40, n)] + 0.3 * rng.standard_normal((n, d), dtype=np.float32)


@pytest.fixture
def small_gpu(monkeypatch):
    """A GPU that reports 1 MB to work with: an index of more than 512 KB does not fit."""
    if not siann.gpu_available():
        pytest.skip("no GPU available")
    monkeypatch.setattr(_memory, "working_set", lambda backend: 1 << 20)


def test_too_large_for_the_gpu_stays_on_the_cpu(small_gpu):
    x = clustered(5_000, 32, 1)                                       # 640 KB
    index = siann.Index(x, "l2")
    assert index.route(10_000) == "cpu"
    assert "too large for the GPU" in str(index.plan) and "every search on the CPU" in str(index.plan)
    ref = siann.Index(x, "l2", device="cpu").search(x[:20], 5).indices
    np.testing.assert_array_equal(index.search(x[:20], 5).indices, ref)
    with pytest.raises(RuntimeError, match="too large for the GPU"):
        index.search(x[:20], 5, device="gpu")
    with pytest.raises(RuntimeError, match="too large for the GPU"):
        siann.Index(x, "l2", device="gpu")
    ivf = siann.Index(x, "l2", recall=0.9, kind="ivf")
    assert ivf._build_device() == "cpu" and ivf.route(10_000) == "cpu"


def test_grown_too_large_moves_to_the_cpu(small_gpu, monkeypatch):
    monkeypatch.setattr(_index, "BUFFER_MIN", 500)
    monkeypatch.setattr(_index, "BUFFER_SHARE", 0.0)
    x = clustered(4_000, 32, 2)                                       # 512 KB: fits, just
    index = siann.Index(x[:3_000], "l2")
    assert index.route(10_000) == "gpu" and "memory: " in str(index.plan)
    index.add(x[3_000:])                                              # merged: 4,000 vectors, still fits
    assert index.route(10_000) == "gpu"
    index.add(clustered(500, 32, 3))                                  # 4,500: no longer
    assert index.route(10_000) == "cpu" and "too large for the GPU" in str(index.plan)


def test_a_saved_index_too_large_loads_on_the_cpu(small_gpu, tmp_path):
    x = clustered(5_000, 32, 4)
    siann.Index(x, "l1", device="cpu").save(tmp_path / "big.siann")
    loaded = siann.Index.load(tmp_path / "big.siann")
    assert loaded.route(10_000) == "cpu" and "too large for the GPU" in str(loaded.plan)
    with pytest.raises(RuntimeError, match="too large"):
        siann.Index.load(tmp_path / "big.siann", device="gpu")


@gpu_only
@pytest.mark.parametrize("path", ["gpu-query", "gpu-list"])
def test_ivf_searches_split_into_chunks_match_one_call(path, monkeypatch):
    x = clustered(30_000, 24, 5)
    q = np.ascontiguousarray(clustered(3_000, 24, 6))
    index = siann.Index(x, "l2", recall=0.9, kind="ivf")
    monkeypatch.setattr(_memory, "BUDGET_SHARE", 1)
    monkeypatch.setattr(_memory, "GPU_BUDGET", 1 << 40)
    whole = index._ivf.search(q, 10, index.nprobe, path)
    monkeypatch.setattr(_memory, "GPU_BUDGET", 1)                     # the smallest chunks: 1,024 queries
    assert _ivf.gpu_chunk(10, index.nprobe, index._ivf.nlist, _memory.budget("mlx")) == 1024
    np.testing.assert_array_equal(index._ivf.search(q, 10, index.nprobe, path), whole)


@gpu_only
@pytest.mark.parametrize("metric", siann.METRICS)
def test_exact_tiles_shrunk_for_memory_match(metric, monkeypatch):
    x = clustered(20_000, 16, 7)
    q = clustered(300, 16, 8)
    whole = siann.Index(x, metric).search(q, 10, device="gpu")
    monkeypatch.setattr(_memory, "GPU_BUDGET", 6 * 20_000 * 7)       # 7 queries per tile
    assert _index._exact_tile(20_000, "mlx") == 7
    small = siann.Index(x, metric).search(q, 10, device="gpu")
    np.testing.assert_array_equal(small.indices, whole.indices)
    np.testing.assert_array_equal(small.scores, whole.scores)


def test_budget_follows_the_working_set(monkeypatch):
    monkeypatch.setattr(_memory, "working_set", lambda backend: 64 << 30)
    assert _memory.budget("mlx") == _memory.GPU_BUDGET                # 4 GB: a quarter would be 16
    monkeypatch.setattr(_memory, "working_set", lambda backend: 8 << 30)
    assert _memory.budget("mlx") == 2 << 30                           # a quarter of 8 GB
    monkeypatch.setattr(_memory, "working_set", lambda backend: None)
    assert _memory.budget("mlx") == _memory.GPU_BUDGET and _memory.fits(1 << 50, "mlx")


def test_budget_follows_the_memory_free_now(monkeypatch):
    """On NVIDIA the budget is at most half the memory free at the call, read each time (another process on the GPU
    then gets smaller calls rather than an out-of-memory error); a backend that reports nothing keeps the cap."""
    torch = _backends.get("torch")
    monkeypatch.setattr(_memory, "working_set", lambda backend: 16 << 30)
    free = [None]
    monkeypatch.setattr(type(torch), "free", lambda self: free[0])
    assert _memory.budget("torch") == _memory.GPU_BUDGET              # nothing reported: a quarter of 16 GB
    free[0] = 3 << 30                                                 # another process holds most of the GPU
    assert _memory.budget("torch") == 3 << 29
    free[0] = 64 << 30
    assert _memory.budget("torch") == _memory.GPU_BUDGET              # plenty free: the cap holds
    free[0] = 0
    assert _memory.budget("torch") == 1 and _index._exact_tile(1_000_000, "torch") == 1
    assert _backends.get("mlx").free() is None                        # Apple's GPU: the working set bounds it


def test_the_free_reading_counts_pytorch_s_own_cache(monkeypatch):
    """What PyTorch's allocator holds unused counts as free (siann's next call reuses it)."""
    torch_mod = pytest.importorskip("torch")
    backend = _backends.get("torch")
    monkeypatch.setattr(type(backend), "device", lambda self: "cuda")
    monkeypatch.setattr(torch_mod.cuda, "mem_get_info", lambda *a: (1 << 30, 16 << 30))
    monkeypatch.setattr(torch_mod.cuda, "memory_reserved", lambda *a: 5 << 30)
    monkeypatch.setattr(torch_mod.cuda, "memory_allocated", lambda *a: 2 << 30)
    assert backend.free() == 4 << 30


@mlx_only
def test_the_cache_cap_keeps_a_lower_one_of_the_programs():
    import mlx.core as mx
    previous = mx.set_cache_limit(1 << 20)                            # the program's own, lower
    try:
        _memory.cap_mlx_cache.__wrapped__()
        assert mx.set_cache_limit(1 << 20) == 1 << 20
        mx.set_cache_limit(1 << 50)                                   # a higher one is capped
        _memory.cap_mlx_cache.__wrapped__()
        assert mx.set_cache_limit(1 << 50) == _memory.budget("mlx")
    finally:
        mx.set_cache_limit(previous)


def test_the_engine_reads_the_index_s_vectors_in_place():
    """The engine is lent the array the index keeps, not a copy, which the array's being read-only makes safe; the
    caller's own float32 array is that array."""
    from siann._cpu import Core
    x = clustered(3000, 16, 7)
    q = clustered(20, 16, 8)
    for kind in ("exact", "ivf"):
        xb = x.copy()
        index = siann.Index(xb, "l2", recall=None if kind == "exact" else 0.9, kind=kind, device="cpu")
        index.search(q, 5, device="cpu")
        assert not xb.flags.writeable
        assert index._core()._vectors_address() == xb.ctypes.data
        with pytest.raises(ValueError, match="read-only"):
            xb[0, 0] = 1.0
    writable = x.copy()
    assert Core(writable, "l2")._vectors_address() != writable.ctypes.data      # a writable array is copied
    assert writable.flags.writeable


@gpu_only
def test_gpu_copies_no_batch_routes_to_are_freed_and_made_again():
    x = clustered(20_000, 32, 3)
    q = clustered(200, 32, 4)
    index = siann.Index(x, "l2", recall=0.9, kind="graph", graph_builder="siann", graph_search="siann")
    gpu_paths = [p for p in index.paths if p.startswith("gpu")]
    assert {"gpu-exact", "gpu-list", "gpu-graph"} <= set(gpu_paths)
    before = {p: index.search(q, 10, path=p).indices for p in gpu_paths}
    # every batch to the CPU's graph: no GPU copy is routed to
    index._routes = {**index._routes, "table": [[b, ["cpu-graph"]] for b, _ in index._routes["table"]],
                     "graph_from": 10 ** 9}
    index._ivf_path(1, None)                                           # the routes as the router reads them now
    assert {index._ivf_path(1 << i, None) for i in range(21)} == {"cpu-graph"}
    freed = index._release_unrouted()
    assert freed == ["exact search's", "the IVF's lists", "the graph's rows"]
    assert "gpu" not in index._layouts and index._ivf._gpu is None and index._ivf.graph._dev is None
    for p in gpu_paths:                                                # each made again when asked for
        assert np.array_equal(index.search(q, 10, path=p).indices, before[p]), p
