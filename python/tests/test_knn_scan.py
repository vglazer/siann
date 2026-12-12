"""graph_knn_scan=: the scan siann's graph builder finds each vector's nearest with, chosen by name instead of by
timing, so that a build repeats exactly; the scan used is in the plan and the saved index."""
import json

import siann

import numpy as np
import pytest


@pytest.fixture
def data():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((4000, 24), dtype=np.float32)
    q = rng.standard_normal((100, 24), dtype=np.float32)
    return x, q


def build(x, q, metric="l2", **kw):
    return siann.Index(x, metric, recall=0.9, kind="graph", device="cpu", graph_search="siann",
                       calibration_queries=q, **kw)


def saved_meta(index, path):
    index.save(path)
    return json.loads(bytes(np.load(path)["meta"]).decode("utf-8"))


@pytest.mark.parametrize("scan", ["cpu", "cpu-blas"])
def test_a_named_scan_repeats_the_build_and_is_recorded(data, tmp_path, scan):
    x, q = data
    first, second = build(x, q, graph_knn_scan=scan), build(x, q, graph_knn_scan=scan)
    a = saved_meta(first, tmp_path / "a.siann")
    saved_meta(second, tmp_path / "b.siann")
    assert np.array_equal(np.load(tmp_path / "a.siann")["graph"], np.load(tmp_path / "b.siann")["graph"])
    assert a["graph"]["knn_scan"] == scan and a["build_args"]["graph_knn_scan"] == scan
    assert f"by the {scan} scan" in str(first.plan)
    loaded = siann.Index.load(tmp_path / "a.siann", device="cpu")
    assert f"by the {scan} scan" in str(loaded.plan)
    assert np.array_equal(loaded.search(q, 10).indices, first.search(q, 10).indices)


def test_auto_records_the_scan_it_chose(data, tmp_path):
    x, q = data
    meta = saved_meta(build(x, q, graph_builder="siann"), tmp_path / "auto.siann")
    assert meta["graph"]["knn_scan"] in ("cpu", "cpu-blas", "gpu")
    assert meta["build_args"]["graph_knn_scan"] == "auto"


def test_a_named_scan_means_siann_builds(data):
    x, q = data
    index = build(x, q, graph_knn_scan="cpu")                 # graph_builder "auto": a plug-in would not build
    assert "by siann (each vector's nearest by the cpu scan)" in str(index.plan)


def test_scans_that_cannot_run_are_refused(data):
    x, q = data
    with pytest.raises(ValueError, match="graph_knn_scan must be"):
        build(x, q, graph_knn_scan="fast")
    with pytest.raises(ValueError, match="for L2, cosine and inner product"):
        build(x, q, metric="l1", graph_knn_scan="cpu-blas")
    with pytest.raises(ValueError, match="for siann's builder"):
        build(x, q, graph_knn_scan="cpu", graph_builder="cuvs")
    with pytest.raises(ValueError, match="no GPU is in use"):
        build(x, q, graph_knn_scan="gpu")                    # device="cpu": the graph is built on the CPU


def test_the_default_scan_follows_the_dimension_and_the_gpu(monkeypatch):
    # an Apple GPU's scan (MLX) from GPU_SCAN_FROM dimensions, the CPU's below; NVIDIA's at every dimension (and
    # its path emulated on PyTorch's CPU device, as CI tests it); PyTorch on a Mac (MPS) and no GPU keep the CPU's:
    # through BLAS for L2 and inner product, the CPU's own otherwise
    from siann import _backends
    from siann._graph_build import GPU_SCAN_FROM, default_scan
    assert default_scan("l2", True, "mlx", GPU_SCAN_FROM) == "gpu-query"
    assert default_scan("l2", True, "mlx", GPU_SCAN_FROM - 1) == "cpu-query-blas"
    assert default_scan("l1", True, "mlx", 100) == "cpu-query"
    assert default_scan("l2", False, "mlx", 4096) == "cpu-query-blas"
    assert default_scan("ip", False, None, 4096) == "cpu-query-blas"
    torch = _backends.get("torch")
    for device, want in (("cuda", "gpu-query"), ("cpu", "gpu-query"), ("mps", "cpu-query-blas")):
        monkeypatch.setattr(torch, "device", lambda device=device: device)
        assert default_scan("l2", True, "torch", 100) == want
        assert default_scan("l2", True, "torch", 4096) == want
