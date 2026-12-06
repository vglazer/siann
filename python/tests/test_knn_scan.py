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
