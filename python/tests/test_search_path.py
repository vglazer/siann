"""search(path=...): the path routing would choose, overridden for one call (siann.Index.paths)."""
import siann

import numpy as np
import pytest

IVF_CPU = ("cpu-split", "cpu-query", "cpu-query-blas", "cpu-list")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((40, 16), dtype=np.float32)
    x = centers[rng.integers(0, 40, 20_000)] + 0.3 * rng.standard_normal((20_000, 16), dtype=np.float32)
    q = x[rng.choice(20_000, 300, replace=False)] + 0.05
    return x, np.ascontiguousarray(q, dtype=np.float32)


@pytest.fixture(scope="module")
def graph_index(data):
    x, q = data
    return siann.Index(x, "l2", recall=0.9, kind="graph", device="cpu", graph_builder="siann",
                       graph_search="siann", calibration_queries=q[:150])


def test_paths_name_what_the_index_has(data, graph_index):
    x, _ = data
    cpu = lambda paths: tuple(p for p in paths if p.startswith("cpu-"))     # GPU paths where a GPU is available
    assert cpu(siann.Index(x, "l2", device="cpu").paths) == ("cpu-exact",)
    assert cpu(graph_index.paths) == ("cpu-exact",) + IVF_CPU + ("cpu-graph",)


def test_the_routed_path_given_explicitly_changes_nothing(data, graph_index):
    _, q = data
    for b in (1, 100):
        routed = graph_index._ivf_path(b, None)
        got = graph_index.search(q[150:150 + b], 10, path=routed)
        want = graph_index.search(q[150:150 + b], 10)
        assert (got.indices == want.indices).all() and (got.scores == want.scores).all()


def test_the_ivf_paths_find_the_same_neighbors(data, graph_index):
    _, q = data
    found = [graph_index.search(q[150:], 10, path=p).indices for p in IVF_CPU]
    for f in found[1:]:
        assert (f == found[0]).all()


def test_exact_and_graph_paths(data, graph_index):
    x, q = data
    truth = siann.Index(x, "l2").search(q[150:], 10, device="cpu").indices
    exact = graph_index.search(q[150:], 10, path="cpu-exact").indices
    assert (exact == truth).all()
    graph = graph_index.search(q[150:], 10, path="cpu-graph").indices
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(graph, truth)]) >= 0.85


def test_nprobe_applies_to_the_ivf_paths(data, graph_index):
    _, q = data
    wide = graph_index.search(q[150:], 10, path="cpu-list", nprobe=graph_index._ivf.nlist).indices
    truth = graph_index.search(q[150:], 10, path="cpu-exact").indices
    assert (wide == truth).mean() > 0.99
    with pytest.raises(ValueError, match="nprobe applies to the IVF's paths"):
        graph_index.search(q[:5], 10, path="cpu-graph", nprobe=8)


def test_bad_paths_say_why(data, graph_index):
    x, q = data
    with pytest.raises(ValueError, match="not one of this index's paths"):
        siann.Index(x, "l2").search(q[:5], 10, path="cpu-graph")      # an exact index has no graph
    with pytest.raises(ValueError, match="not one of this index's paths"):
        graph_index.search(q[:5], 10, path="cpu-fast")
    with pytest.raises(ValueError, match="contradicts"):
        graph_index.search(q[:5], 10, path="cpu-list", device="gpu")


@pytest.mark.skipif(not siann.gpu_available(), reason="no GPU")
def test_gpu_paths(data):
    x, q = data
    index = siann.Index(x, "l2", recall=0.9, kind="graph", graph_builder="siann", graph_search="siann",
                        calibration_queries=q[:150])
    assert {"gpu-exact", "gpu-query", "gpu-list", "gpu-graph"} <= set(index.paths)
    truth = index.search(q[150:], 10, path="cpu-exact").indices
    assert (index.search(q[150:], 10, path="gpu-exact").indices == truth).all()
    ivf = [index.search(q[150:], 10, path=p).indices for p in ("cpu-list", "gpu-query", "gpu-list")]
    assert (ivf[1] == ivf[2]).all()                                      # the GPU's two scans: the same rows
    assert (ivf[1] == ivf[0]).mean() > 0.99         # the GPU's lists in float16, the CPU's in float32: near-ties
    graph = index.search(q[150:], 10, path="gpu-graph").indices
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(graph, truth)]) >= 0.85


def test_ef_widens_the_graph_search(data, graph_index):
    x, q = data
    rng = np.random.default_rng(1)            # Gaussian vectors: hard enough that the width matters
    xg, qg = rng.standard_normal((20_000, 32), dtype=np.float32), rng.standard_normal((300, 32), dtype=np.float32)
    index = siann.Index(xg, "l2", recall=0.9, kind="graph", device="cpu", graph_builder="siann",
                        graph_search="siann", calibration_queries=qg[:150])
    truth = siann.Index(xg, "l2").search(qg[150:], 10, device="cpu").indices
    rec = lambda f: np.mean([len(set(a) & set(b)) / 10 for a, b in zip(f, truth)])
    narrow, wide = (index.search(qg[150:], 10, ef=e).indices for e in (10, 200))
    assert rec(narrow) < 0.8 and rec(wide) >= 0.99
    assert (index.search(qg[150:], 10, ef=200, path="cpu-graph").indices == wide).all()
    with pytest.raises(ValueError, match="ef applies to the graph's paths"):
        graph_index.search(q[:5], 10, ef=50, path="cpu-list")
    with pytest.raises(ValueError, match="give one"):
        graph_index.search(q[:5], 10, ef=50, nprobe=4)
    with pytest.raises(ValueError, match="has no graph"):
        siann.Index(x, "l2").search(q[:5], 10, ef=50)


def test_nprobe_keeps_the_search_on_the_ivf(data, graph_index):
    """nprobe is the IVF's width: given, a batch takes one of the IVF's scans even where routing would take
    the graph, so probing every list is exact search."""
    x, q = data
    truth = siann.Index(x, "l2").search(q[150:], 10, device="cpu").indices
    nlist = graph_index._ivf.nlist
    for b in (1, 10, 100):
        found = np.concatenate([graph_index.search(q[150 + s:150 + s + b], 10, nprobe=nlist).indices
                                for s in range(0, 150 - b + 1, b)])
        assert (found == truth[:len(found)]).mean() > 0.99, b
