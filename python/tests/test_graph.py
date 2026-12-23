"""A graph index alongside the IVF: built by siann's own builder by default, whatever is installed, and by mlxvs where named,
searched on the GPU by siann's own search and by mlxvs's, calibrated, routed to the batch sizes where it is faster,
kept through changes, saved and loaded; graph_builder= and graph_search= choosing either, and refused where the
plug-in cannot run. The tests that need mlxvs or an Apple GPU are skipped without them (as in CI)."""
import siann
from siann import _graph, _index

import numpy as np
import pytest

has_mlxvs = _graph.mlxvs_version() is not None
needs_mlxvs = pytest.mark.skipif(not has_mlxvs, reason="mlxvs (siann[mlxvs]) with an Apple GPU not available")
needs_gpu = pytest.mark.skipif(not siann.gpu_available(), reason="no GPU")
needs_apple_gpu = pytest.mark.skipif(not siann._backends.get("mlx").available(), reason="no Apple GPU (MLX)")


def clustered(n, d, seed, integer=False):
    rng = np.random.default_rng(seed)
    c = np.random.default_rng(42).standard_normal((60, d), dtype=np.float32)
    x = c[rng.integers(0, 60, n)] + 0.3 * rng.standard_normal((n, d), dtype=np.float32)
    if integer:
        x = np.clip(np.rint((x + 3) * 40), 0, 255).astype(np.float32)
    return x


def recall(found, truth):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, truth)])


@pytest.fixture(scope="module")
def built():
    if not has_mlxvs:
        pytest.skip("mlxvs not available")
    x, q = clustered(30_000, 24, 1), clustered(1_200, 24, 2)
    index = siann.Index(x, "l2", recall=0.9, kind="graph", calibration_queries=q[:600], graph_builder="mlxvs")
    truth = siann.Index(x, "l2").search(q[600:], 10, device="cpu").indices
    return x, q[600:], index, truth


@needs_mlxvs
def test_the_graph_meets_the_target_and_the_plan_says_so(built):
    _x, q, index, truth = built
    text = str(index.plan)
    assert "graph index: CAGRA" in text and "by mlxvs" in text and "search width" in text and "ef " in text
    assert "neighbors depend on the path" in text
    assert all(index._ivf_path(b, None).endswith("graph") for b in (1, 10, 1000))   # kind="graph": every batch
    assert recall(index.search(q, 10).indices, truth) >= 0.85
    found = index._ivf.search(q, 10, index.nprobe, "gpu-graph")
    assert recall(found, truth) >= 0.85 and (found >= 0).all()


@needs_mlxvs
def test_single_queries_search_the_graph_on_the_cpu(built):
    _, q, index, truth = built
    assert index.route(1) == "cpu" and index._ivf_path(1, None) == "cpu-graph"   # kind="graph": the CPU too
    found = np.concatenate([index.search(q[i], 10).indices for i in range(len(q))])
    assert recall(found, truth) >= 0.85
    assert index._ivf.graph.ef >= 10 and "on the CPU, ef" in str(index.plan)


@needs_mlxvs
def test_saved_and_loaded_with_its_graph(built, tmp_path):
    _x, q, index, _ = built
    index.save(tmp_path / "g.siann")
    again = siann.Index.load(tmp_path / "g.siann")
    g, h = again._ivf.graph, index._ivf.graph
    assert g is not None and g.itopk == h.itopk
    assert "calibrated here" not in str(again.plan)
    np.testing.assert_array_equal(again._ivf.search(q, 10, again.nprobe, "gpu-graph"),
                                  index._ivf.search(q, 10, index.nprobe, "gpu-graph"))


@needs_mlxvs
def test_a_file_with_a_graph_searches_it_on_the_cpu_without_mlxvs(built, tmp_path, monkeypatch):
    """As on a Linux machine without a GPU: the graph built on the Mac's GPU, saved, loaded without mlxvs, searched
    by siann's own CPU code at the CPU width calibrated when it was built."""
    _, q, index, truth = built
    index.save(tmp_path / "g.siann")
    monkeypatch.setattr(_graph, "mlxvs_version", lambda: None)
    again = siann.Index.load(tmp_path / "g.siann", device="cpu")
    assert again._ivf.graph is not None and again._ivf.graph.ef == index._ivf.graph.ef
    assert "searched on the CPU only" in str(again.plan) and again._ivf_path(1, None) == "cpu-graph"
    np.testing.assert_array_equal(again.search(q, 10, device="cpu").indices, index._ivf.search(q, 10, 0, "cpu-graph"))
    assert recall(again.search(q, 10).indices, truth) >= 0.85


def test_a_merge_extends_the_graph_and_removals_rebuild_it(tmp_path, monkeypatch):
    """Without mlxvs, a merge links the added vectors into the graph by siann's extend: the graph's rows keep their
    forward links; removals past DEAD_MAX (rows compacted) and re-clustering rebuild it."""
    monkeypatch.setattr(_index, "BUFFER_MIN", 300)
    monkeypatch.setattr(_index, "BUFFER_SHARE", 0.0)
    monkeypatch.setattr(_index, "DEAD_MAX", 20)
    monkeypatch.setattr(_graph, "mlxvs_version", lambda: None)        # as on a Linux machine
    x, q = clustered(6_400, 16, 8), clustered(200, 16, 9)
    siann.Index(x[:5_000], "l2", recall=0.9, kind="graph", calibration_queries=q).save(tmp_path / "m.siann")
    again = siann.Index.load(tmp_path / "m.siann", device="cpu")
    before = again._ivf.graph.links()
    again.add(x[5_000:6_000])                                         # merged: the graph extended
    g = again._ivf.graph
    half = _graph.DEGREE // 2                                          # the forward links; the rest are reverse
    assert g.builder == "siann" and g.extends == 1 and g.links().shape == (6_000, _graph.DEGREE)
    assert np.array_equal(g.links()[:5_000, :half], before[:, :half])
    assert "extended by siann at 1 merge" in str(again.plan)
    truth = siann.Index(x[:6_000], "l2").search(q, 10, device="cpu").indices
    assert recall(again.search(q, 10).indices, truth) >= 0.85
    again.add(x[6_000:])
    assert again._ivf.graph.extends == 2 and "extended by siann at 2 merges" in str(again.plan)
    again.remove(again.search(x[:30], 1).indices[:, 0])               # past DEAD_MAX: compacted, graph rebuilt
    g = again._ivf.graph
    assert g.extends == 0 and g.links().shape == (6_370, _graph.DEGREE) and "extended by siann" not in str(again.plan)
    again.recluster()                                                 # re-clustered: rebuilt
    assert again._ivf.graph.extends == 0


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip"])
def test_siann_builds_its_own_graph_without_mlxvs(metric, tmp_path, monkeypatch):
    monkeypatch.setattr(_graph, "mlxvs_version", lambda: None)        # no mlxvs: siann's own builder, anywhere
    x, q = clustered(20_000, 16, 5), clustered(400, 16, 6)
    index = siann.Index(x, metric, recall=0.9, kind="graph", calibration_queries=q[:200])
    g = index._ivf.graph
    assert g is not None and g.builder == "siann" and "by siann" in str(index.plan)
    assert g.searcher == "siann"                                       # siann's own search on the GPU
    if siann.gpu_available():
        assert g.gpu_search == "siann" and f"{g.gpu_label} width" in str(index.plan)   # Metal or Triton
        truth = siann.Index(x, metric).search(q[200:], 10, device="cpu").indices
        assert recall(index.search(q[200:], 10, device="gpu").indices, truth) >= 0.85
    truth = siann.Index(x, metric).search(q[200:], 10, device="cpu").indices
    assert recall(index.search(q[200:], 10).indices, truth) >= 0.85
    index.save(tmp_path / "s.siann")
    again = siann.Index.load(tmp_path / "s.siann", device="cpu")
    assert again._ivf.graph.builder == "siann"
    np.testing.assert_array_equal(again._ivf.graph.links(), g.links())


@needs_mlxvs
def test_changes_keep_the_graph(monkeypatch):
    monkeypatch.setattr(_index, "BUFFER_MIN", 500)
    monkeypatch.setattr(_index, "BUFFER_SHARE", 0.0)
    monkeypatch.setattr(_index, "DEAD_MAX", 20)
    x = clustered(12_000, 16, 3, integer=True)
    q = clustered(300, 16, 4, integer=True)
    index = siann.Index(x[:10_000], "l2", recall=0.9, kind="graph", calibration_queries=q, graph_builder="mlxvs")
    index.add(x[10_000:])                                            # a merge: extended by siann's extend
    g = index._ivf.graph
    assert g.links().shape[0] == 12_000 and g.extends == 1 and g.builder.startswith("mlxvs")
    found = index._ivf.search(q, 10, index.nprobe, "gpu-graph")
    truth = siann.Index(x, "l2").search(q, 10, device="cpu").indices
    assert recall(found, truth) >= 0.85
    gone = index.remove(np.arange(30))                               # past DEAD_MAX: compacted, graph rebuilt
    assert gone == 30 and index._ivf.graph.links().shape[0] == 11_970 and index._ivf.graph.extends == 0
    assert not np.isin(index.search(q, 10, device="gpu").indices, np.arange(30)).any()


@needs_mlxvs
@pytest.mark.parametrize("metric", ["cosine", "ip"])
def test_cosine_and_inner_product(metric):
    x, q = clustered(20_000, 16, 5), clustered(400, 16, 6)
    truth = siann.Index(x, metric).search(q[200:], 10, device="cpu").indices
    qq = np.ascontiguousarray(q[200:] / np.linalg.norm(q[200:], axis=1, keepdims=True)) if metric == "cosine" else q[200:]
    for search in ("siann", "mlxvs"):                                   # siann's search, and mlxvs's
        index = siann.Index(x, metric, recall=0.9, kind="graph", calibration_queries=q[:200], graph_search=search)
        assert recall(index._ivf.search(qq, 10, index.nprobe, "gpu-graph"), truth) >= 0.8


@pytest.mark.parametrize("metric", ["l1", "linf"])
def test_l1_and_linf_graphs_are_siann_s_own(metric):
    x, q = clustered(20_000, 16, 5), clustered(400, 16, 6)
    index = siann.Index(x, metric, recall=0.9, kind="graph", calibration_queries=q[:200])
    g = index._ivf.graph
    assert g is not None and g.builder == "siann"                          # mlxvs has neither metric
    assert g.on_gpu == siann.gpu_available()                               # siann's own search on the GPU
    truth = siann.Index(x, metric).search(q[200:], 10, device="cpu").indices
    for path in ("cpu-graph",) + (("gpu-graph",) if g.on_gpu else ()):
        assert recall(index._ivf.search(q[200:], 10, index.nprobe, path), truth) >= 0.85


def test_kind_graph_refused_where_it_cannot_run(monkeypatch):
    x = clustered(3_000, 8, 7)
    monkeypatch.setattr(_graph, "mlxvs_version", lambda: None)        # without mlxvs: siann's own graph instead
    assert siann.Index(x, "l2", recall=0.9, kind="graph")._ivf.graph.builder == "siann"
    index = siann.Index(x, "l2", recall=0.9, kind="ivf")              # kind="ivf" never builds one
    assert index._ivf.graph is None
    with pytest.raises(ValueError, match="needs a recall target"):
        siann.Index(x, "l2", kind="graph")


def test_plugin_choices_are_checked(monkeypatch):
    x = clustered(3_000, 8, 7)
    for search in ("cuda", "auto"):                                   # one search on the GPU, named
        with pytest.raises(ValueError, match="graph_search must be"):
            siann.Index(x, "l2", recall=0.9, graph_search=search)
    with pytest.raises(ValueError, match="graph_builder must be"):
        siann.Index(x, "l2", recall=0.9, graph_builder="faiss")
    monkeypatch.setattr(_graph, "mlxvs_version", lambda: None)
    with pytest.raises(RuntimeError, match="graph_builder='mlxvs', but mlxvs is not installed"):
        siann.Index(x, "l2", recall=0.9, graph_builder="mlxvs")


@needs_mlxvs
def test_mlxvs_refused_where_it_cannot_run():
    x = clustered(3_000, 8, 7)
    with pytest.raises(RuntimeError, match="mlxvs has no l1"):
        siann.Index(x, "l1", recall=0.9, graph_search="mlxvs")
    with pytest.raises(RuntimeError, match="mlxvs runs on MLX"):
        siann.Index(x, "l2", recall=0.9, backend="torch", graph_search="mlxvs")


@needs_mlxvs
def test_by_default_siann_builds_whatever_is_installed(built):
    """With mlxvs installed, the default builder is still siann's (the same graph on every machine); named, mlxvs
    builds, and siann's search serves its graph."""
    x, _, _, _ = built
    default = siann.Index(x[:5_000], "l2", recall=0.9, kind="graph")
    assert default._ivf.graph.builder == "siann"
    _, q, index, truth = built
    g = index._ivf.graph
    assert g.builder.startswith("mlxvs") and g.gpu_search == "siann" and g.itopk
    text = str(index.plan)
    assert "siann's Metal search width" in text and "mlxvs's search width" not in text
    assert "gpu-plugin-graph" not in index.paths
    assert recall(index._ivf.search(q, 10, index.nprobe, "gpu-graph"), truth) >= 0.85


@needs_mlxvs
def test_each_plugin_chosen_explicitly(tmp_path):
    x, q = clustered(20_000, 16, 5), clustered(400, 16, 6)
    truth = siann.Index(x, "l2").search(q[200:], 10, device="cpu").indices
    index = siann.Index(x, "l2", recall=0.9, kind="graph", calibration_queries=q[:200], graph_builder="siann",
                        graph_search="mlxvs")
    g = index._ivf.graph
    assert g.builder == "siann" and g.gpu_search == "mlxvs"
    assert "mlxvs's search width" in str(index.plan) and "Metal" not in str(index.plan)
    assert recall(index.search(q[200:], 10, device="gpu").indices, truth) >= 0.85
    index.save(tmp_path / "p.siann")
    again = siann.Index.load(tmp_path / "p.siann")
    assert (again._graph_builder, again._graph_search) == ("siann", "mlxvs")
    assert again._ivf.graph.gpu_search == "mlxvs" and again._ivf.graph.itopk == g.itopk
    other = siann.Index(x, "l2", recall=0.9, kind="graph", calibration_queries=q[:200], graph_builder="mlxvs",
                        graph_search="siann")
    assert other._ivf.graph.builder.startswith("mlxvs") and other._ivf.graph.gpu_search == "siann"


@needs_mlxvs
def test_a_file_choosing_mlxvs_loads_without_it(tmp_path, monkeypatch):
    x, q = clustered(10_000, 16, 5), clustered(300, 16, 6)
    siann.Index(x, "l2", recall=0.9, kind="graph", calibration_queries=q, graph_search="mlxvs").save(
        tmp_path / "m.siann")
    monkeypatch.setattr(_graph, "mlxvs_version", lambda: None)
    again = siann.Index.load(tmp_path / "m.siann")
    text = str(again.plan)
    assert again._graph_search == "siann" and "graph_search='mlxvs' as saved, but mlxvs is not installed" in text
    assert again._ivf.graph.gpu_search == "siann" and "GPU search width calibrated here" in text


@pytest.mark.skipif(not siann.gpu_available(), reason="no GPU available")
def test_kind_graph_stays_on_the_graph_when_its_gpu_search_is_left_out(monkeypatch):
    """kind="graph": every batch through the graph. A kept graph searched at its widest on the CPU (wider than
    siann's defaults route to: they treat it as absent) whose GPU search falls short and is left out sends every
    batch to the graph on the CPU, not to the GPU's IVF."""
    monkeypatch.setattr(_graph, "MAX_ITOPK", 12)                 # the GPU's search falls short
    rng = np.random.default_rng(0)
    far = rng.standard_normal((200, 32), dtype=np.float32)       # tight clusters far apart: the CPU's search too
    x = far[rng.integers(0, 200, 20_000)] + 0.3 * rng.standard_normal((20_000, 32), dtype=np.float32)
    q = far[rng.integers(0, 200, 300)] + 0.3 * rng.standard_normal((300, 32), dtype=np.float32)
    index = siann.Index(x, "l2", recall=0.95, kind="graph", calibration_queries=q, graph_builder="siann",
                        require_recall=False, graph_degree=32)    # 32 links: these clusters stay apart
    g = index._ivf.graph
    assert g.ef > 512 and not g.on_gpu                           # the state: wide on the CPU, left out on the GPU
    assert {index._ivf_path(b, None) for b in (1, 16, 256, 4096)} == {"cpu-graph"}


@pytest.mark.parametrize("degree", [16, 64])
def test_graph_degree_builds_saves_loads_and_serves(degree, tmp_path):
    """graph_degree= sets the links per vector of a graph siann builds: the plan says it, the saved index keeps it
    (and rebuilds take it), and Rust serves it with the same neighbors; a bad degree is refused."""
    from siann._cpu import Core
    x = clustered(3_000, 16, 21)
    q = clustered(200, 16, 22)
    index = siann.Index(x, "l2", recall=0.9, kind="graph", graph_builder="siann", graph_degree=degree,
                        calibration_queries=q, device="cpu")
    g = index._ivf.graph
    assert g.links().shape == (len(x), degree) and g.degree == degree
    assert f"CAGRA ({degree} links per vector)" in str(index.plan)
    found = index.search(q, 10, path="cpu-graph").indices
    index.save(tmp_path / "d.siann")
    back = siann.Index.load(tmp_path / "d.siann", device="cpu")
    assert back._ivf.graph.degree == degree and back._graph_degree == degree
    assert np.array_equal(back.search(q, 10, path="cpu-graph").indices, found)
    served = Core.load(tmp_path / "d.siann").graph_stats(np.ascontiguousarray(q), 10, g.ef)
    assert np.array_equal(served[0], index._ivf.core("graph").graph_stats(q, 10, g.ef)[0])
    for bad in (0, 33, 256, 32.0, True, "64"):
        with pytest.raises(ValueError, match="graph_degree must be one of"):
            siann.Index(x[:500], "l2", recall=0.9, graph_degree=bad)


def test_siann_s_gpu_search_takes_any_degree_up_to_128():
    """siann's GPU searches (Metal, Triton) take a graph of any of siann's degrees, and one imported with another
    number of links up to 128 (the most a graph holds), padded on the device to the next of them with empty slots."""
    from siann._graph import Graph
    x = clustered(500, 8, 23)
    for degree in (16, 32, 64, 128):
        g = Graph(x, "l2", "float32", links=np.zeros((500, degree), dtype=np.int32), gpu="mlx")
        assert g.siann_gpu and g.gpu_links().shape == (500, degree)
    for degree, padded in ((8, 16), (24, 32), (48, 64), (100, 128)):
        g = Graph(x, "l2", "float32", links=np.zeros((500, degree), dtype=np.int32), gpu="mlx")
        assert g.siann_gpu and g.gpu_links().shape == (500, padded) and (g.gpu_links()[:, degree:] == -1).all()


@needs_apple_gpu
def test_a_graph_of_64_links_is_searched_on_apple_s_gpu():
    x, q = clustered(8_000, 16, 24), clustered(400, 16, 25)
    index = siann.Index(x, "l2", recall=0.9, kind="graph", graph_builder="siann", graph_degree=64,
                        calibration_queries=q[:200])
    g = index._ivf.graph
    assert g.degree == 64 and g.on_gpu and "siann's Metal search width" in str(index.plan)
    truth = siann.Index(x, "l2").search(q[200:], 10, device="cpu").indices
    assert recall(index._ivf.search(q[200:], 10, index.nprobe, "gpu-graph"), truth) >= 0.85
