"""require_recall=False: a graph index (kind="graph") that cannot reach its target is kept, searched at its widest
width, and reports and saves the recall it reached (Index.graph_recall; by each search, Index.graph_recalls). Graphs are made to fall short by narrowing
the widest search siann tries (MAX_EF)."""
import siann
import siann._graph

import numpy as np
import pytest


@pytest.fixture
def data():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4000, 24), dtype=np.float32)
    q = rng.standard_normal((150, 24), dtype=np.float32)
    return x, q


def build(x, q, **kw):
    return siann.Index(x, "l2", recall=0.99, kind="graph", device="cpu", graph_builder="siann",
                       graph_search="siann", calibration_queries=q, **kw)


def test_require_recall_needs_kind_graph(data):
    x, _ = data
    with pytest.raises(ValueError, match="needs kind='graph'"):
        siann.Index(x, "l2", recall=0.9, kind="ivf", require_recall=False)


def test_short_graph_is_refused_by_default_and_kept_on_request(data, monkeypatch, tmp_path):
    x, q = data
    monkeypatch.setattr(siann._graph, "MAX_EF", 12)        # the widest search: too narrow for recall 0.99
    with pytest.raises(RuntimeError, match="below the target"):
        build(x, q)

    index = build(x, q, require_recall=False)
    reached = index.graph_recall
    assert reached is not None and 0 < reached < 0.99
    assert index.graph_recalls == {"cpu": reached}                # on the CPU only: no GPU search ran
    assert any("kept below the target" in line for line in str(index.plan).splitlines())
    ids = index.search(q, 10).indices
    assert ids.shape == (len(q), 10) and (ids >= 0).all()

    path = tmp_path / "short.siann"
    index.save(path)
    loaded = siann.Index.load(path, device="cpu")
    assert loaded.graph_recall == pytest.approx(reached)
    assert loaded.graph_recalls == pytest.approx({"cpu": reached})
    assert np.array_equal(loaded.search(q, 10).indices, ids)


def test_reachable_graph_reports_no_shortfall(data):
    x, q = data
    index = siann.Index(x, "l2", recall=0.9, kind="graph", device="cpu", graph_builder="siann",
                        graph_search="siann", calibration_queries=q, require_recall=False)
    assert index.graph_recall is None and index.graph_recalls is None


def test_a_merge_recalibrates_the_recalls(data, monkeypatch):
    x, q = data
    monkeypatch.setattr(siann._graph, "MAX_EF", 12)
    index = build(x, q, require_recall=False)
    before = index.graph_recall
    more = np.random.default_rng(4).standard_normal((10_000, 24), dtype=np.float32)
    index.add(more)                                              # 10,000 added: merged, the graph recalibrated
    assert any("merged" in line and "recalibrated" in line for line in str(index.plan).splitlines())
    assert index.graph_recall != before and 0 < index.graph_recall < 0.99
    assert index.graph_recalls == {"cpu": index.graph_recall}


@pytest.mark.skipif(not siann.gpu_available(), reason="no GPU")
def test_each_gpu_search_s_recall_is_reported(data, monkeypatch):
    x, q = data
    monkeypatch.setattr(siann._graph, "MAX_EF", 12)
    monkeypatch.setattr(siann._graph, "MAX_ITOPK", 12)
    index = siann.Index(x, "l2", recall=0.99, kind="graph", device="auto", graph_builder="siann",
                        graph_search="siann", calibration_queries=q, require_recall=False)
    r = index.graph_recalls
    assert r["cpu"] == index.graph_recall and set(r) == {"cpu", "gpu-siann"}
    assert all(0 < v < 0.99 for v in r.values())


def test_a_merge_that_leaves_the_graph_short_reports_it_kept(data, monkeypatch):
    """A graph that reached the target at its build but whose CPU search falls short when a merge recalibrates it
    is kept, as require_recall=False keeps one (an add neither raises nor drops it), and reported as kept."""
    x, q = data
    index = build(x, q)                                         # reaches 0.99 at the build
    assert index.graph_recall is None
    monkeypatch.setattr(siann._graph, "MAX_EF", 12)            # from now on too narrow for 0.99
    index.add(np.random.default_rng(6).standard_normal((10_000, 24), dtype=np.float32))
    assert index.kind == "graph" and 0 < index.graph_recall < 0.99
    assert index.graph_recalls["cpu"] == index.graph_recall
    assert f"CPU search reached recall@10 {index.graph_recall:.3f}" in str(index.plan)
