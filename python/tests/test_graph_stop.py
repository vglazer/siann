"""The CPU graph search's Adaptive Beam Search, as calibration chooses it: kept where it saves at least STOP_GAIN of the
distances (here the threshold is moved, since small random data saves little), the width then a cap of STOP_CAP
times the calibrated one; the plan says what was decided; a kept rule still reaches the target, and an index
saved with it loads with it and finds the same neighbors. The inner product, whose scores are not distances, is
never offered it."""
import siann
import siann._graph

import numpy as np
import pytest


def data(seed: int):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((4000, 24), dtype=np.float32), rng.standard_normal((300, 24), dtype=np.float32)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(a) & set(t)) / truth.shape[1] for a, t in zip(found, truth, strict=True)]))


def graph_line(index: siann.Index) -> str:
    return next(line for line in str(index.plan).splitlines() if "graph index" in line)


@pytest.mark.parametrize("metric", ["l2", "l1", "linf", "cosine"])
def test_a_rule_that_saves_enough_is_kept_and_saved(metric, monkeypatch, tmp_path):
    x, q = data(1)
    monkeypatch.setattr(siann._graph, "STOP_GAIN", 1.0)              # the width alone: no rule saves everything
    plain_width = siann.Index(x, metric, recall=0.95, kind="graph", graph_builder="siann", graph_search="siann",
                              calibration_queries=q)._ivf.graph.ef
    monkeypatch.setattr(siann._graph, "STOP_GAIN", 0.0)              # any saving at all keeps it
    index = siann.Index(x, metric, recall=0.95, kind="graph", graph_builder="siann", graph_search="siann",
                        calibration_queries=q)
    g = index._ivf.graph
    assert g.stop is not None and g.stop >= 1.0
    assert g.ef == min(siann._graph.MAX_EF, max(plain_width, int(np.ceil(siann._graph.STOP_CAP * plain_width))))
    assert "Adaptive Beam Search: stopping a search once its next candidate is beyond" in graph_line(index)
    truth = index.search(q, 10, path="cpu-exact").indices
    found = index.search(q, 10, path="cpu-graph").indices
    assert recall(found, truth) >= 0.95 - 0.03
    path = tmp_path / "i.siann"
    index.save(path)
    loaded = siann.Index.load(path)
    assert loaded._ivf.graph.stop == g.stop
    assert np.array_equal(loaded.search(q, 10, path="cpu-graph").indices, found)


def test_a_rule_that_saves_too_little_is_not_used(monkeypatch):
    monkeypatch.setattr(siann._graph, "STOP_GAIN", 1.0)              # no rule saves every distance
    x, q = data(2)
    index = siann.Index(x, "l2", recall=0.95, kind="graph", graph_builder="siann", graph_search="siann",
                        calibration_queries=q)
    assert index._ivf.graph.stop is None
    assert "not used" in graph_line(index)


def test_the_inner_product_is_not_offered_a_rule(monkeypatch):
    monkeypatch.setattr(siann._graph, "STOP_GAIN", 0.0)
    x, q = data(3)
    index = siann.Index(x, "ip", recall=0.95, kind="graph", graph_builder="siann", graph_search="siann",
                        calibration_queries=q)
    assert index._ivf.graph.stop is None
    assert "Adaptive Beam Search" not in graph_line(index) and "stopping a search" not in graph_line(index)
    with pytest.raises(ValueError, match="not distances"):
        index._ivf.core("graph").set_graph_stop(1.1)


@pytest.mark.parametrize(("used", "baseline", "words"), [
    (700, 1000, "saved 30% of the distances"), (1002, 1000, "saved none of the distances"),
    (1050, 1000, "computed 5% more distances")])
def test_the_plan_says_what_the_unused_rule_saved(used, baseline, words):
    """Not kept: the plan says what the rule saved, none where that rounds to zero (not "-0%"), or what it cost."""
    from types import SimpleNamespace

    from siann._index import Index
    index = Index.__new__(Index)
    index._stop_tried = (0.1, 0.95, used, baseline)
    g = SimpleNamespace(stop=None, ef=40)
    assert f"Adaptive Beam Search {words}" in index._stop_words(g)
    assert "-0%" not in index._stop_words(g)

