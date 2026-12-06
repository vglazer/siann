"""An index agrees with itself after its build, after each kind of merge and after saving and loading: every batch
size routes to a path the index offers, every routed path reaches the recall target on the calibration queries
(where the index holds to it), the plan names the graph's searches in use and those left out as the graph has them,
and the recall a graph kept below its target reports is the plan's. The merges: added vectors linked into the
graph (the index not doubled), removals (the graph rebuilt), and the index doubled (re-clustered).
Settings that make a graph's searches fall short narrow the widest search siann tries (MAX_EF, MAX_ITOPK)."""
import siann
import siann._graph
from siann import _index

import numpy as np
import pytest

BATCHES = (1, 4, 16, 64, 256, 1024, 4096)

SCENARIOS = {
    # id: (kind, metric, device, target, siann's searches only, {narrowed widest search}, require_recall)
    "auto-l2": ("auto", "l2", "auto", 0.95, True, {}, True),
    "auto-cosine": ("auto", "cosine", "auto", 0.95, True, {}, True),
    "graph-l1": ("graph", "l1", "auto", 0.95, True, {}, True),
    "graph-l2-cpu": ("graph", "l2", "cpu", 0.95, True, {}, True),
    "graph-l2-plugins": ("graph", "l2", "auto", 0.95, False, {}, True),
    "ivf-ip": ("ivf", "ip", "auto", 0.95, True, {}, True),
    "auto-l2-graph-declined": ("auto", "l2", "auto", 0.99, True, {"MAX_EF": 12}, True),
    "graph-l2-gpu-short": ("graph", "l2", "auto", 0.99, True, {"MAX_ITOPK": 12}, True),
    "graph-l2-kept": ("graph", "l2", "auto", 0.99, True, {"MAX_EF": 12}, False),
    "graph-l2-kept-gpu-short": ("graph", "l2", "auto", 0.99, True, {"MAX_EF": 12, "MAX_ITOPK": 12}, False),
}


@pytest.fixture
def small_limits(monkeypatch):
    """Merges after 500 added vectors and after 8 removed, so that the test reaches every kind."""
    monkeypatch.setattr(_index, "BUFFER_MIN", 500)
    monkeypatch.setattr(_index, "BUFFER_SHARE", 0.0)
    monkeypatch.setattr(_index, "DEAD_MAX", 8)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(a) & set(t)) / truth.shape[1] for a, t in zip(found, truth, strict=True)]))


def check(index: siann.Index, q: np.ndarray, target: float, when: str) -> None:
    plan = str(index.plan)
    if index.kind == "exact":
        assert index.graph_recall is None and index.graph_recalls is None, when
        return
    paths = set(index.paths)
    routed = {index._ivf_path(b, None) for b in BATCHES}
    assert routed <= paths, (when, routed - paths)

    kept = index.graph_recall is not None
    assert kept == ("kept below the target" in plan), when
    if kept:
        assert index.graph_recalls["cpu"] == index.graph_recall, when
        assert f"CPU search reached recall@10 {index.graph_recall:.3f}" in plan, when
    else:
        assert index.graph_recalls is None, when

    graph = index._ivf.graph
    if graph is not None:
        searches = {"siann": "gpu-graph"} | ({graph.plugin: "gpu-plugin-graph"} if graph.plugin else {})
        for search, path in searches.items():
            label = graph.search_label(search)
            named = f"{label} width" in plan or f"calibrated here ({label})" in plan    # at the build, or at a load
            assert named == (path in paths), (when, search)
            assert (f"left out ({label})" in plan) == (search in graph.short), (when, search)
            assert not (search in graph.short and path in paths), (when, search)

    truth = index.search(q, 10, path="cpu-exact").indices
    for path in sorted(routed):
        if kept and path.endswith("graph"):
            continue                                   # held below the target by request
        got = recall(index.search(q, 10, path=path).indices, truth)
        assert got >= target - 0.03, (when, path, got)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_an_index_agrees_with_itself_through_merges(name, small_limits, monkeypatch, tmp_path):
    kind, metric, device, target, siann_only, narrowed, require = SCENARIOS[name]
    for attr, width in narrowed.items():
        monkeypatch.setattr(siann._graph, attr, width)
    rng = np.random.default_rng(sorted(SCENARIOS).index(name))
    x = rng.standard_normal((3000, 24), dtype=np.float32)
    q = rng.standard_normal((150, 24), dtype=np.float32)
    options = {"graph_builder": "siann", "graph_search": "siann"} if siann_only and kind != "ivf" else {}
    if not require:
        options["require_recall"] = False
    index = siann.Index(x, metric, recall=target, kind=kind, device=device, calibration_queries=q, **options)
    check(index, q, target, "built")

    index.add(rng.standard_normal((600, 24), dtype=np.float32))
    assert "merged 1 time" in str(index.plan)
    check(index, q, target, "merged: added vectors linked in")

    index.remove(np.arange(20))                                 # more than 8 removed: merged, the graph rebuilt
    assert "merged 2 time" in str(index.plan)
    check(index, q, target, "merged after removals")

    index.add(rng.standard_normal((600, 24), dtype=np.float32))
    assert "merged 3 time" in str(index.plan)
    check(index, q, target, "merged: added to a rebuilt graph")

    index.add(rng.standard_normal((4000, 24), dtype=np.float32))
    assert "re-clustered" in str(index.plan) or index.kind == "exact"
    check(index, q, target, "merged: doubled, re-clustered")

    index.save(tmp_path / "i.siann")
    check(siann.Index.load(tmp_path / "i.siann"), q, target, "loaded")
