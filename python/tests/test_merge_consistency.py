"""An index agrees with itself after its build, after each kind of merge and after saving and loading: every batch
size routes to a path the index offers and its options allow (kind="graph": the graph; kind="ivf": the IVF;
device="cpu": the CPU), the plan's routing line says the graph where the graph is routed, every routed path reaches
the recall target on the calibration queries (where the index holds to it), the plan names the graph's searches in
use and those left out as the graph has them, the recall a graph kept below its target reports is the plan's, and a
tuned index keeps what it measured (an exact one: its GPU threshold, which its routes follow). The merges: added vectors linked into the
graph (the index not doubled), removals (the graph rebuilt), and the index doubled (re-clustered).
Settings that make a graph's searches fall short narrow the widest search siann tries (MAX_EF, MAX_ITOPK)."""
import siann
import siann._graph
from siann import _cpu_choices, _index
from siann._cpu import blas_available

import numpy as np
import pytest

BATCHES = (1, 4, 16, 64, 256, 1024, 4096)

SCENARIOS = {
    # id: (kind, metric, device, target, siann's searches only, {narrowed widest search}, require_recall[, tune])
    "auto-l2": ("auto", "l2", "auto", 0.95, True, {}, True),
    "auto-l2-tuned": ("auto", "l2", "auto", 0.95, True, {}, True, True),
    "exact-l2-tuned": ("exact", "l2", "auto", 0.95, True, {}, True, True),
    "auto-cosine": ("auto", "cosine", "auto", 0.95, True, {}, True),
    "graph-l1": ("graph", "l1", "auto", 0.95, True, {}, True),
    "graph-l2-cpu": ("graph", "l2", "cpu", 0.95, True, {}, True),
    "graph-l2-plugins": ("graph", "l2", "auto", 0.95, False, {}, True),
    "ivf-ip": ("ivf", "ip", "auto", 0.95, True, {}, True),
    "auto-l2-graph-declined": ("auto", "l2", "auto", 0.99, True, {"MAX_EF": 12}, True),
    "graph-l2-gpu-short": ("graph", "l2", "auto", 0.99, True, {"MAX_ITOPK": 12}, True),
    "graph-l2-kept": ("graph", "l2", "auto", 0.99, True, {"MAX_EF": 12}, False),
    "graph-l2-kept-gpu-short": ("graph", "l2", "auto", 0.99, True, {"MAX_EF": 12, "MAX_ITOPK": 12}, False),
    "graph-l2-kept-gpu-short-tuned": ("graph", "l2", "auto", 0.99, True, {"MAX_EF": 12, "MAX_ITOPK": 12}, False, True),
}
TORCH = ("auto-l2", "graph-l2-gpu-short", "graph-l2-kept-gpu-short")      # also run on PyTorch's MPS backend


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
        assert index.graph_recall is None, when
        t = index._cpu_choices.get("exact_gpu_from", _cpu_choices.EXACT_GPU_FROM[index.metric])
        gpu = index._gpu is not None and not index._too_big and index._device == "auto"
        for b in BATCHES:                                       # the routes follow the threshold, measured or not
            want = "gpu" if gpu and t is not None and b >= t else ("cpu" if index._device != "gpu" else "gpu")
            assert index.route(b) == want, (when, b, t)
        return
    paths = set(index.paths)
    table = index._routes.get("table") or []                     # and the first batch size of each row the plan names
    routed = {index._ivf_path(b, None) for b in sorted(set(BATCHES) | {row[0] for row in table})}
    assert routed <= paths, (when, routed - paths)
    if index._kind_arg == "graph":                              # every batch through the graph
        assert all(p.endswith("graph") for p in routed), (when, routed)
    if index._kind_arg == "ivf":                                # the IVF alone: no graph, no exact search
        assert not any(p.endswith(("graph", "exact")) for p in routed), (when, routed)
    if index._device == "cpu":
        assert all(p.startswith("cpu") for p in routed), (when, routed)
    routing = next(line for line in plan.splitlines() if line.lstrip().startswith("routing"))
    assert ("through the graph" in routing) == any(p.endswith("graph") for p in routed), (when, routing, routed)

    kept = index.graph_recall is not None
    assert kept == ("kept below the target" in plan), when
    if kept:
        assert f"CPU search reached recall@10 {index.graph_recall['cpu']:.3f}" in plan, when
    else:
        assert index.graph_recall is None, when

    graph = index._ivf.graph
    if graph is not None:
        searches = {graph.searcher: "gpu-graph"}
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


torch_mps = pytest.mark.skipif(not _index._torch_gpu(), reason="PyTorch with an Apple GPU (MPS) not available")


@pytest.mark.parametrize("name,backend", [(n, "auto") for n in SCENARIOS]
                         + [pytest.param(n, "torch", marks=torch_mps) for n in TORCH])
def test_an_index_agrees_with_itself_through_merges(name, backend, small_limits, monkeypatch, tmp_path):
    kind, metric, device, target, siann_only, narrowed, require, *rest = SCENARIOS[name]
    tune = bool(rest and rest[0])
    for attr, width in narrowed.items():
        monkeypatch.setattr(siann._graph, attr, width)
    rng = np.random.default_rng(sorted(SCENARIOS).index(name))
    x = rng.standard_normal((3000, 24), dtype=np.float32)
    q = rng.standard_normal((150, 24), dtype=np.float32)
    options = {"graph_builder": "siann", "graph_search": "siann"} if siann_only and kind not in ("ivf", "exact") else {}
    if not require:
        options["require_recall"] = False
    if kind == "exact":
        index = siann.Index(x, metric, device=device, backend=backend, tune=tune)
        index.tune(q)                                           # an exact index measures when asked
    else:
        index = siann.Index(x, metric, recall=target, kind=kind, device=device, backend=backend,
                            calibration_queries=q, tune=tune, **options)
    measurable = (index._ivf is not None or (blas_available() and metric in ("l2", "ip", "cosine"))
                  or (index._gpu_usable() and index._device == "auto"))
    if tune and measurable:                                     # a split, the BLAS's batch size or the GPU's
        assert index._cpu_choices, "tuned: the CPU's choices measured"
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

    measured = dict(index._cpu_choices)
    index.save(tmp_path / "i.siann")
    loaded = siann.Index.load(tmp_path / "i.siann", backend=backend)
    assert loaded._cpu_choices == measured, "loaded: the choices measured, as saved"
    if kind != "exact":
        assert loaded._routes == index._routes or "redone as the index loaded" in str(loaded.plan)
    check(loaded, q, target, "loaded")
