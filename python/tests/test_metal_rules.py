"""The early-termination rules in siann's search on Apple's GPU: the kernel applies Adaptive Beam Search and Terminus
(a step, at any depth, or decaying weights) as siann's CPU search does, so that from the same starts (cuVS's, which
both take) and at the same width they find the same neighbors in the same number of expansions; calibration tunes
the GPU's own settings, saved and loaded; a search can set its own. Skipped without an Apple GPU (as in CI)."""
import siann
from siann import _backends

import numpy as np
import pytest

has_mlx = _backends.get("mlx").available()
pytestmark = pytest.mark.skipif(not has_mlx, reason="no Apple GPU (MLX)")

CASES = [("none", None, "none"),
         ("distance", ((1.1) ** 2, None), {"gamma": 0.1}),
         ("step", (None, (16, 5, None)), {"patience": 5, "depth": 16}),
         ("pip", (None, (10, 2, None)), {"patience": 2}),
         ("decay", (None, (10, 3, (1.8, 0.5, 0.3))), {"patience": 3, "tau": 1.8, "beta": 0.5, "epsilon": 0.3})]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    return rng.standard_normal((6000, 24), dtype=np.float32), rng.standard_normal((200, 24), dtype=np.float32)


@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize(("name", "rules", "stop"), CASES)
def test_the_kernel_applies_the_rules_as_the_cpu_does(data, metric, name, rules, stop):
    from siann import graph_metal

    import mlx.core as mx
    if metric == "ip" and rules is not None and rules[0] is not None:
        pytest.skip("the inner product has no Adaptive Beam Search")
    x, q = data
    index = siann.Index(x, metric, recall=0.95, kind="graph", device="cpu", calibration_queries=q[:100],
                        entries="cuvs", stop="none")
    g = index._ivf.graph
    width = 64
    e = graph_metal.cuvs_entries(len(x), width, g.degree)
    cpu = index.graph_stats(q[100:], 10, ef=width, stop=stop)
    found, work = graph_metal.mlx_search(mx.array(x), mx.array(g.links()), mx.array(e), q[100:], 10, width, metric,
                                         count=len(e), rules=rules, work=True)
    assert all(set(a) == set(b) for a, b in zip(found, cpu.indices, strict=True))
    assert np.array_equal(work[:, 0], cpu.hops)                    # the same expansions, query by query
    assert (work[:, 1] >= cpu.distances).all()                     # its table, cleared when full, may recompute
    if _backends.get("torch").available() and _backends.get("torch").device() == "mps":
        import torch
        dev = [torch.from_numpy(np.array(a)).to("mps") for a in (x, g.links(), e)]
        t_found, t_work = graph_metal.torch_search(*dev, q[100:], 10, width, metric, "float32", count=len(e),
                                                   rules=rules, work=True)
        assert np.array_equal(t_found, found) and np.array_equal(t_work, work)


def test_the_wide_form_applies_them_too(data, monkeypatch):
    """The kernel's device-memory form (for beams wider than threadgroup memory), forced: the same neighbors and
    the same expansions as the threadgroup form, under each rule."""
    from siann import graph_metal

    import mlx.core as mx
    x, q = data
    index = siann.Index(x, "l2", recall=0.95, kind="graph", device="cpu", calibration_queries=q[:100],
                        entries="cuvs", stop="none")
    g = index._ivf.graph
    e = graph_metal.cuvs_entries(len(x), 64, g.degree)
    args = (mx.array(x), mx.array(g.links()), mx.array(e), q[100:], 10, 64, "l2")
    for _, rules, _ in CASES:
        on_chip = graph_metal.mlx_search(*args, count=len(e), rules=rules, work=True)
        with monkeypatch.context() as m:
            m.setattr(graph_metal, "wide", lambda w, d: True)
            in_device = graph_metal.mlx_search(*args, count=len(e), rules=rules, work=True)
        assert np.array_equal(in_device[0], on_chip[0]) and np.array_equal(in_device[1][:, 0], on_chip[1][:, 0])


def hard():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((20000, 64), dtype=np.float32)
    q = rng.standard_normal((700, 64), dtype=np.float32)
    return x, q


def test_calibration_tunes_the_gpu_s_own_rules(tmp_path):
    x, q = hard()
    index = siann.Index(x, "l2", recall=0.95, kind="graph", calibration_queries=q[:500], stop="distance")
    g = index._ivf.graph
    if not g.rules_on_gpu or g.itopk is None:
        pytest.skip("siann's Metal search does not search this index")
    gpu = index.stop["gpu"]
    assert gpu["rule"] == "distance" and gpu["gamma"] is not None and gpu["width"] == g.itopk
    assert "tuned for it" in str(index.plan)
    found = index.search(q[500:], 10, path="gpu-graph").indices
    alone = index.search(q[500:], 10, path="gpu-graph", stop="none").indices
    assert not np.array_equal(found, alone)                        # the rule applies by default, and stop= sets another
    index.save(tmp_path / "r.siann")
    back = siann.Index.load(tmp_path / "r.siann")
    assert back.stop == index.stop
    assert np.array_equal(back.search(q[500:], 10, path="gpu-graph").indices, found)


def test_no_rules_on_the_gpu_with_stop_none():
    x, q = hard()
    index = siann.Index(x, "l2", recall=0.95, kind="graph", calibration_queries=q[:500], stop="none")
    g = index._ivf.graph
    if not g.rules_on_gpu or g.itopk is None:
        pytest.skip("siann's Metal search does not search this index")
    assert index.stop["gpu"]["rule"] == "none" and g.kept_rules() is None


def test_a_gpu_search_sets_its_own_rules():
    x, q = hard()
    index = siann.Index(x, "l2", recall=0.95, kind="graph", calibration_queries=q[:500], stop="none")
    if not index._ivf.graph.rules_on_gpu or "gpu-graph" not in index.paths:
        pytest.skip("siann's Metal search does not search this index")
    a = index.search(q[500:], 10, device="gpu", stop={"patience": 1}).indices
    b = index.search(q[500:], 10, device="gpu").indices
    assert not np.array_equal(a, b)
    with pytest.raises(ValueError, match="not 'gpu-query'"):
        index.search(q[500:], 10, path="gpu-query", stop="none")


def test_the_gpu_s_rules_do_not_depend_on_its_kernel_s_distance_count(monkeypatch):
    """The GPU's rules are tuned on its starting vectors plus its expansions times the degree, which the Metal and
    the Triton search share exactly, not on the distances each kernel computes (they differ: Metal's table of computed
    vectors saves some): a kernel counting three times the distances keeps the same rules."""
    from siann._graph import Graph
    x, q = hard()
    build = {"recall": 0.95, "kind": "graph", "calibration_queries": q[:500], "stop": "auto"}
    first = siann.Index(x, "l2", **build)
    if not first._ivf.graph.rules_on_gpu or first._ivf.graph.itopk is None:
        pytest.skip("siann's Metal search does not search this index")
    real = Graph.search_work

    def counted_otherwise(self, *args, **kwargs):
        found, work = real(self, *args, **kwargs)
        work = work.copy()
        work[:, 1] *= 3
        return found, work
    monkeypatch.setattr(Graph, "search_work", counted_otherwise)
    second = siann.Index(x, "l2", **build)
    assert second.stop["gpu"] == first.stop["gpu"]
    assert second._stop_tried_gpu == first._stop_tried_gpu
