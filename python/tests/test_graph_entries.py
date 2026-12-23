"""The CPU graph search's entry vectors, chosen by calibration: fewer (GRAPH_FEW_ENTRIES) where they reach the target
with at least FEW_ENTRIES_GAIN fewer distances, the default number (GRAPH_ENTRIES) where they do not, as on a graph of
separate clusters, where fewer would leave most clusters without one. Kept in the saved file, for the package and the
crate alike."""
import siann
from siann._cpu import GRAPH_ENTRIES, GRAPH_FEW_ENTRIES, Core

import numpy as np


def gaussian(n, d, seed):
    return np.random.default_rng(seed).standard_normal((n, d), dtype=np.float32)


def clustered(n, d, seed):
    rng = np.random.default_rng(seed)
    c = np.random.default_rng(42).standard_normal((60, d), dtype=np.float32)
    return c[rng.integers(0, 60, n)] + 0.3 * rng.standard_normal((n, d), dtype=np.float32)


def build(x, q, **kw):
    return siann.Index(x, "l2", recall=0.9, kind="graph", calibration_queries=q, graph_builder="siann",
                       device="cpu", **kw)


def recall(found, truth):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, truth, strict=True)])


def test_one_connected_mass_is_searched_from_fewer_entry_vectors(tmp_path):
    x, q = gaussian(5000, 16, 1), gaussian(1200, 16, 2)
    index = build(x, q[:600])
    g = index._ivf.graph
    assert g.entries == GRAPH_FEW_ENTRIES
    assert f"from about {GRAPH_FEW_ENTRIES} entry vectors" in str(index.plan)
    truth = siann.Index(x, "l2").search(q[600:], 10, device="cpu").indices
    assert recall(index.search(q[600:], 10, path="cpu-graph").indices, truth) >= 0.85
    # fewer distances than from the default number, at the same width
    st = index.graph_stats(q[600:], 10)
    assert st.distances.min() < GRAPH_ENTRIES
    index.save(tmp_path / "i.siann")
    loaded = siann.Index.load(tmp_path / "i.siann", device="cpu")
    assert loaded._ivf.graph.entries == GRAPH_FEW_ENTRIES
    np.testing.assert_array_equal(loaded.search(q[600:], 10, path="cpu-graph").indices,
                                  index.search(q[600:], 10, path="cpu-graph").indices)
    # the crate reads the number from the file too: the same neighbors and the same work
    core = Core.load(tmp_path / "i.siann")
    counted = core.graph_stats(np.ascontiguousarray(q[600:]), 10)
    np.testing.assert_array_equal(counted[3], st.distances)


def test_separate_clusters_keep_the_default_number():
    """At 32 links these 60 clusters stay apart, and from 16 entry vectors most have none: calibration keeps 256 (at
    64 links the graph joins them, and 16 suffice)."""
    x, q = clustered(5000, 16, 1), clustered(600, 16, 2)
    index = build(x, q, graph_degree=32)
    assert index._ivf.graph.entries == GRAPH_ENTRIES
    assert f"from about {GRAPH_ENTRIES} entry vectors" in str(index.plan)


def test_a_file_from_before_the_choice_starts_from_the_default_number(tmp_path):
    import json
    x, q = gaussian(5000, 16, 1), gaussian(600, 16, 2)
    index = build(x, q)
    index.save(tmp_path / "i.siann")
    data = dict(np.load(tmp_path / "i.siann"))
    meta = json.loads(data["meta"].tobytes())
    del meta["graph"]["entries"]
    data["meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    with open(tmp_path / "old.siann", "wb") as f:
        np.savez(f, **data)
    assert siann.Index.load(tmp_path / "old.siann", device="cpu")._ivf.graph.entries == GRAPH_ENTRIES
    assert Core.load(tmp_path / "old.siann").graph_stats(np.ascontiguousarray(q[:5]), 10)[3].min() >= GRAPH_ENTRIES // 2
