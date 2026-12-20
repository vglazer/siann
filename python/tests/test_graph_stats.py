"""Index.graph_stats: the CPU graph search with its work counted. Its neighbors are search(path="cpu-graph")'s, and
its counts are consistent: every neighbor reached at a hop the search took, each distance computed once, and at
least as many hops as the width it reports, which is the calibrated one by default."""
import siann

import numpy as np
import pytest


def clustered(n, d, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((30, d), dtype=np.float32)
    return (scale * (c[rng.integers(0, 30, n)] + 0.3 * rng.standard_normal((n, d), dtype=np.float32))).astype(
        np.float32)


def graph_index(x, metric, **kw):
    return siann.Index(x, metric, recall=0.9, kind="graph", device="cpu", graph_builder="siann",
                       graph_search="siann", **kw)


@pytest.mark.parametrize("metric", ["l2", "l1", "linf", "cosine", "ip"])
def test_the_neighbors_are_the_cpu_graph_search_s(metric):
    x, q = clustered(4000, 24, 1), clustered(150, 24, 2)
    index = graph_index(x, metric, calibration_queries=q)
    for ef in (None, 12, 80):
        st = index.graph_stats(q, 10, ef=ef)
        want = index.search(q, 10, path="cpu-graph", ef=ef)
        assert np.array_equal(st.indices, want.indices) and np.array_equal(st.scores, want.scores)
        assert st.hops.shape == st.distances.shape == (len(q),) and st.found_at.shape == (len(q), 10)
        assert (st.hops >= 1).all() and (st.distances <= len(x)).all()
        assert ((st.found_at >= 0) & (st.found_at <= st.hops[:, None])).all()
        assert st.ef == (ef or st.ef) and (st.hops >= st.ef).all()
        if ef is None:                                   # the calibrated width, as search uses it by default
            assert np.array_equal(index.search(q, 10, path="cpu-graph", ef=st.ef).indices, want.indices)


@pytest.mark.parametrize("ids", [False, True])
def test_the_expanded_vectors_are_the_search_s(ids):
    """Recorded, the search finds the same: one vector expanded for each hop, each once, every neighbor found at a
    hop after 0 linked from the vector expanded at that hop, and by id where the index has its own."""
    x, q = clustered(4000, 24, 13), clustered(80, 24, 14)
    if ids:                                                # 1,000 added with ids of their own, merged first
        index = graph_index(x[:3000], "l2")
        index.add(x[3000:], ids=np.arange(3000, 4000) + 10_000)
    else:
        index = graph_index(x, "l2")
    plain = index.graph_stats(q, 10, ef=40)
    st = index.graph_stats(q, 10, ef=40, expanded=True)
    assert plain.expanded is None and st.ef == plain.ef == 40
    assert not ids or (st.expanded >= 10_000).any()
    for field in ("indices", "scores", "hops", "distances", "found_at"):
        assert np.array_equal(getattr(st, field), getattr(plain, field)), field
    assert len(st.expanded) == st.hops.sum()
    links = index._ivf.graph.links()                       # internal: rows, as the index holds them
    def row(v: int) -> int:                                # the index's rows: its first 3,000, then the added
        return v - 10_000 if v >= 10_000 else v
    for i in range(len(q)):
        mine = st.expanded_by(i)
        assert len(mine) == st.hops[i] and len(set(mine.tolist())) == len(mine)
        for v, hop in zip(st.indices[i], st.found_at[i], strict=True):
            if hop > 0:
                assert row(int(v)) in links[row(int(mine[hop - 1]))], (i, v, hop)
    with pytest.raises(ValueError, match="expanded=True"):
        plain.expanded_by(0)


def test_a_wider_search_does_more_work():
    x, q = clustered(5000, 16, 3), clustered(200, 16, 4)
    index = graph_index(x, "l2")
    # without a rule: a kept one could stop both searches as soon (the width is what is tested here)
    narrow, wide = index.graph_stats(q, 10, ef=10, stop="none"), index.graph_stats(q, 10, ef=200, stop="none")
    assert wide.hops.mean() > narrow.hops.mean() and wide.distances.mean() > narrow.distances.mean()


def test_byte_and_float16_rows():
    x = np.round(clustered(3000, 16, 5, scale=20) + 128).clip(0, 255).astype(np.float32)    # stored as bytes
    q = np.round(clustered(50, 16, 6, scale=20) + 128).clip(0, 255).astype(np.float32)
    index = graph_index(x, "l2")
    assert np.array_equal(index.graph_stats(q, 10).indices, index.search(q, 10, path="cpu-graph").indices)
    wide = graph_index(clustered(3000, 260, 7), "l2")                       # float16 rows from 256 dimensions
    qw = clustered(40, 260, 8)
    assert np.array_equal(wide.graph_stats(qw, 5).indices, wide.search(qw, 5, path="cpu-graph").indices)


def test_added_vectors_are_merged_first_and_counted():
    x, q = clustered(4000, 16, 9), clustered(60, 16, 10)
    index = graph_index(x[:3000], "l2")
    index.add(x[3000:], ids=np.arange(3000, 4000) + 10_000)
    st = index.graph_stats(q, 10)
    assert index.n == 4000
    assert np.array_equal(st.indices, index.search(q, 10, path="cpu-graph").indices)
    assert (st.indices >= 10_000).any()                                      # the added vectors are in the graph
    assert (st.found_at >= 0).all()


def test_an_index_without_a_graph_is_refused():
    x, q = clustered(3000, 16, 11), clustered(10, 16, 12)
    with pytest.raises(ValueError, match="has none"):
        siann.Index(x, "l2", recall=0.9, kind="ivf", device="cpu").graph_stats(q)
    with pytest.raises(ValueError, match="positive integer"):
        graph_index(x, "l2").graph_stats(q, 10, ef=0)
