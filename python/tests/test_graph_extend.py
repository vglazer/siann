"""siann's graph extend (siann._graph_build.extend_links): vectors added to a graph linked in without a rebuild, the
graph's own rows keeping their forward links; the extended graph as good as one rebuilt over all the vectors, and
the same every time. benchmarks/graph_extend.py measures it on SIFT."""
import siann
from siann._cpu import GraphIndex
from siann._graph_build import build_links, extend_links

import numpy as np
import pytest


def recall(x, links, q, truth, ef):
    found = np.asarray(GraphIndex(x, np.ascontiguousarray(links, dtype=np.int64), x.shape[1], "l2").search(q, 10, ef),
                       dtype=np.int64).reshape(len(q), 10)
    return np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth, strict=True)])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    return rng.standard_normal((11_000, 16), dtype=np.float32), rng.standard_normal((300, 16), dtype=np.float32)


def test_an_extended_graph_is_as_good_as_a_rebuilt_one(data):
    x, q = data
    base, _ = build_links(x[:10_000], "l2", device="cpu", gpu=None)
    grown = extend_links(x, base, "l2")
    assert grown.shape == (11_000, 32) and grown.dtype == np.int32
    assert np.array_equal(grown[:10_000, :16], base[:, :16])                # the graph's forward links kept
    assert not (grown == np.arange(11_000)[:, None]).any()
    assert np.bincount(grown[grown >= 0], minlength=11_000).min() > 0      # every vector reached by a link
    rebuilt, _ = build_links(x, "l2", device="cpu", gpu=None)
    truth = siann.Index(x, "l2").search(q, 10).indices
    for ef in (16, 32):
        assert recall(x, grown, q, truth, ef) >= recall(x, rebuilt, q, truth, ef) - 0.02
    assert np.array_equal(extend_links(x, base, "l2"), grown)              # the same every time


def test_extending_by_nothing_changes_nothing(data):
    x, _ = data
    base, _ = build_links(x[:2_000], "l2", device="cpu", gpu=None)
    assert np.array_equal(extend_links(x[:2_000], base, "l2"), base)
