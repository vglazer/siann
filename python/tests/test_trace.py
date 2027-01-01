"""graph_stats(..., trace=True): every vector the search computed the distance of, with its distance, hop and parent.
The engine's trace is siann._reference's, step for step; its helpers rebuild the search's state (the distances so far,
the k nearest by hop); and a stopping rule replayed from one trace of the search without a rule stops where siann's own
search with that rule stops, its distances counted the same: what offline studies of the rules rest on."""
from pathlib import Path

import siann
from siann import _reference as ref

import numpy as np
import pytest

FAISS = Path(__file__).parent / "faiss_files"


def data(seed, n=2000, d=24, nq=20):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d), dtype=np.float32), rng.standard_normal((nq, d), dtype=np.float32)


def graph_index(metric, seed=0):
    x, q = data(seed)
    return siann.Index(x, metric, recall=0.9, kind="graph", device="cpu", calibration_queries=q[:10], stop="none"), x, q


def same_trace(st, want, x_ids=None) -> None:
    t = st.trace
    for i, rows in enumerate(want):
        seen, dist, hop, parent = t.seen_by(i)
        ids, d, h, p, kept = (np.array(c) for c in zip(*rows))
        np.testing.assert_array_equal(seen, ids, err_msg=f"query {i}: the vectors seen")
        np.testing.assert_array_equal(hop, h, err_msg=f"query {i}: the hops")
        np.testing.assert_array_equal(parent, p, err_msg=f"query {i}: the parents")
        np.testing.assert_array_equal(t.kept_by(i), kept, err_msg=f"query {i}: which entered the ef best")
        np.testing.assert_allclose(dist, d, rtol=1e-5, atol=1e-5, err_msg=f"query {i}: the distances")


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine", "l1", "linf"])
def test_the_engine_s_trace_is_the_reference_s(metric):
    index, x, q = graph_index(metric)
    g = index._ivf.graph
    st = index.graph_stats(q, 10, ef=48, stop="none", trace=True)
    want = ref.graph(x, g.links(), q, 10, 48, metric, starts=ref.entries(ref.prepared(x, metric), g.entries),
                     rows=g.cpu_rows, trace=True)["trace"]
    same_trace(st, want)


def test_an_hnsw_graph_s_trace_starts_where_the_descent_ends():
    q = np.load(FAISS / "hnsw_search.npz")["queries"][:20]
    index = siann.Index.from_hnsw(FAISS / "hnsw_l2.faiss", "l2", 0.9, calibration_queries=q[:10], stop="none")
    g = index._ivf.graph
    st = index.graph_stats(q, 10, ef=32, stop="none", trace=True)
    same_trace(st, ref.graph(g.x, g.links(), q, 10, 32, "l2", layers=g.layers, rows=g.cpu_rows, trace=True)["trace"])
    for i in range(len(q)):
        seen, _, hop, parent = st.trace.seen_by(i)
        assert (hop == 0).sum() == 1 and parent[0] == -1                # one start: where the descent ended
        assert st.trace.computed(i)[-1] == st.distances[i] > len(seen)  # the descent's distances counted too


def test_float16_rows_are_traced_by_their_own_distances():
    index, x, q = graph_index("l2", seed=1)
    g = index._ivf.graph
    g.cpu_rows = "float16"
    st = index.graph_stats(q, 10, ef=32, stop="none", trace=True)
    same_trace(st, ref.graph(x, g.links(), q, 10, 32, "l2", starts=ref.entries(x, g.entries), rows="float16",
                             trace=True)["trace"])


def test_the_helpers_rebuild_the_search_s_state():
    index, _x, q = graph_index("l2", seed=2)
    st = index.graph_stats(q, 10, ef=40, stop="none", trace=True)
    t = st.trace
    for i in range(len(q)):
        last = int(st.hops[i])
        work = t.computed(i)
        assert len(work) == last + 1 and work[-1] == st.distances[i] and (np.diff(work) >= 0).all()
        np.testing.assert_array_equal(t.nearest(i, last, 10), st.indices[i])   # the search's results, by the end
        kth = t.kth(i, 10)
        _, dist, _hop, _ = t.seen_by(i)
        assert kth[-1] == np.sort(dist)[9] and (np.diff(kth[np.isfinite(kth)]) <= 0).all()   # it only falls
        changed = t.changed(i, 10)
        assert changed[0] and len(changed) == last + 1


def replay_abs(t, i, expanded, factor, k=10):
    """The distances siann's search with Adaptive Beam Search would compute, replayed from a trace without a rule:
    before each expansion, stop where the candidate lies beyond factor times the max(k, 10)-th nearest."""
    seen, dist, _, _ = t.seen_by(i)
    score = dict(zip(seen.tolist(), dist.tolist()))
    kth, work = t.kth(i, max(k, ref.REFERENCE_RANK)), t.computed(i)
    for h, node in enumerate(expanded):                                # hop h + 1 expands node, after hop h's state
        if np.isfinite(kth[h]) and kth[h] > 0 and score[node] > factor * kth[h]:
            return work[h]
    return work[-1]


def replay_terminus(t, i, depth, patience, k=10):
    """The same for Terminus with a step weight: stop before an expansion once `patience` in a row changed nothing
    among the max(depth, k) nearest."""
    changed, work = t.changed(i, max(depth, k)), t.computed(i)
    stalled = 0
    for h in range(len(changed) - 1):
        if stalled >= patience:
            return work[h]
        stalled = 0 if changed[h + 1] else stalled + 1
    return work[-1]


def test_a_rule_replayed_from_one_trace_stops_where_siann_s_search_with_it_stops():
    index, _x, q = graph_index("l2", seed=3)
    plain = index.graph_stats(q, 10, ef=64, stop="none", trace=True, expanded=True)
    for gamma in (0.05, 0.1, 0.3):
        ruled = index.graph_stats(q, 10, ef=64, stop={"gamma": gamma})
        replayed = [replay_abs(plain.trace, i, plain.expanded_by(i).tolist(), (1 + gamma) ** 2) for i in range(len(q))]
        np.testing.assert_array_equal(replayed, ruled.distances, err_msg=f"Adaptive Beam Search, gamma {gamma}")
    for depth, patience in ((10, 3), (16, 5), (32, 8)):
        ruled = index.graph_stats(q, 10, ef=64, stop={"patience": patience, "depth": depth})
        replayed = [replay_terminus(plain.trace, i, depth, patience) for i in range(len(q))]
        np.testing.assert_array_equal(replayed, ruled.distances, err_msg=f"Terminus, depth {depth}")


@pytest.mark.parametrize("metric", ["l2", "ip", "linf"])
def test_kept_is_what_entered_the_ef_best_and_the_stopper_lies_beyond_it(metric):
    """A vector seen entered the ef best exactly when fewer than ef seen before it were nearer (ties by id): kept,
    derived here from the order alone. The search stopped by the width (no rule), so the candidate that ended it,
    the nearest kept vector never expanded, lies beyond the ef-th nearest seen, or none was left."""
    index, _, q = graph_index(metric)
    ef = 24
    st = index.graph_stats(q, 10, ef=ef, stop="none", trace=True, expanded=True)
    t = st.trace
    for i in range(len(q)):
        seen, dist, _, _ = t.seen_by(i)
        nearer = [np.count_nonzero((dist[:j] < dist[j]) | ((dist[:j] == dist[j]) & (seen[:j] < seen[j])))
                  for j in range(len(seen))]
        np.testing.assert_array_equal(t.kept_by(i), np.array(nearer) < ef, err_msg=f"query {i}")
        stopper = t.stopped_by(i, st.expanded_by(i))
        worst = np.sort(dist)[ef - 1] if len(dist) >= ef else np.inf
        assert stopper is None or stopper[1] >= worst, f"query {i}: {stopper} within the ef best ({worst})"


def test_without_trace_there_is_none():
    index, _, q = graph_index("l2", seed=4)
    assert index.graph_stats(q, 10).trace is None
