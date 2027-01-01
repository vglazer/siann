"""siann._reference, the plain NumPy copy of siann's search methods, finds what siann finds: query for query the same
rows, and for the graph the same work (distances computed, hops), under every metric and rule, from HNSW's upper
layers too, over float16 rows, from either count of entry vectors; the IVF on every CPU path at every probe; exact
search the same nearest. If siann's algorithm changes, its copy here must change with it (that is the point)."""
from pathlib import Path

import siann
from siann import _reference as ref
from siann._ivf import IVF

import numpy as np
import pytest

FAISS = Path(__file__).parent / "faiss_files"
RULES = {"none": ("none", None, None),
         "distance": ({"gamma": 0.1}, "factor", None),
         "rank": ({"patience": 5, "depth": 16}, None, {"depth": 16, "patience": 5, "decay": None}),
         "decay": ({"patience": 4, "depth": 16, "tau": 2.0, "beta": 1.0, "epsilon": 0.01}, None,
                   {"depth": 16, "patience": 4, "decay": {"tau": 2.0, "beta": 1.0, "epsilon": 0.01}})}


def data(seed, n=2000, d=24, nq=40):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d), dtype=np.float32), rng.standard_normal((nq, d), dtype=np.float32)


def same(st, r) -> None:
    for i in range(len(st.indices)):
        assert np.array_equal(st.indices[i], r["ids"][i]), f"query {i}: {st.indices[i]} against {r['ids'][i]}"
    np.testing.assert_array_equal(st.distances, r["distances"])
    np.testing.assert_array_equal(st.hops, r["hops"])


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine", "l1", "linf"])
@pytest.mark.parametrize("rule", list(RULES))
def test_the_graph_search_is_siann_s_query_for_query(metric, rule):
    if rule == "distance" and metric == "ip":
        pytest.skip("Adaptive Beam Search needs distances: siann refuses it for the inner product")
    x, q = data(0)
    index = siann.Index(x, metric, recall=0.9, kind="graph", device="cpu", calibration_queries=q[:20], stop="none")
    g = index._ivf.graph
    stop, factor, rank_rule = RULES[rule]
    if factor:
        factor = 1.1 ** 2 if metric in ("l2", "cosine") else 1.1       # siann compares squared scores for these
    starts = ref.entries(ref.prepared(x, metric), g.entries)
    for ef in (16, 64):
        same(index.graph_stats(q, 10, ef=ef, stop=stop),
             ref.graph(x, g.links(), q, 10, ef, metric, starts=starts, factor=factor, rank_rule=rank_rule,
                       rows=g.cpu_rows))


@pytest.mark.parametrize("rows, count", [("float16", 16), ("float32", 256), ("float16", 256)])
def test_float16_rows_and_either_count_of_entries(rows, count):
    """float16 rows decide the rows found; siann then ranks them by exact scores, as the copy does."""
    x, q = data(1)
    index = siann.Index(x, "l2", recall=0.9, kind="graph", device="cpu", calibration_queries=q[:20], stop="none")
    g = index._ivf.graph
    g.cpu_rows, g.entries = rows, count
    same(index.graph_stats(q, 10, ef=32, stop="none"),
         ref.graph(x, g.links(), q, 10, 32, "l2", starts=ref.entries(x, count), rows=rows))


@pytest.mark.parametrize("metric", ["l2", "l1"])
def test_hnsw_s_descent_then_layer_zero(metric):
    q = np.load(FAISS / "hnsw_search.npz")["queries"][:60]
    index = siann.Index.from_hnsw(FAISS / f"hnsw_{metric}.faiss", metric, 0.9, calibration_queries=q[:30], stop="none")
    g = index._ivf.graph
    for ef in (16, 64):
        same(index.graph_stats(q, 10, ef=ef, stop="none"),
             ref.graph(g.x, g.links(), q, 10, ef, metric, layers=g.layers, rows=g.cpu_rows))


@pytest.mark.parametrize("metric", ["l2", "ip", "l1", "linf"])
def test_the_ivf_is_siann_s_on_every_cpu_path(metric):
    x, q = data(2, n=3000, d=33, nq=30)
    ivf = IVF(x, metric, 50, "float", "cpu", gpu=None)
    for nprobe in (1, 4, 16):
        want = ref.ivf(x, ivf.built.centroids, ivf.built.assign, q, 10, nprobe, metric)
        for path in ("cpu-split", "cpu-query", "cpu-query-blas", "cpu-list"):
            if path == "cpu-query-blas" and metric not in ("l2", "ip"):
                continue
            np.testing.assert_array_equal(ivf.search(q, 10, nprobe, path), want, err_msg=f"{path} nprobe {nprobe}")


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine", "l1", "linf"])
def test_exact_search_is_siann_s(metric):
    x, q = data(3, n=1500, d=17, nq=20)
    ids, dists = ref.exact(x, q, 10, metric)
    np.testing.assert_array_equal(siann.Index(x, metric).search(q, 10).indices, ids)
    assert (np.diff(dists, axis=1) >= 0).all()


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_the_cross_check_without_a_blas_agrees(metric):
    """distances_einsum, the cross-check for a disagreement on summed products (BLAS libraries have had faults), gives
    the reference's distances by NumPy's own loops; it refuses the metrics that sum no products."""
    x, q = data(5, n=300, d=33, nq=8)
    np.testing.assert_allclose(ref.distances_einsum(q, x, metric), ref.distances(q, x, metric), rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError):
        ref.distances_einsum(q, x, "l1")
