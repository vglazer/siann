"""The siann crate's serving API (siann::Index, what a Rust service calls) against the Python package: an index
saved by index.save, loaded by the crate, finds the same neighbors with the same scores as
index.search(..., device="cpu") at every batch size (each takes the CPU path the index routes it to), for every
metric, every kind (exact, the IVF, the graph), byte storage, and the index's own ids; explicit methods, fewer
vectors than k, and the errors."""
import siann
from siann._cpu import Core
from siann._graph import mlxvs_version

import numpy as np
import pytest

BATCHES = (1, 2, 7, 64, 300)


def data(n, d, seed, integer=False):
    rng = np.random.default_rng(seed)
    c = np.random.default_rng(42).standard_normal((40, d), dtype=np.float32)
    x = c[rng.integers(0, 40, n)] + 0.4 * rng.standard_normal((n, d), dtype=np.float32)
    if integer:
        x = np.clip(np.rint((x + 3) * 40), 0, 255).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def same_as_python(index, path, q, k=10):
    index.save(path)
    served = Core.load(path)
    n, d, metric, kind, nprobe, ef, graph = served.describe()
    assert (n, d, metric, kind, nprobe) == (index.n, index.d, index.metric, index.kind, index.nprobe)
    assert graph == (index.kind == "graph")
    if graph:
        assert ef == index._ivf.graph.ef
    for b in BATCHES:
        want = index.search(q[:b], k, device="cpu")
        ids, scores = served.search(q[:b], k)
        assert np.array_equal(ids, want.indices), (b, index._ivf_path(b, "cpu") if index.kind != "exact" else "exact")
        np.testing.assert_array_equal(scores, want.scores)
    return served


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip", "l1", "linf"])
def test_exact(metric, tmp_path):
    x, q = data(3000, 16, 1), data(300, 16, 2)
    same_as_python(siann.Index(x, metric, device="cpu"), tmp_path / "e.siann", q)


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip", "l1", "linf"])
@pytest.mark.parametrize("kind", ["ivf", "graph"])
def test_ivf_and_graph(metric, kind, tmp_path):
    x, q = data(6000, 16, 3), data(300, 16, 4)
    index = siann.Index(x, metric, recall=0.9, kind=kind, calibration_queries=q[:200], device="cpu")
    same_as_python(index, tmp_path / "a.siann", q)


def test_auto_bytes_and_own_ids(tmp_path):
    x, q = data(8000, 24, 5, integer=True), data(300, 24, 6, integer=True)
    index = siann.Index(np.empty((0, 24), dtype=np.float32), "l2", recall=0.9, calibration_queries=q[:200],
                        device="cpu")
    index.add(x, ids=np.arange(8000, dtype=np.int64) * 7 + 3)        # merged at save: built, with these ids
    index.save(tmp_path / "b.siann")
    again = siann.Index.load(tmp_path / "b.siann", device="cpu")
    assert again.kind in ("ivf", "graph") and again._storage == "uint8"
    served = same_as_python(again, tmp_path / "c.siann", q)
    ids, _ = served.search(q[:5], 10)
    assert (ids % 7 == 3).all()


def test_methods_and_edges(tmp_path):
    x, q = data(6000, 16, 7), data(200, 16, 8)
    index = siann.Index(x, "l2", recall=0.9, kind="graph", calibration_queries=q[:100], device="cpu")
    index.save(tmp_path / "m.siann")
    served = Core.load(tmp_path / "m.siann")
    truth = siann.Index(x, "l2").search(q, 10).indices

    def recall(ids):
        return np.mean([len(set(a) & set(t)) / 10 for a, t in zip(ids, truth, strict=True)])
    assert np.array_equal(served.search(q, 10, "exact")[0], truth)
    assert recall(served.search(q, 10, "graph")[0]) >= 0.85
    assert recall(served.search(q, 10, "ivf")[0]) >= 0.85
    assert recall(served.search(q, 10, "ivf", width=1)[0]) < recall(served.search(q, 10, "ivf", width=64)[0])
    small = siann.Index(x[:3], "l1")
    small.save(tmp_path / "s.siann")
    ids, scores = Core.load(tmp_path / "s.siann").search(q[:2], 5)
    assert (ids[:, 3:] == -1).all() and np.isinf(scores[:, 3:]).all()
    with pytest.raises(ValueError, match="d columns"):
        served.search(np.zeros((2, 15), dtype=np.float32), 10)
    with pytest.raises(ValueError, match="has no IVF or graph"):
        Core.load(tmp_path / "s.siann").search(q[:2], 5, "graph")
    (tmp_path / "bad.siann").write_bytes(b"not an index")
    with pytest.raises(ValueError, match="not a siann index file"):
        Core.load(tmp_path / "bad.siann")


def test_the_file_rust_writes_is_numpys_npz(tmp_path):
    """index.save writes through Rust (siann::npz::write): NumPy reads the file, every member's CRC checks, and its
    arrays are the ones np.savez would write."""
    import zipfile
    x, q = data(5000, 16, 9, integer=True), data(100, 16, 10, integer=True)
    index = siann.Index(x, "l2", recall=0.9, kind="graph", calibration_queries=q, device="cpu")
    index.save(tmp_path / "r.siann")
    with zipfile.ZipFile(tmp_path / "r.siann") as zf:
        assert zf.testzip() is None
    z = np.load(tmp_path / "r.siann")
    assert {"meta", "x", "centroids", "assign", "graph", "calibration_queries"} <= set(z.files)
    assert z["x"].dtype == np.uint8 and np.array_equal(z["x"], x.astype(np.uint8))
    assert np.array_equal(z["graph"], index._ivf.graph.links()) and z["assign"].dtype == np.int32


@pytest.mark.parametrize("metric", ["l2", "ip", "l1"])
def test_every_path_and_width_as_python_overrides_them(metric, tmp_path):
    """siann::Method::Path and Index::paths against search(path=..., nprobe=..., ef=...): the same CPU paths,
    and each path, at its calibrated width and at another, the same neighbors and scores."""
    x, q = data(6000, 16, 7), data(300, 16, 8)
    index = siann.Index(x, metric, recall=0.9, kind="graph", calibration_queries=q[:200], device="cpu",
                        graph_builder="siann", graph_search="siann")
    index.save(tmp_path / "p.siann")
    served = Core.load(tmp_path / "p.siann")
    assert tuple(served.paths()) == tuple(p for p in index.paths if p.startswith("cpu-"))
    for path in served.paths():
        widths = [None] if path == "cpu-exact" else [None, 5, 60]
        for w in widths:
            given = {} if w is None else ({"ef": w} if path == "cpu-graph" else {"nprobe": w})
            for b in (1, 64):
                want = index.search(q[:b], 10, path=path, **given)
                ids, scores = served.search(q[:b], 10, path, w)
                assert np.array_equal(ids, want.indices), (path, w, b)
                np.testing.assert_array_equal(scores, want.scores)
    with pytest.raises(ValueError, match="takes no width"):
        served.search(q[:5], 10, "cpu-exact", 3)


@pytest.mark.parametrize("metric", ["l2", "ip", "l1"])
def test_float16_graph_rows(metric, tmp_path):
    """The CPU graph search over float16 copies of the rows: the same neighbors and scores from Python and the
    crate (the file says which rows it searches), at least about the float32 rows' recall."""
    x, q = data(6000, 16, 9), data(300, 16, 10)
    index = siann.Index(x, metric, recall=0.9, kind="graph", calibration_queries=q[:200], device="cpu",
                        graph_builder="siann", graph_search="siann")
    full = index.search(q[200:], 10, path="cpu-graph").indices
    index._ivf.graph.cpu_rows = "float16"
    half = index.search(q[200:], 10, path="cpu-graph")
    assert (half.indices == full).mean() > 0.95
    index.save(tmp_path / "h.siann")
    served = Core.load(tmp_path / "h.siann")
    for b in (1, 64):
        ids, scores = served.search(q[200:200 + b], 10, "cpu-graph")
        assert np.array_equal(ids, half.indices[:b]) and np.array_equal(scores, half.scores[:b])
    again = siann.Index.load(tmp_path / "h.siann", device="cpu")
    assert again._ivf.graph.cpu_rows == "float16"
    assert np.array_equal(again.search(q[200:], 10, path="cpu-graph").indices, half.indices)


def test_float16_rows_need_float16_range():
    from siann._cpu import Core
    x = data(500, 8, 11) * 1e5                       # past 65,504
    links = np.zeros((500, 32), dtype=np.int64) - 1
    core = Core(x, "l2")
    core.set_ivf(np.ascontiguousarray(x[:1]), np.zeros(500, dtype=np.int64), "l2", False, 1)
    with pytest.raises(ValueError, match="float16's range"):
        core.set_graph(links, 64, True)


def test_float16_graph_rows_by_default_from_256_dimensions(tmp_path):
    x, q = data(4000, 300, 12), data(200, 300, 13)
    index = siann.Index(x, "l2", recall=0.9, kind="graph", calibration_queries=q[:100], device="cpu",
                        graph_builder="siann", graph_search="siann")
    assert index._ivf.graph.cpu_rows == "float16" and "over float16 copies of the rows" in str(index.plan)
    index.save(tmp_path / "d.siann")
    ids, scores = Core.load(tmp_path / "d.siann").search(q[100:], 10, "cpu-graph")
    want = index.search(q[100:], 10, path="cpu-graph")
    assert np.array_equal(ids, want.indices) and np.array_equal(scores, want.scores)
    big = siann.Index(x * 1e5, "l2", recall=0.9, kind="graph", calibration_queries=q[:100] * 1e5, device="cpu",
                      graph_builder="siann", graph_search="siann")
    assert big._ivf.graph.cpu_rows == "float32"                       # past float16's range
    narrow = siann.Index(x[:, :100], "l2", recall=0.9, kind="graph", calibration_queries=q[:100, :100],
                         device="cpu", graph_builder="siann", graph_search="siann")
    assert narrow._ivf.graph.cpu_rows == "float32"


@pytest.mark.skipif(mlxvs_version() is None or not siann.gpu_available(), reason="mlxvs with an Apple GPU")
@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_a_graph_mlxvs_built_is_served_by_the_crate(metric, tmp_path):
    """A plug-in's graph lives in siann's own file: the crate loads it and searches it as Python's CPU search does."""
    x, q = data(6000, 16, 14), data(300, 16, 15)
    index = siann.Index(x, metric, recall=0.9, kind="graph", calibration_queries=q[:200], graph_builder="mlxvs")
    assert index._ivf.graph.builder.startswith("mlxvs")
    index.save(tmp_path / "m.siann")
    served = Core.load(tmp_path / "m.siann")
    for b in (1, 64):
        ids, scores = served.search(q[200:200 + b], 10, "cpu-graph")
        want = index.search(q[200:200 + b], 10, path="cpu-graph")
        assert np.array_equal(ids, want.indices) and np.array_equal(scores, want.scores)


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_a_graph_searched_from_cuvs_s_nodes_is_served_so(metric, tmp_path):
    """entries="cuvs" saved and read by the crate: its searches start from cuVS's nodes, as Python's do."""
    x, q = data(6000, 16, 7), data(300, 16, 8)
    index = siann.Index(x, metric, recall=0.9, kind="graph", calibration_queries=q[:200], device="cpu",
                        entries="cuvs")
    same_as_python(index, tmp_path / "c.siann", q)
