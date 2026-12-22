"""NVIDIA cuVS as a plug-in: its CAGRA file format read and written on any machine (a graph's round trip; short
lists as cuVS's empty slots; files cuVS 26.06 wrote, with and without their vectors, for each metric), and
graph_builder= / graph_search= "cuvs" refused, with the reason, where cuVS cannot run. cuVS's own build and search
run on an NVIDIA GPU only (benchmarks/nvidia_cuvs.py).

The files in cuvs_files/ were written by cuVS 26.06 alone on a T4 (benchmarks/cuvs_export.py): CAGRA graphs over
fixture_x.npy, 2,000 Gaussian vectors of 32 dimensions; by L2 at cuVS's default degree (64) with the vectors, by
inner product at degree 32 without them, by cosine at degree 64 without them."""
from pathlib import Path

import siann
from siann import _cuvs

import numpy as np
import pytest


def test_cagra_file_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    links = rng.integers(0, 500, (500, 32)).astype(np.int32)
    links[3, 30:] = -1                                      # a short list
    _cuvs.write_cagra(tmp_path / "g.cuvs", links, 24, "ip")
    back = _cuvs.read_cagra(tmp_path / "g.cuvs")
    assert back["metric"] == "ip" and (back["n"], back["d"], back["degree"]) == (500, 24, 32)
    assert np.array_equal(back["links"], links)


def test_cagra_file_records_are_cuvs_s(tmp_path):
    """The layout of cuVS 26.06's own file (checked byte for byte against one written by cuVS on a T4): a type
    string, then .npy records with 128-byte headers, the last a uint32 0 (no vectors)."""
    b = _cuvs.cagra_bytes(np.zeros((2, 32), dtype=np.int32), 8, "l2")
    assert b.startswith(b"<f4\x00\x93NUMPY\x01\x00v\x00{'descr': '<i4', 'fortran_order': False, 'shape': ()}")
    assert b.endswith(b"'shape': ()}" + b" " * 64 + b"\n\x00\x00\x00\x00")


FILES = Path(__file__).with_name("cuvs_files")


@pytest.mark.parametrize(("name", "metric", "degree", "with_vectors"), [
    ("fixture_sqeuclidean_default_data.cagra", "l2", 64, True),
    ("fixture_inner_product_32_nodata.cagra", "ip", 32, False),
    ("fixture_cosine_default_nodata.cagra", "cosine", 64, False)])
def test_files_cuvs_wrote(name, metric, degree, with_vectors):
    x = np.load(FILES / "fixture_x.npy")
    g = _cuvs.read_cagra(FILES / name)
    assert (g["metric"], g["degree"], g["n"], g["d"], g["dtype"]) == (metric, degree, 2000, 32, "<f4")
    assert g["links"].shape == (2000, degree) and g["links"].min() >= 0 and g["links"].max() < 2000
    if with_vectors:
        assert np.array_equal(g["vectors"], x)
    else:
        assert g["vectors"] is None
        assert _cuvs.cagra_bytes(g["links"], 32, metric) == (FILES / name).read_bytes()     # byte for byte


@pytest.mark.parametrize(("name", "metric", "degree", "with_vectors"), [
    ("fixture_sqeuclidean_default_data.cagra", "l2", 64, True),
    ("fixture_inner_product_32_nodata.cagra", "ip", 32, False),
    ("fixture_cosine_default_nodata.cagra", "cosine", 64, False)])
def test_read_cagra_keeps_the_graph_as_built(name, metric, degree, with_vectors):
    g = siann.read_cagra(FILES / name)
    raw = _cuvs.read_cagra(FILES / name)
    assert isinstance(g, siann.CagraGraph)
    assert (g.metric, g.degree, g.dimensions) == (metric, degree, 32)
    assert np.array_equal(g.links, raw["links"])                     # every link, none pruned
    if with_vectors:
        assert np.array_equal(g.vectors, np.load(FILES / "fixture_x.npy"))
    else:
        assert g.vectors is None


def test_a_file_with_compressed_vectors_is_refused(tmp_path):
    b = bytearray((FILES / "fixture_sqeuclidean_default_data.cagra").read_bytes())
    tag = 4 + 132 * 5 + (128 + 2000 * 64 * 4) + 132 + 132 - 4      # type string, 5 scalars, the graph, 2 scalars
    assert b[tag:tag + 4] == b"\x02\x00\x00\x00"                     # each record: a 128-byte header, then data
    b[tag] = 3
    (tmp_path / "c.cagra").write_bytes(bytes(b))
    with pytest.raises(ValueError, match="stores its vectors compressed"):
        _cuvs.read_cagra(tmp_path / "c.cagra")


@pytest.mark.skipif(_cuvs.cuvs_version() is not None, reason="cuVS is installed here")
def test_cuvs_refused_where_it_cannot_run():
    x = np.random.default_rng(2).standard_normal((2000, 8), dtype=np.float32)
    for name in ("graph_builder", "graph_search"):
        with pytest.raises(RuntimeError, match=f"{name}='cuvs', but cuVS is not installed"):
            siann.Index(x, "l2", recall=0.9, **{name: "cuvs"})


def test_a_cuvs_graph_pruned_to_32():
    """cuVS's 64 links per vector pruned to siann's 32 as siann's own build prunes: each list ordered nearest first,
    then CAGRA's optimization; on lists already in that order, exactly siann's own optimization."""
    from siann import _graph_build
    from siann._cpu import optimize_graph
    g = _cuvs.read_cagra(FILES / "fixture_sqeuclidean_default_data.cagra")
    x, n = g["vectors"], g["n"]
    links = _graph_build.prune_links(x, g["links"], "l2")
    assert links.shape == (n, 32) and links.min() >= 0 and links.max() < n
    assert not (links == np.arange(n)[:, None]).any()
    assert all(len(set(r)) == 32 for r in links)
    assert np.array_equal(_graph_build.prune_links(x, g["links"], "l2"), links)          # the same every time
    knn, _ = _graph_build.knn_graph(x, "l2", device="cpu", gpu=None)
    assert np.array_equal(_graph_build.prune_links(x, knn, "l2"),
                          np.asarray(optimize_graph(np.ascontiguousarray(knn), 32), dtype=np.int32))


def test_from_cagra_imports_a_cuvs_graph(tmp_path):
    """siann.Index.from_cagra over a graph cuVS built: its 64 links kept as built (pruned to 32 where graph_degree=32
    asks), calibrated, searched, saved and loaded with the same neighbors and degree; the plan says where the graph
    came from."""
    x = np.load(FILES / "fixture_x.npy")
    q = np.random.default_rng(5).standard_normal((300, 32), dtype=np.float32)
    index = siann.Index.from_cagra(FILES / "fixture_sqeuclidean_default_data.cagra", "l2", 0.9, device="cpu",
                                   calibration_queries=q[:200])
    assert "imported from fixture_sqeuclidean_default_data.cagra (an L2 graph, 64 links per vector)" in str(index.plan)
    assert index._ivf.graph.links().shape == (len(x), 64) and "CAGRA (64 links per vector)" in str(index.plan)
    pruned = siann.Index.from_cagra(FILES / "fixture_sqeuclidean_default_data.cagra", "l2", 0.9, device="cpu",
                                    calibration_queries=q[:200], graph_degree=32)
    assert "(an L2 graph, 64 links per vector, pruned to 32 by siann)" in str(pruned.plan)
    assert pruned._ivf.graph.links().shape == (len(x), 32)
    assert "cpu-graph" in index.paths
    found = index.search(q[200:], 10, path="cpu-graph").indices
    truth = siann.Index(x, "l2").search(q[200:], 10).indices
    assert np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth, strict=True)]) >= 0.85
    index.save(tmp_path / "imported.siann")
    back = siann.Index.load(tmp_path / "imported.siann", device="cpu")
    assert np.array_equal(back.search(q[200:], 10, path="cpu-graph").indices, found)
    assert back._ivf.graph.degree == 64 and back._graph_degree == 64          # a rebuild after removals: 64 too
    cos = siann.Index.from_cagra(FILES / "fixture_sqeuclidean_default_data.cagra", "cosine", 0.9, device="cpu")
    assert "cpu-graph" in cos.paths                                        # cosine from an L2 graph
    ip = siann.Index.from_cagra(FILES / "fixture_inner_product_32_nodata.cagra", "ip", 0.9, xb=x, device="cpu")
    assert "(an inner-product graph, 32 links per vector)" in str(ip.plan)                     # 32 links: taken as they are
    chosen = siann.Index.from_cagra(FILES / "fixture_sqeuclidean_default_data.cagra", "l2", 0.9, device="cpu",
                                    calibration_queries=q[:200], stop={"patience": 4}, tune=True)
    assert chosen.stop["rule"] == "terminus" and chosen.stop["patience"] == 4               # stop= and tune= as for Index
    assert chosen._tune and "routing measured" in str(chosen.plan)


@pytest.mark.parametrize(("name", "metric", "xb", "match"), [
    ("fixture_cosine_default_nodata.cagra", "l2", "x", "holds a cosine graph: it serves 'cosine', not 'l2'"),
    ("fixture_cosine_default_nodata.cagra", "cosine", None, "saved without its vectors: pass them as xb"),
    ("fixture_inner_product_32_nodata.cagra", "ip", "shuffled", "xb does not fit the graph"),
    ("fixture_sqeuclidean_default_data.cagra", "l2", "changed", "in 1 row \\(the first: 7\\)"),
    ("fixture_sqeuclidean_default_data.cagra", "l2", "short", "xb is 1,999 x 32, the graph 2,000 x 32")])
def test_from_cagra_refuses(name, metric, xb, match):
    x = np.load(FILES / "fixture_x.npy")
    given = {"x": x, None: None, "shuffled": x[np.random.default_rng(1).permutation(len(x))],
             "changed": x + (np.arange(len(x)) == 7)[:, None], "short": x[1:]}[xb]
    with pytest.raises(ValueError, match=match):
        siann.Index.from_cagra(FILES / name, metric, 0.9, xb=given, device="cpu")
