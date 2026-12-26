"""NVIDIA cuVS as a plug-in: its CAGRA file format read and written on any machine (a graph's round trip; short
lists as cuVS's empty slots; files cuVS 26.06 wrote, with and without their vectors, for each metric), and
graph_builder= / graph_search= "cuvs" refused, with the reason, where cuVS cannot run. cuVS's own build and search
run on an NVIDIA GPU only (benchmarks/nvidia_cuvs.py).

The fixture_* files in cuvs_files/ were written by cuVS 26.06 alone on a T4 (benchmarks/cuvs_export.py; format 5):
CAGRA graphs over fixture_x.npy, 2,000 Gaussian vectors of 32 dimensions; by L2 at cuVS's default degree (64) with
the vectors, by inner product at degree 32 without them, by cosine at degree 64 without them. The cuvs6_* files were
written by cuVS 26.12 on a T4 (benchmarks/nvidia_format6.py; format 6): by L2, inner product and cosine at cuVS's
default degree, each with and without its vectors (cuvs6_<metric>_x.npy, 2,000 Gaussian vectors of 32 dimensions)."""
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
        assert _cuvs.cagra_bytes(g["links"], 32, metric, version=5) == (FILES / name).read_bytes()  # byte for byte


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
    with pytest.raises(ValueError, match="has 64 links per vector; an import can prune"):
        siann.Index.from_cagra(FILES / "fixture_sqeuclidean_default_data.cagra", "l2", 0.9, device="cpu",
                               graph_degree=128)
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


def _cagra_file(tmp_path, version: int, with_data: bool = True, ids: np.ndarray | None = None) -> Path:
    """The L2 fixture cuVS 26.06 wrote (format 5) laid out as cuVS writes format ``version`` (4, 5 or 6; from cuVS's
    cagra_serialize.cuh at v25.10, v26.06 and v26.12), with or without its vectors and source indices: a check of the
    reader against the source until files cuVS 26.08 on wrote are in cuvs_files."""
    from siann._cuvs import _record, _records
    with open(FILES / "fixture_sqeuclidean_default_data.cagra", "rb") as f:
        dtype, r = _records(f)
    _, n, d, degree, metric, graph, _, tag, cuda, rows, dim, stride, data = r
    out = [np.int32(version)] + ([np.uint32(2 if with_data else 0)] if version >= 6 else [])
    out += [np.uint32(n), np.uint32(d), np.uint32(degree), np.int32(metric), graph]
    flags = (1 if with_data else 0) | (2 if ids is not None else 0)
    out.append(np.bool_(with_data) if version == 4 else np.uint32(flags))
    if with_data:
        out += [np.uint32(tag), np.int32(cuda), np.int64(rows), np.uint32(dim), np.uint32(stride),
                np.ascontiguousarray(data[:, :d])]
    if ids is not None:
        out.append(ids.astype(np.uint32))
    path = tmp_path / f"v{version}.cagra"
    path.write_bytes(dtype.encode("latin1").ljust(4, b"\x00") + b"".join(_record(np.asarray(a)) for a in out))
    return path


@pytest.mark.parametrize("version", [4, 5, 6])
def test_cagra_files_of_each_format(version, tmp_path):
    """Formats 4 (cuVS 25.08-25.10), 5 (25.12-26.06) and 6 (26.08-26.12) read alike: the graph, the vectors, the
    metric."""
    want = _cuvs.read_cagra(FILES / "fixture_sqeuclidean_default_data.cagra")
    got = _cuvs.read_cagra(_cagra_file(tmp_path, version))
    assert got["version"] == version and got["metric"] == want["metric"] and got["ids"] is None
    assert np.array_equal(got["links"], want["links"]) and np.array_equal(got["vectors"], want["vectors"])
    with pytest.raises(ValueError, match="siann reads formats 4, 5, 6"):
        b = bytearray(_cagra_file(tmp_path, version).read_bytes())
        p = tmp_path / "bad.cagra"
        b[4 + 128] = 9                                                   # the version record's first data byte
        p.write_bytes(bytes(b))
        _cuvs.read_cagra(p)


@pytest.mark.parametrize("version", [5, 6])
def test_source_indices_become_the_index_s_ids(version, tmp_path):
    """From format 5 the flag is a bitmask: source indices (each graph row's index in the original data) without the
    vectors are read as such, not as vectors; with them, from_cagra's index answers in those ids."""
    x = np.load(FILES / "fixture_x.npy")
    src = 5_000 + 3 * np.arange(len(x))
    alone = _cuvs.read_cagra(_cagra_file(tmp_path, version, with_data=False, ids=src))
    assert alone["vectors"] is None and np.array_equal(alone["ids"], src)
    public = siann.read_cagra(_cagra_file(tmp_path, version, with_data=False, ids=src))
    assert public.vectors is None and public.ids.dtype == np.int64 and np.array_equal(public.ids, src)
    assert siann.read_cagra(FILES / "fixture_sqeuclidean_default_data.cagra").ids is None
    path = _cagra_file(tmp_path, version, ids=src)
    q = np.random.default_rng(7).standard_normal((300, 32), dtype=np.float32)
    index = siann.Index.from_cagra(path, "l2", 0.9, device="cpu", calibration_queries=q[:200])
    assert "its ids from cuVS's source indices" in str(index.plan)
    found = index.search(q[200:], 10, path="cpu-graph").indices
    assert np.isin(found, src).all()
    truth = siann.Index(x, "l2").search(q[200:], 10).indices
    rows = (found - 5_000) // 3
    assert np.mean([len(set(f) & set(t)) / 10 for f, t in zip(rows, truth, strict=True)]) >= 0.85


@pytest.mark.parametrize("name", ["fixture_sqeuclidean_default_data.cagra", "fixture_inner_product_32_nodata.cagra",
                                  "fixture_cosine_default_nodata.cagra"])
def test_the_writer_writes_cuvs_s_own_files(name):
    """Format 5, with or without the vectors: byte for byte the files cuVS 26.06 wrote on a T4."""
    g = _cuvs.read_cagra(FILES / name)
    data = _cuvs.cagra_bytes(g["links"], g["d"], g["metric"], g["dtype"], version=5, vectors=g["vectors"])
    assert data == (FILES / name).read_bytes()


@pytest.mark.parametrize("version", [4, 5, 6])
def test_to_cagra_round_trips(version, tmp_path):
    """A cuVS graph imported and written back by to_cagra, and a graph siann built, at each format: read back with
    the same links and vectors, and searched as well."""
    x = np.load(FILES / "fixture_x.npy")
    q = np.random.default_rng(8).standard_normal((300, 32), dtype=np.float32)
    imported = siann.Index.from_cagra(FILES / "fixture_sqeuclidean_default_data.cagra", "l2", 0.9, device="cpu",
                                      calibration_queries=q[:200])
    built = siann.Index(x, "l2", recall=0.9, kind="graph", device="cpu", calibration_queries=q[:200])
    for index in (imported, built):
        out = index.to_cagra(tmp_path / "g.cagra", version=version)
        assert out["version"] == version and out["degree"] == index._ivf.graph.degree and out["ids"] is None
        g = _cuvs.read_cagra(tmp_path / "g.cagra")
        assert g["version"] == version and np.array_equal(g["links"], index._ivf.graph.links())
        assert np.array_equal(g["vectors"], x)
        back = siann.Index.from_cagra(tmp_path / "g.cagra", "l2", 0.9, device="cpu", calibration_queries=q[:200])
        truth = siann.Index(x, "l2").search(q[200:], 10).indices
        found = back.search(q[200:], 10, path="cpu-graph").indices
        assert np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth, strict=True)]) >= 0.85


def test_to_cagra_writes_an_hnsw_graph_its_ids_and_cosine(tmp_path):
    """An HNSW graph from FAISS: its layer 0 written with its empty slots (all-ones ids, read back as empty), its
    upper layers left out, its IndexIDMap's ids as source indices; ids that do not fit, or format 4, beside the file;
    cosine over the normalized vectors; L1 refused."""
    hfiles = Path(__file__).with_name("faiss_files")
    index = siann.Index.from_hnsw(hfiles / "hnsw_idmap_l2.faiss", "l2", 0.9, stop="none")
    out = index.to_cagra(tmp_path / "h.cagra")
    assert out["upper_layers"] == "left out" and out["ids"] == "source indices"
    g = _cuvs.read_cagra(tmp_path / "h.cagra")
    assert np.array_equal(g["links"], index._ivf.graph.links()) and (g["links"] < 0).any()
    assert np.array_equal(g["ids"], 1_000_000 + 7 * np.arange(500))
    four = index.to_cagra(tmp_path / "h4.cagra", version=4)
    assert four["ids"] == f"beside: {tmp_path / 'h4.cagra'}.ids.npy"
    assert np.array_equal(np.load(str(tmp_path / "h4.cagra") + ".ids.npy"), 1_000_000 + 7 * np.arange(500))
    x = np.load(FILES / "fixture_x.npy")
    cos = siann.Index(x, "cosine", recall=0.9, kind="graph", device="cpu")
    assert cos.to_cagra(tmp_path / "c.cagra")["metric"] == "cosine"
    c = _cuvs.read_cagra(tmp_path / "c.cagra")
    assert c["metric"] == "cosine" and np.allclose(np.linalg.norm(c["vectors"], axis=1), 1, atol=1e-5)
    with pytest.raises(ValueError, match="take L2, inner product and cosine"):
        siann.Index(x, "l1", recall=0.9, kind="graph", device="cpu").to_cagra(tmp_path / "l1.cagra")
    with pytest.raises(ValueError, match="version must be one of"):
        index.to_cagra(tmp_path / "v.cagra", version=7)


def test_to_cagra_takes_its_version_by_name(tmp_path):
    """to_cagra's version is keyword-only, like every option in siann's API."""
    index = siann.Index.from_cagra(FILES / "fixture_sqeuclidean_default_data.cagra", "l2", 0.9, device="cpu")
    with pytest.raises(TypeError):
        index.to_cagra(tmp_path / "g.cagra", 5)
    assert index.to_cagra(tmp_path / "g.cagra", version=5)["version"] == 5


def test_imports_keep_a_short_graph_on_request(monkeypatch):
    """require_recall=False on the imports as on siann.Index: a graph short of the target is refused by default and
    kept on request, with the recall it reached."""
    import siann._graph
    monkeypatch.setattr(siann._graph, "MAX_EF", 10)          # the widest search: too narrow for recall 0.999
    q = np.random.default_rng(9).standard_normal((200, 32), dtype=np.float32)
    path = FILES / "fixture_sqeuclidean_default_data.cagra"
    with pytest.raises(RuntimeError, match="below the target"):
        siann.Index.from_cagra(path, "l2", 0.999, device="cpu", calibration_queries=q, stop="none")
    kept = siann.Index.from_cagra(path, "l2", 0.999, device="cpu", calibration_queries=q, stop="none",
                                  require_recall=False)
    assert 0 < kept.graph_recall["cpu"] < 0.999


FORMAT6 = [(name, kind) for name in ("sqeuclidean", "inner_product", "cosine") for kind in ("data", "nodata")]


@pytest.mark.parametrize(("name", "kind"), FORMAT6)
def test_files_cuvs_26_12_wrote_in_format_6(name, kind):
    """Format 6, as cuVS 26.12 wrote it on a T4 (benchmarks/nvidia_format6.py, 2026-12-24: 2,000 Gaussian vectors of
    32 dimensions, cuVS's defaults, saved with and without the vectors): siann reads every link and vector as cuVS
    saved them, and its writer gives the same file byte for byte."""
    path = FILES / f"cuvs6_{name}_{kind}.cagra"
    x = np.load(FILES / f"cuvs6_{name}_x.npy")
    g = _cuvs.read_cagra(path)
    assert g["version"] == 6 and g["links"].shape == (len(x), 64)
    assert {"sqeuclidean": "l2", "inner_product": "ip", "cosine": "cosine"}[name] == g["metric"]
    assert (g["vectors"] is None) if kind == "nodata" else np.array_equal(g["vectors"], x)
    data = _cuvs.cagra_bytes(g["links"], g["d"], g["metric"], g["dtype"], version=6, vectors=g["vectors"])
    assert data == path.read_bytes()
    public = siann.read_cagra(path)
    assert np.array_equal(public.links, g["links"])
    metric = {"sqeuclidean": "l2", "inner_product": "ip", "cosine": "cosine"}[name]
    index = siann.Index.from_cagra(path, metric, 0.9, xb=None if kind == "data" else x, device="cpu")
    assert index._ivf.graph.links().shape == (len(x), 64)


def test_from_hnsw_prunes_layer_zero_as_from_cagra_prunes(tmp_path):
    """graph_degree on an HNSW import: layer 0 pruned as siann prunes a cuVS graph, the upper layers left out (their
    links assume M), the graph searched and written for cuVS at the degree asked; more than layer 0 has, refused."""
    hfiles = Path(__file__).with_name("faiss_files")
    full = siann.Index.from_hnsw(hfiles / "hnsw_l2.faiss", "l2", 0.9, stop="none")
    have = full._ivf.graph.degree
    pruned = siann.Index.from_hnsw(hfiles / "hnsw_l2.faiss", "l2", 0.9, stop="none", graph_degree=16)
    g = pruned._ivf.graph
    assert have > 16 and g.degree == 16 and g.layers is None and "pruned to 16" in str(pruned.plan)
    x = np.asarray(pruned._x)
    found = pruned.search(x[:20], 5).indices
    assert (found[:, 0] == np.arange(20)).mean() >= 0.9                    # each vector finds itself
    assert pruned.to_cagra(tmp_path / "p.cagra")["degree"] == 16
    assert _cuvs.read_cagra(tmp_path / "p.cagra")["degree"] == 16
    with pytest.raises(ValueError, match="never add"):
        siann.Index.from_hnsw(hfiles / "hnsw_l2.faiss", "l2", 0.9, graph_degree=128)


def test_a_graph_carried_between_cuvs_s_and_faiss_s_formats(tmp_path):
    """The converter both ways, no NVIDIA hardware: a CAGRA file of 64 links pruned to 32 and written for FAISS
    (IndexHNSWCagra, M 16), read back; FAISS's HNSW pruned to 16 and written for cuVS, read back at that degree."""
    x = np.load(FILES / "fixture_x.npy")
    built = siann.Index(x, "l2", recall=0.9, kind="graph", device="cpu", stop="none")
    built.to_cagra(tmp_path / "g.cagra")
    to_faiss = siann.Index.from_cagra(tmp_path / "g.cagra", "l2", 0.9, xb=x, graph_degree=32, stop="none")
    out = to_faiss.to_hnsw(tmp_path / "g.faiss")
    assert out["format"] == "IndexHNSWCagra" and to_faiss._ivf.graph.degree == 32
    back = siann.Index.from_hnsw(tmp_path / "g.faiss", "l2", 0.9, stop="none")
    assert np.array_equal(back._ivf.graph.links(), to_faiss._ivf.graph.links())
    hfiles = Path(__file__).with_name("faiss_files")
    to_cuvs = siann.Index.from_hnsw(hfiles / "hnsw_l2.faiss", "l2", 0.9, stop="none", graph_degree=16)
    to_cuvs.to_cagra(tmp_path / "h.cagra")
    again = siann.Index.from_cagra(tmp_path / "h.cagra", "l2", 0.9, xb=np.asarray(to_cuvs._x), stop="none")
    assert again._ivf.graph.degree == 16
    assert np.array_equal(again._ivf.graph.links(), to_cuvs._ivf.graph.links())
