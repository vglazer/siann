"""HNSW graphs FAISS built, imported by Index.from_hnsw: siann reads FAISS's files itself; its search of them
(HNSW's greedy descent of the upper layers, then siann's best-first search on layer 0) finds exactly what FAISS's own
search finds at the same width, computing one distance more per query (the entry point's, which FAISS's statistics
leave out); calibration and the early-termination rules as for any graph, saving, loading and serving from Rust (the
crate loads the layers and the rules), growth, files from several FAISS versions, and the errors.

The files in faiss_files/ were written by FAISS alone (benchmarks/faiss_export.py) over cuvs_files/fixture_x.npy
(2,000 Gaussian vectors of 32 dimensions), with FAISS's own searches of them (hnsw_search.npz). Only the last test
needs FAISS installed: it checks that siann reads each file, and an index passed in memory, as FAISS reads them."""
from pathlib import Path

import siann
import siann._graph
from siann import _backends
from siann._cpu import Core
from siann._faiss import read_hnsw

import numpy as np
import pytest

HERE = Path(__file__).parent
FILES = HERE / "faiss_files"
X = np.load(HERE / "cuvs_files" / "fixture_x.npy")
FOUND = np.load(FILES / "hnsw_search.npz")
Q = FOUND["queries"]
EFS = (10, 24, 80)
VERSIONS = sorted(FILES.glob("hnsw_l2_faiss*.faiss"))
CAGRA_FILES = sorted(FILES.glob("hnsw_cagra_l2_faiss*.faiss"))         # IndexHNSWCagra: IHNc (1.10), IHc2 (1.16)


def data(seed: int, n: int = 6000, d: int = 24):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d), dtype=np.float32), rng.standard_normal((400, d), dtype=np.float32)


def graph_line(index: siann.Index) -> str:
    return next(line.strip() for line in str(index.plan).splitlines() if "graph index" in line)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(a) & set(t)) / 10 for a, t in zip(found, truth, strict=True)]))


@pytest.mark.parametrize("metric", ["l2", "ip", "l1", "linf"])
def test_siann_finds_what_faiss_finds_at_the_same_width(metric):
    index = siann.Index.from_hnsw(FILES / f"hnsw_{metric}.faiss", metric, 0.9, calibration_queries=Q[:200],
                                  stop="none")
    g = index._ivf.graph
    assert g.layers is not None and g.links().shape[1] == 2 * 12
    assert g.on_gpu == (index._gpu is not None)                    # layer 0 on the GPU, where there is one
    core = index._ivf.core("graph")
    for ef in EFS:
        assert np.array_equal(g.search_cpu(Q, 10, ef), FOUND[f"{metric}_ids{ef}"])
        distances = core.graph_stats(Q, 10, ef)[3]
        assert distances.sum() == int(FOUND[f"{metric}_ndis{ef}"]) + len(Q)


def test_from_a_file_calibrated_and_planned():
    index = siann.Index.from_hnsw(FILES / "hnsw_l2.faiss", "l2", 0.95, calibration_queries=Q[:200], stop="none",
                                  tune=True)
    assert index.kind == "graph" and index.stop["rule"] == "none" and index._tune
    assert "routing measured" in str(index.plan)
    line = graph_line(index)
    assert line.startswith("graph index: HNSW (24 links per vector on layer 0, searched by siann), imported from "
                           "hnsw_l2.faiss (FAISS's HNSW, ")
    assert "from where HNSW's greedy descent of its" in line
    assert ("layer 0 from spread starting nodes" in line) == index._ivf.graph.siann_gpu
    truth = index.search(Q[200:], 10, path="cpu-exact").indices
    assert recall(index.search(Q[200:], 10, path="cpu-graph").indices, truth) >= 0.95 - 0.03


def test_saved_loaded_and_served_from_rust_with_its_layers_and_rule(tmp_path):
    index = siann.Index.from_hnsw(FILES / "hnsw_l2.faiss", "l2", 0.95, calibration_queries=Q[:200], stop="terminus")
    g = index._ivf.graph
    assert g.terminus is not None
    found = index.search(Q, 10, path="cpu-graph").indices
    path = tmp_path / "i.siann"
    index.save(path)
    loaded = siann.Index.load(path)
    lg = loaded._ivf.graph
    assert lg.layers["entry"] == g.layers["entry"] and lg.layers["widths"] == g.layers["widths"]
    assert np.array_equal(lg.layers["levels"], g.layers["levels"])
    assert np.array_equal(lg.layers["links"], g.layers["links"])
    assert graph_line(loaded) == graph_line(index)
    assert np.array_equal(loaded.search(Q, 10, path="cpu-graph").indices, found)
    want = index._ivf.core("graph").graph_stats(Q, 10, g.ef)
    got = Core.load(path).graph_stats(np.ascontiguousarray(Q), 10, g.ef)
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[3], want[3])     # layers and patience alike


def test_the_crate_loads_the_stopping_rules_of_any_graph(tmp_path):
    """Not HNSW's alone: a CAGRA graph's rules, saved, are the rules the crate searches with."""
    x, q = data(4, n=4000)
    index = siann.Index(x, "l2", recall=0.95, kind="graph", graph_builder="siann", calibration_queries=q[:200],
                        stop={"gamma": 0.1, "patience": 20})
    index.save(tmp_path / "c.siann")
    g = index._ivf.graph
    want = index._ivf.core("graph").graph_stats(q, 10, g.ef)
    got = Core.load(tmp_path / "c.siann").graph_stats(np.ascontiguousarray(q), 10, g.ef)
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[3], want[3])


def test_added_vectors_join_layer_zero():
    more = np.random.default_rng(5).standard_normal((400, X.shape[1]), dtype=np.float32)
    index = siann.Index.from_hnsw(FILES / "hnsw_l2.faiss", "l2", 0.9, calibration_queries=Q[:200], stop="none")
    index.add(more)
    if index._buf is not None:
        index._merge("test")
    g = index._ivf.graph
    assert g.layers is not None and len(g.layers["levels"]) == len(X) + len(more)
    assert g.on_gpu == (index._gpu is not None)
    assert (g.layers["levels"][len(X):] == 0).all()
    truth = index.search(Q[200:], 10, path="cpu-exact").indices
    assert recall(index.search(Q[200:], 10, path="cpu-graph").indices, truth) >= 0.85


@pytest.mark.parametrize("path", VERSIONS, ids=[p.stem for p in VERSIONS])
def test_files_from_several_faiss_versions(path):
    """FAISS 1.7.4, 1.10.0 and 1.16.0 each wrote the same 500 vectors' graph (1.16.0 builds it a little
    differently): each file reads to those vectors and a well-formed graph, which siann's search uses well."""
    h = read_hnsw(path)
    n = 500
    assert np.array_equal(h["x"], X[:n]) and h["metric"] == "l2" and h["links"].shape == (n, 24)
    assert h["links"].min() >= -1 and h["links"].max() < n and (h["links"][:, 0] >= 0).all()
    levels = h["layers"]["levels"]
    assert len(levels) == n and levels[h["layers"]["entry"]] == levels.max() == len(h["layers"]["widths"])
    upper = np.concatenate([[0], np.cumsum(h["layers"]["widths"])])      # upper-layer links of a node at each level
    assert len(h["layers"]["links"]) == upper[levels].sum()
    index = siann.Index.from_hnsw(path, "l2", 0.95, calibration_queries=Q[:200], stop="none")
    truth = index.search(Q[200:], 10, path="cpu-exact").indices
    assert recall(index.search(Q[200:], 10, path="cpu-graph").indices, truth) >= 0.95 - 0.03


def test_an_index_hnsw_cagra_at_float16_is_read_exactly(tmp_path):
    """FAISS's IndexHNSWCagra at Float16 (its vectors in FAISS's scalar quantizer at QT_fp16) is read as float32,
    exactly: the float16 values themselves, as FAISS's own reconstruction gives them."""
    from siann._faiss import read_hnsw
    h = read_hnsw(FILES / "cagra_fp16.faiss")
    assert h["dtype"] == "float16" and h["layers"] is not None        # base_level_only off: HNSW's upper layers
    np.testing.assert_array_equal(h["x"].astype(np.float16).astype(np.float32), h["x"])
    pytest.importorskip("faiss")
    np.testing.assert_array_equal(h["x"], faiss_vectors(FILES / "cagra_fp16.faiss", tmp_path)["x"])
    assert siann.Index.from_hnsw(FILES / "cagra_fp16.faiss", "l2", 0.9).n == len(h["x"])


def test_the_errors(tmp_path):
    with pytest.raises(TypeError, match="not a FAISS HNSW index"):
        siann.Index.from_hnsw(FILES / "flat.faiss", "l2", 0.9)
    with pytest.raises(ValueError, match="it serves 'ip' or 'cosine', not 'l2'"):
        siann.Index.from_hnsw(FILES / "hnsw_ip.faiss", "l2", 0.9)
    with pytest.raises(TypeError, match="IndexHNSWSQ, whose vectors are stored compressed"):
        siann.Index.from_hnsw(FILES / "sq.faiss", "l2", 0.9)
    with pytest.raises(ValueError, match="metric must be one of"):
        siann.Index.from_hnsw(FILES / "hnsw_l2.faiss", "hamming", 0.9)
    cut = tmp_path / "cut.faiss"
    cut.write_bytes((FILES / "hnsw_l2.faiss").read_bytes()[:100_000])
    with pytest.raises(ValueError, match="ends early"):
        siann.Index.from_hnsw(cut, "l2", 0.9)


@pytest.mark.parametrize("path", sorted(FILES.glob("hnsw_*.faiss")), ids=lambda p: p.stem)
def test_read_as_faiss_reads_it(path):
    """With FAISS installed: siann's reading of each file (and of the index FAISS reads from it, passed in memory)
    gives FAISS's own arrays: the vectors, the levels, the links of every layer, the entry point."""
    faiss = pytest.importorskip("faiss")
    f = faiss.read_index(str(path))
    h, m = read_hnsw(path), read_hnsw(f)
    assert m["version"] == faiss.__version__ and h["version"] is None
    for k in ("x", "links", "ids"):
        assert np.array_equal(h[k], m[k]) if h[k] is not None else m[k] is None
    if h["layers"] is not None:
        for k in ("entry", "levels", "widths", "links"):
            assert np.array_equal(np.asarray(h["layers"][k]), np.asarray(m["layers"][k]))
    owner = f                                    # owns the C++ index: the downcast proxies below do not
    top = faiss.downcast_index(owner)
    f = top
    if isinstance(top, faiss.IndexIDMap):                                # its ids, then the HNSW it wraps
        assert np.array_equal(h["ids"], faiss.vector_to_array(top.id_map))
        f = faiss.downcast_index(top.index)
    hnsw = f.hnsw
    levels = faiss.vector_to_array(hnsw.levels)
    offsets = faiss.vector_to_array(hnsw.offsets).astype(np.int64)
    neighbors = faiss.vector_to_array(hnsw.neighbors)
    assert np.array_equal(h["x"], faiss.downcast_index(f.storage).reconstruct_n(0, f.ntotal))
    if h["layers"] is not None:
        assert np.array_equal(h["layers"]["levels"], levels - 1) and h["layers"]["entry"] == hnsw.entry_point
    assert np.array_equal(h["links"], neighbors[offsets[:-1, None] + np.arange(h["links"].shape[1])])
    assert h["ef_search"] == hnsw.efSearch


@pytest.mark.parametrize("path", CAGRA_FILES, ids=[p.stem for p in CAGRA_FILES])
def test_faiss_s_index_hnsw_cagra_searched_from_layer_0_as_faiss_searches_it(path):
    """FAISS's IndexHNSWCagra (IHNc from FAISS 1.10, IHc2 from 1.16) at float32 with base_level_only: read without
    FAISS, its upper layers left aside as FAISS's search leaves them, searched from siann's spread starting nodes."""
    h = read_hnsw(path)
    assert h["kind"] == "IndexHNSWCagra" and h["layers"] is None and h["ids"] is None
    assert np.array_equal(h["x"], X[:500]) and h["links"].shape == (500, 24)
    index = siann.Index.from_hnsw(path, "l2", 0.95, calibration_queries=Q[:200], stop="none")
    assert index._ivf.graph.layers is None
    assert "IndexHNSWCagra, an L2 graph, layer 0 alone" in graph_line(index)
    truth = index.search(Q[200:], 10, path="cpu-exact").indices
    assert recall(index.search(Q[200:], 10, path="cpu-graph").indices, truth) >= 0.95 - 0.03


def test_an_index_id_map_gives_the_index_its_ids(tmp_path):
    """An IndexHNSWFlat inside FAISS's IndexIDMap: each row's id from the map, searches answering in those ids, kept by
    a saved index."""
    index = siann.Index.from_hnsw(FILES / "hnsw_idmap_l2.faiss", "l2", 0.95, calibration_queries=Q[:200], stop="none")
    ids = 1_000_000 + 7 * np.arange(500)
    assert "its ids from an IndexIDMap" in graph_line(index)
    found = index.search(Q[200:], 10, path="cpu-graph").indices
    assert np.isin(found, ids).all()
    rows = (found - 1_000_000) // 7
    truth = siann.Index(X[:500], "l2").search(Q[200:], 10).indices
    assert recall(rows, truth) >= 0.95 - 0.03
    index.save(tmp_path / "m.siann")
    assert np.array_equal(siann.Index.load(tmp_path / "m.siann").search(Q[200:], 10, path="cpu-graph").indices, found)


def test_to_hnsw_writes_faiss_s_own_file_back(tmp_path):
    """An HNSW graph imported from FAISS, written back by to_hnsw: FAISS's file again, byte for byte but for its
    efConstruction (not carried) and efSearch (siann's calibrated width)."""
    index = siann.Index.from_hnsw(FILES / "hnsw_l2.faiss", "l2", 0.95, calibration_queries=Q[:200], stop="none")
    out = index.to_hnsw(tmp_path / "back.faiss")
    assert out["format"] == "IndexHNSWFlat" and out["ef_search"] == index._ivf.graph.ef and not out["ids"]
    old, new = (FILES / "hnsw_l2.faiss").read_bytes(), (tmp_path / "back.faiss").read_bytes()
    assert len(old) == len(new) and sum(a != b for a, b in zip(old, new, strict=True)) <= 8
    h = read_hnsw(tmp_path / "back.faiss")
    assert h["ef_search"] == out["ef_search"] and np.array_equal(h["links"], read_hnsw(FILES / "hnsw_l2.faiss")["links"])


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine", "l1", "linf"])
def test_to_hnsw_writes_a_siann_graph_as_index_hnsw_cagra(metric, tmp_path):
    """A graph siann built, written by to_hnsw as FAISS's IndexHNSWCagra (layer 0 alone): read back by siann with the
    same links and vectors (cosine as inner product over the normalized vectors), and searched as well."""
    index = siann.Index(X, metric, recall=0.95, kind="graph", calibration_queries=Q[:200], stop="none")
    out = index.to_hnsw(tmp_path / "g.faiss")
    assert out["format"] == "IndexHNSWCagra" and out["metric"] == {"cosine": "ip"}.get(metric, metric)
    h = read_hnsw(tmp_path / "g.faiss")
    g = index._ivf.graph
    assert h["kind"] == "IndexHNSWCagra" and h["layers"] is None and np.array_equal(h["links"], g.links())
    assert np.allclose(h["x"], index._x) and h["metric"] == out["metric"]
    back = siann.Index.from_hnsw(tmp_path / "g.faiss", metric, 0.95, calibration_queries=Q[:200], stop="none")
    truth = index.search(Q[200:], 10, path="cpu-exact").indices
    assert recall(back.search(Q[200:], 10, path="cpu-graph").indices, truth) >= 0.95 - 0.03


def test_to_hnsw_keeps_ids_merges_first_and_refuses_an_index_without_a_graph(tmp_path):
    index = siann.Index.from_hnsw(FILES / "hnsw_idmap_l2.faiss", "l2", 0.9, calibration_queries=Q[:200], stop="none")
    out = index.to_hnsw(tmp_path / "ids.faiss")
    assert out["ids"] and np.array_equal(read_hnsw(tmp_path / "ids.faiss")["ids"], 1_000_000 + 7 * np.arange(500))
    grown = siann.Index(X[:1500], "l2", recall=0.9, kind="graph", calibration_queries=Q[:200], stop="none")
    grown.add(X[1500:])
    grown.to_hnsw(tmp_path / "grown.faiss")                           # merged first: every vector written
    assert len(read_hnsw(tmp_path / "grown.faiss")["x"]) == len(X)
    with pytest.raises(ValueError, match="has none"):
        siann.Index(X, "l2").to_hnsw(tmp_path / "exact.faiss")


# FAISS's search, in a process of its own: it starts FAISS's OpenMP runtime, which cannot share a process with
# PyTorch's on macOS (other tests start PyTorch's); reading files, as the tests above do, starts neither
FAISS_SEARCH = """
import sys, numpy as np, faiss
path, queries, ef, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
owner = faiss.read_index(path)                 # owns the C++ index; the proxies below do not
f = faiss.downcast_index(owner)
inner = faiss.downcast_index(f.index) if isinstance(f, faiss.IndexIDMap) else f
if ef:
    inner.hnsw.efSearch = ef
kind = type(faiss.downcast_index(inner)).__name__
base = bool(getattr(inner, "base_level_only", False))
np.savez(out, found=f.search(np.load(queries), 10)[1], kind=kind, base=base)
"""


FAISS_VECTORS = """
import sys, numpy as np, faiss
owner = faiss.read_index(sys.argv[1])
f = faiss.downcast_index(owner)
np.savez(sys.argv[2], x=f.reconstruct_n(0, f.ntotal), base=bool(getattr(f, "base_level_only", False)))
"""


def faiss_vectors(path, tmp_path) -> dict:
    """The vectors FAISS reconstructs from a file, and its base_level_only, in a process of its own (as above)."""
    import subprocess
    import sys
    subprocess.run([sys.executable, "-c", FAISS_VECTORS, str(path), str(tmp_path / "v.npz")], check=True)
    with np.load(tmp_path / "v.npz") as r:
        return {"x": r["x"], "base": bool(r["base"])}


def faiss_search(path, queries: np.ndarray, ef: int, tmp_path) -> dict:
    import subprocess
    import sys
    np.save(tmp_path / "q.npy", queries)
    subprocess.run([sys.executable, "-c", FAISS_SEARCH, str(path), str(tmp_path / "q.npy"), str(ef),
                    str(tmp_path / "r.npz")], check=True)
    with np.load(tmp_path / "r.npz") as r:
        return {"found": r["found"], "kind": str(r["kind"]), "base": bool(r["base"])}


@pytest.mark.parametrize("source, metric", [("hnsw", "l2"), ("siann", "l2"), ("ids", "l2"), ("hnsw", "l1"),
                                            ("siann", "l1")])
def test_faiss_reads_and_searches_what_to_hnsw_writes(source, metric, tmp_path):
    """With FAISS installed: FAISS reads each file to_hnsw writes and searches it (in a process of its own). FAISS's
    search of its own graph written back finds what it found before; of a siann graph (IndexHNSWCagra, from random
    entries, so not siann's exact results), the recall siann's own search reaches; with ids, it answers in them."""
    pytest.importorskip("faiss")
    if source == "hnsw":
        index = siann.Index.from_hnsw(FILES / f"hnsw_{metric}.faiss", metric, 0.95, calibration_queries=Q[:200],
                                      stop="none")
    elif source == "siann":
        index = siann.Index(X, metric, recall=0.95, kind="graph", calibration_queries=Q[:200], stop="none")
    else:
        index = siann.Index.from_hnsw(FILES / "hnsw_idmap_l2.faiss", "l2", 0.95, calibration_queries=Q[:200],
                                      stop="none")
    index.to_hnsw(tmp_path / "f.faiss")
    if source == "hnsw":
        assert np.array_equal(faiss_search(tmp_path / "f.faiss", Q, 24, tmp_path)["found"], FOUND[f"{metric}_ids24"])
        return
    r = faiss_search(tmp_path / "f.faiss", Q[200:], 0, tmp_path)
    if index._ivf.graph.layers is None:                              # a CAGRA graph: IndexHNSWCagra, layer 0 alone
        # a FAISS build whose Python wrapper lacks IndexHNSWCagra (FAISS 1.14.1's GPU wheels on PyPI, from
        # faiss-gpu-wheels) gives its parent class, and no base_level_only to read; the recall below still holds
        assert (r["kind"] == "IndexHNSWCagra" and r["base"]) or r["kind"] == "IndexHNSW"
    else:                                                            # an HNSW graph: IndexHNSWFlat with its layers
        assert r["kind"] == "IndexHNSWFlat"
    truth = index.search(Q[200:], 10, path="cpu-exact").indices
    assert recall(r["found"], truth) >= recall(index.search(Q[200:], 10, path="cpu-graph").indices, truth) - 0.05
    if source == "ids":
        assert np.isin(r["found"], 1_000_000 + 7 * np.arange(500)).all()


def test_from_hnsw_keeps_a_short_graph_on_request(monkeypatch):
    """require_recall=False on from_hnsw as on siann.Index: a graph short of the target is refused by default and
    kept on request, with the recall it reached."""
    monkeypatch.setattr(siann._graph, "MAX_EF", 10)          # the widest search: too narrow for recall 0.999
    with pytest.raises(RuntimeError, match="below the target"):
        siann.Index.from_hnsw(FILES / "hnsw_l2.faiss", "l2", 0.999, calibration_queries=Q[:200], stop="none")
    kept = siann.Index.from_hnsw(FILES / "hnsw_l2.faiss", "l2", 0.999, calibration_queries=Q[:200], stop="none",
                                 require_recall=False)
    assert 0 < kept.graph_recall["cpu"] < 0.999



@pytest.mark.skipif(not _backends.get("mlx").available(), reason="no Apple GPU (MLX)")
@pytest.mark.parametrize("metric", ["l2", "ip", "l1", "linf"])
def test_layer_zero_searched_on_the_gpu(metric, tmp_path):
    """siann's GPU search takes an HNSW graph's layer 0 from spread starting nodes, its 24 links (M 12) padded to 32
    with empty slots, which change nothing (64 finds the same); calibrated on its own, saved, loaded."""
    from siann import graph_metal

    import mlx.core as mx
    index = siann.Index.from_hnsw(FILES / f"hnsw_{metric}.faiss", metric, 0.95, calibration_queries=Q[:200])
    g = index._ivf.graph
    assert "gpu-graph" in index.paths and g.itopk is not None and "layer 0 from spread starting nodes" in str(index.plan)
    padded = g.gpu_links()
    assert padded.shape[1] == 32 and (padded[:, 24:] == -1).all() and np.array_equal(padded[:, :24], g.links())
    truth = index.search(Q[200:], 10, path="cpu-exact").indices
    found = index.search(Q[200:], 10, path="gpu-graph").indices
    assert recall(found, truth) >= 0.9
    wider = np.concatenate([padded, np.full((len(padded), 32), -1, dtype=padded.dtype)], axis=1)
    e = mx.array(graph_metal.entries(len(X), g.itopk))
    x = mx.array(np.asarray(index._x, dtype=np.float32))
    assert np.array_equal(graph_metal.mlx_search(x, mx.array(padded), e, Q[200:], 10, g.itopk, metric),
                          graph_metal.mlx_search(x, mx.array(wider), e, Q[200:], 10, g.itopk, metric))
    index.save(tmp_path / "h.siann")
    back = siann.Index.load(tmp_path / "h.siann")
    assert back._ivf.graph.itopk == g.itopk
    assert np.array_equal(back.search(Q[200:], 10, path="gpu-graph").indices, found)
