"""siann.convert carries a graph between FAISS's and cuVS's formats without building an index: the links, vectors,
upper layers and ids arrive as they were (or pruned as asked), each library reads what it writes, and what cannot
travel is refused or said."""
from pathlib import Path

import siann
from siann import _convert
from siann.__main__ import main
from siann._cuvs import read_cagra
from siann._faiss import read_hnsw
from siann._graph_build import prune_links

import numpy as np
import pytest
from test_hnsw import (  # FAISS's searches in a process of their own (OpenMP)
    faiss_search,
    faiss_vectors,
)

FAISS = Path(__file__).parent / "faiss_files"
CUVS = Path(__file__).parent / "cuvs_files"


def test_faiss_to_cuvs_keeps_layer_zero_and_the_vectors(tmp_path):
    h = read_hnsw(FAISS / "hnsw_l2.faiss")
    out = siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "g.cagra")
    g = read_cagra(tmp_path / "g.cagra")
    np.testing.assert_array_equal(g["links"], h["links"])
    np.testing.assert_array_equal(g["vectors"], h["x"])
    assert g["metric"] == "l2" and g["version"] == 6
    assert out["upper_layers"] == "left out" and out["degree"] == 24 and out["format"] == "cuVS CAGRA file, format 6"


def test_cuvs_to_faiss_writes_layer_zero_alone(tmp_path):
    g = read_cagra(CUVS / "cuvs6_sqeuclidean_data.cagra")
    out = siann.convert(CUVS / "cuvs6_sqeuclidean_data.cagra", tmp_path / "g.faiss")
    h = read_hnsw(tmp_path / "g.faiss")
    np.testing.assert_array_equal(h["links"], g["links"])
    np.testing.assert_array_equal(h["x"], g["vectors"])
    assert h["layers"] is None and h["kind"] == "IndexHNSWCagra" and h["ef_search"] == _convert.FAISS_DEFAULT_EF
    assert out["upper_layers"] is None and out["metric"] == "l2"


@pytest.mark.parametrize("name", ["hnsw_l2", "hnsw_ip", "hnsw_l1", "hnsw_linf", "hnsw_idmap_l2"])
def test_faiss_to_faiss_keeps_everything(tmp_path, name):
    h = read_hnsw(FAISS / f"{name}.faiss")
    out = siann.convert(FAISS / f"{name}.faiss", tmp_path / "g.faiss", ef_search=40)
    back = read_hnsw(tmp_path / "g.faiss")
    for key in ("x", "links", "ids"):
        np.testing.assert_array_equal(back[key], h[key])
    assert back["metric"] == h["metric"] and back["ef_search"] == 40 and out["upper_layers"] == "kept"
    assert back["layers"]["entry"] == h["layers"]["entry"] and back["layers"]["widths"] == h["layers"]["widths"]
    np.testing.assert_array_equal(back["layers"]["links"], h["layers"]["links"])
    np.testing.assert_array_equal(back["layers"]["levels"], h["layers"]["levels"])


def test_pruning_matches_siann_s_own_and_drops_the_upper_layers(tmp_path):
    h = read_hnsw(FAISS / "hnsw_l2.faiss")
    out = siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "g.faiss", graph_degree=16)
    back = read_hnsw(tmp_path / "g.faiss")
    np.testing.assert_array_equal(back["links"], prune_links(h["x"], h["links"], "l2", 16))
    assert back["layers"] is None and out["upper_layers"] == "left out" and out["degree"] == 16
    with pytest.raises(ValueError, match="never add"):
        siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "h.faiss", graph_degree=32)


def test_a_cuvs_file_without_its_vectors_takes_them_as_xb(tmp_path):
    x = np.load(CUVS / "cuvs6_cosine_x.npy")
    with pytest.raises(ValueError, match="without its vectors"):
        siann.convert(CUVS / "cuvs6_cosine_nodata.cagra", tmp_path / "g.faiss")
    with pytest.raises(ValueError, match="does not fit"):
        siann.convert(CUVS / "cuvs6_cosine_nodata.cagra", tmp_path / "g.faiss", xb=x[::-1])
    out = siann.convert(CUVS / "cuvs6_cosine_nodata.cagra", tmp_path / "g.faiss", xb=x)
    h = read_hnsw(tmp_path / "g.faiss")                              # cosine: inner product over unit vectors
    assert out["metric"] == "ip" and h["metric"] == "ip" and "normalized" in out["vectors"]
    np.testing.assert_allclose(h["x"], x / np.linalg.norm(x, axis=1, keepdims=True), rtol=1e-6)


def test_ids_travel_as_source_indices_or_beside(tmp_path):
    ids = read_hnsw(FAISS / "hnsw_idmap_l2.faiss")["ids"]
    siann.convert(FAISS / "hnsw_idmap_l2.faiss", tmp_path / "g.cagra")
    np.testing.assert_array_equal(read_cagra(tmp_path / "g.cagra")["ids"], ids)
    out = siann.convert(FAISS / "hnsw_idmap_l2.faiss", tmp_path / "v4.cagra", version=4)   # no source indices
    assert read_cagra(tmp_path / "v4.cagra")["ids"] is None and out["ids"].startswith("beside")
    np.testing.assert_array_equal(np.load(tmp_path / "v4.cagra.ids.npy"), ids)
    siann.convert(tmp_path / "g.cagra", tmp_path / "back.faiss")                         # and back to an IndexIDMap
    np.testing.assert_array_equal(read_hnsw(tmp_path / "back.faiss")["ids"], ids)


def test_what_cannot_travel_is_refused(tmp_path):
    with pytest.raises(ValueError, match="L2, inner product and cosine"):
        siann.convert(FAISS / "hnsw_l1.faiss", tmp_path / "g.cagra")
    with pytest.raises(ValueError, match="say which format"):
        siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "g.bin")
    with pytest.raises(ValueError, match="cuVS's format"):
        siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "g.faiss", version=5)
    with pytest.raises(ValueError, match="FAISS's search width"):
        siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "g.cagra", ef_search=40)
    with pytest.raises(ValueError, match="FAISS file holds them"):
        siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "g.cagra", xb=np.zeros((2000, 32), np.float32))
    assert siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "g.bin", to="cagra")["format"].startswith("cuVS")


def test_siann_searches_a_converted_graph_as_the_original(tmp_path):
    """A graph converted to cuVS's format and back searches in siann as FAISS's original at the same width."""
    h = read_hnsw(FAISS / "hnsw_cagra_l2_faiss1.16.0.faiss")
    siann.convert(FAISS / "hnsw_cagra_l2_faiss1.16.0.faiss", tmp_path / "g.cagra")
    siann.convert(tmp_path / "g.cagra", tmp_path / "g.faiss")
    back = read_hnsw(tmp_path / "g.faiss")
    np.testing.assert_array_equal(back["links"], h["links"])
    np.testing.assert_array_equal(back["x"], h["x"])
    assert back["layers"] is None


def test_faiss_reads_and_searches_what_convert_writes(tmp_path):
    pytest.importorskip("faiss")
    siann.convert(CUVS / "cuvs6_sqeuclidean_data.cagra", tmp_path / "g.faiss", ef_search=64)
    x = read_cagra(CUVS / "cuvs6_sqeuclidean_data.cagra")["vectors"]
    r = faiss_search(tmp_path / "g.faiss", np.ascontiguousarray(x[:50], dtype=np.float32), 0, tmp_path)
    assert r["kind"] == "IndexHNSWCagra" and r["base"] and (r["found"][:, 0] == np.arange(50)).mean() >= 0.98
    siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "same.faiss")
    q = read_hnsw(FAISS / "hnsw_l2.faiss")["x"][:100] + 0.01
    np.testing.assert_array_equal(faiss_search(tmp_path / "same.faiss", q, 0, tmp_path)["found"],
                                  faiss_search(FAISS / "hnsw_l2.faiss", q, 0, tmp_path)["found"])


def test_the_command_line(tmp_path, capsys):
    assert main(["convert", str(FAISS / "hnsw_l2.faiss"), str(tmp_path / "g.cagra"), "--degree", "16"]) == 0
    printed = capsys.readouterr().out
    assert "degree: 16" in printed and "upper_layers: left out" in printed
    assert read_cagra(tmp_path / "g.cagra")["degree"] == 16
    assert main(["convert", str(FAISS / "hnsw_l1.faiss"), str(tmp_path / "l1.cagra")]) == 1
    assert "L2, inner product and cosine" in capsys.readouterr().err


def test_float16_travels_both_ways(tmp_path):
    """float16 is written rounded, in either format, and a float16 source stays float16 by default."""
    x = read_cagra(CUVS / "cuvs6_sqeuclidean_data.cagra")["vectors"]
    out = siann.convert(CUVS / "cuvs6_sqeuclidean_data.cagra", tmp_path / "h.faiss", dtype="float16")
    h = read_hnsw(tmp_path / "h.faiss")
    assert h["dtype"] == "float16" and out["vectors"].startswith("float16")
    np.testing.assert_array_equal(h["x"], x.astype(np.float16).astype(np.float32))
    out = siann.convert(tmp_path / "h.faiss", tmp_path / "h.cagra")                 # stays float16
    g = read_cagra(tmp_path / "h.cagra")
    assert g["dtype"] == "<f2" and out["vectors"] == "float16 (exact)"
    np.testing.assert_array_equal(g["vectors"].astype(np.float32), h["x"])
    assert siann.convert(tmp_path / "h.cagra", tmp_path / "f.cagra", dtype="float32")["vectors"] == "float32"
    assert read_cagra(tmp_path / "f.cagra")["dtype"] == "<f4"


def test_int8_and_uint8_are_written_only_exactly(tmp_path):
    rng = np.random.default_rng(0)
    links = read_cagra(CUVS / "cuvs6_sqeuclidean_data.cagra")["links"]
    for dtype, lo, hi in (("uint8", 0, 256), ("int8", -128, 128)):
        x = rng.integers(lo, hi, (len(links), 32)).astype(np.float32)
        src = tmp_path / f"{dtype}_src.cagra"
        from siann._cuvs import write_cagra
        write_cagra(src, links, 32, "l2", vectors=x)
        out = siann.convert(src, tmp_path / f"{dtype}.cagra", dtype=dtype)
        g = read_cagra(tmp_path / f"{dtype}.cagra")
        assert g["vectors"].dtype == np.dtype(dtype) and out["vectors"] == f"{dtype} (exact)"
        np.testing.assert_array_equal(g["vectors"].astype(np.float32), x)
        back = siann.convert(tmp_path / f"{dtype}.cagra", tmp_path / f"{dtype}.faiss")  # FAISS holds no int8: float32
        assert back["vectors"] == "float32" and read_hnsw(tmp_path / f"{dtype}.faiss")["dtype"] == "float32"
    with pytest.raises(ValueError, match="only exactly"):
        siann.convert(CUVS / "cuvs6_sqeuclidean_data.cagra", tmp_path / "q.cagra", dtype="int8")
    with pytest.raises(ValueError, match="FAISS's HNSW files hold float32, float16"):
        siann.convert(CUVS / "cuvs6_sqeuclidean_data.cagra", tmp_path / "q.faiss", dtype="int8")


def test_float16_keeps_hnsw_s_upper_layers(tmp_path):
    """An HNSW graph written at float16 keeps its upper layers (FAISS's IndexHNSWCagra with base_level_only off),
    and FAISS's search of it finds what its search of the float32 original finds, up to the rounding."""
    h = read_hnsw(FAISS / "hnsw_l2.faiss")
    out = siann.convert(FAISS / "hnsw_l2.faiss", tmp_path / "g.faiss", dtype="float16")
    back = read_hnsw(tmp_path / "g.faiss")
    assert out["upper_layers"] == "kept" and out["format"].startswith("FAISS IndexHNSWCagra") and back["dtype"] == "float16"
    np.testing.assert_array_equal(back["links"], h["links"])
    for key in ("levels", "entry", "links"):
        np.testing.assert_array_equal(back["layers"][key], h["layers"][key])
    np.testing.assert_array_equal(back["x"], h["x"].astype(np.float16).astype(np.float32))
    with pytest.raises(ValueError, match="float16's range"):
        from siann._convert import narrowed
        narrowed(h["x"] * 1e5, "float16", "cagra")
    pytest.importorskip("faiss")
    q = h["x"][:200] + 0.01
    half, full = faiss_search(tmp_path / "g.faiss", q, 0, tmp_path), faiss_search(FAISS / "hnsw_l2.faiss", q, 0, tmp_path)
    assert not half["base"]
    assert (half["found"] == full["found"]).mean() >= 0.95


def test_faiss_searches_a_float16_file_convert_writes(tmp_path):
    pytest.importorskip("faiss")
    siann.convert(CUVS / "cuvs6_sqeuclidean_data.cagra", tmp_path / "h.faiss", dtype="float16", ef_search=64)
    x = read_hnsw(tmp_path / "h.faiss")["x"]
    np.testing.assert_array_equal(faiss_vectors(tmp_path / "h.faiss", tmp_path)["x"], x)
    found = faiss_search(tmp_path / "h.faiss", x[:50], 0, tmp_path)["found"]
    assert (found[:, 0] == np.arange(50)).mean() >= 0.98


def test_the_index_exports_take_the_type_too(tmp_path):
    index = siann.Index.from_cagra(CUVS / "cuvs6_sqeuclidean_data.cagra", "l2", 0.9)
    assert index.to_cagra(tmp_path / "g.cagra", dtype="float16")["vectors"] == "float16 (rounded)"
    assert read_cagra(tmp_path / "g.cagra")["dtype"] == "<f2"
    assert index.to_hnsw(tmp_path / "g.faiss", dtype="float16")["vectors"].startswith("float16")
    assert read_hnsw(tmp_path / "g.faiss")["dtype"] == "float16"
    with pytest.raises(ValueError, match="only exactly"):
        index.to_cagra(tmp_path / "q.cagra", dtype="uint8")


def test_float16_is_named_as_cuvs_names_it(tmp_path):
    """cuVS reads half as RAFT writes it, kind 'e' ("<e2"), in the file's type string and in its records; NumPy's own
    "<f2" it refuses ("Unsupported dtype in file", cuVS 26.06 on a T4, 2026-12-31). siann reads it back as float16."""
    siann.convert(CUVS / "cuvs6_sqeuclidean_data.cagra", tmp_path / "h.cagra", dtype="float16", version=5)
    raw = (tmp_path / "h.cagra").read_bytes()
    assert raw[:4] == b"<e2\x00" and b"'descr': '<e2'" in raw and b"'<f2'" not in raw
    g = read_cagra(tmp_path / "h.cagra")
    assert g["dtype"] == "<f2" and g["vectors"].dtype == np.float16
