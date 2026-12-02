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
