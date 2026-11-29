"""NVIDIA cuVS as a plug-in: its CAGRA file format read and written on any machine (a graph's round trip; short
lists as cuVS's empty slots; a file holding its vectors refused), and graph_builder= / graph_search= "cuvs"
refused, with the reason, where cuVS cannot run. cuVS's own build and search run on an NVIDIA GPU only
(benchmarks/nvidia_cuvs.py)."""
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


def test_a_file_with_its_vectors_is_refused(tmp_path):
    b = bytearray(_cuvs.cagra_bytes(np.zeros((2, 32), dtype=np.int32), 8, "l2"))
    b[-4] = 1                                              # "the vectors follow"
    (tmp_path / "v.cuvs").write_bytes(bytes(b))
    with pytest.raises(ValueError, match="includes its vectors"):
        _cuvs.read_cagra(tmp_path / "v.cuvs")


@pytest.mark.skipif(_cuvs.cuvs_version() is not None, reason="cuVS is installed here")
def test_cuvs_refused_where_it_cannot_run():
    x = np.random.default_rng(2).standard_normal((2000, 8), dtype=np.float32)
    for name in ("graph_builder", "graph_search"):
        with pytest.raises(RuntimeError, match=f"{name}='cuvs', but cuVS is not installed"):
            siann.Index(x, "l2", recall=0.9, **{name: "cuvs"})
