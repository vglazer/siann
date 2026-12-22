"""mlxvs's saved CAGRA graphs (siann._mlxvs), read on any machine and imported by siann.Index.from_cagra as cuVS's
are. The files in mlxvs_files/ were written by mlxvs alone (benchmarks/mlxvs_export.py) over cuvs_files/
fixture_x.npy: by L2 (32 links, float32), inner product (32 links, float16) and cosine (64 links)."""
import json
import struct
from pathlib import Path

import siann
from siann import _mlxvs

import numpy as np
import pytest

HERE = Path(__file__).parent
FILES = HERE / "mlxvs_files"
X = np.load(HERE / "cuvs_files" / "fixture_x.npy")


@pytest.mark.parametrize(("name", "metric", "degree", "dtype"), [
    ("mlxvs_l2.safetensors", "l2", 32, "<f4"),
    ("mlxvs_ip_float16.safetensors", "ip", 32, "<f2"),
    ("mlxvs_cosine_64.safetensors", "cosine", 64, "<f4")])
def test_files_mlxvs_wrote(name, metric, degree, dtype):
    g = _mlxvs.read_mlxvs(FILES / name)
    assert (g["metric"], g["degree"], g["n"], g["d"], g["dtype"]) == (metric, degree, 2000, 32, dtype)
    assert g["links"].shape == (2000, degree) and g["links"].min() >= 0 and g["links"].max() < 2000
    if metric == "l2":
        assert np.array_equal(g["vectors"], X)
    if metric == "ip":
        assert np.array_equal(g["vectors"], X.astype(np.float16))


def test_read_cagra_reads_mlxvs_files_as_built():
    g = siann.read_cagra(FILES / "mlxvs_cosine_64.safetensors")
    assert (g.metric, g.degree, g.dimensions) == ("cosine", 64, 32)
    assert np.array_equal(g.links, _mlxvs.read_mlxvs(FILES / "mlxvs_cosine_64.safetensors")["links"])


def recall(found, truth):
    return np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth, strict=True)])


def test_from_cagra_imports_an_mlxvs_graph(tmp_path):
    q = np.random.default_rng(5).standard_normal((300, 32), dtype=np.float32)
    index = siann.Index.from_cagra(FILES / "mlxvs_l2.safetensors", "l2", 0.9, device="cpu", calibration_queries=q[:200])
    assert "imported from mlxvs_l2.safetensors (an L2 graph, 32 links per vector)" in str(index.plan)
    found = index.search(q[200:], 10, path="cpu-graph").indices
    assert recall(found, siann.Index(X, "l2").search(q[200:], 10).indices) >= 0.85
    index.save(tmp_path / "m.siann")
    back = siann.Index.load(tmp_path / "m.siann", device="cpu")
    assert np.array_equal(back.search(q[200:], 10, path="cpu-graph").indices, found)
    cos = siann.Index.from_cagra(FILES / "mlxvs_cosine_64.safetensors", "cosine", 0.9, device="cpu")
    assert "(a cosine graph, 64 links per vector)" in str(cos.plan)                # kept as built
    ip = siann.Index.from_cagra(FILES / "mlxvs_ip_float16.safetensors", "ip", 0.9, device="cpu")
    assert ip.kind == "graph"


def test_from_cagra_refuses_mlxvs_files_that_do_not_fit(tmp_path):
    with pytest.raises(ValueError, match="holds an inner-product graph: it serves 'ip' or 'cosine', not 'l2'"):
        siann.Index.from_cagra(FILES / "mlxvs_ip_float16.safetensors", "l2", 0.9, device="cpu")
    with pytest.raises(ValueError, match="xb differs from the vectors"):         # stored as float16, given float32
        siann.Index.from_cagra(FILES / "mlxvs_ip_float16.safetensors", "ip", 0.9, xb=X, device="cpu")
    head = json.dumps({"__metadata__": {"format": "something.else"}}).encode()
    (tmp_path / "other.safetensors").write_bytes(struct.pack("<Q", len(head)) + head)
    with pytest.raises(ValueError, match="not an mlxvs CAGRA file"):
        siann.Index.from_cagra(tmp_path / "other.safetensors", "l2", 0.9, device="cpu")
