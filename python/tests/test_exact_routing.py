"""Exact search's device: siann's default threshold for each metric, the one index.tune() measures, kept by a saved
index; device= overrides it."""
import json

import siann
from siann import _cpu_choices

import numpy as np
import pytest

gpu_only = pytest.mark.skipif(not siann.gpu_available(), reason="no GPU available")
XB = np.random.default_rng(0).standard_normal((2000, 16), dtype=np.float32)


def test_defaults():
    assert _cpu_choices.EXACT_GPU_FROM == {"l2": 5, "l1": 2, "linf": 2, "cosine": 1, "ip": 1}
    assert _cpu_choices.describe_exact(None) == "always on the CPU"
    assert _cpu_choices.describe_exact(1) == "always on the GPU"
    assert "below 5 queries" in _cpu_choices.describe_exact(5)


@gpu_only
def test_routing_follows_the_threshold():
    index = siann.Index(XB, "l2")
    assert [index.route(b) for b in (1, 4, 5, 500)] == ["cpu", "cpu", "gpu", "gpu"]
    assert "below 5 queries" in str(index.plan) and "siann's default" in str(index.plan)
    index._cpu_choices["exact_gpu_from"] = None                  # as index.tune() records "always the CPU"
    assert index.route(10_000) == "cpu"


def test_device_overrides_it():
    assert siann.Index(XB, "l1", device="cpu").route(10_000) == "cpu"


def test_devices_give_the_same_neighbors():
    q = XB[:40] + 0.01
    index = siann.Index(XB, "l2")
    cpu = index.search(q, 5, device="cpu")
    other = index.search(q, 5, device="gpu" if siann.gpu_available() else "cpu")
    np.testing.assert_allclose(other.scores, cpu.scores, rtol=1e-4, atol=1e-4)


@gpu_only
def test_tune_measures_it_and_a_saved_index_keeps_it(tmp_path):
    index = siann.Index(XB, "l2")
    index.tune()
    t = index._cpu_choices["exact_gpu_from"]
    assert t is None or t >= 1
    assert "exact search" in str(index.plan) and "measured by index.tune()" in str(index.plan)
    index.save(tmp_path / "e.siann")
    assert siann.Index.load(tmp_path / "e.siann")._exact_gpu_from() == t


def test_a_file_from_before_3_keeps_its_profile_s_threshold(tmp_path):
    index = siann.Index(XB, "l2")
    index.save(tmp_path / "old.siann")
    data = dict(np.load(tmp_path / "old.siann"))
    meta = json.loads(bytes(data["meta"]).decode("utf-8"))
    meta["profile"] = {"source": "tuned", "cpu_below": {"l2": 9}, "meta": {}, "rates": []}
    data["meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez(tmp_path / "old2.npz", **data)
    assert siann.Index.load(tmp_path / "old2.npz")._exact_gpu_from() == 9
