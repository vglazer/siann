"""siann._graph.CALIBRATE_CPU = False (benchmarks timing the GPU alone, metal_rules_timing.py --gpu-only): a graph
index's GPU search is calibrated as always, its rules included, and its CPU search is left at the GPU's width,
untuned; by default nothing changes."""
import siann
import siann._graph
from siann import _backends

import numpy as np
import pytest


def _gpu() -> str | None:
    """Apple's GPU through MLX, or NVIDIA's through PyTorch."""
    if _backends.get("mlx").available():
        return "mlx"
    torch = _backends.get("torch")
    return "torch" if torch.available() and torch.device() == "cuda" else None


GPU = _gpu()


@pytest.mark.skipif(GPU is None, reason="needs a GPU siann searches graphs on (Apple's or NVIDIA's)")
def test_the_gpu_alone_is_calibrated(monkeypatch):
    rng = np.random.default_rng(3)
    xb = rng.standard_normal((4000, 16), dtype=np.float32)
    cal = rng.standard_normal((100, 16), dtype=np.float32)
    monkeypatch.setattr(siann._graph, "CALIBRATE_CPU", False)
    index = siann.Index(xb, "l2", recall=0.9, kind="graph", backend=GPU, calibration_queries=cal,
                        graph_knn_scan="cpu", stop="distance")
    g = index._ivf.graph
    assert g.itopk is not None and g.ef == g.itopk                 # the CPU search at the GPU's width
    assert g.distance_rule is None and g.rank_rule is None          # the CPU's rules not tuned
    assert index.stop["gpu"] is not None                             # the GPU's were
