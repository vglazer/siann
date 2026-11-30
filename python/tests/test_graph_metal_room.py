"""The Metal graph search's threadgroup memory (siann.graph_metal): the kept set, the query and the table of
computed indices within Apple's 32 KB at every width and dimension it runs at; the table as before wherever it
fitted; and a 1,536-dimension search at its widest (run where there is an Apple GPU)."""
from siann import _backends, graph_metal

import numpy as np
import pytest


def test_everything_fits_and_nothing_that_fitted_changed():
    old = lambda w: min(4 * w, 4096 if w <= 512 else 2048)       # the table's size before it depended on d
    for d in range(1, 8000, 3):
        top = graph_metal.max_width(d)
        for w in (32, 64, 128, 256, 512, 1024):
            h = graph_metal.hs(w, d)
            if w <= top:
                assert h >= graph_metal.min_hs(w) and h & (h - 1) == 0        # room after a refill
                assert 18 * w + 256 + 4 * d + 4 * h <= graph_metal.THREADGROUP_BYTES, (w, d)
            if 18 * w + 256 + 4 * d + 4 * old(w) <= graph_metal.THREADGROUP_BYTES:
                assert h == old(w), (w, d)
    assert graph_metal.max_width(128) == 1024 and graph_metal.max_width(1536) == 512


@pytest.mark.skipif(not _backends.get("mlx").available(), reason="no Apple GPU (MLX)")
def test_the_widest_search_at_1536_dimensions():
    from siann._graph_build import build_links

    import mlx.core as mx
    rng = np.random.default_rng(5)
    xb = rng.standard_normal((3000, 1536), dtype=np.float32)
    xq = rng.standard_normal((20, 1536), dtype=np.float32)
    links, _ = build_links(xb, "l2", 32, device="cpu", gpu=None)
    w = graph_metal.max_width(1536)
    e = graph_metal.entries(len(xb), w)
    found = graph_metal.mlx_search(mx.array(xb.astype(np.float16)), mx.array(links), mx.array(e), xq, 10, w, "l2")
    truth = np.argsort(((xq[:, None, :] - xb[None]) ** 2).sum(-1), axis=1)[:, :10]
    assert np.mean([len(set(a) & set(t)) / 10 for a, t in zip(found, truth, strict=True)]) >= 0.95


@pytest.mark.skipif(not _backends.get("mlx").available(), reason="no Apple GPU (MLX)")
def test_a_gpu_search_short_of_the_target_is_left_out(monkeypatch, tmp_path):
    """Held to a width too narrow for the target, siann's GPU graph search is left out, said so in the plan; the
    graph stays, searched on the CPU, and so it loads."""
    import siann
    monkeypatch.setattr(graph_metal, "max_width", lambda d: 32)
    rng = np.random.default_rng(6)
    x, q = rng.standard_normal((20_000, 32), dtype=np.float32), rng.standard_normal((400, 32), dtype=np.float32)
    index = siann.Index(x, "l2", recall=0.98, kind="graph", graph_builder="siann", graph_search="siann",
                        calibration_queries=q[:200])
    assert "cpu-graph" in index.paths and "gpu-graph" not in index.paths
    assert "the graph's GPU search left out" in str(index.plan)
    truth = siann.Index(x, "l2").search(q[200:], 10, device="cpu").indices
    found = index.search(q[200:], 10, path="cpu-graph").indices
    assert np.mean([len(set(a) & set(t)) / 10 for a, t in zip(found, truth, strict=True)]) >= 0.97
    index.save(tmp_path / "s.siann")
    again = siann.Index.load(tmp_path / "s.siann")
    assert "cpu-graph" in again.paths and "gpu-graph" not in again.paths
