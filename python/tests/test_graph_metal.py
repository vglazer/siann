"""siann's graph search on Apple's GPU (siann.graph_metal): on MLX and on PyTorch's MPS backend the same neighbors,
every metric, about siann's CPU graph search's recall at the same width, no index twice, -1 where fewer than k
were found. Skipped without an Apple GPU (as in CI)."""
import siann
from siann import _backends

import numpy as np
import pytest

has_mlx = _backends.get("mlx").available()
pytestmark = pytest.mark.skipif(not has_mlx, reason="no Apple GPU (MLX)")


@pytest.mark.parametrize("metric", ["l2", "ip", "l1", "linf"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "uint8"])
def test_metal_graph_search(metric, dtype):
    from siann import graph_metal
    from siann._cpu import graph_candidates
    from siann._graph_build import build_links

    import mlx.core as mx
    rng = np.random.default_rng(3)
    xb = rng.standard_normal((4000, 20), dtype=np.float32)
    xq = rng.standard_normal((120, 20), dtype=np.float32)
    if dtype == "uint8":
        xb = np.clip(np.rint(xb * 40 + 128), 0, 255).astype(np.float32)
        xq = np.clip(np.rint(xq * 40 + 128), 0, 255).astype(np.float32)
    elif dtype == "float16":
        xb = xb.astype(np.float16).astype(np.float32)
    links, _ = build_links(xb, metric, 32, device="cpu", gpu=None)
    truth = siann.Index(xb, metric).search(xq, 10).indices
    rows = xb.astype(np.uint8) if dtype == "uint8" else xb.astype(dtype)
    width = 48
    e = graph_metal.entries(len(xb), width)
    found = graph_metal.mlx_search(mx.array(rows), mx.array(links), mx.array(e), xq, 10, width, metric)
    cpu = graph_candidates(xb, np.ascontiguousarray(links, dtype=np.int64), metric, xq, 10, width)

    def recall(f):
        return np.mean([len(set(a) & set(t)) / 10 for a, t in zip(f, truth, strict=True)])
    assert all(len(set(r)) == 10 for r in found)
    assert recall(found) >= recall(cpu) - 0.03
    if _backends.get("torch").available() and _backends.get("torch").device() == "mps":
        import torch
        dev = [torch.from_numpy(np.ascontiguousarray(a)).to("mps") for a in (rows, links, e)]
        assert np.array_equal(graph_metal.torch_search(*dev, xq, 10, width, metric, dtype), found)


def test_fewer_vectors_than_k():
    from siann import graph_metal

    import mlx.core as mx
    x = mx.array(np.arange(12, dtype=np.float32).reshape(3, 4))
    links = np.full((3, 32), -1, dtype=np.int32)
    links[0, :2], links[1, :2], links[2, :2] = [1, 2], [0, 2], [0, 1]
    found = graph_metal.mlx_search(x, mx.array(links), mx.array(graph_metal.entries(3, 32)),
                                   np.zeros((2, 4), np.float32), 5, 32, "l2")
    assert found[0].tolist() == [0, 1, 2, -1, -1]


@pytest.mark.parametrize("metric", ["l2", "ip", "l1"])
@pytest.mark.parametrize("degree", [16, 32, 64, 128])
def test_metal_graph_search_at_each_degree(metric, degree):
    """Each of siann's degrees, its links expanded 32 at a time (lanes past 16 idle): about the CPU search's recall
    and, mostly, its very neighbors at the same width (a graph of 16 links is the most sensitive to rounding in which
    candidate comes next), the same on MLX and PyTorch's MPS."""
    from siann import graph_metal
    from siann._cpu import graph_candidates
    from siann._graph_build import build_links

    import mlx.core as mx
    rng = np.random.default_rng(3)
    xb = rng.standard_normal((4000, 20), dtype=np.float32)
    xq = rng.standard_normal((120, 20), dtype=np.float32)
    links, _ = build_links(xb, metric, degree, 2 * degree, device="cpu", gpu=None)
    assert links.shape == (len(xb), degree)
    truth = siann.Index(xb, metric).search(xq, 10).indices
    width = 48
    e = graph_metal.entries(len(xb), width)
    found = graph_metal.mlx_search(mx.array(xb), mx.array(links), mx.array(e), xq, 10, width, metric)
    cpu = graph_candidates(xb, np.ascontiguousarray(links, dtype=np.int64), metric, xq, 10, width)

    def recall(f):
        return np.mean([len(set(a) & set(t)) / 10 for a, t in zip(f, truth, strict=True)])
    assert all(len(set(r)) == 10 for r in found)
    assert recall(found) >= recall(cpu) - 0.03
    assert np.mean([set(a) == set(b) for a, b in zip(found, cpu, strict=True)]) >= (0.85 if degree == 16 else 0.98)
    if _backends.get("torch").available() and _backends.get("torch").device() == "mps":
        import torch
        dev = [torch.from_numpy(np.array(a)).to("mps") for a in (xb, links, e)]          # writable copies
        assert np.array_equal(graph_metal.torch_search(*dev, xq, 10, width, metric, "float32"), found)


def test_empty_link_slots_and_rounds_change_nothing():
    """A graph of 16 links padded with empty slots (-1) to 32 or 64 finds exactly what the 16 find: idle lanes and
    further rounds of 32 add no candidate."""
    from siann import graph_metal
    from siann._graph_build import build_links

    import mlx.core as mx
    rng = np.random.default_rng(4)
    xb = rng.standard_normal((3000, 16), dtype=np.float32)
    xq = rng.standard_normal((80, 16), dtype=np.float32)
    l16, _ = build_links(xb, "l2", 16, 32, device="cpu", gpu=None)
    e = graph_metal.entries(len(xb), 48)
    want = graph_metal.mlx_search(mx.array(xb), mx.array(l16), mx.array(e), xq, 10, 48, "l2")
    for width in (32, 64):
        padded = np.full((len(xb), width), -1, dtype=np.int32)
        padded[:, :16] = l16
        assert np.array_equal(graph_metal.mlx_search(mx.array(xb), mx.array(padded), mx.array(e), xq, 10, 48, "l2"),
                              want)


@pytest.mark.parametrize("metric", ["l2", "ip", "l1"])
def test_the_device_memory_form_finds_what_the_threadgroup_form_finds(metric, monkeypatch):
    """The kernel's form for beams wider than threadgroup memory (its kept set, table and query in device memory),
    forced where the threadgroup form also fits: exactly the same neighbors, on MLX and on PyTorch's MPS."""
    from siann import graph_metal
    from siann._graph_build import build_links

    import mlx.core as mx
    rng = np.random.default_rng(6)
    xb = rng.standard_normal((3000, 24), dtype=np.float32)
    xq = rng.standard_normal((80, 24), dtype=np.float32)
    links, _ = build_links(xb, metric, 64, 128, device="cpu", gpu=None)
    for width in (48, 200):
        e = graph_metal.entries(len(xb), width)
        on_chip = graph_metal.mlx_search(mx.array(xb), mx.array(links), mx.array(e), xq, 10, width, metric)
        with monkeypatch.context() as m:
            m.setattr(graph_metal, "wide", lambda w, d: True)
            in_device = graph_metal.mlx_search(mx.array(xb), mx.array(links), mx.array(e), xq, 10, width, metric)
            if _backends.get("torch").available() and _backends.get("torch").device() == "mps":
                import torch
                dev = [torch.from_numpy(np.array(a)).to("mps") for a in (xb, links, e)]
                assert np.array_equal(graph_metal.torch_search(*dev, xq, 10, width, metric, "float32"), on_chip)
        assert np.array_equal(in_device, on_chip)


def test_a_beam_wider_than_threadgroup_memory_runs_in_device_memory():
    """At 2,000 dimensions threadgroup memory holds a kept set of 512 at most: wider searches run in device memory
    and find what the CPU's search finds at the same width."""
    from siann import graph_metal
    from siann._cpu import graph_candidates
    from siann._graph_build import build_links

    import mlx.core as mx
    rng = np.random.default_rng(5)
    xb = rng.standard_normal((3000, 2000), dtype=np.float32)
    xq = rng.standard_normal((40, 2000), dtype=np.float32)
    links, _ = build_links(xb, "l2", 32, 64, device="cpu", gpu=None)
    assert graph_metal.max_width(2000) == 512 and graph_metal.wide(1024, 2000)
    e = graph_metal.entries(len(xb), 1024)
    found = graph_metal.mlx_search(mx.array(xb), mx.array(links), mx.array(e), xq, 10, 1024, "l2")
    cpu = graph_candidates(xb, np.ascontiguousarray(links, dtype=np.int64), "l2", xq, 10, 1024)
    assert np.mean([set(a) == set(b) for a, b in zip(found, cpu, strict=True)]) >= 0.95
