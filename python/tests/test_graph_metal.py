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
    from siann._cpu import GraphIndex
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
    cpu = np.asarray(GraphIndex(xb, np.ascontiguousarray(links, dtype=np.int64), 20, metric).search(xq, 10, width),
                     dtype=np.int64).reshape(-1, 10)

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
