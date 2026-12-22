"""entries="cuvs": graph searches start from the nodes NVIDIA cuVS's CAGRA search starts every query from (its
single-CTA search, cuVS 26.12: node i of round32(width) + degree is xorshift64(i ^ 0x128394) mod n, repeats left
out), on the CPU and on Apple's GPU; chosen at the build, saved, and loaded."""
import siann
from siann import _backends

import numpy as np
import pytest

MASK64 = (1 << 64) - 1


def xorshift64(u: int) -> int:
    """cuVS's xorshift64 (neighbors_device_intrinsics.cuh), as the CAGRA study's copy of cuVS's seeding has it."""
    u ^= u >> 12
    u = (u ^ (u << 25)) & MASK64
    u ^= u >> 27
    return (u * 0x2545F4914F6CDD1D) & MASK64


def reference(n: int, width: int, degree: int) -> list[int]:
    out = []
    for i in range(-(-width // 32) * 32 + degree):
        e = xorshift64(i ^ 0x128394) % n
        if e not in out:
            out.append(e)
    return out


@pytest.mark.parametrize(("n", "width", "degree"), [(1_000_000, 64, 64), (4000, 48, 32), (4000, 100, 16),
                                                   (50, 32, 32), (7, 10, 32)])
def test_the_nodes_are_cuvs_s(n, width, degree):
    from siann._cpu import graph_cuvs_entries
    assert graph_cuvs_entries(n, width, degree).tolist() == reference(n, width, degree)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(21)
    x = rng.standard_normal((4000, 24), dtype=np.float32)
    q = rng.standard_normal((300, 24), dtype=np.float32)
    return x, q


def recall(found, truth):
    return np.mean([len(set(a) & set(t)) / 10 for a, t in zip(found, truth, strict=True)])


def test_an_index_searches_from_cuvs_s_nodes(data, tmp_path):
    x, q = data
    index = siann.Index(x, "l2", recall=0.95, kind="graph", device="cpu", calibration_queries=q[:200],
                        entries="cuvs", stop="none")
    assert "from cuVS's starting nodes" in str(index.plan)
    truth = siann.Index(x, "l2").search(q[200:], 10).indices
    found = index.search(q[200:], 10, path="cpu-graph").indices
    assert recall(found, truth) >= 0.9
    ef = index._ivf.graph.ef
    seeds = len(reference(len(x), ef, index._ivf.graph.degree))
    stats = index.graph_stats(q[200:], 10)
    assert (stats.distances >= seeds).all()                        # every start's distance computed
    spread = siann.Index(x, "l2", recall=0.95, kind="graph", device="cpu", calibration_queries=q[:200],
                         stop="none")
    assert not np.array_equal(spread.graph_stats(q[200:], 10, ef=ef).distances, stats.distances)
    index.save(tmp_path / "cuvs.siann")
    back = siann.Index.load(tmp_path / "cuvs.siann", device="cpu")
    assert back._entries == "cuvs" and back._ivf.graph.entries == "cuvs"
    assert np.array_equal(back.search(q[200:], 10, path="cpu-graph").indices, found)


def test_entries_are_checked(data):
    x, _ = data
    with pytest.raises(ValueError, match="entries must be 'spread' or 'cuvs'"):
        siann.Index(x, "l2", recall=0.9, kind="graph", entries="random")


@pytest.mark.skipif(not _backends.get("mlx").available(), reason="no Apple GPU (MLX)")
@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_apple_s_gpu_starts_where_the_cpu_does(metric):
    """The Metal search from cuVS's nodes (more than the width, the nearest kept) finds what the CPU's search from
    them finds, as from spread entries."""
    from siann import graph_metal

    import mlx.core as mx
    rng = np.random.default_rng(5)
    x = rng.standard_normal((4000, 20), dtype=np.float32)
    q = rng.standard_normal((200, 20), dtype=np.float32)
    index = siann.Index(x, metric, recall=0.95, kind="graph", device="cpu", calibration_queries=q[:100],
                        entries="cuvs", stop="none")
    g = index._ivf.graph
    width = 48
    cpu = index.search(q[100:], 10, path="cpu-graph", ef=width).indices
    e = graph_metal.cuvs_entries(len(x), width, g.degree)
    assert len(e) > width
    found = graph_metal.mlx_search(mx.array(x), mx.array(g.links()), mx.array(e), q[100:], 10, width, metric,
                                   count=len(e))
    same = np.mean([set(a) == set(b) for a, b in zip(found, cpu, strict=True)])
    assert same >= 0.97
    late = np.concatenate([np.full(width, -1, np.int32), e])        # the entries past the width are read
    none = graph_metal.mlx_search(mx.array(x), mx.array(g.links()), mx.array(late), q[100:], 10, width, metric)
    assert (none == -1).all()
    read = graph_metal.mlx_search(mx.array(x), mx.array(g.links()), mx.array(late), q[100:], 10, width, metric,
                                  count=len(late))
    assert recall(read, found) >= 0.97


@pytest.mark.skipif(not _backends.get("mlx").available(), reason="no Apple GPU (MLX)")
def test_an_index_on_the_gpu_starts_from_cuvs_s_nodes(data):
    """Calibrated and searched on the GPU from cuVS's nodes, as on the CPU."""
    x, q = data
    index = siann.Index(x, "l2", recall=0.95, kind="graph", calibration_queries=q[:200], entries="cuvs")
    if index._ivf.graph.itopk is None:
        pytest.skip("the GPU does not search this index")
    truth = siann.Index(x, "l2").search(q[200:], 10).indices
    assert recall(index.search(q[200:], 10, device="gpu").indices, truth) >= 0.9
    assert any(c for _, c in index._ivf.graph._dev["entries"])
