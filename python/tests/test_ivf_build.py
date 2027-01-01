"""siann's k-means and the IVF's shared lists: the same lists for every backend."""
from siann import _backends
from siann._cpu import Core
from siann.ivf_build import assign_metric, build_lists, nearest
from siann.kmeans import kmeans

import numpy as np
import pytest

RNG = np.random.default_rng(5)
X = RNG.standard_normal((4000, 24), dtype=np.float32)
Q = RNG.standard_normal((30, 24), dtype=np.float32)
# "mlx" is the build's device on Apple's GPU; NVIDIA's ("torch") is tested through backend="torch" elsewhere
DEVICES = ["cpu"] + (["mlx"] if _backends.get("mlx").available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_kmeans(device):
    c = kmeans(X, 40, seed=3, device=device)
    assert c.shape == (40, 24) and c.dtype == np.float32 and np.isfinite(c).all()
    np.testing.assert_array_equal(c, kmeans(X, 40, seed=3, device=device))       # reproducible
    assert len(np.unique(nearest(X, c, "l2", device))) == 40                       # no empty cluster
    with pytest.raises(ValueError):
        kmeans(X[:5], 10)


@pytest.mark.parametrize("metric", ["l1", "l2", "linf", "ip"])
def test_nearest_agrees_across_devices(metric):
    if len(DEVICES) < 2:
        pytest.skip("no GPU available")
    c = X[:50]
    np.testing.assert_array_equal(nearest(X, c, metric, "cpu"), nearest(X, c, metric, "mlx"))


@pytest.mark.parametrize("metric", ["l1", "l2", "linf", "ip"])
def test_lists(metric):
    built = build_lists(X, 32, metric, device="cpu")
    assert built.nlist == 32 and built.sizes().sum() == len(X)
    assert assign_metric(metric) == ("l2" if metric == "ip" else metric)
    # stored contiguously by list, each vector once
    np.testing.assert_array_equal(np.sort(built.order), np.arange(len(X)))
    np.testing.assert_array_equal(built.assign[built.order], np.repeat(np.arange(32), built.sizes()))


@pytest.mark.parametrize("metric", ["l1", "l2", "linf", "ip"])
def test_rust_ivf_takes_the_shared_lists(metric):
    built = build_lists(X, 32, metric, device="cpu")
    centroids = np.ascontiguousarray(built.centroids, dtype=np.float32)
    core = Core(X, metric)
    core.set_ivf(centroids, np.ascontiguousarray(built.assign, dtype=np.int64), metric, False, 4)
    # every list probed: every vector in exactly one list, so the IVF finds exact search's neighbors
    assert np.array_equal(core.rows(Q, 10, "cpu-query", 32, "rust"), core.rows(Q, 10, "cpu-exact", 0, "rust"))
    with pytest.raises(ValueError, match="lists"):
        Core(X, metric).set_ivf(centroids, np.full(len(X), 99, dtype=np.int64), metric, False, 4)


def test_the_former_device_name_still_works():
    """"gpu", the build's former name for Apple's GPU through MLX, is still accepted as "mlx"."""
    if len(DEVICES) < 2:
        pytest.skip("no GPU available")
    c = X[:50]
    np.testing.assert_array_equal(nearest(X, c, "l2", "gpu"), nearest(X, c, "l2", "mlx"))
