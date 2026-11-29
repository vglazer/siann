"""Every GPU backend this machine has (siann._backends), checked against NumPy the same way: exact search by each
metric and the nearest-centroid search the build uses. Data of small integers, so that ties are common and
distances exact in float32. Among vectors tied at the k-th distance a kernel may return any (siann.Index then
orders what it returns by exact score and index), so each query's found distances must equal NumPy's exactly,
with no vector twice."""
from siann import _backends

import numpy as np
import pytest

AVAILABLE = [name for name, b in _backends.BACKENDS.items() if b.available()]
METRICS = ("l2", "ip", "l1", "linf")
pytestmark = pytest.mark.skipif(not AVAILABLE, reason="no GPU backend finds a GPU")


def distances(x, q, metric):
    if metric == "l2":
        d = ((q[:, None, :] - x[None, :, :]) ** 2).sum(2)
    elif metric == "ip":
        d = -(q @ x.T)
    elif metric == "l1":
        d = np.abs(q[:, None, :] - x[None, :, :]).sum(2)
    else:
        d = np.abs(q[:, None, :] - x[None, :, :]).max(2)
    return d


def check(got, x, q, k, metric):
    d = distances(x, q, metric)
    for row, found in zip(d, got, strict=True):
        assert len(set(found)) == k
        assert np.array_equal(np.sort(row[found]), np.sort(row)[:k])


@pytest.mark.parametrize("name", AVAILABLE)
@pytest.mark.parametrize("metric", METRICS)
def test_exact_matches_numpy(name, metric):
    rng = np.random.default_rng(7)
    x = rng.integers(0, 4, (2000, 24)).astype(np.float32)
    q = rng.integers(0, 4, (37, 24)).astype(np.float32)
    b = _backends.get(name)
    got = b.exact(b.copy(x, metric), q, 10, metric, tile=16)
    assert got.dtype == np.int64 and got.shape == (len(q), 10)
    check(got, x, q, 10, metric)


@pytest.mark.parametrize("name", AVAILABLE)
@pytest.mark.parametrize("metric", ("l2", "ip", "l1"))
def test_nearest_matches_numpy(name, metric):
    rng = np.random.default_rng(8)
    c = rng.integers(0, 4, (64, 16)).astype(np.float32)
    x = rng.integers(0, 4, (500, 16)).astype(np.float32)
    got = _backends.get(name).nearest(x, c, metric, tile=128)
    assert got.dtype == np.int64 and got.shape == (len(x),)
    check(got[:, None], c, x, 1, metric)


def test_default_is_an_available_backend():
    assert _backends.default() == (AVAILABLE[0] if AVAILABLE else None)
