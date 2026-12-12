"""siann's TPU kernel (siann.pallas_kernels) through Pallas's interpreter, on any machine: each query's k nearest
equal exact search's in NumPy (ties by index), for L2 and inner product, with the base and the queries padded.
Skipped where JAX is not installed."""
import numpy as np
import pytest

# CI turns EncodingWarning into an error; JAX raises one itself when it first compiles, not the code under test
pytestmark = pytest.mark.filterwarnings("ignore::EncodingWarning")

pytest.importorskip("jax")
from siann import pallas_kernels as pk

import jax.numpy as jnp


def exact(x, q, k, metric):
    if metric == "l2":
        d = (x.astype(np.float64) ** 2).sum(1)[None, :] - 2 * q.astype(np.float64) @ x.astype(np.float64).T
    else:
        d = -(q.astype(np.float64) @ x.astype(np.float64).T)
    return np.stack([np.lexsort((np.arange(x.shape[0]), row))[:k] for row in d])


@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize("k", [1, 10, 33])
def test_the_kernel_finds_exact_searchs_neighbors(metric, k):
    rng = np.random.default_rng(k)
    x = rng.standard_normal((3000, 24), dtype=np.float32)            # 3,000 rows: padded to 2 blocks of 2,048
    q = rng.standard_normal((150, 24), dtype=np.float32)             # 150 queries: padded to 2 blocks of 128
    xp, norms = pk.pad_base(x, metric)
    got = np.asarray(pk.knn(jnp.asarray(xp), jnp.asarray(norms), jnp.asarray(pk.pad_queries(q)), k,
                            interpret=True))[:len(q)]
    assert np.array_equal(got, exact(x, q, k, metric))


def test_padding_rows_are_never_found():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 8), dtype=np.float32)                # 5 real rows among 2,048
    q = rng.standard_normal((3, 8), dtype=np.float32)
    xp, norms = pk.pad_base(x, "l2")
    got = np.asarray(pk.knn(jnp.asarray(xp), jnp.asarray(norms), jnp.asarray(pk.pad_queries(q)), 5,
                            interpret=True))[:3]
    assert (got < 5).all() and all(sorted(r) == list(range(5)) for r in got)


def test_other_metrics_are_refused():
    with pytest.raises(ValueError, match="L2 and inner product"):
        pk.pad_base(np.zeros((4, 4), np.float32), "l1")
