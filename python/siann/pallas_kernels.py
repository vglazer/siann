"""siann's exact search kernel for Google TPUs, in Pallas (JAX's kernel language), which PyTorch runs on a TPU
through TorchTPU's ``torch.tpu.pallas.jax_op`` (experimental).

One kernel, for L2 and inner product (cosine as inner product over unit vectors): a grid of (query block, base
block) programs, the base blocks in order. Each computes its tile of scores on the TPU's matrix unit at full
float32 precision (``lax.Precision.HIGHEST``, which exact results need: the default, bfloat16 inputs, matched
exact search on 70% of queries), as ``norms - 2 q.x`` (L2: the base's squared norms; inner product: zero, so that
the order is the negated dot product's), and merges it into its query block's best k, kept in the output across
the base blocks, so that no distance matrix reaches memory. The merge takes as many passes as the block's busiest
query has candidates nearer than its worst kept, none where no query has one; ties go to the smaller index, as in
siann's other kernels. On a TPU v5e (benchmarks/results/torchtpu_pallas_v5e.txt), 128 x 2048 blocks searched
1,000,000 vectors 2.5 times as fast as PyTorch's own exact search, and batches of 10,000 that PyTorch's could not
fit in memory.

``knn`` takes the base padded to a multiple of the base block (``pad_base``: rows that are never nearer than a
real one) and queries padded to a multiple of the query block; k is at most ``KP``.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

KP = 128                     # the kept best k, padded to the TPU's 128 lanes: k is at most this
BLOCK_Q = 128                # queries per program (more were slower: one busy query sets a block's passes)
BLOCK_N = 2048               # base vectors per program
BIG = 3.0e38                 # "no candidate"
PAD = 1.0e15                 # a padding row's norm: never nearer than a real row
TOP = 2 ** 31 - 1
HIGHEST = lax.Precision.HIGHEST


def _merge(d, j, v_ref, i_ref, *, k, block_n):
    """Merges the tile's scores d (BQ, BN; base block j) into the kept best k (v_ref, i_ref: BQ x KP, unordered):
    as many passes as the block's busiest query has candidates nearer than its worst kept, each moving that
    query's nearest remaining candidate in, in place of its worst kept."""
    di = j * block_n + lax.broadcasted_iota(jnp.int32, d.shape, 1)
    kv, ki = v_ref[...], i_ref[...]
    lane = lax.broadcasted_iota(jnp.int32, kv.shape, 1)
    live = lane < k
    worst = jnp.max(jnp.where(live, kv, -BIG), axis=1, keepdims=True)
    passes = jnp.minimum(jnp.max(jnp.sum((d < worst).astype(jnp.int32), axis=1)), k)

    def move(p, carry):
        kv, ki, d = carry
        m = jnp.min(d, axis=1, keepdims=True)
        mi = jnp.min(jnp.where(d == m, di, TOP), axis=1, keepdims=True)
        wv = jnp.max(jnp.where(live, kv, -BIG), axis=1, keepdims=True)
        wi = jnp.max(jnp.where(live & (kv == wv), ki, -1), axis=1, keepdims=True)      # ties: the larger index
        take = (m < wv) | ((m == wv) & (mi < wi))
        slot = jnp.min(jnp.where(live & (kv == wv) & (ki == wi), lane, KP), axis=1, keepdims=True)
        put = take & (lane == slot)
        kv, ki = jnp.where(put, m, kv), jnp.where(put, mi, ki)
        d = jnp.where((d == m) & (di == mi), BIG, d)
        return kv, ki, d

    kv, ki, _ = lax.fori_loop(0, passes, move, (kv, ki, d))
    v_ref[...] = kv
    i_ref[...] = ki


def _kernel(q_ref, x_ref, n_ref, v_ref, i_ref, *, k, block_n):
    j = pl.program_id(1)

    @pl.when(j == 0)
    def _():
        v_ref[...] = jnp.full(v_ref.shape, BIG, jnp.float32)
        i_ref[...] = jnp.full(i_ref.shape, TOP, jnp.int32)
    s = lax.dot_general(q_ref[...], x_ref[...], (((1,), (1,)), ((), ())), precision=HIGHEST,
                        preferred_element_type=jnp.float32)              # (BQ, BN) on the matrix unit
    _merge(n_ref[...] - 2.0 * s, j, v_ref, i_ref, k=k, block_n=block_n)


@functools.partial(jax.jit, static_argnames=("k", "bq", "bn", "interpret"))
def knn(x, norms, q, k: int, bq: int = BLOCK_Q, bn: int = BLOCK_N, interpret: bool = False):
    """Each query's k nearest rows of ``x`` (int32, nearest first, ties by index): ``x`` (m, d) and ``norms``
    (m,) as ``pad_base`` gives them, m a multiple of ``bn``; ``q`` (mq, d), mq a multiple of ``bq``. With
    ``interpret``, through Pallas's interpreter (any machine, for tests)."""
    mq, n, d = q.shape[0], x.shape[0], q.shape[1]
    out = pl.pallas_call(
        functools.partial(_kernel, k=k, block_n=bn), grid=(mq // bq, n // bn),
        in_specs=[pl.BlockSpec((bq, d), lambda a, b: (a, 0)), pl.BlockSpec((bn, d), lambda a, b: (b, 0)),
                  pl.BlockSpec((1, bn), lambda a, b: (0, b))],
        out_specs=[pl.BlockSpec((bq, KP), lambda a, b: (a, 0)), pl.BlockSpec((bq, KP), lambda a, b: (a, 0))],
        out_shape=[jax.ShapeDtypeStruct((mq, KP), jnp.float32), jax.ShapeDtypeStruct((mq, KP), jnp.int32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if interpret else False)(q, x, norms[None, :])
    _, i = lax.sort((out[0][:, :k], out[1][:, :k]), dimension=1, num_keys=2)      # by score, then index
    return i


def pad_base(x: np.ndarray, metric: str, bn: int = BLOCK_N) -> tuple[np.ndarray, np.ndarray]:
    """The base (n, d) float32 padded to a multiple of ``bn`` rows, and each row's term of the score: L2 its
    squared norm, inner product zero; padding rows get ``PAD``, so that no query finds them nearer than a real
    row."""
    if metric not in ("l2", "ip"):
        raise ValueError(f"the TPU's exact search is for L2 and inner product, not {metric!r}")
    n, d = x.shape
    m = -(-n // bn) * bn
    xp = np.zeros((m, d), dtype=np.float32)
    xp[:n] = x
    norms = ((xp.astype(np.float64) ** 2).sum(axis=1) if metric == "l2" else np.zeros(m)).astype(np.float32)
    norms[n:] = PAD
    return xp, norms


def pad_queries(q: np.ndarray, bq: int = BLOCK_Q) -> np.ndarray:
    """``q`` padded with zero rows to a multiple of ``bq``."""
    m = -(-len(q) // bq) * bq
    out = np.zeros((m, q.shape[1]), dtype=np.float32)
    out[:len(q)] = q
    return out
