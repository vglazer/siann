"""A go/no-go probe for a JAX + Pallas backend on Google TPUs: can siann's selection, written in Pallas, beat JAX's
built-in top-k for exact search? Exact L2 k-nearest neighbors (k = 10) of Gaussian vectors, every row pinned to
one method, checked against NumPy (recall@10 and the share of queries whose neighbors are exactly NumPy's, ties
by index).

- JAX's built-ins: the scores by one matrix multiply (precision HIGHEST, which exact results need; DEFAULT,
  bfloat16 inputs, for approx_min_k too), then lax.top_k (exact), lax.approx_min_k (the TPU's approximate top-k,
  recall target 0.95), or lax.top_k in two stages (each CHUNK columns' best k, then the best k of those).
- siann's Pallas kernels: a grid of (query block, base block) programs that keeps each query block's best k across
  the base blocks (the base blocks in order, the kept k in the output), merged by passes of a minimum (ties by
  index). "select" reads the distance matrix XLA's matrix multiply wrote; "fused" computes its tile's scores
  itself (the MXU, precision HIGHEST) from the queries, the base and the base's norms, so no distance matrix
  reaches memory. Passes: k always ("static"), or as many as the block's busiest query has candidates nearer than
  its current k-th ("dynamic", none where no query has one).

Each method is jitted for the batch's fixed shape (compile time reported once), warmed up, then timed as the
median of a few synchronized calls.

    python tpu_select_probe.py --budget 200                 # on a TPU (Colab: Runtime, Change runtime type, TPU)
    python tpu_select_probe.py --check --interpret          # the kernels against NumPy anywhere, small shapes
"""
import argparse
import functools
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

K = 10
KP = 128                     # the kept best k, padded to the TPU's 128 lanes
BIG = 3.0e38                 # "no candidate"
PAD = 1.0e15                 # padding rows of the base: never nearer than a real row (its norm far beyond any)
TOP = 2 ** 31 - 1
CHUNK = 2048                 # columns per first stage of the two-stage built-in top-k
HIGHEST = lax.Precision.HIGHEST
BLOCKS = ((8, 1024), (32, 1024), (128, 1024), (32, 2048))


class Deadline:
    def __init__(self, seconds):
        self.end = time.perf_counter() + seconds

    def over(self, what):
        if time.perf_counter() < self.end:
            return False
        print(f"  out of time: {what} skipped", flush=True)
        return True


def exact_numpy(xb, xq, k):
    """NumPy's k nearest by L2 (int64 indices, ties by index): the reference."""
    sq = (xb.astype(np.float64) ** 2).sum(axis=1)
    out = []
    for q in xq:
        d = sq - 2 * (xb.astype(np.float64) @ q.astype(np.float64))
        part = np.argpartition(d, k)[:k + 1]
        cand = np.flatnonzero(d <= d[part].max())
        out.append(cand[np.lexsort((cand, d[cand]))][:k])
    return np.array(out)


# --- siann's Pallas selection ------------------------------------------------------------------------------------

def _merge(d, j, v_ref, i_ref, *, k, block_n, dynamic):
    """Merges the tile's distances d (BQ, BN; base block j) into the kept best k (v_ref, i_ref: BQ x KP)."""
    di = j * block_n + lax.broadcasted_iota(jnp.int32, d.shape, 1)
    kv, ki = v_ref[...], i_ref[...]
    lane = lax.broadcasted_iota(jnp.int32, kv.shape, 1)

    def one(p, carry):
        kv, ki, d, nv, ni = carry
        m = jnp.minimum(jnp.min(kv, axis=1, keepdims=True), jnp.min(d, axis=1, keepdims=True))
        mi = jnp.minimum(jnp.min(jnp.where(kv == m, ki, TOP), axis=1, keepdims=True),
                         jnp.min(jnp.where(d == m, di, TOP), axis=1, keepdims=True))      # ties: the smaller index
        nv = jnp.where(lane == p, m, nv)
        ni = jnp.where(lane == p, mi, ni)
        kv = jnp.where((kv == m) & (ki == mi), BIG, kv)
        d = jnp.where((d == m) & (di == mi), BIG, d)
        return kv, ki, d, nv, ni

    if dynamic:
        # the kept k unordered (sorted once at the end): as many passes as the block's busiest query has
        # candidates nearer than its worst kept, each moving that query's nearest remaining candidate in, in place
        # of the worst kept (Triton's merge in siann.triton_kernels); none where no query has one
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
        return
    init = (kv, ki, d, jnp.full(kv.shape, BIG, jnp.float32), jnp.full(ki.shape, TOP, jnp.int32))
    _, _, _, nv, ni = lax.fori_loop(0, k, one, init, unroll=True)
    v_ref[...] = nv
    i_ref[...] = ni


def _init(j, v_ref, i_ref):
    @pl.when(j == 0)
    def _():
        v_ref[...] = jnp.full(v_ref.shape, BIG, jnp.float32)
        i_ref[...] = jnp.full(i_ref.shape, TOP, jnp.int32)


def _select_kernel(d_ref, v_ref, i_ref, *, k, block_n, dynamic):
    j = pl.program_id(1)
    _init(j, v_ref, i_ref)
    _merge(d_ref[...], j, v_ref, i_ref, k=k, block_n=block_n, dynamic=dynamic)


def _fused_kernel(q_ref, x_ref, n_ref, v_ref, i_ref, *, k, block_n, dynamic):
    j = pl.program_id(1)
    _init(j, v_ref, i_ref)
    s = lax.dot_general(q_ref[...], x_ref[...], (((1,), (1,)), ((), ())), precision=HIGHEST,
                        preferred_element_type=jnp.float32)              # (BQ, BN) on the MXU
    _merge(n_ref[...] - 2.0 * s, j, v_ref, i_ref, k=k, block_n=block_n, dynamic=dynamic)


def _call(kernel, args, in_specs, mq, grid, interpret):
    bq = in_specs[0].block_shape[0]
    return pl.pallas_call(
        kernel, grid=grid, in_specs=in_specs,
        out_specs=[pl.BlockSpec((bq, KP), lambda a, b: (a, 0)), pl.BlockSpec((bq, KP), lambda a, b: (a, 0))],
        out_shape=[jax.ShapeDtypeStruct((mq, KP), jnp.float32), jax.ShapeDtypeStruct((mq, KP), jnp.int32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if interpret else False)(*args)


@functools.partial(jax.jit, static_argnames=("k", "bq", "bn", "dynamic", "interpret"))
def pallas_select(x, norms, q, k, bq, bn, dynamic=False, interpret=False):
    """The distance matrix by XLA's matrix multiply (HIGHEST), selected by the Pallas kernel. x, norms padded to
    a multiple of bn; q to a multiple of bq."""
    mq, n = q.shape[0], x.shape[0]
    d = norms[None, :] - 2.0 * jnp.matmul(q, x.T, precision=HIGHEST)
    kern = functools.partial(_select_kernel, k=k, block_n=bn, dynamic=dynamic)
    v, i = _call(kern, (d,), [pl.BlockSpec((bq, bn), lambda a, b: (a, b))], mq, (mq // bq, n // bn), interpret)
    return ordered(v, i, k)


@functools.partial(jax.jit, static_argnames=("k", "bq", "bn", "dynamic", "interpret"))
def pallas_fused(x, norms, q, k, bq, bn, dynamic=False, interpret=False):
    """Scores and selection in one Pallas kernel: no distance matrix in memory."""
    mq, n = q.shape[0], x.shape[0]
    d = q.shape[1]
    kern = functools.partial(_fused_kernel, k=k, block_n=bn, dynamic=dynamic)
    specs = [pl.BlockSpec((bq, d), lambda a, b: (a, 0)), pl.BlockSpec((bn, d), lambda a, b: (b, 0)),
             pl.BlockSpec((1, bn), lambda a, b: (0, b))]
    v, i = _call(kern, (q, x, norms[None, :]), specs, mq, (mq // bq, n // bn), interpret)
    return ordered(v, i, k)


def ordered(v, i, k):
    """The kept k sorted by (distance, index): the dynamic kernels keep them unordered, the static ones in order."""
    v, i = lax.sort((v[:, :k], i[:, :k]), dimension=1, num_keys=2)
    return i


def padded(x, bn):
    """The base padded to a multiple of bn with rows never nearer than a real one, and its squared norms."""
    n = x.shape[0]
    m = -(-n // bn) * bn
    xp = jnp.pad(x, ((0, m - n), (0, 0)))
    norms = jnp.sum(xp * xp, axis=1).at[n:].set(PAD)
    return xp, norms


def pad_queries(q, bq):
    m = -(-q.shape[0] // bq) * bq
    return jnp.pad(q, ((0, m - q.shape[0]), (0, 0)))


# --- JAX's built-ins ---------------------------------------------------------------------------------------------

def builtins(x, k):
    sq = jnp.sum(x * x, axis=1)
    n = x.shape[0]
    m = -(-n // CHUNK) * CHUNK

    def scores(q, precision):
        return sq[None, :] - 2.0 * jnp.matmul(q, x.T, precision=precision)

    def top_k(q):
        return lax.top_k(-scores(q, HIGHEST), k)[1]

    def approx(q, precision):
        return lax.approx_min_k(scores(q, precision), k, recall_target=0.95)[1]

    def two_stage(q):
        s = jnp.pad(scores(q, HIGHEST), ((0, 0), (0, m - n)), constant_values=BIG).reshape(q.shape[0], -1, CHUNK)
        v, i = lax.top_k(-s, k)                                          # each chunk's best k
        i = i + (jnp.arange(m // CHUNK, dtype=jnp.int32) * CHUNK)[None, :, None]
        v, i = v.reshape(q.shape[0], -1), i.reshape(q.shape[0], -1)
        return jnp.take_along_axis(i, lax.top_k(v, k)[1], axis=1)

    return {"matmul (HIGHEST) + lax.top_k": jax.jit(top_k),
            "matmul (HIGHEST) + top_k in two stages": jax.jit(two_stage),
            "matmul (HIGHEST) + approx_min_k": jax.jit(functools.partial(approx, precision=HIGHEST)),
            "matmul (DEFAULT) + approx_min_k": jax.jit(functools.partial(approx, precision=lax.Precision.DEFAULT))}


# --- the check and the bench -------------------------------------------------------------------------------------

def agreement(found, ref):
    found = np.asarray(found)
    recall = np.mean([len(set(f) & set(r)) / len(r) for f, r in zip(found, ref, strict=True)])
    return recall, float(np.mean([np.array_equal(f, r) for f, r in zip(found, ref, strict=True)]))


def check(interpret: bool) -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3000, 32), dtype=np.float32)
    q = rng.standard_normal((20, 32), dtype=np.float32)
    ref = exact_numpy(x, q, K)
    for bq, bn in ((8, 512), (16, 1024)):
        xp, norms = padded(jnp.asarray(x), bn)
        qp = pad_queries(jnp.asarray(q), bq)
        for name, fn in (("select", pallas_select), ("fused", pallas_fused)):
            for dynamic in (False, True):
                got = np.asarray(fn(xp, norms, qp, K, bq, bn, dynamic, interpret))[:len(q)]
                recall, same = agreement(got, ref)
                print(f"  {name:6s} {'dynamic' if dynamic else 'static':7s} blocks {bq} x {bn}: recall {recall:.4f}, "
                      f"exact matches {same:.4f}", flush=True)
                assert recall == 1.0


def timed(fn, q, reps=5):
    """(compile seconds, median seconds per call)."""
    t = time.perf_counter()
    jax.block_until_ready(fn(q))
    first = time.perf_counter() - t
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(fn(q))
        times.append(time.perf_counter() - t)
    return first - float(np.median(times)), float(np.median(times))


def bench(n: int, d: int, batches, budget: float) -> None:
    deadline = Deadline(budget)
    dev = jax.devices()[0]
    print(f"JAX {jax.__version__} on {dev.device_kind}: {n:,} Gaussian vectors, {d} dimensions, k = {K}", flush=True)
    rng = np.random.default_rng(0)
    xb = rng.standard_normal((n, d), dtype=np.float32)
    xq = rng.standard_normal((max(batches), d), dtype=np.float32)
    ref = exact_numpy(xb, xq[:50], K)
    x = jnp.asarray(xb)
    rows = [(name, fn) for name, fn in builtins(x, K).items()]
    for bq, bn in BLOCKS:
        xp, norms = padded(x, bn)
        for kind, fn in (("fused", pallas_fused), ("select", pallas_select)):
            for dynamic in ((False, True) if kind == "fused" else (True,)):
                rows.append((f"Pallas {kind}, {'dynamic' if dynamic else 'static'} passes, {bq} x {bn}",
                             lambda qq, fn=fn, xp=xp, norms=norms, bq=bq, bn=bn, dynamic=dynamic:
                             fn(xp, norms, pad_queries(qq, bq), K, bq, bn, dynamic)[:qq.shape[0]]))
    head = "".join(f"{f'batch {b:,}':>13s}" for b in batches)
    print(f"\n  queries per second (compile seconds), then recall@10 and exact matches on 50 queries\n"
          f"  {'':52s}{head}", flush=True)
    for name, fn in rows:
        if deadline.over(name):
            break
        cells = []
        try:
            for b in batches:
                q = jnp.asarray(xq[:b])
                comp, sec = timed(fn, q)
                cells.append(f"{b / sec:>8,.0f} ({comp:.1f})")
            recall, same = agreement(np.asarray(fn(jnp.asarray(xq[:max(batches)])))[:50], ref)
            print(f"  {name:52s}" + "".join(f"{c:>13s}" for c in cells) + f"   recall {recall:.4f}, exact {same:.2f}",
                  flush=True)
        except Exception as e:  # noqa: BLE001 (a kernel the compiler refuses: reported, the rest go on)
            print(f"  {name:52s}  failed: {type(e).__name__}: {str(e).splitlines()[0][:150]}", flush=True)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    a.add_argument("--interpret", action="store_true")
    a.add_argument("--n", type=int, default=200_000)
    a.add_argument("--d", type=int, default=128)
    a.add_argument("--batches", type=int, nargs="+", default=[100, 1000])
    a.add_argument("--budget", type=float, default=200)
    args = a.parse_args()
    if args.check:
        check(args.interpret)
    else:
        check(args.interpret)
        bench(args.n, args.d, args.batches, args.budget)


if __name__ == "__main__":
    main()
