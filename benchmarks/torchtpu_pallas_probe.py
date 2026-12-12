"""A probe of siann's Pallas kernels run from PyTorch on a Google TPU, through TorchTPU's
``torch.tpu.pallas.jax_op``, against PyTorch's own exact search on the same device.

Exact L2 k-nearest neighbors (k = 10) of Gaussian vectors, on the device "tpu" (TorchTPU), float32 matrix
multiplies at full precision (``torch.set_float32_matmul_precision("highest")``, which exact results need):

- PyTorch's built-ins: the scores by one matrix multiply (``torch.addmm``), then ``torch.topk``, eagerly and
  through ``torch.compile(backend="tpu")``;
- siann's Pallas kernels (``tpu_select_probe.py``, unchanged), each wrapped by ``jax_op`` with its settings fixed
  (one wrapped operation per setting): "fused" computes each tile's scores on the MXU and keeps each query block's
  best k across the base blocks, so no distance matrix reaches memory; "select" keeps the best k of the distance
  matrix XLA's multiply wrote. Passes: k always ("static") or as many as the block's busiest query needs
  ("dynamic"). The queries are padded to the kernel's block of queries inside the timed call.

Every method is checked against NumPy (recall@10 and the share of queries whose neighbors are exactly NumPy's) on
50 queries. Each batch size's first call (compile included) is reported; the timing is then interleaved: several
rounds, every method once in each round on the same queries (other queries each round), the order reversed every
other round, the median over rounds and the spread (lowest and highest round) reported. A method that fails to
compile or run is reported and dropped; the rest go on.

    python torchtpu_pallas_probe.py --budget 400        # on a TPU with TorchTPU and JAX installed
    python torchtpu_pallas_probe.py --check-local       # the wrappers' JAX side on any machine (Pallas interpreted)
"""
import argparse
import time

import numpy as np

K = 10
BLOCKS = ((8, 1024), (32, 1024), (128, 1024), (32, 2048))
PAD = 1.0e15                 # padding rows of the base: never nearer than a real row (as tpu_select_probe)


class Deadline:
    def __init__(self, seconds):
        self.seconds, self.end = seconds, time.perf_counter() + seconds

    def over(self, what):
        if time.perf_counter() < self.end:
            return False
        print(f"  out of time (the {self.seconds:.0f} s budget): {what} skipped", flush=True)
        return True


def padded_base(xb: np.ndarray, bn: int):
    """The base padded to a multiple of bn with rows never nearer than a real one, and its squared norms."""
    n, d = xb.shape
    m = -(-n // bn) * bn
    xp = np.zeros((m, d), dtype=np.float32)
    xp[:n] = xb
    norms = (xp.astype(np.float64) ** 2).sum(axis=1).astype(np.float32)
    norms[n:] = PAD
    return xp, norms


def jax_side(kind: str, bq: int, bn: int, dynamic: bool, interpret: bool = False):
    """The JAX function jax_op wraps: arrays in (the padded base, its norms, queries padded to bq), indices out.
    jax_op requires each argument's type annotated."""
    import jax
    from tpu_select_probe import pallas_fused, pallas_select
    fn = pallas_fused if kind == "fused" else pallas_select

    def run(x: jax.Array, norms: jax.Array, q: jax.Array) -> jax.Array:
        return fn(x, norms, q, K, bq, bn, dynamic, interpret)
    return run


def label(kind, bq, bn, dynamic):
    return f"Pallas {kind}, {'dynamic' if dynamic else 'static'}, {bq} x {bn}"


def check_local() -> None:
    """The wrapped functions on JAX arrays (Pallas's TPU interpreter), against NumPy: the JAX side of each
    method, on any machine."""
    import jax.numpy as jnp
    from tpu_select_probe import agreement, exact_numpy
    rng = np.random.default_rng(1)
    xb = rng.standard_normal((3000, 32), dtype=np.float32)
    xq = rng.standard_normal((20, 32), dtype=np.float32)
    ref = exact_numpy(xb, xq, K)
    for bq, bn in ((8, 512), (16, 1024)):
        xp, norms = padded_base(xb, bn)
        qp = np.zeros((-(-len(xq) // bq) * bq, xq.shape[1]), dtype=np.float32)
        qp[:len(xq)] = xq
        for kind, dynamic in (("fused", False), ("fused", True), ("select", True)):
            got = np.asarray(jax_side(kind, bq, bn, dynamic, True)(jnp.asarray(xp), jnp.asarray(norms),
                                                                  jnp.asarray(qp)))[:len(xq)]
            recall, same = agreement(got, ref)
            print(f"  {label(kind, bq, bn, dynamic)}: recall {recall:.4f}, exact matches {same:.4f}", flush=True)
            assert recall == 1.0


def device():
    import torch
    try:
        import torch_tpu  # noqa: F401 (registers the "tpu" device where autoloading does not)
    except ImportError:
        pass
    torch.ones(1, device="tpu")
    return torch.device("tpu")


def sync():
    import torch
    torch.accelerator.synchronize()


def methods(xb: np.ndarray, dev, blocks):
    """(name, function of a device tensor of queries returning their k nearest rows' indices on the device)."""
    import torch
    x = torch.from_numpy(xb).to(dev)
    sq = (x * x).sum(dim=1)

    def builtin(q):
        return torch.topk(torch.addmm(sq, q, x.T, beta=1.0, alpha=-2.0), K, dim=1, largest=False).indices

    out = [("PyTorch addmm + topk, eager", builtin),
           ("PyTorch addmm + topk, compiled", torch.compile(builtin, backend="tpu", dynamic=False))]
    for bq, bn in blocks:
        xp_np, norms_np = padded_base(xb, bn)
        xp, norms = torch.from_numpy(xp_np).to(dev), torch.from_numpy(norms_np).to(dev)
        for kind, dynamic in (("fused", False), ("fused", True), ("select", True)):
            name = f"siann::{kind}_{'dynamic' if dynamic else 'static'}_{bq}x{bn}"
            op = torch.tpu.pallas.jax_op(name, jax_side(kind, bq, bn, dynamic))

            def run(q, op=op, xp=xp, norms=norms, bq=bq):
                b = q.shape[0]
                m = -(-b // bq) * bq
                qp = q if m == b else torch.nn.functional.pad(q, (0, 0, 0, m - b))
                return op(xp, norms, qp)[:b]
            out.append((label(kind, bq, bn, dynamic), run))
    return out


def bench(n: int, d: int, batches, rounds: int, budget: float, blocks) -> None:
    import jax
    import torch
    from tpu_select_probe import agreement, exact_numpy
    deadline = Deadline(budget)
    dev = device()
    torch.set_float32_matmul_precision("highest")
    try:
        p = torch.tpu.get_device_properties(0)
        what = f"{getattr(p, 'name', '?')} ({getattr(p, 'version', '?')})"
    except Exception:  # noqa: BLE001
        what = "a TPU"
    try:
        import torch_tpu
        tv = getattr(torch_tpu, "__version__", "?")
    except ImportError:
        tv = "?"
    print(f"TorchTPU {tv}, PyTorch {torch.__version__}, JAX {jax.__version__}, on {what}: {n:,} Gaussian vectors, "
          f"{d} dimensions, k = {K}; float32 matmul precision {torch.get_float32_matmul_precision()}", flush=True)
    rng = np.random.default_rng(0)
    xb = rng.standard_normal((n, d), dtype=np.float32)
    xq = rng.standard_normal((rounds * max(batches), d), dtype=np.float32)
    ref = exact_numpy(xb, xq[:50], K)
    live = methods(xb, dev, blocks)
    print(f"  {len(live)} methods; NumPy's neighbors for 50 queries computed", flush=True)

    for b in batches:
        print(f"\n  batch {b:,}: first call (compile included) and the check against NumPy on 50 queries", flush=True)
        q0 = torch.from_numpy(xq[:b]).to(dev)
        kept = []
        for name, fn in live:
            if deadline.over(f"{name} at batch {b:,}"):
                break
            try:
                t = time.perf_counter()
                got = fn(q0)
                sync()
                first = time.perf_counter() - t
                got = got.cpu().numpy()
                recall, same = agreement(got[:50], ref)
                print(f"    {name:44s} first call {first:6.2f} s; recall {recall:.4f}, exact matches {same:.2f}",
                      flush=True)
                kept.append((name, fn))
            except Exception as e:  # noqa: BLE001 (a method that fails: reported, the rest go on)
                print(f"    {name:44s} failed: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}",
                      flush=True)
        if not kept:
            continue
        times = {name: [] for name, _ in kept}
        done = 0
        for r in range(rounds):
            if deadline.over(f"round {r + 1} of {rounds} at batch {b:,}"):
                break
            q = torch.from_numpy(xq[r * b:(r + 1) * b]).to(dev)
            sync()
            for name, fn in (kept if r % 2 == 0 else kept[::-1]):
                t = time.perf_counter()
                fn(q)
                sync()
                times[name].append(time.perf_counter() - t)
            done += 1
        if not done:
            continue
        print(f"  batch {b:,}: queries per second, median of {done} interleaved rounds [lowest, highest round]",
              flush=True)
        for name, _ in kept:
            ts = np.array(times[name][:done])
            print(f"    {name:44s} {b / np.median(ts):>10,.0f}   [{b / ts.max():,.0f}, {b / ts.min():,.0f}]", flush=True)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--check-local", action="store_true")
    a.add_argument("--n", type=int, default=200_000)
    a.add_argument("--d", type=int, default=128)
    a.add_argument("--batches", type=int, nargs="+", default=[100, 1000])
    a.add_argument("--rounds", type=int, default=7)
    a.add_argument("--blocks", default=",".join(f"{q}x{n}" for q, n in BLOCKS),
                   help="Pallas blocks, queries x base vectors, comma-separated")
    a.add_argument("--budget", type=float, default=400)
    args = a.parse_args()
    if args.check_local:
        check_local()
        return
    blocks = [tuple(int(v) for v in s.split("x")) for s in args.blocks.split(",")]
    bench(args.n, args.d, args.batches, args.rounds, args.budget, blocks)


if __name__ == "__main__":
    main()
