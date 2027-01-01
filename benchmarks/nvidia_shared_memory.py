"""siann's exact search on a GPU that is almost full: in the process the quickstart test ran out of GPU memory in
(2026-12-24, 11 of a T4's 15 GiB held by pytest's own process), now with each call sized from the memory free at that
moment. An exact index over --n vectors is copied to the GPU, then a filler tensor takes all but about --free GiB, then a
batch of --queries runs: with the old budget (a quarter of the GPU's memory, about 3.75 GiB on a T4, whatever was free)
its calls would not fit; with the free-memory budget they do. Checked against the CPU's search on a sample of the
queries. Counts only: no timing.

    python nvidia_shared_memory.py                       # on an NVIDIA GPU (Kaggle's T4)
    SIANN_TORCH_DEVICE=cpu python nvidia_shared_memory.py --n 20000 --queries 64    # the code path, no GPU
"""
import argparse

import siann
from siann import _backends, _index, _memory

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2_000_000)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--queries", type=int, default=4096)
    p.add_argument("--free", type=float, default=1.0, help="GiB the filler leaves free")
    a = p.parse_args()
    import torch
    backend = _backends.get("torch")
    cuda = backend.device() == "cuda"
    rng = np.random.default_rng(0)
    xb = rng.standard_normal((a.n, a.d), dtype=np.float32)
    xq = rng.standard_normal((a.queries, a.d), dtype=np.float32)
    index = siann.Index(xb, "l2", backend="torch")
    index.search(xq[:8], 10, device="gpu")                     # the index's copy on the GPU first
    old = min(_memory.GPU_BUDGET, (backend.working_set() or _memory.GPU_BUDGET * 4) // _memory.BUDGET_SHARE)
    filler = None
    if cuda:
        free = torch.cuda.mem_get_info()[0]
        take = free - int(a.free * 2**30)
        filler = torch.empty(take // 4, dtype=torch.float32, device="cuda")
        print(f"GPU {torch.cuda.get_device_name(0)}: {free / 2**30:.2f} GiB free after the index's copy; a filler "
              f"takes {take / 2**30:.2f} GiB, leaving {torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB", flush=True)
    else:
        print("no CUDA device (PyTorch's CPU device): the code path alone, no memory pressure", flush=True)
    budget = _memory.budget("torch")
    tile = _index._exact_tile(a.n, "torch")
    print(f"the budget now: {budget / 2**30:.3f} GiB a call, {tile} queries a call; the old budget would have been "
          f"{old / 2**30:.2f} GiB a call", flush=True)
    found = index.search(xq, 10, device="gpu").indices
    sample = np.random.default_rng(1).choice(len(xq), min(64, len(xq)), replace=False)
    cpu = index.search(xq[sample], 10, device="cpu").indices
    same = float(np.mean([np.array_equal(a_, b) for a_, b in zip(found[sample], cpu)]))
    del filler
    print(f"{a.queries:,} queries over {a.n:,} vectors on the GPU: done; the CPU's results on {same:.0%} of a sample of "
          f"{len(sample)}", flush=True)
    if same < 1.0:
        raise SystemExit("the GPU's results differ from the CPU's")


if __name__ == "__main__":
    main()
