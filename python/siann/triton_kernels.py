"""siann's exact search on NVIDIA GPUs through PyTorch: L2, cosine and inner product as a matrix multiply
(cuBLAS, through torch.matmul) followed by siann's Triton selection kernel, which reads the distance matrix a
tile at a time and keeps each query's best k in registers; L1 and L-infinity, which have no matrix-multiply
form, by a Triton kernel that computes a tile of distances and keeps each query's best k the same way (the
"merge" kernel: no distance matrix is written). Both then take torch.topk over each query's few survivors.

The merge kernel: each program takes BLOCK_Q queries and one stretch of the base, scans it BLOCK_N vectors at a
time, and keeps its queries' best K as 64-bit keys (a distance's bits above, the vector's index below: distances
are non-negative, so the keys order by distance, then index). A block's candidates no nearer than a query's
current K-th are dropped first; then as many passes run as the busiest query has candidates left, each moving
one in. The base is split into stretches so that enough programs run to fill the GPU at small batches.

The same code runs on PyTorch's CPU device under Triton's interpreter (TRITON_INTERPRET=1), which is how it is
tested on machines without an NVIDIA GPU."""
from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

MAX_KEY = 0x7FFFFFFFFFFFFFFF
MERGE = {"BLOCK_Q": 32, "BLOCK_N": 128, "num_warps": 4}   # the T4's fastest (benchmarks/triton_probe.py)
MERGE_MAX_K = 64           # above this k, each query's kept keys would crowd the registers: distances via torch


@triton.jit
def _merge_topk(qt_ptr, xt_ptr, out_ptr, nq, n, d, per_split,
                BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
                LINF: tl.constexpr):
    """Each program: BLOCK_Q queries (qt: d x nq) against one stretch of the base (xt: d x n), its queries'
    best K keys written to their slots of out (nq x splits*K)."""
    pq = tl.program_id(0)
    ps = tl.program_id(1)
    nsplit = tl.num_programs(1)
    rq = pq * BLOCK_Q + tl.arange(0, BLOCK_Q)
    lane = tl.arange(0, KP)
    # the best K so far, in no order: MAX where not yet filled; -1 in the KP - K unused lanes (never the worst)
    run = tl.where(lane[None, :] < K, tl.full((BLOCK_Q, KP), 0x7FFFFFFFFFFFFFFF, tl.int64), -1)
    start = ps * per_split
    stop = tl.minimum(start + per_split, n)
    for s0 in range(start, stop, BLOCK_N):
        rn = s0 + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
        for j in range(d):
            qj = tl.load(qt_ptr + j * nq + rq, mask=rq < nq, other=0.0)
            xj = tl.load(xt_ptr + j * n + rn, mask=rn < stop, other=0.0)
            diff = tl.abs(qj[:, None] - xj[None, :])
            if LINF:
                acc = tl.maximum(acc, diff)
            else:
                acc += diff
        bits = acc.to(tl.int32, bitcast=True).to(tl.int64)
        key = (bits << 32) | rn[None, :].to(tl.int64)
        key = tl.where(rn[None, :] < stop, key, 0x7FFFFFFFFFFFFFFF)
        worst = tl.max(run, axis=1)                                   # each query's K-th best so far
        key = tl.where(key < worst[:, None], key, 0x7FFFFFFFFFFFFFFF)  # only candidates that would get in
        passes = tl.minimum(tl.max(tl.sum((key < 0x7FFFFFFFFFFFFFFF).to(tl.int32), axis=1), axis=0), K)
        for _ in range(passes):                                        # keys unique: each pass moves one in
            m = tl.min(key, axis=1)
            worst = tl.max(run, axis=1)
            take = m < worst
            slot = tl.min(tl.where(run == worst[:, None], lane[None, :], KP), axis=1)   # one slot: empty ones tie
            run = tl.where((lane[None, :] == slot[:, None]) & take[:, None], m[:, None], run)
            key = tl.where(key == m[:, None], 0x7FFFFFFFFFFFFFFF, key)
    out = out_ptr + rq[:, None] * (nsplit * K) + ps * K + lane[None, :]
    tl.store(out, run, mask=(rq[:, None] < nq) & (lane[None, :] < K))


@triton.jit
def _select_topk(d_ptr, norms_ptr, out_ptr, nq, n, per_split,
                 BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
                 MODE: tl.constexpr):
    """Each program: BLOCK_Q rows of the distance matrix d (nq x n, row-major) over one stretch of its columns,
    the rows' best K keys written to their slots of out (nq x splits*K). MODE 0 reads distances as they are;
    1 reads a matrix of products q.x and ranks |x|^2 - 2 q.x (L2, |x|^2 from norms); 2 ranks -q.x (inner
    product): so that cuBLAS writes the bare product, and no other pass over the matrix is made. A distance may
    be negative, so its bits are made to sort as the float does: a non-negative value's sign bit set, a
    negative value's bits all flipped."""
    pq = tl.program_id(0)
    ps = tl.program_id(1)
    nsplit = tl.num_programs(1)
    rq = pq * BLOCK_Q + tl.arange(0, BLOCK_Q)
    lane = tl.arange(0, KP)
    # unused lanes hold the smallest key, never the worst: real keys may be negative here
    run = tl.where(lane[None, :] < K, tl.full((BLOCK_Q, KP), 0x7FFFFFFFFFFFFFFF, tl.int64), -0x7FFFFFFFFFFFFFFF - 1)
    start = ps * per_split
    stop = tl.minimum(start + per_split, n)
    for s0 in range(start, stop, BLOCK_N):
        rn = s0 + tl.arange(0, BLOCK_N)
        ok = (rq[:, None] < nq) & (rn[None, :] < stop)
        dv = tl.load(d_ptr + rq[:, None].to(tl.int64) * n + rn[None, :], mask=ok, other=0.0)
        if MODE == 1:
            dv = tl.load(norms_ptr + rn, mask=rn < stop, other=0.0)[None, :] - 2.0 * dv
        elif MODE == 2:
            dv = -dv
        bits = (dv + 0.0).to(tl.int32, bitcast=True)                 # -0.0 as +0.0: equal distances tie
        mono = bits ^ ((bits >> 31) & 0x7FFFFFFF)                     # signed order = the float's order
        key = (mono.to(tl.int64) << 32) | rn[None, :].to(tl.int64)      # signed: by distance, then column
        key = tl.where(ok, key, 0x7FFFFFFFFFFFFFFF)
        worst = tl.max(run, axis=1)
        key = tl.where(key < worst[:, None], key, 0x7FFFFFFFFFFFFFFF)
        passes = tl.minimum(tl.max(tl.sum((key < 0x7FFFFFFFFFFFFFFF).to(tl.int32), axis=1), axis=0), K)
        for _ in range(passes):
            m = tl.min(key, axis=1)
            worst = tl.max(run, axis=1)
            take = m < worst
            slot = tl.min(tl.where(run == worst[:, None], lane[None, :], KP), axis=1)
            run = tl.where((lane[None, :] == slot[:, None]) & take[:, None], m[:, None], run)
            key = tl.where(key == m[:, None], 0x7FFFFFFFFFFFFFFF, key)
    out = out_ptr + rq[:, None] * (nsplit * K) + ps * K + lane[None, :]
    tl.store(out, run, mask=(rq[:, None] < nq) & (lane[None, :] < K))


def _splits(device, nq: int, n: int, bq: int, bn: int) -> tuple[int, int]:
    """Stretches of the base per query block, and their width, so that about eight programs run per
    multiprocessor: many for small batches, few for large ones."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 2
    nblocks = triton.cdiv(n, bn)
    split = max(1, min(nblocks, triton.cdiv(8 * sms, triton.cdiv(nq, bq))))
    per = triton.cdiv(nblocks, split) * bn                          # whole blocks per stretch
    return triton.cdiv(n, per), per


def select_k(dist: torch.Tensor, k: int, norms: torch.Tensor | None = None, mode: int = 0) -> torch.Tensor:
    """Each row's k smallest columns of the distance matrix (int64, smallest first, ties by column), through the
    selection kernel; the twin of torch.topk(dist, k, largest=False).indices. With ``mode`` 1 or 2, ``dist``
    holds products q.x, ranked as L2 (``norms``: |x|^2) or as inner product (see _select_topk)."""
    nq, n = dist.shape
    bq, bn, warps = MERGE["BLOCK_Q"], MERGE["BLOCK_N"], MERGE["num_warps"]
    split, per = _splits(dist.device, nq, n, bq, bn)
    kp = 1 << (k - 1).bit_length()
    out = torch.empty((nq, split * k), dtype=torch.int64, device=dist.device)
    _select_topk[(triton.cdiv(nq, bq), split)](dist.contiguous(), dist if norms is None else norms, out, nq, n, per,
                                               BLOCK_Q=bq, BLOCK_N=bn, K=k, KP=kp, MODE=mode, num_warps=warps)
    return torch.topk(out, k, dim=1, largest=False, sorted=True).values & 0xFFFFFFFF


def merge_knn(xt: torch.Tensor, q: torch.Tensor, k: int, metric: str) -> torch.Tensor:
    """Each query's k nearest by L1 or L-infinity through the merge kernel (xt: the base transposed, d x n,
    contiguous; q: the queries, nq x d), int64 indices, nearest first, ties by index."""
    d, n = xt.shape
    nq = q.shape[0]
    bq, bn, warps = MERGE["BLOCK_Q"], MERGE["BLOCK_N"], MERGE["num_warps"]
    qblocks = triton.cdiv(nq, bq)
    split, per = _splits(xt.device, nq, n, bq, bn)
    kp = 1 << (k - 1).bit_length()
    out = torch.empty((nq, split * k), dtype=torch.int64, device=xt.device)
    _merge_topk[(qblocks, split)](q.T.contiguous(), xt, out, nq, n, d, per, BLOCK_Q=bq, BLOCK_N=bn, K=k, KP=kp,
                                  LINF=metric == "linf", num_warps=warps)
    return torch.topk(out, k, dim=1, largest=False, sorted=True).values & 0xFFFFFFFF


def distance_matrix(x: torch.Tensor, norms: torch.Tensor | None, q: torch.Tensor, metric: str) -> torch.Tensor:
    """The queries' distances to every row of x, smaller nearer: L2 as |x|^2 - 2 q.x (``norms``: |x|^2; the
    query's own norm does not change its order), inner product as -q.x, both by matrix multiply (cuBLAS); L1
    and L-infinity by torch.cdist (for k above MERGE_MAX_K)."""
    if metric == "l2":
        dist = torch.addmm(norms[None, :], q, x.T, alpha=-2.0)
    elif metric == "ip":
        dist = -(q @ x.T)
    else:
        dist = torch.cdist(q, x, p=1.0 if metric == "l1" else float("inf"))
    return dist


def dense_knn(x: torch.Tensor, norms: torch.Tensor | None, q: torch.Tensor, k: int, metric: str,
              select: str = "triton") -> torch.Tensor:
    """Each query's k nearest rows of x through the distance matrix, selected by siann's kernel (``select``
    "triton", for k up to MERGE_MAX_K) or by torch.topk ("torch")."""
    k = min(k, x.shape[0])
    if select == "triton" and k <= MERGE_MAX_K:
        if metric in ("l2", "ip"):                     # the bare product: the kernel forms the distance
            return select_k(q @ x.T, k, norms, 1 if metric == "l2" else 2)
        return select_k(distance_matrix(x, norms, q, metric), k)
    return torch.topk(distance_matrix(x, norms, q, metric), k, dim=1, largest=False, sorted=True).indices


def copy(x: np.ndarray, metric: str, device: str) -> dict:
    """The collection on ``device`` as exact search by ``metric`` reads it: the rows and their squared norms
    for L2, the rows for inner product, the rows transposed (d x n) for L1 and L-infinity."""
    from ._backends import to_torch
    xt = to_torch(np.ascontiguousarray(x, dtype=np.float32), device)
    out = {"x": xt, "n": len(x)}
    if metric == "l2":
        out["norms"] = (xt * xt).sum(1)
    if metric in ("l1", "linf"):
        out["xt"] = xt.T.contiguous()
    return out


def knn(c: dict, xq: np.ndarray, k: int, metric: str) -> np.ndarray:
    """Each query's k nearest rows of the copied collection ``c``, int64, nearest first; -1 in the slots past
    the collection's size."""
    x = c["x"]
    q = torch.from_numpy(np.ascontiguousarray(xq, dtype=np.float32)).to(x.device)
    kk = min(k, c["n"])
    if metric in ("l1", "linf") and kk <= MERGE_MAX_K:
        r = merge_knn(c["xt"], q, kk, metric)
    else:
        r = dense_knn(x, c.get("norms"), q, kk, metric)
    out = r.cpu().numpy().astype(np.int64)             # synchronizes: a call's time is its GPU work's
    if kk < k:
        out = np.concatenate([out, np.full((len(out), k - kk), -1, dtype=np.int64)], axis=1)
    return out
