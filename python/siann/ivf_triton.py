"""siann's IVF on NVIDIA GPUs, through PyTorch: the lists stored contiguously on the GPU (float16, or bytes where
every coordinate is an integer 0-255; distances in float32), the coarse step by cuBLAS (L2, inner product) or
torch.cdist (L1, L-infinity) and torch.topk, then one of two scans of each query's probed lists:

- "triton", siann's Triton kernel: a program per query and stretch of its probes, which walks its lists
  BLOCK_N vectors at a time and keeps the best k as 64-bit keys in registers (the distance's bits made to order
  as signed integers, then the vector's position), as siann's exact kernels do; torch.topk then merges each
  query's stretches.
- "torch", PyTorch's built-in operations: each query's probed lists gathered into one padded block of
  candidates, their distances, torch.topk; queries in chunks within the memory budget.

Lists are by L2 for inner product, probes by inner product (as siann's other IVFs). The same code runs on
PyTorch's CPU device under Triton's interpreter (TRITON_INTERPRET=1), which is how it is tested on machines
without an NVIDIA GPU."""
from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from .triton_graph import METRIC_CODES

BLOCK_N = 64             # vectors per step of a list
DCH = 32                 # coordinates per step of a distance
WARPS = 4
TORCH_TYPE = {"float32": torch.float32, "float16": torch.float16, "uint8": torch.uint8}
MAX = 0x7FFFFFFFFFFFFFFF


@triton.jit
def _scan(q_ptr, x_ptr, probes_ptr, offsets_ptr, out_ptr, d, nprobe,
          K: tl.constexpr, KP: tl.constexpr, METRIC: tl.constexpr, BLOCK_N: tl.constexpr, DCH: tl.constexpr):
    """Program (query qi, stretch s of S): probes s, s + S, ... of query qi; its best K keys written to out's
    slots (nq x S*K)."""
    qi = tl.program_id(0)
    s = tl.program_id(1)
    nsplit = tl.num_programs(1)
    lane = tl.arange(0, KP)
    big = tl.full((), 0x7FFFFFFFFFFFFFFF, tl.int64)
    run = tl.where(lane < K, big, -0x7FFFFFFFFFFFFFFF - 1)        # unused lanes: the smallest key, never worst
    for p in range(s, nprobe, nsplit):
        lst = tl.load(probes_ptr + qi * nprobe + p)
        start = tl.load(offsets_ptr + lst)
        stop = tl.load(offsets_ptr + lst + 1)
        for r0 in range(start, stop, BLOCK_N):
            rows = r0 + tl.arange(0, BLOCK_N)
            ok = rows < stop
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for c0 in range(0, d, DCH):
                cols = c0 + tl.arange(0, DCH)
                cm = cols < d
                qc = tl.load(q_ptr + qi * d + cols, mask=cm, other=0.0)
                xc = tl.load(x_ptr + rows[:, None].to(tl.int64) * d + cols[None, :], mask=ok[:, None] & cm[None, :],
                             other=0.0).to(tl.float32)
                if METRIC == 0:
                    diff = xc - qc[None, :]
                    acc += tl.sum(diff * diff, axis=1)
                elif METRIC == 1:
                    acc -= tl.sum(xc * qc[None, :], axis=1)
                elif METRIC == 2:
                    acc += tl.sum(tl.abs(xc - qc[None, :]), axis=1)
                else:
                    acc = tl.maximum(acc, tl.max(tl.abs(xc - qc[None, :]), axis=1))
            bits = (acc + 0.0).to(tl.int32, bitcast=True)              # -0.0 as +0.0: equal distances tie
            mono = bits ^ ((bits >> 31) & 0x7FFFFFFF)
            key = tl.where(ok, (mono.to(tl.int64) << 32) | rows.to(tl.int64), big)
            worst = tl.max(run, axis=0)
            key = tl.where(key < worst, key, big)                      # only candidates that would get in
            passes = tl.minimum(tl.sum((key < big).to(tl.int32), axis=0), K)
            for _ in range(passes):                                    # keys unique: each pass moves one in
                m = tl.min(key, axis=0)
                worst = tl.max(run, axis=0)
                slot = tl.min(tl.where(run == worst, lane, KP), axis=0)
                run = tl.where((lane == slot) & (m < worst), m, run)
                key = tl.where(key == m, big, key)
    tl.store(out_ptr + qi * (nsplit * K) + s * K + lane, run, mask=lane < K)


class CudaIVF:
    """The GPU IVF over the lists ``built`` (siann.ivf_build.Lists) on ``device``, stored as ``lists``
    ("float16", "uint8" or "float32"), searched by ``metric`` ("l1", "l2", "linf", "ip")."""

    def __init__(self, xb: np.ndarray, built, metric: str, lists: str = "float16", device: str = "cuda",
                 scan: str = "triton"):
        self.metric, self.built, self.nlist, self.scan = metric, built, built.nlist, scan
        self.device = torch.device(device)
        self.centroids = torch.from_numpy(np.ascontiguousarray(built.centroids, dtype=np.float32)).to(device)
        self.cnorms = (self.centroids * self.centroids).sum(1)
        self.ids = torch.from_numpy(np.ascontiguousarray(built.order, dtype=np.int64)).to(device)
        rows = np.ascontiguousarray(xb[built.order])
        self.x = torch.from_numpy(rows.astype(np.uint8) if lists == "uint8" else rows.astype(np.float32)).to(
            device).to(TORCH_TYPE[lists])
        self.offsets = torch.from_numpy(built.offsets.astype(np.int64)).to(device)
        self.sizes = self.offsets[1:] - self.offsets[:-1]
        self.longest = int(np.diff(built.offsets).max()) if self.nlist else 0
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count if self.device.type == "cuda" else 2
        self.programs = 8 * sms                     # programs that fill the GPU: about eight per multiprocessor

    def probe_lists(self, q: torch.Tensor, nprobe: int) -> torch.Tensor:
        """Each query's nprobe nearest lists (unordered), by the metric (inner product's by inner product)."""
        if self.metric == "l2":
            dist = torch.addmm(self.cnorms[None, :], q, self.centroids.T, alpha=-2)
        elif self.metric == "ip":
            dist = -(q @ self.centroids.T)
        else:
            dist = torch.cdist(q, self.centroids, p=1.0 if self.metric == "l1" else float("inf"))
        return torch.topk(dist, nprobe, dim=1, largest=False, sorted=False).indices

    def search(self, xq: np.ndarray, k: int, nprobe: int, scan: str | None = None) -> np.ndarray:
        """Each query's k nearest base ids (int64, nearest first; -1 where fewer than k were found), probing
        nprobe lists, by ``scan`` ("triton" or "torch"; the index's by default)."""
        nprobe = min(nprobe, self.nlist)
        q = torch.from_numpy(np.ascontiguousarray(xq, dtype=np.float32)).to(self.device)
        if len(q) == 0:
            return np.empty((0, k), dtype=np.int64)
        probes = self.probe_lists(q, nprobe)
        pos = (self._triton if (scan or self.scan) == "triton" else self._torch)(q, probes, k)
        ids = torch.where(pos >= 0, self.ids[pos.clamp(min=0)], -1)
        return ids.cpu().numpy()                    # synchronizes: a call's time is its GPU work's

    search_list_major = search                      # one scan on CUDA: routing finds them equal

    def _triton(self, q: torch.Tensor, probes: torch.Tensor, k: int) -> torch.Tensor:
        nq, d = q.shape
        nprobe = probes.shape[1]
        split = max(1, min(nprobe, triton.cdiv(self.programs, nq)))
        kp = max(16, triton.next_power_of_2(k))
        out = torch.empty((nq, split * k), dtype=torch.int64, device=self.device)
        _scan[(nq, split)](q, self.x, probes.to(torch.int32).contiguous(), self.offsets, out, d, nprobe,
                           K=k, KP=kp, METRIC=METRIC_CODES[self.metric], BLOCK_N=BLOCK_N, DCH=DCH, num_warps=WARPS)
        keys = torch.topk(out, min(k, out.shape[1]), dim=1, largest=False, sorted=True).values
        pos = keys & 0xFFFFFFFF
        return torch.where(keys == MAX, -1, pos)

    def _torch(self, q: torch.Tensor, probes: torch.Tensor, k: int, budget: int = 1 << 30) -> torch.Tensor:
        nq, d = q.shape
        nprobe = probes.shape[1]
        span = torch.arange(self.longest, device=self.device)
        width = nprobe * self.longest
        chunk = max(1, budget // max(1, width * d * 4 * 3))
        out = []
        for a in range(0, nq, chunk):
            p = probes[a:a + chunk]
            pos = self.offsets[p][:, :, None] + span                  # (queries, nprobe, longest)
            ok = (span < self.sizes[p][:, :, None]).reshape(len(p), width)
            pos = torch.where(ok, pos.reshape(len(p), width), 0)
            xg = self.x[pos].float()                                 # (queries, candidates, d)
            qq = q[a:a + chunk, None, :]
            if self.metric == "l2":
                dist = ((xg - qq) ** 2).sum(-1)
            elif self.metric == "ip":
                dist = -(xg * qq).sum(-1)
            elif self.metric == "l1":
                dist = (xg - qq).abs().sum(-1)
            else:
                dist = (xg - qq).abs().amax(-1)
            dist = torch.where(ok, dist, float("inf"))
            kk = min(k, width)
            val, at = torch.topk(dist, kk, dim=1, largest=False, sorted=True)
            got = torch.where(torch.isinf(val), -1, torch.gather(pos, 1, at))
            if kk < k:
                got = torch.cat([got, torch.full((len(p), k - kk), -1, device=self.device, dtype=got.dtype)], 1)
            out.append(got)
        return torch.cat(out)
