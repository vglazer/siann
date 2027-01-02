"""siann's kernels checked against a reference on the same data, one backend at a time (``--backend``), on one grid
of units. The backends: "nvidia" (the default), every Triton kernel of siann's NVIDIA path against siann's CPU search; "cpu",
siann's CPU search (every CPU path: exact search by its own kernel and by BLAS, the IVF's four paths, the graph)
against NumPy in float64, an independent reference; "apple", siann's Metal kernels on Apple's GPU through MLX and
PyTorch's MPS backend against siann's CPU search.
A unit a backend does not support is reported as a gap, not a failure.

For NVIDIA: every Triton kernel checked against siann's CPU search, at real size and at
dimensions that are not multiples of the kernels' tiles (1, 3, 31, 33, 100, 129, 960; GloVe's 100 faulted the graph
kernel on Triton 3.8, 2026-12-26, and nothing covered it): exact search (the merge kernel for L1 and L-infinity, the
selection kernel after a matrix multiply for L2, inner product and cosine, its mode 0 on a precomputed distance
matrix, and torch.topk above k 64), the IVF's scan (float32, uint8 and the default float16 lists) and the graph
search (every metric the kernel has, a few widths, and an index searched through siann.Index). Random data, a seed
per unit, so a failure repeats.

Compared as the tests compare: exact and IVF results by their sorted true scores (ties may order differently), the
float16 IVF by recall against the CPU IVF's, graph searches by recall against the CPU graph search's from width
COMPARABLE (nvidia_gpu_check's criteria), a graph index by its recall target on held-out queries. Every launch of the four kernels is counted, and the merge fails where one
never ran: a grid that misses a kernel would pass without checking it.

Units are split over the session's GPUs (shares.py: ``run --share I/N``, one job per GPU), then merged. A share runs
its units in a child process, which it restarts after a crash (a CUDA fault breaks the process's context) or a unit
running past LIMIT seconds (a hang), recording that unit as failed and going on with the rest.

    python kernel_coverage.py run --share 1/2           # and 2/2 beside it, on the other GPU
    python kernel_coverage.py merge --shares 2
    SIANN_COVERAGE_SCALE=small SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1 python kernel_coverage.py run --share 1/1
    SIANN_COVERAGE_ONLY=smoke ... run --share 1/1, then merge --shares 1     # a unit of each kind (CI)
"""
import argparse
import faulthandler
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
from shares import WORK, merge, mine, parse, save

SCALE = os.environ.get("SIANN_COVERAGE_SCALE", "full")
ONLY = os.environ.get("SIANN_COVERAGE_ONLY", "")                 # "smoke": a unit of each kind (CI, the interpreter)         # "small": the same grid, quickly (the interpreter)
N = {"full": 200_000, "small": 3_000}[SCALE]                    # vectors for d up to 129
N_WIDE = {"full": 50_000, "small": 1_500}[SCALE]                # for d 960
NQ = {"full": 100, "small": 12}[SCALE]
DIMS = (1, 3, 31, 33, 100, 129, 960)
METRICS = ("l2", "ip", "cosine", "l1", "linf")
# how a share starts its child: this Python, or the command SIANN_COVERAGE_PYTHON gives (scripts/qemu_x86.sh: an x86-64
# Python under QEMU's emulator, which an x86-64 binary started directly would bypass)
CHILD = os.environ.get("SIANN_COVERAGE_PYTHON", "").split() or [sys.executable]
# seconds for one unit before it counts as a hang (SIANN_COVERAGE_LIMIT overrides)
LIMIT = int(os.environ.get("SIANN_COVERAGE_LIMIT", "0")) or {"full": 300, "small": 900}[SCALE]
TOLERANCE, COMPARABLE = 0.03, 32                                # as nvidia_gpu_check: recall gap, from this width
EXACT_SHARE = 1.0                                               # the CPU against siann._reference: every query
FLOAT32_TIE = 1e-6                                              # relative: rows this near are tied in float32
GRAPH_TARGET, GRAPH_MARGIN = 0.9, 0.05                         # a graph index's recall target, held out
RTOL, ATOL = 1e-4, 1e-3                                         # sorted true scores, GPU's results against CPU's


def units(backend: str = "nvidia") -> list[dict]:
    """The grid, in a fixed order (a unit's index is its id and its seed); the same for every backend, but for the
    smoke selection, which leaves out the kinds a backend runs too slowly there."""
    out = []
    for metric in METRICS:
        for j, d in enumerate(DIMS):
            n = N_WIDE if d > 129 else N
            out.append({"kind": "exact", "metric": metric, "d": d, "n": n, "k": 10, "nq": NQ})
            out.append({"kind": "exact", "metric": metric, "d": d, "n": n, "k": (1, 64, 100)[j % 3],
                        "nq": (1, NQ)[j % 2]})
        out.append({"kind": "exact", "metric": metric, "d": 7, "n": 5, "k": 10, "nq": 3})          # fewer than k
        out.append({"kind": "exact", "metric": metric, "d": 33, "n": 1031, "k": 10, "nq": NQ})     # off the block
    for metric in ("l1", "linf"):                                   # the selection kernel's mode 0
        for d, k in ((3, 1), (100, 64), (129, 10)):
            out.append({"kind": "dense", "metric": metric, "d": d, "n": N // 4, "k": k, "nq": NQ})
    for metric in ("l2", "ip", "l1", "linf"):
        for storage in ("float32", "uint8", "float16"):
            for d in (3, 100, 129):
                out.append({"kind": "ivf", "metric": metric, "storage": storage, "d": d, "n": N // 2, "nq": NQ})
    for metric in ("l2", "ip", "l1", "linf"):
        for d in (3, 33, 100, 129):
            out.append({"kind": "graph", "metric": metric, "d": d, "n": N // 2, "nq": NQ})
    for metric in METRICS:
        out.append({"kind": "graph-index", "metric": metric, "d": 100, "n": N // 10, "nq": NQ})
    every = [{"id": i, **u} for i, u in enumerate(out)]
    if ONLY == "smoke":                     # the first unit of each kind: every kernel, in a minute (CI's check)
        first = {}
        for u in every:
            first.setdefault(u["kind"], u)
        return [u for kind, u in first.items() if kind not in BACKENDS[backend].smoke_skips]
    return every


def describe(u: dict) -> str:
    extra = f" {u['storage']}" if "storage" in u else (f" k={u['k']}" if "k" in u else "")
    return f"unit {u['id']} {u['kind']} {u['metric']}{extra} d={u['d']} n={u['n']:,} nq={u['nq']}"


def stamp() -> str:
    return time.strftime("%H:%M:%S UTC", time.gmtime())


# --- the checks (in the child process) --------------------------------------------------------------------------

def _data(u: dict, integers: bool = False):
    rng = np.random.default_rng(u["id"])
    if integers:                                         # bytes, and ties at the k-th distance
        xb = rng.integers(0, 256, (u["n"], u["d"])).astype(np.float32)
        xq = (rng.standard_normal((u["nq"], u["d"])) * 60 + 128).astype(np.float32)
    else:
        xb = rng.standard_normal((u["n"], u["d"]), dtype=np.float32)
        xq = rng.standard_normal((u["nq"], u["d"]), dtype=np.float32)
    return xb, xq


def _same_results(exact, xq, got, want, n: int, k: int) -> tuple[bool, str]:
    """Valid, unique ids, and the same sorted true scores as the CPU's results (-1 past the collection's size)."""
    kk = min(k, n)
    if got.shape != want.shape:
        return False, f"shape {got.shape} against {want.shape}"
    head = got[:, :kk]
    if not ((head >= 0) & (head < n)).all() or (kk < k and not (got[:, kk:] == -1).all()):
        return False, "ids out of range"
    if not all(len(set(r)) == kk for r in head):
        return False, "repeated ids"
    gs, ws = np.sort(exact._scores(xq, head), axis=1), np.sort(exact._scores(xq, want[:, :kk]), axis=1)
    if not np.allclose(gs, ws, rtol=RTOL, atol=ATOL):
        worst = float(np.max(np.abs(gs - ws)))
        return False, f"scores differ from the CPU's (largest gap {worst:.3g})"
    same = float(np.mean(got == want))
    return True, f"same scores as the CPU's; {same:.1%} of ids in the same slots"


def _recall(found, truth) -> float:
    return float(np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, truth, strict=True)]))


def _check_nvidia(u: dict, device: str) -> tuple[bool, str]:
    import siann

    import torch
    if u["kind"] == "exact":
        xb, xq = _data(u)
        index = siann.Index(xb, u["metric"], backend="torch")
        gpu, cpu = index.search(xq, u["k"], device="gpu"), index.search(xq, u["k"], device="cpu")
        return _same_results(index, xq, gpu.indices, cpu.indices, u["n"], u["k"])
    if u["kind"] == "dense":
        from siann.triton_kernels import copy, dense_knn
        xb, xq = _data(u)
        index = siann.Index(xb, u["metric"])
        c = copy(xb, u["metric"], device)
        got = dense_knn(c["x"], None, torch.from_numpy(xq).to(device), u["k"], u["metric"]).cpu().numpy()
        return _same_results(index, xq, got.astype(np.int64), index.search(xq, u["k"]).indices, u["n"], u["k"])
    if u["kind"] == "ivf":
        from siann._ivf import IVF
        from siann.ivf_triton import CudaIVF
        xb, xq = _data(u, integers=u["storage"] == "uint8")
        ivf = IVF(xb, u["metric"], max(4, int(math.sqrt(u["n"]))), "uint8" if u["storage"] == "uint8" else "float",
                  "cpu", gpu=None)
        g = CudaIVF(xb, ivf.built, u["metric"], u["storage"], device=device)
        exact, notes = siann.Index(xb, u["metric"]), []
        if u["storage"] == "float16":                        # exact over the rounded vectors, every list probed
            for k in (10, 64):
                ok, why = _rounded_exact(xb, xq, g.search(xq, k, ivf.nlist), k, u["metric"])
                if not ok:
                    return False, f"k {k}: {why}"
            notes.append("every list probed: NumPy's exact search over the rounded vectors")
        for k, nprobe in ((10, 8), (64, 32)):
            got, want = g.search(xq, k, nprobe), ivf.search(xq, k, nprobe, "cpu-query")
            if u["storage"] == "float16":                    # rounded lists: compared by recall, not scores
                truth = exact.search(xq, k).indices
                rg, rc = _recall(got, truth), _recall(want, truth)
                if not (((got >= 0) & (got < u["n"])).all() and all(len(set(r)) == k for r in got)):
                    return False, f"k {k}: ids out of range or repeated"
                if rg < rc - 0.01:
                    return False, f"k {k} nprobe {nprobe}: recall {rg:.4f} on the GPU, {rc:.4f} on the CPU"
                notes.append(f"k {k}: recall {rg:.4f} (CPU {rc:.4f})")
            else:
                ok, why = _same_results(exact, xq, got, want, u["n"], k)
                if not ok:
                    return False, f"k {k} nprobe {nprobe}: {why}"
                notes.append(f"k {k}: {why}")
        return True, "; ".join(notes)
    if u["kind"] == "graph":
        from siann import triton_graph as tg
        from siann._cpu import graph_candidates
        from siann._graph_build import build_links
        xb, xq = _data(u)
        cuda = device == "cuda"
        links, _ = build_links(xb, u["metric"], 64, device="gpu" if cuda else "cpu", gpu="torch" if cuda else None)
        truth = siann.Index(xb, u["metric"]).search(xq, 10).indices
        x, lk, notes = torch.from_numpy(xb).to(device), torch.from_numpy(np.array(links)).to(device), []
        for width in (16, 64, 200):
            found = tg.search(x, lk, tg.entries(len(xb), width, device), xq, 10, width, u["metric"])
            cpu = np.asarray(graph_candidates(xb, np.ascontiguousarray(links, dtype=np.int64), u["metric"], xq, 10,
                                              width))[:, :10]
            if not (((found >= 0) & (found < u["n"])).all() and all(len(set(r)) == 10 for r in found)):
                return False, f"width {width}: ids out of range or repeated"
            rg, rc = _recall(found, truth), _recall(cpu, truth)
            if width >= COMPARABLE and rc - rg > TOLERANCE:
                return False, f"width {width}: recall {rg:.4f} on the GPU, {rc:.4f} on the CPU"
            notes.append(f"width {width}: {rg:.3f} (CPU {rc:.3f})")
        if cuda and _cupy():
            ok, why = _cuda_graph_exact(u, xb, xq, links, device)
            if not ok:
                return False, f"CUDA kernel: {why}"
            notes.append(f"CUDA kernel: {why}")
        return True, "; ".join(notes)
    if u["kind"] == "graph-index":
        xb, xq = _data(u)
        rng = np.random.default_rng(10_000 + u["id"])
        calib = rng.standard_normal((max(NQ, 50), u["d"]), dtype=np.float32)
        index = siann.Index(xb, u["metric"], kind="graph", backend="torch", recall=GRAPH_TARGET,
                            calibration_queries=calib)
        gpu, cpu = index.search(xq, 10, device="gpu").indices, index.search(xq, 10, device="cpu").indices
        truth = siann.Index(xb, u["metric"]).search(xq, 10).indices
        rg, rc = _recall(gpu, truth), _recall(cpu, truth)
        # the index's promise on held-out queries (its own starts differ from the CPU's: no result-by-result match)
        ok = bool(((gpu >= 0) & (gpu < u["n"])).all()) and rg >= GRAPH_TARGET - GRAPH_MARGIN
        return ok, f"recall {rg:.3f} on the GPU, {rc:.3f} on the CPU (target {GRAPH_TARGET}, margin {GRAPH_MARGIN})"
    raise ValueError(u["kind"])


def _cupy() -> bool:
    """Whether siann's CUDA graph kernel can run here (CuPy, and with it NVRTC)."""
    from siann import _graph
    return _graph._cupy()


def _cuda_graph_exact(u: dict, xb, xq, links, device: str) -> tuple[bool, str]:
    """siann's CUDA graph kernel against siann._reference, as the Apple backend holds the Metal kernel (the same design):
    from the same starting nodes over float16 rows, the rows padded as siann's NVIDIA copy is
    (triton_graph.device_rows, so the kernel's row stride is exercised), the same vectors found (up to float16 ties) and
    the same expansions, query for query."""
    from siann import _reference as reference
    from siann import cuda_graph, triton_graph

    import torch
    rows = xb.astype(np.float16)
    x_dev = triton_graph.device_rows(torch.from_numpy(rows).to(device))
    lk = torch.from_numpy(np.ascontiguousarray(links, dtype=np.int32)).to(device)
    links64 = np.ascontiguousarray(links, dtype=np.int64)
    dist16 = _np_all(xq, rows.astype(np.float32), u["metric"])
    notes = []
    for width in (16, 64, 200):
        if not cuda_graph.fits(width, xb.shape[1]):
            notes.append(f"width {width}: wide (the Triton kernel's)")
            continue
        e = triton_graph.entries(len(xb), width, device)
        found, work = cuda_graph.search(x_dev, lk, e, xq, 10, width, u["metric"], work=True)
        if not (((found >= 0) & (found < u["n"])).all() and all(len(set(r)) == 10 for r in found)):
            return False, f"width {width}: ids out of range or repeated"
        starts = e.cpu().numpy()
        starts = starts[starts >= 0].astype(np.int64)
        ref = reference.graph(xb, links64, xq, 10, width, u["metric"], starts=starts, rows="float16")
        same = np.array([set(a) == set(b) for a, b in zip(found, ref["ids"], strict=True)])
        tied = np.all(np.isclose(_of(dist16, found), _of(dist16, ref["ids"]), rtol=GPU_TIE, atol=1e-6), axis=1)
        if not (same | tied).all():
            return False, f"width {width}: not the reference's vectors (query {int(np.flatnonzero(~(same | tied))[0])})"
        if not (work[:, 0] == ref["hops"]).all():
            bad = int(np.flatnonzero(work[:, 0] != ref["hops"])[0])
            return False, f"width {width}: {int(work[bad, 0])} expansions, the reference {int(ref['hops'][bad])} (query {bad})"
        notes.append(f"width {width}: the reference's vectors and expansions"
                     + (f" ({int((~same).sum())} up to float16 ties)" if (~same).any() else ""))
    return True, "; ".join(notes)


class Backend:
    """What a backend gives the script: its device, the kernels whose launches are counted (every one must run for the
    merge to pass), which units it supports, and the check of one unit against the reference."""
    name = ""
    kernels: ClassVar[dict[str, str]] = {}   # kernel name -> the file it lives in
    smoke_skips: tuple[str, ...] = ()       # kinds the smoke selection leaves out for this backend

    def device(self) -> str:
        raise NotImplementedError

    def count(self, hits: set) -> None:
        """Wraps the backend's kernels so that each launch adds its name to ``hits``."""

    def supports(self, u: dict) -> bool:
        return True

    def check(self, u: dict, device: str) -> tuple[bool, str]:
        raise NotImplementedError

    def fatal(self, why: str) -> bool:
        """Whether a failure leaves the process unusable (the parent restarts it for the rest)."""
        return False

    def required(self) -> tuple[dict[str, str], list[str]]:
        """The kernels this build must run (a merge fails where one never ran), and lines naming any left out."""
        return dict(self.kernels), []

    def preflight(self) -> None:
        """Refuses a run that cannot check what it is asked to (before any unit runs)."""


class Nvidia(Backend):
    """siann's Triton kernels (through PyTorch, on CUDA, or on PyTorch's CPU device under Triton's interpreter)
    against siann's CPU search."""
    name = "nvidia"
    smoke_skips = ("graph-index",)          # its calibration takes minutes through the interpreter
    kernels: ClassVar[dict[str, str]] = {"_merge_topk": "triton_kernels.py", "_select_topk": "triton_kernels.py",
                                         "_scan": "ivf_triton.py", "_beam": "triton_graph.py"}

    def device(self) -> str:
        from siann import _backends
        return _backends.get("torch").device()

    def count(self, hits: set) -> None:
        from siann import cuda_graph, ivf_triton, triton_graph, triton_kernels
        for module, name in ((triton_kernels, "_merge_topk"), (triton_kernels, "_select_topk"),
                             (ivf_triton, "_scan"), (triton_graph, "_beam")):
            setattr(module, name, _Counted(name, getattr(module, name), hits))
        _counted_function(cuda_graph, "search", "cuda graph", hits)

    def required(self) -> tuple[dict[str, str], list[str]]:
        """The Triton kernels everywhere; siann's CUDA graph kernel too where it can run (an NVIDIA GPU with CuPy)."""
        kernels = dict(self.kernels)
        if self.device() == "cuda" and _cupy():
            kernels["cuda graph"] = "cuda_graph.py"
            return kernels, []
        return kernels, ["siann's CUDA graph kernel not run: it needs an NVIDIA GPU and CuPy (a gap here, not on Kaggle)"]

    def check(self, u: dict, device: str) -> tuple[bool, str]:
        return _check_nvidia(u, device)

    def fatal(self, why: str) -> bool:
        return "CUDA" in why                                    # the context is likely broken


# --- the CPU against NumPy in float64 (an independent reference) ---------------------------------------------------

# NumPy's answer is ordinary NumPy (matmul, through whatever BLAS it links), what siann stands in for. BLAS libraries
# have real faults (OpenBLAS's AVX-512 kernels in its Windows builds overran a buffer: wrong products, then crashes,
# OpenBLAS #6232 and #6236), so a failure where products are summed is cross-checked without any BLAS before siann is
# blamed (user, 2026-12-31).
CROSS_CHECKED = ("l2", "ip", "cosine")
CROSS_CHECK = ("A failure where products are summed (L2, inner product, cosine): before blaming siann, recompute "
               "NumPy's answer without a BLAS, siann._reference.distances_einsum (NumPy's own loops), and see "
               "which side it agrees with; BLAS libraries have had faults (OpenBLAS #6232, #6236).")


def _np_distances(xq: np.ndarray, xb: np.ndarray, metric: str) -> np.ndarray:
    """Distances in float64, smaller nearer: squared L2, L1, L-infinity, the negated inner product, and for cosine
    the negated cosine."""
    q, b = xq.astype(np.float64), xb.astype(np.float64)
    if metric == "cosine":
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
    if metric in ("ip", "cosine"):
        return -(q @ b.T)
    if metric == "l2":
        return (q * q).sum(1)[:, None] - 2 * (q @ b.T) + (b * b).sum(1)[None, :]
    out = np.empty((len(q), len(b)))
    for i, row in enumerate(q):                                   # L1 and L-infinity, a query at a time
        diff = np.abs(b - row)
        out[i] = diff.sum(1) if metric == "l1" else diff.max(1)
    return out


def _np_all(xq, xb, metric) -> np.ndarray:
    """Every query's float64 distance to every vector (computed once per unit)."""
    return np.concatenate([_np_distances(xq[s:s + 16], xb, metric) for s in range(0, len(xq), 16)])


def _np_topk(dist: np.ndarray, k: int) -> np.ndarray:
    """The k smallest distances per query, sorted (NumPy's exact search)."""
    kk = min(k, dist.shape[1])
    return np.sort(np.partition(dist, kk - 1, axis=1)[:, :kk], axis=1)


def _of(dist: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The distances of the ids found, sorted per query."""
    return np.sort(np.take_along_axis(dist, np.maximum(ids, 0), axis=1), axis=1)


def _close(a, b) -> bool:
    return bool(np.allclose(a, b, rtol=RTOL, atol=ATOL * max(1.0, float(np.abs(b).max()))))


def _np_same(dist: np.ndarray, got: np.ndarray, k: int) -> tuple[bool, str]:
    """Valid, unique ids whose float64 distances, sorted, are NumPy's k smallest (ties may pick other ids)."""
    n, kk = dist.shape[1], min(k, dist.shape[1])
    head = got[:, :kk]
    if not ((head >= 0) & (head < n)).all() or (kk < k and not (got[:, kk:] == -1).all()):
        return False, "ids out of range"
    if not all(len(set(r)) == kk for r in head):
        return False, "repeated ids"
    mine, truth = _of(dist, head), _np_topk(dist, k)
    if not _close(mine, truth):
        return False, f"distances differ from NumPy's (largest gap {float(np.max(np.abs(mine - truth))):.3g})"
    return True, "NumPy's k nearest"


class Cpu(Backend):
    """siann's CPU search (its Rust kernels, and the BLAS it links) against NumPy: exact search against float64 distances,
    the IVF and the graph against siann._reference (siann's methods in NumPy), row for row. The kernels counted are
    its paths: exact search through siann's own kernel and through BLAS, the IVF's four CPU paths, the Rust graph
    search, and a calibrated graph index's search; the GPU's own (the dense selection kernel, float16 lists) are
    gaps."""
    name = "cpu"
    kernels: ClassVar[dict[str, str]] = {"exact": "the Rust kernel", "exact-blas": "the BLAS siann links",
                                         "cpu-split": "the IVF", "cpu-query": "the IVF",
                                         "cpu-query-blas": "the IVF", "cpu-list": "the IVF",
                                         "graph": "the Rust graph search", "cpu-graph": "a graph index"}

    BLAS_PATHS = ("exact-blas", "cpu-query-blas")

    def __init__(self):
        self.hits: set = set()

    @staticmethod
    def blas() -> bool:
        """Whether this build of siann calls a BLAS: the release's wheels and the Mac's builds do; a plain build on
        Linux or Windows (without the openblas feature) does not, and then its BLAS paths run siann's own kernels."""
        from siann._cpu import blas_available
        return bool(blas_available())

    def required(self) -> tuple[dict[str, str], list[str]]:
        if self.blas():
            return dict(self.kernels), []
        return ({k: v for k, v in self.kernels.items() if k not in self.BLAS_PATHS},
                [f"no BLAS in this build: {', '.join(self.BLAS_PATHS)} not checked (siann's own kernels ran there)"])

    def preflight(self) -> None:
        if os.environ.get("SIANN_EXPECT_BLAS") == "1" and not self.blas():
            raise SystemExit("SIANN_EXPECT_BLAS=1, but this build of siann calls no BLAS (built without the openblas "
                             "feature?): its BLAS paths cannot be checked")

    def device(self) -> str:
        return "cpu"

    def count(self, hits: set) -> None:
        self.hits = hits

    def supports(self, u: dict) -> bool:
        return u["kind"] != "dense" and u.get("storage") != "float16"

    def check(self, u: dict, device: str) -> tuple[bool, str]:
        import siann
        if u["kind"] == "exact":
            xb, xq = _data(u)
            index = siann.Index(xb, u["metric"], device="cpu")
            dist, notes = _np_all(xq, xb, u["metric"]), []
            cuts = (("exact", 1 << 40), ("exact-blas", 1)) if u["metric"] in ("l2", "ip", "cosine") and self.blas() \
                else (("exact", None),)
            for name, cut in cuts:
                if cut is not None:
                    index._core().set_cpu_choices(None, cut)
                ok, why = _np_same(dist, index.search(xq, u["k"], path="cpu-exact").indices, u["k"])
                self.hits.add(name)
                if not ok:
                    return False, f"{name}: {why}"
                notes.append(f"{name}: {why}")
            return True, "; ".join(notes)
        if u["kind"] == "ivf":
            from siann import _reference as reference
            from siann._ivf import IVF
            xb, xq = _data(u, integers=u["storage"] == "uint8")
            nlist = max(4, int(math.sqrt(u["n"])))
            ivf = IVF(xb, u["metric"], nlist, "uint8" if u["storage"] == "uint8" else "float", "cpu", gpu=None)
            paths, notes = ("cpu-split", "cpu-query", "cpu-query-blas", "cpu-list"), []
            if u["metric"] not in ("l2", "ip") or not self.blas():
                paths = tuple(p for p in paths if p != "cpu-query-blas")       # BLAS's coarse step: L2 and IP
            dist = _np_all(xq, xb, u["metric"])
            for k in (10, 64):
                ties = 0
                for path in paths:                                  # every list probed: exact
                    ok, why = _np_same(dist, ivf.search(xq, k, nlist, path), k)
                    self.hits.add(path)
                    if not ok:
                        return False, f"k {k}, {path}, every list: {why}"
                for nprobe in (8, 32):                              # some lists: the reference's, row for row
                    want = reference.ivf(xb, ivf.built.centroids, ivf.built.assign, xq, k, nprobe, u["metric"])
                    for p in paths:
                        found = ivf.search(xq, k, nprobe, p)
                        exact_rows = np.array([np.array_equal(a, b) for a, b in zip(found, want)])
                        # a query that differs only among rows tied at float32's precision (siann's dot products and
                        # NumPy's sums round differently: same rows, an adjacent pair swapped, 1e-8 apart) passes
                        tied = np.all(np.isclose(_of(dist, found), _of(dist, want), rtol=FLOAT32_TIE, atol=0), axis=1)
                        if not (exact_rows | tied).all():
                            bad = int(np.flatnonzero(~(exact_rows | tied))[0])
                            return False, f"k {k}, nprobe {nprobe}: {p} differs from the reference on query {bad}"
                        ties += int((~exact_rows).sum())
                self.hits.update(paths)
                notes.append(f"k {k}: every list as NumPy; {len(paths)} paths as the reference at nprobe 8, 32"
                             + (f" ({ties} queries up to float32 ties)" if ties else ""))
            return True, "; ".join(notes)
        if u["kind"] == "graph":
            from siann import _reference as reference
            from siann._cpu import GRAPH_ENTRIES, graph_candidates
            from siann._graph_build import build_links
            xb, xq = _data(u)
            links, _ = build_links(xb, u["metric"], 64, device="cpu", gpu=None)
            links = np.ascontiguousarray(links, dtype=np.int64)
            starts = reference.entries(xb, GRAPH_ENTRIES)       # graph_candidates starts from the default count
            notes = []
            for width in (16, 64, 200):
                found = np.asarray(graph_candidates(xb, links, u["metric"], xq, 10, width))[:, :10]
                self.hits.add("graph")
                want = reference.graph(xb, links, xq, 10, width, u["metric"], starts=starts)["ids"]
                same = float(np.mean([np.array_equal(a, b) for a, b in zip(found, want)]))
                if same < EXACT_SHARE:
                    return False, f"width {width}: the reference's rows on {same:.0%} of queries"
                notes.append(f"width {width}: the reference's rows on {same:.0%}")
            return True, "; ".join(notes)
        if u["kind"] == "graph-index":
            xb, xq = _data(u)
            rng = np.random.default_rng(10_000 + u["id"])
            calib = rng.standard_normal((max(NQ, 50), u["d"]), dtype=np.float32)
            index = siann.Index(xb, u["metric"], kind="graph", device="cpu", recall=GRAPH_TARGET,
                                calibration_queries=calib)
            found = index.search(xq, 10, path="cpu-graph").indices
            self.hits.add("cpu-graph")
            dist = _np_all(xq, xb, u["metric"])
            tenth = _np_topk(dist, 10)[:, -1:]
            near = _of(dist, found) <= tenth + 1e-6 * np.abs(tenth) + 1e-9          # as near as the true 10th
            rec = float(np.mean(near & (found >= 0)))
            if not (bool(((found >= 0) & (found < u["n"])).all()) and rec >= GRAPH_TARGET - GRAPH_MARGIN):
                return False, f"recall {rec:.3f} (target {GRAPH_TARGET}, margin {GRAPH_MARGIN})"
            from siann import _reference as reference
            g = index._ivf.graph                                 # the search as calibrated, its kept rule too
            st = index.graph_stats(xq, 10)
            want = reference.graph(xb, g.links(), xq, 10, st.ef, u["metric"],
                                   starts=reference.entries(reference.prepared(xb, u["metric"]), g.entries),
                                   layers=g.layers, factor=g.distance_rule, rank_rule=g.rank_rule, rows=g.cpu_rows)
            same = float(np.mean([np.array_equal(a, b) for a, b in zip(st.indices, want["ids"])]))
            work = float(np.mean((st.distances == want["distances"]) & (st.hops == want["hops"])))
            rule = index.stop["rule"]
            ok = same >= EXACT_SHARE and work >= EXACT_SHARE
            return ok, (f"recall {rec:.3f} (target {GRAPH_TARGET}); rule {rule}: the reference's rows on {same:.0%}, "
                        f"its work on {work:.0%}")
        raise ValueError(u["kind"])


# --- Apple's GPU against siann's CPU search ---------------------------------------------------------------------

def _counted_function(module, name: str, label: str, hits: set) -> None:
    """Replaces ``module.name`` by a wrapper that adds ``label`` to ``hits`` on each call (siann imports these at the
    call, so the wrapper is what runs)."""
    real = getattr(module, name)

    def counted(*a, **kw):
        hits.add(label)
        return real(*a, **kw)
    setattr(module, name, counted)


def _graph_gap(found, ref, truth, width) -> tuple[bool, float, float, float]:
    """Whether a graph search's recall is within the reference's from width COMPARABLE: allowed the larger of the
    tolerance and three standard errors of the paired per-query difference (the two start from other nodes)."""
    per = np.array([[len(set(a) & set(t)) / len(t) for a, t in zip(f, truth)] for f in (found, ref)])
    got, want = per.mean(axis=1)
    allowed = max(TOLERANCE, 3 * float(np.std(per[1] - per[0], ddof=1)) / math.sqrt(len(truth)))
    return width < COMPARABLE or want - got <= allowed, float(got), float(want), allowed


GPU_TIE = 1e-5          # relative: a GPU's float32 sums over float16 rows and NumPy's float64 ones break such ties apart


def _rounded_exact(xb, xq, got, k: int, metric: str) -> tuple[bool, str]:
    """A GPU IVF over float16 lists, every list probed, against NumPy's exact search over the float16-rounded vectors
    (as check_kernels.py holds Metal's): the same k nearest by their float64 distances to the rounded vectors, rows
    tied within GPU_TIE allowed to swap."""
    dist = _np_all(xq, xb.astype(np.float16).astype(np.float32), metric)
    n, kk = dist.shape[1], min(k, dist.shape[1])
    head = got[:, :kk]
    if not ((head >= 0) & (head < n)).all() or not all(len(set(r)) == kk for r in head):
        return False, "ids out of range or repeated"
    mine, truth = _of(dist, head), _np_topk(dist, k)
    if not np.allclose(mine, truth, rtol=GPU_TIE, atol=GPU_TIE * max(1.0, float(np.abs(truth).max()))):
        bad = int(np.flatnonzero(~np.isclose(mine, truth, rtol=GPU_TIE).all(axis=1))[0])
        return False, f"every list probed: not NumPy's exact search over the rounded vectors (query {bad})"
    return True, "every list probed: NumPy's exact search over the rounded vectors"


class Apple(Backend):
    """siann's Metal kernels on Apple's GPU, through each framework installed (MLX, and PyTorch's MPS backend), against
    siann's CPU search: exact search, the IVF's two GPU scans (query-major and list-major), the graph search, and a
    calibrated graph index searched on the GPU. Counted at siann's entry points for each (``exact_mlx.mlx_knn``,
    ``torch_kernels.torch_knn``, the GPU IVFs' scans, ``graph_metal``'s searches). The dense selection kernel is
    NVIDIA's: a gap. Lists other than bytes are float16 on the GPU, so the IVF is compared by recall there."""
    name = "apple"
    kernels: ClassVar[dict[str, str]] = {
        "mlx exact": "exact_mlx.py", "mlx ivf query": "ivf_mlx.py", "mlx ivf list": "ivf_mlx.py",
        "mlx graph": "graph_metal.py", "mps exact": "torch_kernels.py", "mps ivf query": "ivf_torch.py",
        "mps ivf list": "ivf_torch.py", "mps graph": "graph_metal.py"}

    def __init__(self):
        self.hits: set = set()

    def device(self) -> str:
        return "mps"

    def frameworks(self) -> list[str]:
        from siann import _backends
        return [b for b in ("mlx", "torch") if _backends.get(b).available()
                and (b == "mlx" or _backends.get(b).device() == "mps")]

    def count(self, hits: set) -> None:
        from siann import exact_mlx, graph_metal, ivf_mlx, ivf_torch, torch_kernels
        self.hits = hits
        _counted_function(exact_mlx, "mlx_knn", "mlx exact", hits)
        _counted_function(torch_kernels, "torch_knn", "mps exact", hits)
        _counted_function(graph_metal, "mlx_search", "mlx graph", hits)
        _counted_function(graph_metal, "torch_search", "mps graph", hits)
        for cls, fw in ((ivf_mlx.GpuIVF, "mlx"), (ivf_torch.TorchIVF, "mps")):
            for method, what in (("search", "query"), ("search_list_major", "list")):
                real = getattr(cls, method)

                def counted(self_, *a, _real=real, _label=f"{fw} ivf {what}", **kw):
                    hits.add(_label)
                    return _real(self_, *a, **kw)
                setattr(cls, method, counted)

    def supports(self, u: dict) -> bool:
        return u["kind"] != "dense"

    def check(self, u: dict, device: str) -> tuple[bool, str]:
        import siann
        frameworks = self.frameworks()
        if not frameworks:
            return False, "no Apple GPU framework found (MLX, or PyTorch with MPS)"
        notes = []
        for fw in frameworks:
            ok, why = self._check(siann, u, fw)
            if not ok:
                return False, f"{fw}: {why}"
            notes.append(f"{fw}: {why}")
        return True, "; ".join(notes)

    def _check(self, siann, u: dict, fw: str) -> tuple[bool, str]:
        if u["kind"] == "exact":
            xb, xq = _data(u)
            index = siann.Index(xb, u["metric"], backend=fw)
            gpu, cpu = index.search(xq, u["k"], device="gpu"), index.search(xq, u["k"], device="cpu")
            return _same_results(index, xq, gpu.indices, cpu.indices, u["n"], u["k"])
        if u["kind"] == "ivf":
            from siann._ivf import IVF
            xb, xq = _data(u, integers=u["storage"] == "uint8")
            ivf = IVF(xb, u["metric"], max(4, int(math.sqrt(u["n"]))), "uint8" if u["storage"] == "uint8" else "float",
                      "cpu", gpu=fw)
            exact, notes = siann.Index(xb, u["metric"]), []
            if u["storage"] != "uint8":                      # float16 lists on the GPU: exact over the rounded vectors
                for k in (10, 64):
                    for path in ("gpu-query", "gpu-list"):
                        ok, why = _rounded_exact(xb, xq, ivf.search(xq, k, ivf.nlist, path), k, u["metric"])
                        if not ok:
                            return False, f"{path} k {k}: {why}"
                notes.append("every list probed: NumPy's exact search over the rounded vectors, both scans")
            for k, nprobe in ((10, 8), (64, 32)):
                want = ivf.search(xq, k, nprobe, "cpu-query")
                for path in ("gpu-query", "gpu-list"):
                    got = ivf.search(xq, k, nprobe, path)
                    if u["storage"] == "uint8":
                        ok, why = _same_results(exact, xq, got, want, u["n"], k)
                        if not ok:
                            return False, f"{path} k {k} nprobe {nprobe}: {why}"
                        continue
                    truth = exact.search(xq, k).indices          # float16 lists on the GPU: by recall
                    rg, rc = _recall(got, truth), _recall(want, truth)
                    if not (((got >= 0) & (got < u["n"])).all() and all(len(set(r)) == k for r in got)):
                        return False, f"{path} k {k}: ids out of range or repeated"
                    if rg < rc - 0.01:
                        return False, f"{path} k {k} nprobe {nprobe}: recall {rg:.4f} on the GPU, {rc:.4f} on the CPU"
                notes.append(f"k {k}: both scans as the CPU's")
            return True, "; ".join(notes)
        if u["kind"] == "graph":
            from siann import graph_metal
            from siann._backends import to_torch
            from siann._graph_build import build_links
            xb, xq = _data(u)
            links, _ = build_links(xb, u["metric"], 64, device="cpu", gpu=None)
            links64 = np.ascontiguousarray(links, dtype=np.int64)
            rows, lk = xb.astype(np.float16), np.ascontiguousarray(links, dtype=np.int32)   # as siann's GPU copy
            if fw == "mlx":
                import mlx.core as mx
                x_dev, links_dev = mx.array(rows), mx.array(lk)
            else:
                x_dev, links_dev = to_torch(rows, "mps"), to_torch(lk, "mps")
            from siann import _reference as reference
            dist16 = _np_all(xq, rows.astype(np.float32), u["metric"])          # the distances the search ranks by
            notes = []
            for width in (16, 64, 200):
                e = graph_metal.entries(len(xb), width)
                if fw == "mlx":
                    import mlx.core as mx
                    found, work = graph_metal.mlx_search(x_dev, links_dev, mx.array(e), xq, 10, width, u["metric"],
                                                         work=True)
                else:
                    found, work = graph_metal.torch_search(x_dev, links_dev, to_torch(e, "mps"), xq, 10, width,
                                                           u["metric"], "float16", work=True)
                if not (((found >= 0) & (found < u["n"])).all() and all(len(set(r)) == 10 for r in found)):
                    return False, f"width {width}: ids out of range or repeated"
                # the reference, from Metal's starting nodes over its float16 rows: the same vectors found and the same
                # expansions, query for query (Metal orders its results by float16 distance, and recomputes some
                # distances once its bounded table of computed vectors clears: its distance count is its own)
                starts = np.asarray(e)[np.asarray(e) >= 0].astype(np.int64)
                ref = reference.graph(xb, links64, xq, 10, width, u["metric"], starts=starts, rows="float16")
                same = np.array([set(a) == set(b) for a, b in zip(found, ref["ids"])])
                tied = np.all(np.isclose(_of(dist16, found), _of(dist16, ref["ids"]), rtol=GPU_TIE, atol=1e-6), axis=1)
                if not (same | tied).all():
                    bad = int(np.flatnonzero(~(same | tied))[0])
                    return False, f"width {width}: not the reference's vectors (query {bad})"
                if not (work[:, 0] == ref["hops"]).all():
                    bad = int(np.flatnonzero(work[:, 0] != ref["hops"])[0])
                    return False, (f"width {width}: {int(work[bad, 0])} expansions, the reference "
                                   f"{int(ref['hops'][bad])} (query {bad})")
                notes.append(f"width {width}: the reference's vectors and expansions"
                             + (f" ({int((~same).sum())} up to float16 ties)" if (~same).any() else ""))
            return True, "; ".join(notes)
        if u["kind"] == "graph-index":
            xb, xq = _data(u)
            rng = np.random.default_rng(10_000 + u["id"])
            calib = rng.standard_normal((max(NQ, 50), u["d"]), dtype=np.float32)
            index = siann.Index(xb, u["metric"], kind="graph", backend=fw, recall=GRAPH_TARGET,
                                calibration_queries=calib)
            gpu = index.search(xq, 10, device="gpu").indices
            truth = siann.Index(xb, u["metric"]).search(xq, 10).indices
            rg = _recall(gpu, truth)
            ok = bool(((gpu >= 0) & (gpu < u["n"])).all()) and rg >= GRAPH_TARGET - GRAPH_MARGIN
            return ok, f"recall {rg:.3f} on the GPU (target {GRAPH_TARGET}, margin {GRAPH_MARGIN})"
        raise ValueError(u["kind"])


BACKENDS = {b.name: b for b in (Nvidia(), Cpu(), Apple())}


class _Counted:
    """A Triton kernel whose launches are counted (``kernel[grid](...)``), otherwise itself."""

    def __init__(self, name, kernel, hits):
        self.name, self.kernel, self.hits = name, kernel, hits

    def __getitem__(self, grid):
        self.hits.add(self.name)
        return self.kernel[grid]

    def __getattr__(self, attr):
        return getattr(self.kernel, attr)


def child(share: str, backend: str) -> None:
    """Runs the share's units not yet done, appending each start and result to the share's progress file."""
    b = BACKENDS[backend]
    device = b.device()
    hits: set = set()
    b.count(hits)
    progress = _progress(share, backend)
    done = {r["id"] for r in _read(progress) if "pass" in r}
    for u in mine(units(backend), share):
        if u["id"] in done:
            continue
        if not b.supports(u):                                   # a gap, reported as such
            r = {**u, "pass": None, "why": f"not supported by {backend}", "seconds": 0.0, "kernels": []}
            _append(progress, r)
            print(f"{stamp()} {describe(u)}: unsupported", flush=True)
            continue
        _append(progress, {"start": u["id"], "at": time.time()})
        hits.clear()
        t = time.time()
        # a unit near its limit prints every thread's stack, so that a hang shows where it is stuck before it is killed
        faulthandler.dump_traceback_later(max(10, LIMIT - 20), exit=False)
        try:
            ok, why = b.check(u, device)
        except Exception as e:                                  # noqa: BLE001 - every unit reports, whatever it raised
            ok, why = False, f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
        finally:
            faulthandler.cancel_dump_traceback_later()
        r = {**u, "pass": ok, "why": why, "seconds": round(time.time() - t, 1), "kernels": sorted(hits)}
        _append(progress, r)
        print(f"{stamp()} {describe(u)}: {'pass' if ok else 'FAIL'} ({r['seconds']} s; "
              f"{', '.join(r['kernels']) or 'no kernel counted'}): {why}", flush=True)
        if not ok and b.fatal(why):
            sys.exit(3)                                         # the process is likely broken: the parent restarts


# --- the share's parent (no CUDA of its own) ---------------------------------------------------------------------

def _key(backend: str) -> str:
    """The name of a backend's results (shares.py's key)."""
    return f"coverage-{backend}"


def _progress(share: str, backend: str) -> Path:
    i, n = parse(share)
    WORK.mkdir(exist_ok=True)
    return WORK / f"{_key(backend)}.{i}-of-{n}.progress.jsonl"


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.exists() else []


def _append(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def fingerprint() -> str:
    """The siann installed, by the contents of its package's files (its Python and its compiled extension), read
    without importing it (the parent starts no GPU context): a progress file from another siann is not resumed."""
    import hashlib
    import importlib.util
    spec = importlib.util.find_spec("siann")
    root = Path(spec.origin).parent
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".py", ".so", ".pyd")):
        h.update(f.relative_to(root).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _resume(progress: Path, key: dict) -> int:
    """Keeps a share's progress file only where it was written for the same ``key`` (siann's fingerprint, the scale,
    the selection), so that a share stopped midway resumes but a run on other code starts over; returns the units
    already done."""
    records = _read(progress)
    if records and records[0].get("run") != key:
        progress.unlink()
        records = []
    if not records:
        _append(progress, {"run": key})
    return sum("pass" in r for r in records)


def run(share: str, backend: str) -> None:
    if backend == "cpu":
        BACKENDS[backend].preflight()          # the CPU backend's parent may import siann: it starts no GPU context
    mine_ = mine(units(backend), share)
    print(f"{stamp()} {backend}, share {share}: {len(mine_)} units, scale {SCALE}, {LIMIT} s a unit at most",
          flush=True)
    progress, restarts = _progress(share, backend), 0
    done = _resume(progress, {"siann": fingerprint(), "scale": SCALE, "only": ONLY})
    print(f"{stamp()} " + ("resuming: {done} units already done" if done else "starting").format(done=done),
          flush=True)
    while True:
        p = subprocess.Popen([*CHILD, "-u", __file__, "child", "--share", share, "--backend", backend])
        while p.poll() is None:
            time.sleep(1)
            records = _read(progress)
            last = records[-1] if records else None
            if last and "start" in last and time.time() - last["at"] > LIMIT:
                p.kill()
                p.wait()
                break
        records = _read(progress)
        if p.returncode == 0:
            break
        last = records[-1] if records else None
        if last and "start" in last:                         # it died or hung inside a unit: that unit fails
            u = next(x for x in mine_ if x["id"] == last["start"])
            hung = time.time() - last["at"] > LIMIT
            why = f"no result within {LIMIT} s (a hang)" if hung else f"the process died (exit code {p.returncode})"
            _append(progress, {**u, "pass": False, "why": why, "seconds": round(time.time() - last["at"], 1),
                               "kernels": []})
            print(f"{stamp()} {describe(u)}: FAIL: {why}; restarting for the rest", flush=True)
        elif p.returncode != 3:                              # not inside a unit, nor a fatal fault: retrying won't help
            raise SystemExit(f"share {share}: the child failed outside any unit (exit code {p.returncode})")
        restarts += 1
        if restarts > len(mine_):
            raise SystemExit(f"share {share}: the child keeps failing outside any unit")
    results = [r for r in _read(progress) if "pass" in r]
    save(_key(backend), share, results)
    bad = [r for r in results if r["pass"] is False]
    gaps = sum(r["pass"] is None for r in results)
    print(f"{stamp()} share {share}: {len(results) - len(bad) - gaps} of {len(results) - gaps} units pass"
          + (f", {gaps} unsupported" if gaps else ""), flush=True)
    if bad:
        sys.exit(1)


def summary(shares: int, backend: str = "nvidia") -> tuple[bool, list[str]]:
    """The merged shares: whether every supported unit ran and passed and every kernel ran, and the lines saying so,
    the unsupported units named as gaps (exits naming a share whose results are missing)."""
    kernels, left_out = BACKENDS[backend].required()
    results = merge(_key(backend), shares)
    missing = {u["id"] for u in units(backend)} - {r["id"] for r in results}
    bad = [r for r in results if r["pass"] is False]
    gaps = [r for r in results if r["pass"] is None]
    ran = {k for r in results for k in r["kernels"]}
    lines = []
    for kind in dict.fromkeys(u["kind"] for u in units(backend)):
        rs = [r for r in results if r["kind"] == kind and r["pass"] is not None]
        if rs:
            lines.append(f"{kind}: {sum(r['pass'] for r in rs)} of {len(rs)} pass; "
                         f"slowest {max(r['seconds'] for r in rs)} s")
    lines += [f"{module} {name}: {'ran' if name in ran else 'NEVER RAN'}" for name, module in kernels.items()]
    for r in bad:
        where = "" if backend == "cpu" else f" (GPU {r['gpu']})"
        lines.append(f"FAIL {describe(r)}{where}: {r['why']}")
    if any(r.get("metric") in CROSS_CHECKED for r in bad):
        lines.append(CROSS_CHECK)
    if gaps:
        lines.append(f"not supported by {backend} ({len(gaps)} units): "
                     + "; ".join(sorted({" ".join(str(r[f]) for f in ("kind", "metric", "storage") if f in r)
                                         for r in gaps})))
    if missing:
        lines.append(f"not run: units {sorted(missing)}")
    lines += left_out
    passed = not bad and not missing and set(kernels) <= ran
    lines.append(f"coverage ({backend}): "
                 f"{'every kernel ran and every supported unit passed' if passed else 'FAILED'}")
    return passed, lines


APPLE_KERNELS = ("_metal.py", "graph_metal.py", "ivf_mlx.py", "ivf_torch.py", "mlx_kernels.py", "torch_kernels.py")
VERIFIED = Path(__file__).resolve().parent / "results" / "gpu_verified.json"


def record(backend: str) -> None:
    """After a passing Apple coverage on the Mac: adds a record for each of Apple's kernel files (the Metal kernels'
    source and the files that compile it) to results/gpu_verified.json, as the NVIDIA notebook's record does for the
    Triton files (python/tests/test_gpu_verified.py then accepts their content on main). Refuses where the coverage did
    not pass, or where the files siann ran from differ from the checkout's (rebuild: uv sync)."""
    import hashlib
    import importlib.util
    import platform
    if backend != "apple":
        raise SystemExit("record: the Apple backend's alone here (NVIDIA's record comes from the Kaggle notebook)")
    passed, lines = summary(1, backend)
    if not passed:
        raise SystemExit("record: the Apple coverage did not pass: " + lines[-1])
    root = Path(__file__).resolve().parent.parent
    installed = Path(importlib.util.find_spec("siann").origin).parent
    entries = {}
    for name in APPLE_KERNELS:
        mine, ran = (root / "python" / "siann" / name).read_bytes(), (installed / name).read_bytes()
        if mine != ran:
            raise SystemExit(f"record: the installed {name} differs from the checkout's: run uv sync, then the coverage")
        entries[f"python/siann/{name}"] = hashlib.sha256(mine).hexdigest()
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            encoding="utf-8", check=True).stdout.strip()
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                          encoding="utf-8", check=False).stdout.strip() or platform.machine()
    from importlib.metadata import PackageNotFoundError, version
    versions = {}
    for package in ("siann", "mlx", "torch"):
        try:
            versions[package] = version(package)               # mlx has no __version__: the installed metadata
        except PackageNotFoundError:
            versions[package] = None
    data = json.loads(VERIFIED.read_text(encoding="utf-8"))
    for path, digest in entries.items():
        have = data["files"].setdefault(path, [])
        entry = {"sha256": digest, "commit": commit, "build": versions["siann"], "date": time.strftime("%Y-%m-%d"),
                 "gpu": chip, "mlx": versions["mlx"], "torch": versions["torch"], "outcome": "pass",
                 "evidence": f"kernel_coverage.py --backend apple: {lines[-1]}"}
        if not any(x.get("sha256") == digest and x.get("commit") == commit for x in have):
            have.append(entry)
    VERIFIED.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"{stamp()} recorded {len(entries)} Apple kernel files as verified on {chip} at {commit}", flush=True)


def merged(shares: int, backend: str) -> None:
    passed, lines = summary(shares, backend)
    for line in lines:
        print(line, flush=True)
    if not passed:
        sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("run", "child", "merge", "record"))
    p.add_argument("--share", default="1/1")
    p.add_argument("--shares", type=int, default=1)
    p.add_argument("--backend", choices=sorted(BACKENDS), default="nvidia")
    a = p.parse_args()
    {"run": lambda: run(a.share, a.backend), "child": lambda: child(a.share, a.backend),
     "merge": lambda: merged(a.shares, a.backend), "record": lambda: record(a.backend)}[a.step]()


if __name__ == "__main__":
    main()
