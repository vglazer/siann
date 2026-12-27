"""Every Triton kernel of siann's NVIDIA path checked against siann's CPU search on the same data, at real size and at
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

    python triton_coverage.py run --share 1/2           # and 2/2 beside it, on the other GPU
    python triton_coverage.py merge --shares 2
    SIANN_COVERAGE_SCALE=small SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1 python triton_coverage.py run --share 1/1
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

import numpy as np
from shares import WORK, merge, mine, parse, save

SCALE = os.environ.get("SIANN_COVERAGE_SCALE", "full")
ONLY = os.environ.get("SIANN_COVERAGE_ONLY", "")                 # "smoke": a unit of each kind (CI, the interpreter)         # "small": the same grid, quickly (the interpreter)
N = {"full": 200_000, "small": 3_000}[SCALE]                    # vectors for d up to 129
N_WIDE = {"full": 50_000, "small": 1_500}[SCALE]                # for d 960
NQ = {"full": 100, "small": 12}[SCALE]
DIMS = (1, 3, 31, 33, 100, 129, 960)
METRICS = ("l2", "ip", "cosine", "l1", "linf")
# seconds for one unit before it counts as a hang (SIANN_COVERAGE_LIMIT overrides)
LIMIT = int(os.environ.get("SIANN_COVERAGE_LIMIT", "0")) or {"full": 300, "small": 900}[SCALE]
KERNELS = {"_merge_topk": "triton_kernels.py", "_select_topk": "triton_kernels.py", "_scan": "ivf_triton.py",
           "_beam": "triton_graph.py"}
TOLERANCE, COMPARABLE = 0.03, 32                                # as nvidia_gpu_check: recall gap, from this width
GRAPH_TARGET, GRAPH_MARGIN = 0.9, 0.05                         # a graph index's recall target, held out
RTOL, ATOL = 1e-4, 1e-3                                         # sorted true scores, GPU's results against CPU's


def units() -> list[dict]:
    """The grid, in a fixed order (a unit's index is its id and its seed)."""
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
        return [u for kind, u in first.items() if kind != "graph-index"]    # its calibration: minutes interpreted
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


def check(u: dict, device: str) -> tuple[bool, str]:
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


class _Counted:
    """A Triton kernel whose launches are counted (``kernel[grid](...)``), otherwise itself."""

    def __init__(self, name, kernel, hits):
        self.name, self.kernel, self.hits = name, kernel, hits

    def __getitem__(self, grid):
        self.hits.add(self.name)
        return self.kernel[grid]

    def __getattr__(self, attr):
        return getattr(self.kernel, attr)


def child(share: str) -> None:
    """Runs the share's units not yet done, appending each start and result to the share's progress file."""
    from siann import _backends, ivf_triton, triton_graph, triton_kernels
    device = _backends.get("torch").device()
    hits: set = set()
    for module, name in ((triton_kernels, "_merge_topk"), (triton_kernels, "_select_topk"), (ivf_triton, "_scan"),
                         (triton_graph, "_beam")):
        setattr(module, name, _Counted(name, getattr(module, name), hits))
    progress = _progress(share)
    done = {r["id"] for r in _read(progress) if "pass" in r}
    for u in mine(units(), share):
        if u["id"] in done:
            continue
        _append(progress, {"start": u["id"], "at": time.time()})
        hits.clear()
        t = time.time()
        # a unit near its limit prints every thread's stack, so that a hang shows where it is stuck before it is killed
        faulthandler.dump_traceback_later(max(10, LIMIT - 20), exit=False)
        try:
            ok, why = check(u, device)
        except Exception as e:                                  # noqa: BLE001 - every unit reports, whatever it raised
            ok, why = False, f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
        finally:
            faulthandler.cancel_dump_traceback_later()
        r = {**u, "pass": ok, "why": why, "seconds": round(time.time() - t, 1), "kernels": sorted(hits)}
        _append(progress, r)
        print(f"{stamp()} {describe(u)}: {'pass' if ok else 'FAIL'} ({r['seconds']} s; "
              f"{', '.join(r['kernels']) or 'no Triton kernel'}): {why}", flush=True)
        if not ok and "CUDA" in why:
            sys.exit(3)                                         # the context is likely broken: the parent restarts


# --- the share's parent (no CUDA of its own) ---------------------------------------------------------------------

def _progress(share: str) -> Path:
    i, n = parse(share)
    WORK.mkdir(exist_ok=True)
    return WORK / f"coverage.{i}-of-{n}.progress.jsonl"


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.exists() else []


def _append(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run(share: str) -> None:
    mine_ = mine(units(), share)
    print(f"{stamp()} share {share}: {len(mine_)} units, scale {SCALE}, {LIMIT} s a unit at most", flush=True)
    progress, restarts = _progress(share), 0
    while True:
        p = subprocess.Popen([sys.executable, "-u", __file__, "child", "--share", share])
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
        elif p.returncode != 3:                              # not inside a unit, nor a CUDA fault: retrying won't help
            raise SystemExit(f"share {share}: the child failed outside any unit (exit code {p.returncode})")
        restarts += 1
        if restarts > len(mine_):
            raise SystemExit(f"share {share}: the child keeps failing outside any unit")
    results = [r for r in _read(progress) if "pass" in r]
    save("coverage", share, results)
    bad = [r for r in results if not r["pass"]]
    print(f"{stamp()} share {share}: {len(results) - len(bad)} of {len(results)} units pass", flush=True)
    if bad:
        sys.exit(1)


def summary(shares: int) -> tuple[bool, list[str]]:
    """The merged shares: whether every unit ran and passed and every kernel ran, and the lines saying so (exits
    naming a share whose results are missing)."""
    results = merge("coverage", shares)
    missing = {u["id"] for u in units()} - {r["id"] for r in results}
    bad = [r for r in results if not r["pass"]]
    ran = {k for r in results for k in r["kernels"]}
    lines = []
    for kind in dict.fromkeys(u["kind"] for u in units()):
        rs = [r for r in results if r["kind"] == kind]
        if rs:
            lines.append(f"{kind}: {sum(r['pass'] for r in rs)} of {len(rs)} pass; "
                         f"slowest {max(r['seconds'] for r in rs)} s")
    lines += [f"{module} {name}: {'ran' if name in ran else 'NEVER RAN'}" for name, module in KERNELS.items()]
    lines += [f"FAIL {describe(r)} (GPU {r['gpu']}): {r['why']}" for r in bad]
    if missing:
        lines.append(f"not run: units {sorted(missing)}")
    passed = not bad and not missing and ran == set(KERNELS)
    lines.append(f"coverage: {'every kernel ran and every unit passed' if passed else 'FAILED'}")
    return passed, lines


def merged(shares: int) -> None:
    passed, lines = summary(shares)
    for line in lines:
        print(line, flush=True)
    if not passed:
        sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("run", "child", "merge"))
    p.add_argument("--share", default="1/1")
    p.add_argument("--shares", type=int, default=1)
    a = p.parse_args()
    {"run": lambda: run(a.share), "child": lambda: child(a.share), "merge": lambda: merged(a.shares)}[a.step]()


if __name__ == "__main__":
    main()
