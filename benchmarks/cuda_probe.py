"""Probes of siann's two NVIDIA graph kernels, the CUDA search (siann.cuda_graph) and the Triton search
(siann.triton_graph), to find why each is faster where it is. Each probe tests one explanation:

- resources: each kernel's registers, shared memory per query and the blocks (queries) and warps resident per
  multiprocessor (occupancy): whether the CUDA kernel's one warp per query, with its lists and table in shared memory,
  leaves too few warps to hide memory latency;
- work: each kernel's expansions and distances per query at the same width, and how often their results agree: whether
  one does more work (the Triton search keeps no table of the vectors computed, so it may compute some twice);
- phase clocks: the CUDA kernel rebuilt with clock64() counters around its four phases (choosing the candidate to
  expand, the table of computed vectors, the distances, the merge into the kept list), summed per query, at one query
  a call and at a batch: where its time goes, and whether the distances' share grows with the dimension;
- cooperative distances: the CUDA kernel rebuilt with one change, its 32 lanes computing each candidate's distance
  together over the coordinates (coalesced reads, about d/32 steps a candidate) instead of each lane one candidate's
  whole distance (d dependent steps, 32 rows read at once), timed interleaved against the kernel as shipped and the
  Triton search: whether the distance loop is what makes the CUDA kernel slow at high dimension.

The rebuilt kernels come from siann.cuda_graph's own source templates, changed by exact string replacement (each
replacement checked to apply once), so siann's verified kernel file is unchanged; the rebuilt kernel without the
cooperative change must find exactly what the shipped one finds (checked, recorded).

Called by gpu_timing.py --probe on its first build's calibrated index (the real graphs), and on its own over random
vectors and a random graph at dimensions 32 to 1,536 (--sweep: the same graph and width at each dimension, so that
time per distance can be read against the dimension alone):

    python cuda_probe.py --sweep --out sweep.json
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from timing import interleaved

PHASES = ("select", "table", "distance", "merge", "total")
BATCHES = (1, 100, 1000)
DIMS = (32, 64, 128, 256, 512, 960, 1536)
REDUCE = {"l1": "((a) + (b))", "l2": "((a) + (b))", "ip": "((a) + (b))", "linf": "fmaxf((a), (b))"}

# each lane one candidate no longer: the warp takes the lanes' candidates one at a time, every lane summing a share of
# the coordinates (lane t coordinates t, t + 32, ...), the partial results combined across the warp
_COOP_DIST = r"""
        float cd = INF;
        {
            unsigned pending = __ballot_sync(FULL, c >= 0);
            while (pending) {
                int j = __ffs(pending) - 1;
                pending &= pending - 1;
                int cj = __shfl_sync(FULL, c, j);
                const xt *row = x + (size_t)cj * XS;
                float a = 0.0f;
                for (unsigned d = tid; d < D; d += 32) a = combine(a, qs[d], xf(row[d]));
                for (int o = 16; o > 0; o >>= 1) a = REDUCE_OP(a, __shfl_xor_sync(FULL, a, o));
                if ((int)tid == j) cd = a + 0.0f;
            }
        }
"""


def _once(text: str, old: str, new: str) -> str:
    """``text`` with ``old`` replaced by ``new``, refused unless ``old`` occurs exactly once (the templates changed)."""
    if text.count(old) != 1:
        raise ValueError(f"expected one {old!r} in siann.cuda_graph's template, found {text.count(old)}")
    return text.replace(old, new)


def probe_source(metric: str, x_type: str, d: int, k: int, wmax: int, hs: int, deg: int, xs: int,
                 clocks: bool = False, cooperative: bool = False) -> str:
    """siann.cuda_graph's kernel source with the probes' changes: a ``prof`` argument (five counters a query, written
    only with ``clocks``), clock64() counters around the phases (``clocks``), the cooperative distance loop
    (``cooperative``). With neither, the same computation as the shipped kernel."""
    from siann import cuda_graph as cg

    def timed(body: str, counter: str) -> str:
        return f"        p_t = clock64();\n{body}        {counter} += clock64() - p_t;\n" if clocks else body

    head = _once(cg._HEAD, "unsigned BETAB, unsigned EPSB) {", "unsigned BETAB, unsigned EPSB, long long *prof) {")
    if clocks:
        head = _once(head, "float util = 0.0f;\n",
                     "float util = 0.0f;\n    long long p_sel = 0, p_tab = 0, p_dist = 0, p_merge = 0, p_t0 = clock64(), p_t = 0;\n")
    step, tail = cg._STEP, cg._TAIL
    if clocks:
        step = _once(step, "for (unsigned it = 0; it < ITERS; ++it) {\n",
                     "for (unsigned it = 0; it < ITERS; ++it) {\n        long long p_s = clock64();\n")
        step = _once(step, "        for (unsigned g0 = 0; g0 < DEG; g0 += 32) {",
                     "        p_sel += clock64() - p_s;\n        for (unsigned g0 = 0; g0 < DEG; g0 += 32) {")
        tail = _once(tail, "    if (tid == 0) { work[l * 2] = hops;",
                     "    if (tid == 0) { prof[l * 5] = p_sel; prof[l * 5 + 1] = p_tab; prof[l * 5 + 2] = p_dist; "
                     "prof[l * 5 + 3] = p_merge; prof[l * 5 + 4] = clock64() - p_t0; }\n"
                     "    if (tid == 0) { work[l * 2] = hops;")
    dist = _COOP_DIST if cooperative else cg._DIST
    inner = timed(cg._SEEN, "p_tab") + timed(dist, "p_dist") + timed(cg._MERGE, "p_merge")
    defines = (f"#define D {d}u\n#define XS {xs}u\n#define K {k}\n#define WMAX {wmax}\n#define HS {hs}u\n"
               f"#define DEG {deg}u\n#define REDUCE_OP(a, b) {REDUCE[metric]}\n")
    return defines + cg.X_TYPES[x_type] + cg.COMBINE[metric] + cg._HEADER + head + inner + step + inner + tail


@functools.cache
def _compiled(src: str):
    from siann import cuda_graph

    import cupy as cp
    with cuda_graph._cupy_quiet():
        return cp.RawModule(code=src, options=("--std=c++14",)).get_function("graph_beam")


def run(x, links, ent, q: np.ndarray, k: int, width: int, metric: str, count: int | None = None,
        clocks: bool = False, cooperative: bool = False):
    """One call of a rebuilt CUDA kernel, the width alone (no rule), as siann.cuda_graph.search makes it: each query's
    k nearest found (int64), its work (expansions, distances) and its five counters (cycles: the PHASES)."""
    from siann import cuda_graph
    from siann import graph_metal as gm

    import cupy as cp
    import torch
    nq, d = q.shape
    deg = int(links.shape[1])
    w = gm.wmax(width)
    src = probe_source(metric, cuda_graph._x_type(x), d, k, w, gm.hs(w, d), deg, int(x.shape[1]), clocks, cooperative)
    kern = _compiled(src)
    qt = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32)).to(x.device)
    out = torch.empty(nq * k, dtype=torch.int32, device=x.device)
    done = torch.empty(nq * 2, dtype=torch.int32, device=x.device)
    prof = torch.zeros(nq * 5, dtype=torch.int64, device=x.device)
    e = ent if ent.dtype == torch.int32 else ent.to(torch.int32)
    u = np.uint32
    args = [cp.from_dlpack(t) for t in (qt, x, links, e, out, done)]
    args += [u(nq), u(width), u(10 * w), u(width if count is None else count), *(u(s) for s in gm.rule_sizes(k, None))]
    args.append(cp.from_dlpack(prof))
    torch.cuda.synchronize()
    with cuda_graph._cupy_quiet():
        kern((nq,), (32,), tuple(args))
    cp.cuda.get_current_stream().synchronize()
    return (out.cpu().numpy().astype(np.int64).reshape(nq, k), done.cpu().numpy().astype(np.int64).reshape(nq, 2),
            prof.cpu().numpy().reshape(nq, 5))


def device_properties() -> dict:
    """The GPU's properties that bear on occupancy and memory latency (CUDA's names)."""
    import cupy as cp
    p = cp.cuda.runtime.getDeviceProperties(0)
    keep = ("name", "multiProcessorCount", "maxThreadsPerMultiProcessor", "maxBlocksPerMultiProcessor",
            "sharedMemPerMultiprocessor", "sharedMemPerBlock", "regsPerMultiprocessor", "l2CacheSize", "clockRate",
            "memoryClockRate", "memoryBusWidth", "major", "minor")
    return {key: (p[key].decode() if isinstance(p[key], bytes) else p[key]) for key in keep if key in p}


def cuda_resources(kern, threads: int = 32) -> dict:
    """A compiled CuPy kernel's registers, shared and local memory, and the blocks resident per multiprocessor."""
    import cupy as cp
    out = {"threads_per_query": threads}
    for key in ("num_regs", "shared_size_bytes", "local_size_bytes", "max_threads_per_block"):
        out[key] = getattr(kern, key, None)
    try:
        func = getattr(kern, "kernel", kern)            # CuPy's RawKernel holds the driver's function one level down
        blocks = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(func.ptr, threads, 0)
        out["queries_per_multiprocessor"] = blocks
        out["warps_per_multiprocessor"] = blocks * threads // 32
    except Exception as e:                                  # noqa: BLE001 - recorded: CuPy's API varies by version
        out["occupancy_error"] = f"{type(e).__name__}: {e}"
    return out


def triton_resources() -> list[dict]:
    """The Triton search's compiled kernels (every specialization compiled so far): registers, spills, shared memory,
    warps, and the queries resident per multiprocessor. Triton's cache layout differs by version: what it offers."""
    from siann import triton_graph
    f = triton_graph._beam
    caches = getattr(f, "device_caches", None) or getattr(f, "cache", None) or {}
    out = []
    for v in caches.values():
        table = v[0] if isinstance(v, tuple) else v
        if not isinstance(table, dict):
            continue
        for ck in table.values():
            try:
                ck._init_handles()
            except Exception:                                # noqa: BLE001, S110 - older Triton: handles made at compile
                pass
            md = getattr(ck, "metadata", None)
            warps = getattr(md, "num_warps", None)
            shared = getattr(md, "shared", None)
            row = {"n_regs": getattr(ck, "n_regs", None), "n_spills": getattr(ck, "n_spills", None),
                   "shared_size_bytes": shared, "num_warps": warps}
            func = getattr(ck, "function", None)
            if func is not None and warps:
                try:
                    import cupy as cp
                    blocks = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(int(func), 32 * warps,
                                                                                      int(shared or 0))
                    row["queries_per_multiprocessor"] = blocks
                    row["warps_per_multiprocessor"] = blocks * warps
                except Exception as e:                       # noqa: BLE001 - recorded
                    row["occupancy_error"] = f"{type(e).__name__}: {e}"
            out.append(row)
    return out


def phase_summary(prof: np.ndarray, work: np.ndarray) -> dict:
    """Mean cycles a query in each phase, their shares of the total, and cycles a distance and an expansion."""
    mean = prof.mean(axis=0)
    res = {p: float(m) for p, m in zip(PHASES, mean, strict=True)}
    total = mean[4] or 1.0
    res["shares"] = {p: float(m / total) for p, m in zip(PHASES[:4], mean[:4], strict=True)}
    res["shares"]["other"] = float(1 - mean[:4].sum() / total)
    exp, dist = work.mean(axis=0)
    res["expansions"], res["distances"] = float(exp), float(dist)
    res["distance_cycles_per_distance"] = float(mean[2] / dist) if dist else None
    res["merge_cycles_per_expansion"] = float(mean[3] / exp) if exp else None
    return res


def rate(call, q: np.ndarray, b: int, seconds: float) -> float:
    """Queries per second: distinct batches of b for at least ``seconds`` (one warm-up call first)."""
    call(q[:b])
    done, start, s = 0, time.perf_counter(), 0
    while time.perf_counter() - start < seconds or done == 0:
        if s + b > len(q):
            s = 0
        call(q[s:s + b])
        s, done = s + b, done + b
    return done / (time.perf_counter() - start)


def probe_arrays(x, links, ent, count, q: np.ndarray, width: int, metric: str, k: int = 10,
                 truth: np.ndarray | None = None, batches=BATCHES, rounds: int = 3, seconds: float = 0.3) -> dict:
    """Every probe on one graph's device arrays at one width (the width alone): resources, work, phase clocks, and the
    cooperative kernel timed against the shipped CUDA kernel and the Triton search."""
    from siann import cuda_graph, triton_graph
    from siann import graph_metal as gm
    nq, d = q.shape
    res = {"width": width, "d": d, "metric": metric, "queries": nq, "device": device_properties()}
    if not cuda_graph.fits(width, d):
        res["skipped"] = f"width {width} at {d} dimensions does not fit the CUDA kernel's shared memory"
        return res
    shipped = lambda qq: cuda_graph.search(x, links, ent, qq, k, width, metric, count, work=True)
    triton = lambda qq: triton_graph.search(x, links, ent, qq, k, width, metric, count, work=True)
    coop = lambda qq: run(x, links, ent, qq, k, width, metric, count, cooperative=True)[:2]
    found = {"cuda": shipped(q), "triton": triton(q), "cuda cooperative": coop(q)}
    w = gm.wmax(width)
    res["resources"] = {
        "cuda": cuda_resources(cuda_graph._kernel(metric, cuda_graph._x_type(x), d, k, w, gm.hs(w, d),
                                                  int(links.shape[1]), int(x.shape[1]))),
        "cuda cooperative": cuda_resources(_compiled(probe_source(metric, cuda_graph._x_type(x), d, k, w, gm.hs(w, d),
                                                                  int(links.shape[1]), int(x.shape[1]),
                                                                  cooperative=True))),
        "triton": triton_resources()}
    base = found["cuda"][0]
    res["work"] = {}
    for name, (f, wk) in found.items():
        row = {"expansions": float(wk[:, 0].mean()), "distances": float(wk[:, 1].mean()),
               "same_ids_as_cuda": float(np.mean([set(a) == set(b) for a, b in zip(f, base, strict=True)]))}
        if truth is not None:
            row["recall"] = float(np.mean([len(set(a[a >= 0]) & set(t[:k])) for a, t in zip(f, truth, strict=True)])
                                  / k)
        res["work"][name] = row
    plain = run(x, links, ent, q, k, width, metric, count)
    res["rebuilt_matches_shipped"] = bool(np.array_equal(plain[0], base) and np.array_equal(plain[1], found["cuda"][1]))
    clocks = {}
    one = min(nq, 200)
    rows = [run(x, links, ent, q[i:i + 1], k, width, metric, count, clocks=True) for i in range(one)]
    clocks["batch 1"] = phase_summary(np.concatenate([r[2] for r in rows]), np.concatenate([r[1] for r in rows]))
    big = run(x, links, ent, q, k, width, metric, count, clocks=True)
    clocks[f"batch {nq}"] = phase_summary(big[2], big[1])
    res["phase_clocks"] = clocks
    calls = {"cuda": shipped, "cuda cooperative": coop, "triton": triton}
    shift = max(1, nq // rounds)
    res["timing"] = {}
    for b in batches:
        if b > nq:
            continue
        cases = {name: (lambda r, call=call, b=b: rate(call, np.roll(q, max(r, 0) * shift, axis=0), b, seconds))
                 for name, call in calls.items()}
        stats = interleaved(cases, rounds)
        res["timing"][str(b)] = {name: {"median": s.median, "low": s.low, "high": s.high, "rounds": list(s.values)}
                                 for name, s in stats.items()}
        print(f"    probe, batch {b:,}: " + "; ".join(f"{n} {s.median:,.0f} q/s" for n, s in stats.items()), flush=True)
    return res


def probe(index, q: np.ndarray, truth: np.ndarray, width: int, k: int = 10) -> dict:
    """Every probe on an index's graph (its GPU arrays, its starting nodes) at ``width``, the width alone."""
    g = index._ivf.graph
    dev = g._on_device()
    ent, count = g._triton_entries(dev, width)
    res = probe_arrays(dev["x"], dev["links"], ent, count, q, width, g.metric, k, truth)
    res["scripts"] = scripts()
    summarize(res, "graph")
    return res


def scripts() -> dict:
    """The probe's own files' hashes: the notebook's scripts may be newer than the siann commit it installs."""
    here = Path(__file__).parent
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest()[:16]
            for name in ("cuda_probe.py", "gpu_timing.py") if (here / name).exists()}


def summarize(res: dict, label: str) -> None:
    """Prints a probe's findings in a few lines."""
    if "skipped" in res:
        print(f"  {label}: {res['skipped']}", flush=True)
        return
    r = res["resources"]
    t = r["triton"][0] if r["triton"] else {}
    print(f"  {label}: d {res['d']}, width {res['width']}; CUDA {r['cuda'].get('num_regs')} registers, "
          f"{r['cuda'].get('shared_size_bytes')} B shared, {r['cuda'].get('warps_per_multiprocessor')} warps a "
          f"multiprocessor; Triton {t.get('n_regs')} registers, {t.get('shared_size_bytes')} B shared, "
          f"{t.get('warps_per_multiprocessor')} warps a multiprocessor", flush=True)
    wk = res["work"]
    print(f"  {label}: distances a query CUDA {wk['cuda']['distances']:.0f}, Triton {wk['triton']['distances']:.0f}; "
          f"expansions {wk['cuda']['expansions']:.0f} / {wk['triton']['expansions']:.0f}; same ids as CUDA: Triton "
          f"{wk['triton']['same_ids_as_cuda']:.3f}, cooperative {wk['cuda cooperative']['same_ids_as_cuda']:.3f}; "
          f"rebuilt kernel matches shipped: {res['rebuilt_matches_shipped']}", flush=True)
    for mode, c in res["phase_clocks"].items():
        sh = c["shares"]
        print(f"  {label}, {mode}: cycles a query {c['total']:,.0f}: select {sh['select']:.2f}, table {sh['table']:.2f}, "
              f"distance {sh['distance']:.2f}, merge {sh['merge']:.2f}, other {sh['other']:.2f}; "
              f"{c['distance_cycles_per_distance']:.0f} cycles a distance", flush=True)


def sweep(n: int, dims, width: int, nq: int, degree: int = 64, seed: int = 0, save=None) -> dict:
    """The probes over random vectors and one random graph (``degree`` random links a vertex) at each dimension: the
    same links, starting nodes and width throughout, so that a kernel's time per distance follows the dimension.
    ``save`` is called with the results so far after each dimension (a stop loses one)."""
    from siann import triton_graph

    import torch
    rng = np.random.default_rng(seed)
    links = torch.from_numpy(rng.integers(0, n, size=(n, degree), dtype=np.int32)).cuda()
    ent = triton_graph.entries(n, width, links.device)
    out = {"n": n, "degree": degree, "width": width, "queries": nq, "dims": {}}
    for d in dims:
        gen = torch.Generator(device="cuda").manual_seed(seed + d)
        x = triton_graph.device_rows(torch.randn((n, d), device="cuda", generator=gen))
        q = rng.standard_normal((nq, d), dtype=np.float32)
        t = time.perf_counter()
        res = probe_arrays(x, links, ent, None, q, width, "l2", batches=(1, nq))
        summarize(res, f"d {d}")
        print(f"  d {d}: {time.perf_counter() - t:.0f} s", flush=True)
        out["dims"][str(d)] = res
        if save is not None:
            save(out)
        del x
        torch.cuda.empty_cache()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", action="store_true", help="random vectors and a random graph at each dimension")
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--queries", type=int, default=2000)
    p.add_argument("--dims", type=int, nargs="+", default=list(DIMS))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not a.sweep:
        raise SystemExit("on real graphs the probes run from gpu_timing.py --probe; here only --sweep")
    from gpu_timing import versions
    print(f"# sweep: {a.n:,} random vectors, a random graph, width {a.width}, dimensions {a.dims}", flush=True)
    head = {"provenance": versions("nvidia"), "scripts": scripts()}
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def save(part: dict) -> None:
        a.out.write_text(json.dumps({**head, **part}, indent=1, default=lambda o: o.item()) + "\n", encoding="utf-8")
    save(sweep(a.n, a.dims, a.width, a.queries, save=save))
    print(f"# done: {a.out}", flush=True)


if __name__ == "__main__":
    main()
