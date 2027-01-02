"""siann's graph search in CUDA (siann.cuda_graph: the Metal kernel's design, compiled through NVRTC) against its
Triton search (siann.triton_graph) and cuVS's, on a real NVIDIA GPU: whether CUDA should be siann's NVIDIA graph
backend. In short steps that each save what they made (make_notebook_nvidia_cuda.py runs them), on the graphs
nvidia_gpu_check.py builds (64 links, siann's builder on the GPU, in gpu_check/):

    python nvidia_cuda_graph.py env                  # CuPy, NVRTC, the kernel compiled and run on random data
    python nvidia_cuda_graph.py check glove          # CUDA against the CPU search, a dozen widths, as for Triton
    python nvidia_cuda_graph.py time glove 128 332   # CUDA, Triton and cuVS at these widths, by batch size

``check`` holds the CUDA search to nvidia_gpu_check.py's criteria (each width in a process of its own with a time
limit; ids valid and unique; recall@10 within TOLERANCE of the CPU search's from width COMPARABLE on) on the first
CHECK_Q queries, and reports how many queries return the CPU's ten exactly. ``time`` searches the same graph and rows
(float32) with each engine at the same width (cuVS rounds its list to a multiple of 32, so recall is stated beside
each rate), queries per second by batch size, every engine in each round, interleaved (timing.interleaved), each
round on other queries; past 1,000 queries a call, an engine whose rate at the batch size before says a measurement
would take more than SKIP seconds leaves that batch size out."""
import json
import subprocess
import sys
import time

import numpy as np
import nvidia_gpu_check as g

CHECK_Q = 1000
BATCHES = (1, 100, 1000, 10_000)
ROUNDS = 5
SKIP = 20.0              # seconds a measurement past 1,000 queries a call may take, projected from the batch size before


def stamp() -> str:
    return time.strftime("%H:%M:%S UTC", time.gmtime())


def env() -> None:
    import siann
    from siann import cuda_graph as cg
    from siann import graph_metal as gm
    from siann._cpu import graph_candidates
    from siann._graph_build import build_links

    import cupy as cp
    import torch
    print(f"siann {siann.__version__}; CuPy {cp.__version__}; NVRTC {cp.cuda.nvrtc.getVersion()}; "
          f"torch {torch.__version__}; {torch.cuda.get_device_name(0)}", flush=True)
    rng = np.random.default_rng(0)
    xb = rng.standard_normal((20_000, 32), dtype=np.float32)
    xq = rng.standard_normal((200, 32), dtype=np.float32)
    links, _ = build_links(xb, "l2", 64, device="cpu", gpu=None)
    t = time.time()
    found = cg.search(torch.from_numpy(xb).cuda(), torch.from_numpy(links).cuda(),
                      torch.from_numpy(gm.entries(len(xb), 64)).cuda(), xq, 10, 64, "l2")
    print(f"{stamp()} compiled and searched in {time.time() - t:.1f} s", flush=True)
    cpu = np.asarray(graph_candidates(xb, links.astype(np.int64), "l2", xq, 10, 64))[:, :10]
    truth = siann.Index(xb, "l2").search(xq, 10).indices

    def recall(f):
        return float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(f, truth, strict=True)]))
    print(f"random data, width 64: recall {recall(found):.3f} in CUDA, {recall(cpu):.3f} on the CPU", flush=True)
    if not ((found >= 0) & (found < len(xb))).all() or recall(cpu) - recall(found) > g.TOLERANCE:
        sys.exit(1)


def search_one(name: str, width: int) -> None:
    """One width's CUDA and CPU searches (run in a process of its own by ``check``): a JSON line."""
    from siann import cuda_graph as cg
    from siann import graph_metal as gm
    from siann._cpu import graph_candidates

    import torch
    d = np.load(g.WORK / f"{name}.npz")
    xb, links, metric = d["xb"], d["links"], str(d["metric"])
    xq, truth = d["xq"][:CHECK_Q], d["truth"][:CHECK_Q]
    if not cg.fits(width, xb.shape[1]):                               # siann runs the Triton kernel there
        print(json.dumps({"width": width, "wide": True}), flush=True)
        return
    x, lk = torch.from_numpy(xb).cuda(), torch.from_numpy(links).cuda()
    ent = torch.from_numpy(gm.entries(len(xb), width)).cuda()
    cg.search(x, lk, ent, xq[:1], 10, width, metric)                  # compiled first: not in the time
    t = time.time()
    found, work = cg.search(x, lk, ent, xq, 10, width, metric, work=True)
    seconds = time.time() - t
    cpu = np.asarray(graph_candidates(xb, np.ascontiguousarray(links, dtype=np.int64), metric, xq, 10, width))[:, :10]

    def recall(f):
        return float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(f, truth, strict=True)]))
    print(json.dumps({"width": width, "seconds": round(seconds, 2), "qps": round(len(xq) / seconds),
                      "valid": bool(((found >= 0) & (found < len(xb))).all()),
                      "unique": bool(all(len(set(r)) == len(r) for r in found)),
                      "recall_gpu": round(recall(found), 4), "recall_cpu": round(recall(cpu), 4),
                      "same_as_cpu": round(float(np.mean([set(a) == set(b) for a, b in zip(found, cpu)])), 3),
                      "expansions": float(work[:, 0].mean()), "distances": float(work[:, 1].mean())}), flush=True)


def check(name: str) -> None:
    results = []
    for width in g.WIDTHS:
        try:
            r = subprocess.run([sys.executable, "-u", __file__, "search_one", name, str(width)], capture_output=True,
                               text=True, encoding="utf-8", timeout=g.LIMIT, check=False)
            line = next((ln for ln in r.stdout.splitlines() if ln.startswith("{")), None)
            if line is None:
                res = {"width": width, "pass": False,
                       "why": f"exit {r.returncode}: {(r.stderr.strip().splitlines() or ['no output'])[-1]}"}
            elif json.loads(line).get("wide"):
                res = {"width": width, "pass": True, "why": "too wide for shared memory: siann runs the Triton kernel"}
            else:
                res = json.loads(line)
                gap = res["recall_cpu"] - res["recall_gpu"]
                res["pass"] = res["valid"] and res["unique"] and (width < g.COMPARABLE or gap <= g.TOLERANCE)
                res["why"] = (f"{res['qps']:,} q/s; recall {res['recall_gpu']} in CUDA, {res['recall_cpu']} on the "
                              f"CPU; {res['same_as_cpu']:.0%} of queries the CPU's ten; ids "
                              f"{'valid' if res['valid'] else 'OUT OF RANGE'}, "
                              f"{'unique' if res['unique'] else 'REPEATED'}")
        except subprocess.TimeoutExpired:
            res = {"width": width, "pass": False, "why": f"no result within {g.LIMIT} s (a hang, or far too slow)"}
        results.append(res)
        print(f"{stamp()} {name} width {width:4d}: {'pass' if res['pass'] else 'FAIL'}: {res['why']}", flush=True)
    path = g.WORK / f"cuda_check_{name}.json"
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"{stamp()} {name}: {sum(r['pass'] for r in results)} of {len(results)} widths pass", flush=True)
    if not all(r["pass"] for r in results):
        sys.exit(1)


def timing(name: str, *widths: str) -> None:
    from siann import cuda_graph as cg
    from siann import graph_metal as gm
    from siann import triton_graph as tg
    from siann._cuvs import Cagra

    import torch
    from timing import interleaved
    d = np.load(g.WORK / f"{name}.npz")
    xb, xq, links, truth, metric = d["xb"], d["xq"], d["links"], d["truth"], str(d["metric"])
    x, lk = torch.from_numpy(xb).cuda(), torch.from_numpy(links).cuda()
    t = time.time()
    cuvs = Cagra.from_links(xb, links, metric)
    print(f"{stamp()} {name}: {len(xb):,} x {xb.shape[1]}, {len(xq):,} queries; cuVS's index over the same graph in "
          f"{time.time() - t:.1f} s", flush=True)

    def recall(f, n):
        return float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(f, truth[:n], strict=True)]))
    out = {}
    for width in map(int, widths):
        ce, te = torch.from_numpy(gm.entries(len(xb), width)).cuda(), tg.entries(len(xb), width, "cuda")
        engines = {"CUDA": lambda qq, w=width, e=ce: cg.search(x, lk, e, qq, 10, w, metric),
                   "Triton": lambda qq, w=width, e=te: tg.search(x, lk, e, qq, 10, w, metric),
                   "cuVS": lambda qq, w=width: cuvs.search(qq, 10, w)}
        rec = {}
        for label, fn in engines.items():                  # compiled and checked first, on the first 1,000 queries
            t = time.time()
            rec[label] = recall(fn(xq[:1000]), 1000)
            print(f"{stamp()}   width {width}: {label} recall@10 {rec[label]:.4f} ({time.time() - t:.1f} s with its "
                  "compilation)", flush=True)
        rates, last = {}, {}
        for b in BATCHES:
            m = 200 if b == 1 else max(b, 1000)            # queries per measurement
            if m > len(xq):
                continue
            # past 1,000 queries a call, an engine whose rate at the last batch size says this measurement would take
            # more than SKIP seconds leaves it out (a larger batch is no slower a query on a GPU; batch 1's rate
            # would understate the batched ones, so the smaller batch sizes always run)
            active = {k for k in engines if b <= 1000 or k not in last or m / last[k] <= SKIP}
            if not active:
                print(f"{stamp()}   width {width}, batch {b:,}: skipped (every engine past {SKIP:.0f} s)", flush=True)
                continue

            def case(fn, b=b, m=m):
                def run(r):
                    s = ((r + 1) * m) % (len(xq) - m + 1)  # each round on other queries, alike for every engine
                    t0 = time.perf_counter()
                    for i in range(s, s + m, b):
                        fn(xq[i:i + b])
                    return m / (time.perf_counter() - t0)
                return run
            t = time.time()
            stats = interleaved({k: case(engines[k]) for k in engines if k in active}, rounds=ROUNDS)
            for k, st in stats.items():
                rates[(k, b)] = st
                last[k] = st.median
            cells = "; ".join(f"{k} {st.median:,.0f} q/s ({st.low:,.0f}-{st.high:,.0f})" for k, st in stats.items())
            print(f"{stamp()}   width {width}, batch {b:,}: {cells} [{time.time() - t:.0f} s]", flush=True)
        out[width] = {"recall": rec, "qps": {f"{k} {b}": {"median": st.median, "low": st.low, "high": st.high}
                                             for (k, b), st in rates.items()}}
        (g.WORK / f"cuda_timing_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n{stamp()} {name}: queries per second (median of {ROUNDS} interleaved rounds), recall@10 beside each "
          "engine", flush=True)
    for width, r in out.items():
        print(f"  width {width}: " + ", ".join(f"{k} {v:.4f}" for k, v in r["recall"].items()), flush=True)
        for b in BATCHES:
            row = [f"{k} {r['qps'][f'{k} {b}']['median']:>10,.0f}" for k in r["recall"] if f"{k} {b}" in r["qps"]]
            if row:
                ratio = (f"  CUDA/Triton {r['qps'][f'CUDA {b}']['median'] / r['qps'][f'Triton {b}']['median']:.1f}x"
                         if f"Triton {b}" in r["qps"] and f"CUDA {b}" in r["qps"] else "")
                print(f"    batch {b:>6,}: " + "  ".join(row) + ratio, flush=True)


if __name__ == "__main__":
    step, *args = sys.argv[1:]
    {"env": env, "check": check, "time": timing, "search_one": lambda n, w: search_one(n, int(w))}[step](*args)
