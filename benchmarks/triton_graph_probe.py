"""A probe of CAGRA-graph search in Triton (NVIDIA GPUs, through PyTorch): can a beam search written in Triton beat
siann's own exact search on the same GPU, and siann's graph search on the CPU?

The kernel: one program per query. It keeps its best ITOPK candidates as 64-bit keys (the distance's bits; a flag,
set once the candidate has been expanded; the vector's index) and, until every candidate kept has been expanded
(or MAX_ITERS steps), expands the P best unexpanded ones: their DEG links each, those already kept or repeated
dropped, their distances computed DCH coordinates at a time, merged into the kept by replacing the worst (the
in-register merge of siann's exact kernels: no sort). It starts from ITOPK entry vectors spread evenly through the
base, as siann's CPU search does. No visited table beyond the kept candidates: a vector that left them may be
reached again, at the cost of a repeated distance.

--check, anywhere (TRITON_INTERPRET=1, PyTorch's CPU device): recall on small Gaussian data against exact search,
beside siann's CPU graph search on the same graph. --bench, on an NVIDIA GPU: SIFT's first --n vectors (from the
TEXMEX corpus, or ann-benchmarks' file where that refuses), the graph built here (each vector's 64 nearest by
siann's exact search on the GPU, pruned to 32 links by siann's Rust code), then recall@10 and queries per second
at each ITOPK against siann's exact search on the GPU and siann's graph search on the CPU (all threads); and where
cuVS is installed, cuVS's CAGRA built on the same vectors, searched by cuVS at the same widths and by the Triton
kernel, so that the search code and the graph are compared apart.

    TRITON_INTERPRET=1 python triton_graph_probe.py --check      # anywhere, on the CPU
    python triton_graph_probe.py --bench --budget 200            # on a CUDA GPU (Kaggle, Colab)
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import time
import urllib.error
import urllib.request

import siann
from siann._cpu import Core, optimize_graph

import numpy as np
import torch
import triton
import triton.language as tl

K = 10


def cpu_graph(xb, links):
    """siann's engine with the graph, searched on the CPU by ``.rows(q, k, "cpu-graph", ef)``: the engine keeps a
    graph beside an IVF, so it is given one list, which no search here uses (as benchmarks/engine.py makes it)."""
    core = Core(np.ascontiguousarray(xb, dtype=np.float32), "l2")
    core.set_ivf(np.ascontiguousarray(xb.mean(axis=0, keepdims=True), dtype=np.float32),
                 np.zeros(len(xb), dtype=np.int64), "l2", False, 1)
    core.set_graph(np.ascontiguousarray(links, dtype=np.int64), 64, False)
    return core
DEG = 32
MAX_KEY = 0x7FFFFFFFFFFFFFFF
TEXMEX_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
SIFT_URL = "http://ann-benchmarks.com/sift-128-euclidean.hdf5"


@triton.jit
def _dist(q_ptr, x_ptr, qi, ids, valid, d, DCH: tl.constexpr):
    """Squared L2 distances from query qi to the rows ``ids`` (where ``valid``), DCH coordinates at a time."""
    acc = tl.zeros(ids.shape, dtype=tl.float32)
    for c0 in range(0, d, DCH):
        cols = c0 + tl.arange(0, DCH)
        cm = cols < d
        qc = tl.load(q_ptr + qi * d + cols, mask=cm, other=0.0)
        xc = tl.load(x_ptr + ids[:, None].to(tl.int64) * d + cols[None, :], mask=valid[:, None] & cm[None, :],
                     other=0.0)
        diff = xc - qc[None, :]
        acc += tl.sum(diff * diff, axis=1)
    return acc


@triton.jit
def _beam(q_ptr, x_ptr, links_ptr, entries_ptr, out_ptr, d, max_iters,
          ITOPK: tl.constexpr, DEG: tl.constexpr, P: tl.constexpr, K: tl.constexpr, DCH: tl.constexpr):
    qi = tl.program_id(0)
    slots = tl.arange(0, ITOPK)
    flag = tl.full((), 0x80000000, tl.int64)
    big = tl.full((), 0x7FFFFFFFFFFFFFFF, tl.int64)
    e = tl.load(entries_ptr + slots)
    de = _dist(q_ptr, x_ptr, qi, e, e >= 0, d, DCH)
    buf = (de.to(tl.int32, bitcast=True).to(tl.int64) << 32) | e.to(tl.int64)
    unexp = (buf & flag) == 0
    go = tl.sum(unexp.to(tl.int32), axis=0) > 0
    it = 0
    rows = tl.arange(0, P)
    lanes = tl.arange(0, DEG)
    while go:
        # the P best unexpanded candidates: flagged as expanded, their links gathered as a (P, DEG) block
        nb = tl.full((P, DEG), -1, tl.int32)
        for j in tl.static_range(P):
            m = tl.min(tl.where(unexp, buf, big), axis=0)
            ok = m != big
            parent = (m & 0x7FFFFFFF).to(tl.int32)
            buf = tl.where((buf == m) & ok, buf | flag, buf)
            unexp = unexp & (buf != (m | flag))
            gate = lanes + tl.where(ok, 0, DEG)              # every lane past DEG where there is no parent
            row = tl.load(links_ptr + parent.to(tl.int64) * DEG + lanes, mask=gate < DEG, other=-1)
            nb = tl.where(rows[:, None] == j, row[None, :], nb)
        cand = tl.reshape(nb, (P * DEG,))
        ci = tl.arange(0, P * DEG)
        kept = (buf & 0x7FFFFFFF).to(tl.int32)
        in_buf = tl.max((cand[:, None] == kept[None, :]).to(tl.int32), axis=1) > 0
        dup = tl.max(((cand[:, None] == cand[None, :]) & (ci[None, :] < ci[:, None])).to(tl.int32), axis=1) > 0
        valid = (cand >= 0) & (~in_buf) & (~dup)
        dc = _dist(q_ptr, x_ptr, qi, cand, valid, d, DCH)
        ckey = tl.where(valid, (dc.to(tl.int32, bitcast=True).to(tl.int64) << 32) | cand.to(tl.int64), big)
        worst = tl.max(buf, axis=0)
        ckey = tl.where(ckey < worst, ckey, big)
        passes = tl.sum((ckey < big).to(tl.int32), axis=0)
        for _ in range(passes):                       # each pass moves the best remaining candidate in
            m = tl.min(ckey, axis=0)
            worst = tl.max(buf, axis=0)
            take = m < worst
            slot = tl.min(tl.where(buf == worst, slots, ITOPK), axis=0)
            buf = tl.where((slots == slot) & take, m, buf)
            ckey = tl.where(ckey == m, big, ckey)
        unexp = ((buf & flag) == 0) & (buf != big)
        it += 1
        go = (tl.sum(unexp.to(tl.int32), axis=0) > 0) & (it < max_iters)
    clean = tl.where(buf != big, buf & ~flag, big)
    for j in tl.static_range(K):
        m = tl.min(clean, axis=0)
        tl.store(out_ptr + qi * K + j, tl.where(m != big, (m & 0x7FFFFFFF).to(tl.int32), -1))
        clean = tl.where(clean == m, big, clean)


def beam_search(x: torch.Tensor, links: torch.Tensor, q: torch.Tensor, entries: torch.Tensor, itopk: int,
                p: int = 2, max_iters: int = 1024, dch: int = 32, warps: int = 4) -> np.ndarray:
    """Each query's K nearest found (int32, -1 where fewer), one program per query."""
    nq, d = q.shape
    out = torch.empty((nq, K), dtype=torch.int32, device=q.device)
    _beam[(nq,)](q, x, links, entries, out, d, max_iters, ITOPK=itopk, DEG=DEG, P=p, K=K, DCH=dch,
                 num_warps=warps)
    return out.cpu().numpy()


def spread(n: int, count: int) -> np.ndarray:
    return np.linspace(0, n - 1, count).astype(np.int32)


def recall(found, truth) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def build_graph(xb: np.ndarray, device: str) -> np.ndarray:
    """Each vector's 64 nearest by siann's exact search (on the GPU where there is one), pruned to DEG links by
    CAGRA's optimization (siann's Rust code)."""
    index = siann.Index(xb, "l2", backend="torch")
    knn = index.search(xb, 64, device="gpu" if device != "cpu" else "cpu").indices   # itself included: dropped
    return np.asarray(optimize_graph(np.ascontiguousarray(knn, dtype=np.int64), DEG), dtype=np.int64).reshape(-1, DEG)


def check() -> None:
    device = os.environ.get("SIANN_TORCH_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(3)
    xb = rng.standard_normal((3000, 16), dtype=np.float32)
    xq = rng.standard_normal((40, 16), dtype=np.float32)
    links = build_graph(xb, device)
    truth = siann.Index(xb, "l2").search(xq, K).indices
    g = cpu_graph(xb, links)
    x, lt = torch.from_numpy(xb).to(device), torch.from_numpy(links.astype(np.int32)).to(device)
    q = torch.from_numpy(xq).to(device)
    print(f"  on {device}: 3,000 x 16 Gaussian, 40 queries, {DEG} links per vector", flush=True)
    for itopk, p in ((32, 1), (32, 2), (64, 2)):
        found = beam_search(x, lt, q, torch.from_numpy(spread(len(xb), itopk)).to(device), itopk, p)
        cpu = g.rows(xq, K, "cpu-graph", itopk)
        ok = all(len(set(r[r >= 0])) == (r >= 0).sum() for r in found)
        print(f"    itopk {itopk}, P {p}: recall@10 {recall(found, truth):.3f} (siann's CPU search at ef {itopk}: "
              f"{recall(cpu, truth):.3f}); no index twice in a row: {ok}", flush=True)
        assert ok and recall(found, truth) >= recall(cpu, truth) - 0.05


class Deadline:
    def __init__(self, seconds):
        self.end = time.perf_counter() + seconds

    def left(self):
        return self.end - time.perf_counter()

    def over(self, what):
        if self.left() > 0:
            return False
        print(f"  out of time: {what} skipped", flush=True)
        return True


def download(url: str, path: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; benchmark-download)"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r, open(path + ".part", "wb") as f:
        while chunk := r.read(8 << 20):
            f.write(chunk)
    os.replace(path + ".part", path)
    print(f"  downloaded {url} in {time.perf_counter() - t:.0f} s", flush=True)


def fvecs(data: bytes) -> np.ndarray:
    d = int(np.frombuffer(data[:4], dtype=np.int32)[0])
    return np.frombuffer(data, dtype=np.float32).reshape(-1, d + 1)[:, 1:].copy()


def load_sift() -> tuple[np.ndarray, np.ndarray]:
    """SIFT1M's base vectors and queries: the TEXMEX corpus (170 MB), or ann-benchmarks' file where that fails."""
    try:
        import tarfile
        if not os.path.exists("sift.tar.gz"):
            download(TEXMEX_URL, "sift.tar.gz")
        with tarfile.open("sift.tar.gz") as t:
            read = {m.name.split("/")[-1]: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
        return fvecs(read["sift_base.fvecs"]), fvecs(read["sift_query.fvecs"])
    except (urllib.error.URLError, OSError) as e:
        print(f"  TEXMEX failed ({e}); ann-benchmarks' file instead", flush=True)
        import h5py
        if not os.path.exists("sift.hdf5"):
            download(SIFT_URL, "sift.hdf5")
        with h5py.File("sift.hdf5", "r") as f:
            return np.asarray(f["train"], dtype=np.float32), np.asarray(f["test"], dtype=np.float32)


def per_second(fn, q, b, least=0.5) -> float:
    """Queries per second searching b queries per call: a warm-up, then distinct batches for ``least`` seconds."""
    fn(q[:b])
    done, s, t = 0, b, time.perf_counter()
    while time.perf_counter() - t < least or done == 0:
        if s + b > len(q):
            s = b
        fn(q[s:s + b])
        s, done = s + b, done + b
    return done / (time.perf_counter() - t)


def bench(n: int, budget: float, gaussian: bool = False, queries: int = 5000) -> None:
    deadline = Deadline(budget)
    t0 = time.perf_counter()
    device = os.environ.get("SIANN_TORCH_DEVICE", "cuda")
    if gaussian:                                  # a stand-in for a dry run of this code without the download
        rng = np.random.default_rng(0)
        xb, xq = rng.standard_normal((n, 16), dtype=np.float32), rng.standard_normal((1200, 16), dtype=np.float32)
    else:
        xb, xq = load_sift()
    xb = np.ascontiguousarray(xb[:n])
    xq = np.ascontiguousarray(xq[:queries])
    name = torch.cuda.get_device_name() if device == "cuda" else device
    print(f"{name}: {'Gaussian' if gaussian else 'SIFT'}'s first {n:,} vectors, {len(xq):,} queries "
          f"({time.perf_counter() - t0:.0f} s so far)", flush=True)
    t = time.perf_counter()
    links = build_graph(xb, device)
    print(f"  graph: each vector's 64 nearest on the GPU, pruned to {DEG} links: {time.perf_counter() - t:.1f} s",
          flush=True)
    index = siann.Index(xb, "l2", backend="torch")
    truth = index.search(xq, K, device="gpu").indices
    x, lt = torch.from_numpy(xb).to(device), torch.from_numpy(links.astype(np.int32)).to(device)
    print(f"\n  recall@10 and queries per second; {'':28s} batch 100   batch 1,000", flush=True)

    def row(name, fn, found):
        cells = []
        for b in (100, 1000):
            if deadline.over(f"{name}, batch {b}"):
                return
            cells.append(per_second(fn, xq, b) if 2 * b <= len(xq) else float("nan"))   # distinct batches needed
        print(f"    {name:44s} recall {recall(found, truth):.3f} {cells[0]:>11,.0f} {cells[1]:>12,.0f}", flush=True)

    row("siann's exact search on the GPU", lambda qq: index.search(qq, K, device="gpu"), truth)
    g = cpu_graph(xb, links)
    found = g.rows(xq, K, "cpu-graph", 64)
    row("siann's graph search on the CPU, ef 64", lambda qq: g.rows(np.ascontiguousarray(qq), K, "cpu-graph", 64), found)

    def triton_rows(graph, label):
        for itopk in (32, 64, 128):
            if deadline.over(f"Triton on {label}, itopk {itopk}"):
                return
            ent = torch.from_numpy(spread(n, itopk)).to(device)

            def run(qq, itopk=itopk, ent=ent):
                return beam_search(x, graph, torch.from_numpy(np.ascontiguousarray(qq)).to(device), ent, itopk)
            row(f"Triton on {label}, itopk {itopk}", run, run(xq))

    triton_rows(lt, "siann's graph")
    cuvs_rows(xb, xq, truth, deadline, row, lambda graph: triton_rows(graph, "cuVS's graph"), device)


def cuvs_rows(xb, xq, truth, deadline, row, triton_on, device) -> None:
    """cuVS's CAGRA on the same vectors (its default build, the vectors scaled by 1/255: SIFT's squared distances
    overflow the half-precision tables of the IVF-PQ index that build starts from; L2 order is unchanged), searched
    by cuVS at the same widths, and its graph searched by the Triton kernel."""
    try:
        import cupy as cp
        import cuvs
        from cuvs.neighbors import cagra
    except ImportError as e:
        print(f"\n  cuVS not available ({e}): its rows skipped", flush=True)
        return
    if deadline.over("cuVS"):
        return
    b = cp.asarray(xb / 255.0, dtype=cp.float32)
    t = time.perf_counter()
    index = cagra.build(cagra.IndexParams(metric="sqeuclidean", graph_degree=DEG, intermediate_graph_degree=64), b)
    cp.cuda.Device().synchronize()
    print(f"  cuVS {getattr(cuvs, '__version__', '?')}'s CAGRA on the same vectors: built in "
          f"{time.perf_counter() - t:.1f} s", flush=True)
    for itopk in (32, 64, 128):
        if deadline.over(f"cuVS's search from itopk {itopk}"):
            return
        sp = cagra.SearchParams(itopk_size=itopk)

        def run(qq, sp=sp):
            _, found = cagra.search(sp, index, cp.asarray(np.ascontiguousarray(qq) / 255.0, dtype=cp.float32), K)
            out = cp.asnumpy(found)
            return out
        row(f"cuVS's search of its graph, itopk {itopk}", run, run(xq))
    graph = getattr(index, "graph", None)
    if graph is None:
        print("  this cuVS gives no access to its graph (index.graph): the Triton rows on it skipped", flush=True)
        return
    triton_on(torch.as_tensor(cp.asarray(graph).astype(cp.int32), device=device))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    a.add_argument("--bench", action="store_true")
    a.add_argument("--n", type=int, default=200_000)
    a.add_argument("--budget", type=float, default=200)
    a.add_argument("--gaussian", action="store_true", help="Gaussian stand-in data, for a dry run")
    a.add_argument("--queries", type=int, default=5000)
    args = a.parse_args()
    if args.check:
        check()
    if args.bench:
        bench(args.n, args.budget, args.gaussian, args.queries)


if __name__ == "__main__":
    main()
