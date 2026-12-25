"""siann's graph index on an NVIDIA GPU, through siann.Index (backend="torch", kind="graph": the CAGRA graph built
there, its search widths calibrated to the recall target on 1,000 queries apart from the test queries, the GPU's
search by siann's Triton kernel; siann's own builder and search, graph_builder="siann" and graph_search="siann",
whether or not cuVS is installed), on SIFT's first --n vectors, at recall targets 0.95 and 0.99. For each: the
build's time and plan, then recall@10 on the test queries and queries per second with the path pinned
("gpu-graph", "cpu-graph"), against FAISS's GPU IVF (GpuIndexIVFFlat, 4 sqrt(n) lists as siann's,
nprobe the smallest reaching the recall siann's GPU search reached), timed after siann's rows at that target. Once:
siann's exact search on the GPU, first, and FAISS's GPU brute force, last. Rates: a warm-up call, then distinct
batches for at least MIN_TIMED seconds (FAISS's OpenMP threads set to sleep when idle).

    python nvidia_graph.py --budget 200            # on an NVIDIA GPU (Kaggle, Colab)
    SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1 python nvidia_graph.py --gaussian --n 3000 --queries 140 \\
        --calibration 40 --batches 4 16 --targets 0.9    # a dry run of this code, anywhere
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import time
import urllib.error
import urllib.request

import siann

import numpy as np
from provenance import siann_label
from timing import interleaved

K = 10
MIN_TIMED = 0.5          # seconds of timed calls per measurement, at least (shared among the interleaved rounds)
ROUNDS = 3               # interleaved rounds of every candidate at each batch size
TEXMEX_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
SIFT_URL = "http://ann-benchmarks.com/sift-128-euclidean.hdf5"


class Deadline:
    """A limit on the whole run: each step checks it first, and once past, says what it skipped."""

    def __init__(self, seconds):
        self.end = time.perf_counter() + seconds

    def over(self, what):
        if time.perf_counter() < self.end:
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


def rate(call, q, b, seconds=MIN_TIMED):
    """Queries per second: a warm-up call, then distinct batches of b for at least ``seconds``."""
    call(q[:b])
    done, start, s = 0, time.perf_counter(), b
    while time.perf_counter() - start < seconds or done == 0:
        if s + b > len(q):
            s = b
        call(q[s:s + b])
        s, done = s + b, done + b
    return done / (time.perf_counter() - start)


def compare(rows, test, batches, deadline):
    """Each row's queries per second at each batch size, the rows (label, call, found) timed together:
    timing.interleaved, ROUNDS rounds, every row in each, the order reversed every other round, each round on the
    test queries rotated alike for every row, MIN_TIMED shared among the rounds; the median round. Returns
    {label: [rate per batch size]} (nan where a batch would take more than half the queries, or the deadline
    passed)."""
    cells = {label: [] for label, _, _ in rows}
    shift = len(test) // ROUNDS
    for b in batches:
        if 2 * b > len(test) or deadline.over(f"batch {b:,} of " + ", ".join(cells)):
            for c in cells.values():
                c.append(float("nan"))
            continue
        cases = {label: (lambda r, call=call, b=b: rate(call, np.roll(test, max(r, 0) * shift, axis=0), b,
                                                         MIN_TIMED / ROUNDS)) for label, call, _ in rows}
        for label, st in interleaved(cases, ROUNDS).items():
            cells[label].append(st.median)
        print(f"    batch {b:,}: " + ", ".join(f"{label} {c[-1]:,.0f}" for label, c in cells.items())
              + f" q/s ({time.strftime('%H:%M:%S UTC', time.gmtime())})", flush=True)
    return cells


def recall(found, truth) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=200_000)
    a.add_argument("--queries", type=int, default=10_000, help="test queries plus the calibration's")
    a.add_argument("--calibration", type=int, default=1000, help="queries kept apart for calibration")
    a.add_argument("--budget", type=float, default=200)
    a.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    a.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000])
    a.add_argument("--gaussian", action="store_true", help="Gaussian stand-in data, for a dry run")
    a.add_argument("--untuned", action="store_true", help="siann's defaults, without tune=True")
    args = a.parse_args()
    deadline = Deadline(args.budget)
    t0 = time.perf_counter()
    if args.gaussian:                    # a dry run: routing timed at 1-4 queries (Triton's interpreter is slow)
        from siann import _ivf
        _ivf.ROUTE_BATCHES = (1, 2, 4)
        rng = np.random.default_rng(0)
        xb = rng.standard_normal((args.n, 16), dtype=np.float32)
        xq = rng.standard_normal((args.queries, 16), dtype=np.float32)
    else:
        xb, xq = load_sift()
    xb, xq = np.ascontiguousarray(xb[:args.n]), np.ascontiguousarray(xq[:args.queries])
    cal, test = xq[:args.calibration], xq[args.calibration:]
    import torch
    name = torch.cuda.get_device_name() if torch.cuda.is_available() else "PyTorch's CPU device"
    print(f"{name}: {'Gaussian' if args.gaussian else 'SIFT'}'s first {len(xb):,} vectors, {len(test):,} test "
          f"queries, {len(cal):,} for calibration; siann {siann_label()} "
          f"({time.perf_counter() - t0:.0f} s so far)", flush=True)
    exact = siann.Index(xb, "l2", backend="torch")
    if not args.untuned:                            # timed below: exact search measures only when asked
        exact.tune(cal)
    truth = exact.search(test, K, device="gpu").indices
    head = "".join(f"{f'batch {b:,}':>13s}" for b in args.batches)
    out = [f"\n  recall@10 and queries per second; {'':36s}{head}"]

    def group(rows):
        """The rows timed together (compare), each printed with its recall."""
        rows = [r for r in rows if r is not None]
        cells = compare(rows, test, args.batches, deadline)
        for label, _, found in rows:
            out.append(f"    {label:56s} recall {recall(found, truth):.3f}"
                       + "".join(f"{c:>13,.0f}" for c in cells[label]))
            print(out[-1], flush=True)

    faiss = Faiss(xb, test, truth, deadline)
    group([("siann's exact search on the GPU", lambda qq: exact.search(qq, K, device="gpu"), truth),
           faiss.flat_case()])
    for target in args.targets:
        if deadline.over(f"the build at {target}"):
            break
        t = time.perf_counter()
        index = siann.Index(xb, "l2", backend="torch", recall=target, kind="graph", calibration_queries=cal,
                            graph_builder="siann", graph_search="siann",    # siann alone, cuVS installed or not
                            tune=not args.untuned)
        print(f"\n  siann.Index at recall={target}, kind='graph': built in {time.perf_counter() - t:.1f} s",
              flush=True)
        print("\n".join("    " + line for line in str(index.plan).splitlines()[1:]), flush=True)
        g = index._ivf.graph
        reached, rows = None, []
        for device in ("gpu", "cpu"):
            found = index.search(test, K, path=f"{device}-graph").indices
            reached = reached or recall(found, truth)
            width = f"width {g.itopk}" if device == "gpu" else f"ef {g.ef}"
            rows.append((f"siann's graph on the {device.upper()} (target {target}, {width})",
                         lambda qq, device=device: index.search(qq, K, path=f"{device}-graph"), found))
        group(rows + [faiss.ivf_case(reached)])
    print("\n".join(out), flush=True)


class Faiss:
    """FAISS's GPU indexes, loaded when first needed: its GPU IVF at the smallest nprobe reaching a recall siann's
    GPU search reached, and its GPU brute force, each given as a row (label, call, found) to time beside siann's
    (compare); None where FAISS is missing or the deadline passed."""

    def __init__(self, xb, test, truth, deadline):
        self.xb, self.test, self.truth, self.deadline = xb, test, truth, deadline
        self.faiss = self.res = self.ivf = None
        self.missing = None

    def load(self) -> bool:
        if self.faiss is None and self.missing is None:
            try:
                import faiss
            except ImportError as e:
                self.missing = f"FAISS not available ({e})"
            else:
                if hasattr(faiss, "StandardGpuResources"):
                    self.faiss, self.res = faiss, faiss.StandardGpuResources()
                    print(f"\n  FAISS {faiss.__version__}", flush=True)
                else:
                    self.missing = "this FAISS has no GPU"
            if self.missing:
                print(f"\n  {self.missing}: its rows skipped", flush=True)
        return self.faiss is not None

    def flat_case(self):
        if self.deadline.over("FAISS's GPU brute force") or not self.load():
            return None
        flat = self.faiss.GpuIndexFlatL2(self.res, self.xb.shape[1])
        flat.add(self.xb)
        return ("FAISS's GPU brute force (GpuIndexFlatL2)", lambda qq: flat.search(qq, K), flat.search(self.test, K)[1])

    def ivf_case(self, reached: float):
        if self.deadline.over("FAISS's GPU IVF") or not self.load():
            return None
        from siann._ivf import default_nlist
        faiss, test, truth = self.faiss, self.test, self.truth
        nlist = default_nlist(len(self.xb))
        if self.ivf is None:
            t = time.perf_counter()
            self.ivf = faiss.GpuIndexIVFFlat(self.res, self.xb.shape[1], nlist, faiss.METRIC_L2)
            self.ivf.train(self.xb)
            self.ivf.add(self.xb)
            print(f"  FAISS's GPU IVF: {nlist:,} lists, trained and filled in {time.perf_counter() - t:.1f} s",
                  flush=True)
        ivf = self.ivf
        lo, hi = 0, 1
        while True:                                        # nprobe doubles until siann's recall is reached
            ivf.nprobe = hi
            if recall(ivf.search(test, K)[1], truth) >= reached or hi >= min(nlist, 2048):
                break
            lo, hi = hi, min(2 * hi, nlist, 2048)
        while hi - lo > 1:                                 # then a bisection
            mid = (lo + hi) // 2
            ivf.nprobe = mid
            if recall(ivf.search(test, K)[1], truth) >= reached:
                hi = mid
            else:
                lo = mid
        ivf.nprobe = hi
        return (f"FAISS's GPU IVF (GpuIndexIVFFlat), nprobe {hi} (siann's {reached:.3f})",
                lambda qq: ivf.search(qq, K), ivf.search(test, K)[1])


if __name__ == "__main__":
    main()
