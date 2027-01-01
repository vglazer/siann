"""siann's Triton graph search checked on a real NVIDIA GPU, in short steps that each save what they made (the
correctness notebook, make_notebook_nvidia_check.py, runs them): the platform's versions against the ones siann was
last verified with; each dataset's graph built on the GPU and its queries' exact neighbors; the search at a dozen
widths (powers of two, widths off multiples of 16, wider than 512), every query, each width in a process of its own
with a time limit, against siann's CPU search of the same graph; the record of what was verified, to add to
benchmarks/results/gpu_verified.json.

    python nvidia_gpu_check.py versions
    python nvidia_gpu_check.py build glove          # GloVe-100 (1.18M, cosine), then: build sift (SIFT1M, L2)
    python nvidia_gpu_check.py check glove
    python nvidia_gpu_check.py record <commit> <build>

A width passes if its search finishes within its limit, every id is a row of the data and unique within its query,
and, from width COMPARABLE on, its recall@10 is within TOLERANCE of the CPU search's at the same width. The two
start from different vectors (the GPU from as many as its width, the CPU from at least 16 entries of its own), so
below COMPARABLE (twice the CPU's 16) their recalls are not compared: there the CPU's head start shows (GloVe at
width 10, 2026-12-26: 0.575 on the CPU, 0.528 on the GPU), and only time, validity and uniqueness are checked."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path("gpu_check")
TESTS_PASSED = "tests_passed"   # written by the notebook's test step when siann's NVIDIA tests all passed
COVERAGE_SHARES = 2           # kernel_coverage.py's shares, one per T4 (Kaggle's GPU T4 x2)
DATASETS = ("glove", "sift")   # the record passes only with every one checked (the notebook checks them side by side)
DEVICE = __import__("os").environ.get("SIANN_CHECK_DEVICE", "cuda")      # "cpu" for a dry run through the interpreter
SIZE = int(__import__("os").environ.get("SIANN_CHECK_N", "0"))            # the first SIZE vectors (0: all)
QUERIES = int(__import__("os").environ.get("SIANN_CHECK_Q", "1000"))
WIDTHS = tuple(int(w) for w in __import__("os").environ.get(
    "SIANN_CHECK_WIDTHS", "10,16,37,64,100,128,160,200,257,332,500,700,1000").split(","))
LIMIT = 180              # seconds for one width: loading the graph, compiling, the GPU search and the CPU's (runs vary up to 2x)
TOLERANCE = 0.03
COMPARABLE = 32          # the width from which the GPU's and the CPU's recalls are compared
# the versions every run of siann's uses (platforms.json, written beside this script by the notebook)
_PLATFORM = json.loads((Path(__file__).parent / "platforms.json").read_text(encoding="utf-8"))
EXPECTED = {k: _PLATFORM[k] for k in ("torch", "triton", "cuvs")}
KERNELS = ("triton_graph.py", "triton_kernels.py", "ivf_triton.py", "cuda_graph.py")


def stamp() -> str:
    return time.strftime("%H:%M:%S UTC", time.gmtime())


def versions() -> None:
    import siann

    import torch
    import triton
    found = {"siann": siann.__version__, "triton": triton.__version__, "torch": torch.__version__}
    try:
        import cuvs
        found["cuvs"] = cuvs.__version__
    except ImportError:
        found["cuvs"] = "not installed"
    found["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    for k, v in found.items():
        want = EXPECTED.get(k)
        note = "" if want is None else (" (as expected)" if v.startswith(want) else f" (DIFFERS: expected {want}, "
                                        "benchmarks/platforms.json)")
        print(f"{k}: {v}{note}", flush=True)


def load(name: str) -> tuple[np.ndarray, np.ndarray, str]:
    if name == "glove":
        from nvidia_degree_rules import load_glove
        xb, xq = load_glove()
        xb = xb / np.linalg.norm(xb, axis=1, keepdims=True)
        xq = xq / np.linalg.norm(xq, axis=1, keepdims=True)
        return np.ascontiguousarray(xb, dtype=np.float32), np.ascontiguousarray(xq[:QUERIES], dtype=np.float32), "l2"
    from nvidia_graph import load_sift
    xb, xq = load_sift()
    return np.ascontiguousarray(xb, dtype=np.float32), np.ascontiguousarray(xq[:QUERIES], dtype=np.float32), "l2"


def build(name: str) -> None:
    import siann
    from siann._graph_build import build_links
    WORK.mkdir(exist_ok=True)
    xb, xq, metric = load(name)
    if SIZE:
        xb = np.ascontiguousarray(xb[:SIZE])
    print(f"{stamp()} {name}: {len(xb):,} x {xb.shape[1]}, {len(xq):,} queries; building the graph", flush=True)
    t = time.time()
    links, _ = build_links(xb, metric, 64, device="gpu" if DEVICE == "cuda" else "cpu",
                           gpu="torch" if DEVICE == "cuda" else None)
    print(f"{stamp()} graph built in {time.time() - t:.0f} s: {links.shape}", flush=True)
    t = time.time()
    truth = (siann.Index(xb, metric, backend="torch").search(xq, 10, device="gpu") if DEVICE == "cuda"
             else siann.Index(xb, metric).search(xq, 10)).indices
    print(f"{stamp()} exact neighbors in {time.time() - t:.0f} s", flush=True)
    np.savez(WORK / f"{name}.npz", xb=xb, xq=xq, links=links, truth=truth, metric=np.array(metric))


def search_one(name: str, width: int) -> None:
    """One width's GPU and CPU searches (run in a process of its own by ``check``): a JSON line."""
    from siann import triton_graph as tg
    from siann._cpu import graph_candidates

    import torch
    d = np.load(WORK / f"{name}.npz")
    xb, xq, links, truth, metric = d["xb"], d["xq"], d["links"], d["truth"], str(d["metric"])
    t = time.time()
    found = tg.search(torch.from_numpy(np.array(xb)).to(DEVICE), torch.from_numpy(np.array(links)).to(DEVICE),
                      tg.entries(len(xb), width, DEVICE), xq, 10, width, metric)
    seconds = time.time() - t
    cpu = np.asarray(graph_candidates(xb, np.ascontiguousarray(links, dtype=np.int64), metric, xq, 10, width))[:, :10]

    def recall(f):
        return float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(f, truth, strict=True)]))
    valid = bool(((found >= 0) & (found < len(xb))).all())
    unique = bool(all(len(set(r)) == len(r) for r in found))
    print(json.dumps({"width": width, "seconds": round(seconds, 1), "valid": valid, "unique": unique,
                      "recall_gpu": round(recall(found), 4), "recall_cpu": round(recall(cpu), 4)}), flush=True)


def check(name: str) -> None:
    results = []
    for width in WIDTHS:
        r = _limited(name, width)
        results.append(r)
        ok = r.get("pass", False)
        print(f"{stamp()} {name} width {width:4d}: {'pass' if ok else 'FAIL'}: {r.get('why', '')}", flush=True)
    save_results(name, results)
    print(f"{stamp()} {name}: {sum(r.get('pass', False) for r in results)} of {len(results)} widths pass", flush=True)
    if not all(r.get("pass", False) for r in results):
        sys.exit(1)                           # a failing width fails the step, so the summary shows it


def _limited(name: str, width: int) -> dict:
    """``search_one`` in a process of its own, stopped after LIMIT seconds (a hang costs one width, and is named)."""
    try:
        r = subprocess.run([sys.executable, "-u", __file__, "search_one", name, str(width)], capture_output=True,
                           text=True, encoding="utf-8", timeout=LIMIT, check=False)
    except subprocess.TimeoutExpired:
        return {"width": width, "pass": False, "why": f"no result within {LIMIT} s (a hang, or far too slow)"}
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("{")), None)
    stats = "; ".join(ln for ln in r.stdout.splitlines() if ln.startswith(("STATS", "DUMP", "PROBE")))
    if line is None:
        tail = (r.stderr.strip().splitlines() or ["no output"])[-1]
        return {"width": width, "pass": False, "why": f"exit {r.returncode}: {tail}"}
    res = json.loads(line)
    gap = res["recall_cpu"] - res["recall_gpu"]
    res["pass"] = res["valid"] and res["unique"] and (width < COMPARABLE or gap <= TOLERANCE)
    res["why"] = (f"{res['seconds']} s; recall {res['recall_gpu']} on the GPU, {res['recall_cpu']} on the CPU"
                  f"{' (not compared below width ' + str(COMPARABLE) + ')' if width < COMPARABLE else ''}; ids "
                  f"{'valid' if res['valid'] else 'OUT OF RANGE'}, {'unique' if res['unique'] else 'REPEATED'}"
                  + (f"; {stats}" if stats else ""))
    return res


def save_results(name: str, results: list[dict]) -> None:
    """One dataset's widths, in a file of its own: the datasets are checked side by side, one per GPU, and a file
    they shared (read, updated, written) could lose one's results."""
    WORK.mkdir(exist_ok=True)
    (WORK / f"results_{name}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


def load_results() -> tuple[dict, bool]:
    """Every dataset's widths, and whether the record may pass: every dataset in DATASETS checked, every width passed
    (a dataset missing, its check never finished, fails the record rather than leaving it out)."""
    results = {name: json.loads((WORK / f"results_{name}.json").read_text(encoding="utf-8"))
               for name in DATASETS if (WORK / f"results_{name}.json").exists()}
    cuda = {name: json.loads((WORK / f"cuda_check_{name}.json").read_text(encoding="utf-8"))
            for name in DATASETS if (WORK / f"cuda_check_{name}.json").exists()}   # nvidia_cuda_graph.py check
    passed = (set(results) == set(DATASETS) == set(cuda)
              and all(r.get("pass", False) for rs in (*results.values(), *cuda.values()) for r in rs))
    return results, passed


def coverage() -> tuple[bool, str]:
    """Whether kernel_coverage.py's runs on this machine (written beside this script by the notebook) all ran and
    passed: the CPU against siann's NumPy reference (the anchor), then the NVIDIA shares against the CPU. The record
    passes only with both: every CPU path, and every Triton kernel at odd dimensions."""
    try:
        import kernel_coverage
        cpu_passed, cpu_lines = kernel_coverage.summary(1, "cpu")
        gpu_passed, gpu_lines = kernel_coverage.summary(COVERAGE_SHARES, "nvidia")
    except (ImportError, SystemExit) as e:                    # not written, or a share's results missing
        print(f"{stamp()} coverage not run: {e}", flush=True)
        return False, "not run"
    how = f"{cpu_lines[-1]}; {gpu_lines[-1]}"
    print(f"{stamp()} {how}", flush=True)
    return cpu_passed and gpu_passed, how


def record(commit: str, build_name: str) -> None:
    import siann

    import torch
    import triton
    results, passed = load_results()
    if set(results) != set(DATASETS):
        print(f"{stamp()} not checked: {', '.join(sorted(set(DATASETS) - set(results)))}", flush=True)
    covered, how = coverage()
    tested = (WORK / TESTS_PASSED).exists()
    if not tested:
        print(f"{stamp()} siann's NVIDIA tests did not pass (or did not run): the record fails", flush=True)
    passed = passed and covered and tested
    where = Path(siann.__file__).parent
    entry = {"commit": commit, "build": build_name, "date": time.strftime("%Y-%m-%d", time.gmtime()),
             "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (a dry run)",
             "triton": triton.__version__,
             "outcome": "pass" if passed else "fail",
             "evidence": f"make_notebook_nvidia_check.py: {', '.join(results)}; widths {list(WIDTHS)}, Triton and CUDA; "
                         f"kernel_coverage.py: {how}"}
    files = {f"python/siann/{k}": [{"sha256": hashlib.sha256((where / k).read_bytes()).hexdigest(), **entry}]
             for k in KERNELS}
    print(f"{stamp()} outcome: {entry['outcome']}; the record to add to benchmarks/results/gpu_verified.json:", flush=True)
    print("GPU-VERIFIED " + json.dumps(files), flush=True)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    step, *args = sys.argv[1:]
    {"versions": versions, "build": build, "check": check, "search_one": lambda n, w: search_one(n, int(w)),
     "record": record}[step](*args)
