"""Writes benchmarks/notebooks/nvidia_check.ipynb, for Kaggle with a T4 GPU: the correctness check a change to siann's
GPU kernels needs before it counts as done, and the record it earns (benchmarks/results/gpu_verified.json, whose
test fails on main for a kernel no GPU has verified). siann from TestPyPI (--siann-test, a development build of the
commit --sha), then, most important first: siann's NVIDIA tests; the platform's versions against those last verified;
the Triton graph search against the CPU's at a dozen widths, every query, on GloVe-100 (1.18M, cosine) and SIFT1M,
each width in a process of its own with a time limit (nvidia_gpu_check.py), the two datasets side by side, one per
T4 (notebook_run.run_jobs); every Triton kernel at real size and odd dimensions against the CPU (kernel_coverage.py,
its units shared over both T4s); the record to add, passing only if all of it passed. Every step reports as
it goes (notebook_run's heartbeat and the kernels' diagnostics on); a last step lists every step's outcome.

    python make_notebook_nvidia_check.py --siann-test 4.0.0.dev36 --sha <commit>
"""
import argparse
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from make_notebook_nvidia_all import CUVS
from make_notebook_nvidia_release import SELF_CHECK, TESTS, TESTS_FETCH, check_build
from notebook_cells import Steps, notebook
from nvidia_gpu_check import (  # what the record requires
    COVERAGE_SHARES,
    DATASETS,
    TESTS_PASSED,
)

HERE = Path(__file__).parent
SCRIPTS = ("platforms.json", "timing.py", "provenance.py", "nvidia_graph.py", "nvidia_degree_rules.py",
           "nvidia_gpu_check.py", "nvidia_cuda_graph.py", "shares.py", "kernel_coverage.py", "nvidia_files.py",
           "nvidia_shared_memory.py")


def steps(version: str, sha: str) -> Steps:
    """The notebook's steps for the development build ``version`` of commit ``sha`` (main checks the build first)."""
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {version!r}", 1)
    assert install != INSTALL
    s = Steps(40 * 60)
    s.md(f"""
# siann {version} on an NVIDIA GPU: the correctness check of its GPU kernels

Run on Kaggle (Settings, Accelerator, GPU T4 x2; internet on), then Run all: about 33 minutes (28 in both runs of 2026-12-31, before the CUDA kernel's check), most important first,
every step a few minutes with a heartbeat while it is silent. After siann's NVIDIA tests (its L1 graph searches
among them), two short checks: exact search on a T4 almost full (2M vectors, a filler leaving 1 GiB: each call sized
from the memory free, where a quarter of the GPU's memory per call ran out on 2026-12-24), under a minute; cuVS
26.06 loading the float16, int8 and uint8 files siann.convert writes (format 5), SIFT's first 200,000 downloaded
through nvidia_graph's helper, 1-2 minutes. Then siann's CPU is checked against its NumPy reference
(siann._reference: every CPU path, the same grid as the GPU's below; about 11 minutes, the longest step): the GPU is
then held to a CPU checked on this machine. GloVe and SIFT are built and checked side by side, one
per T4, every line labeled with its dataset and GPU (with one GPU they run one after the other, about 7 minutes
more). Each width of the search runs in a process of its own with a time limit (180 s; the slowest width took 48 s
on 2026-12-26, alone): a hang costs one width and is named. Risk: side by side the two checks share Kaggle's four
CPU cores for the CPU's reference search; a width near the limit would show it. The CUDA graph search (siann's
default on NVIDIA where CuPy is installed) gets the same check at the same widths. Then every Triton kernel (exact,
selection, IVF scan, graph search) at dimensions 1 to 960 against the CPU, 143 units shared over both T4s, each in a
process the share restarts after a crash or a unit past 300 s (its stack printed first), and the CUDA graph kernel
held to siann's NumPy reference (the same vectors and expansions, query for query): about 5 minutes. The last step prints the record to add to
`benchmarks/results/gpu_verified.json` (outcome pass only if the tests' steps, both datasets and both coverages, the
CPU's and the GPU's, passed).
Copy the whole output back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    s.code("Install siann, FAISS and cuVS", 3, install + CUVS + SELF_CHECK.format(version=version, sha=sha))
    s.code("Fetch siann's repository at the build's commit", 0, TESTS_FETCH.format(sha=sha))
    s.shell("siann's NVIDIA tests", 4, "python -m pytest -v -p no:cacheprovider "
            + " ".join(f"siann-src/*/python/tests/{t}" for t in TESTS)
            + f" && mkdir -p gpu_check && touch gpu_check/{TESTS_PASSED}")   # the record passes only with it
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    s.shell("The platform's versions against those last verified", 0, "python -u nvidia_gpu_check.py versions")
    s.shell("Exact search on a GPU almost full: each call sized from the memory free (2M vectors, 1 GiB left free)", 1,
            "python -u nvidia_shared_memory.py")
    s.shell("cuVS loads and searches siann.convert's float16, int8 and uint8 files (format 5, Kaggle's cuVS)", 2,
            "python -u nvidia_files.py --only convert --n 200000")
    s.shell("siann's CPU against its NumPy reference, every CPU path: the anchor the GPU is held to", 11,
            "python -u kernel_coverage.py run --backend cpu --share 1/1 && "
            "python -u kernel_coverage.py merge --backend cpu --shares 1")
    s.parallel("GloVe and SIFT: the graphs built on the GPUs, exact neighbors", 2,
               [(name, f"python -u nvidia_gpu_check.py build {name}") for name in DATASETS])
    s.parallel("GloVe and SIFT: the Triton graph search against the CPU's, a dozen widths, every query", 3,
               [(name, f"python -u nvidia_gpu_check.py check {name}") for name in DATASETS])
    s.parallel("GloVe and SIFT: the CUDA graph search against the CPU's, the same widths, every query", 3,
               [(name, f"python -u nvidia_cuda_graph.py check {name}") for name in DATASETS])
    s.shares("Every Triton kernel at odd dimensions against the CPU, units shared over both GPUs", 5,
             "python -u kernel_coverage.py run", n=COVERAGE_SHARES)
    s.shell("The coverage, merged: every unit and every kernel", 0,
            f"python -u kernel_coverage.py merge --shares {COVERAGE_SHARES}")
    s.shell("The record for gpu_verified.json", 0, f"python -u nvidia_gpu_check.py record {sha[:7]} {version}")
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", required=True, help="the development build on TestPyPI, such as 4.0.0.dev36")
    p.add_argument("--sha", required=True, help="the commit it was built from")
    a = p.parse_args()
    check_build(a.siann_test, a.sha)
    s = steps(a.siann_test, a.sha)
    out = HERE / "notebooks" / "nvidia_check.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
