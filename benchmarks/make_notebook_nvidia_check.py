"""Writes benchmarks/notebooks/nvidia_check.ipynb, for Kaggle with a T4 GPU: the correctness check a change to siann's
GPU kernels needs before it counts as done, and the record it earns (benchmarks/results/gpu_verified.json, whose
test fails on main for a kernel no GPU has verified). siann from TestPyPI (--siann-test, a development build of the
commit --sha), then, most important first: siann's NVIDIA tests; the platform's versions against those last verified;
the Triton graph search against the CPU's at a dozen widths, every query, on GloVe-100 (1.18M, cosine) and SIFT1M,
each width in a process of its own with a time limit (nvidia_gpu_check.py), the two datasets side by side, one per
T4 (notebook_run.run_jobs); the record to add. Every step reports as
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
from nvidia_gpu_check import DATASETS  # the datasets the record requires

HERE = Path(__file__).parent
SCRIPTS = ("platforms.json", "timing.py", "provenance.py", "nvidia_graph.py", "nvidia_degree_rules.py",
           "nvidia_gpu_check.py")


def steps(version: str, sha: str) -> Steps:
    """The notebook's steps for the development build ``version`` of commit ``sha`` (main checks the build first)."""
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {version!r}", 1)
    assert install != INSTALL
    s = Steps(18 * 60)
    s.md(f"""
# siann {version} on an NVIDIA GPU: the correctness check of its GPU kernels

Run on Kaggle (Settings, Accelerator, GPU T4 x2; internet on), then Run all: about 15 minutes, most important first,
every step a few minutes with a heartbeat while it is silent. GloVe and SIFT are built and checked side by side, one
per T4, every line labeled with its dataset and GPU (with one GPU they run one after the other, about 7 minutes
more). Each width of the search runs in a process of its own with a time limit (180 s; the slowest width took 48 s
on 2026-12-26, alone): a hang costs one width and is named. Risk: side by side the two checks share Kaggle's four
CPU cores for the CPU's reference search; a width near the limit would show it. The last step prints the record to
add to `benchmarks/results/gpu_verified.json` (outcome pass or fail). Copy the whole output back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    s.code("Install siann, FAISS and cuVS", 3, install + CUVS + SELF_CHECK.format(version=version, sha=sha))
    s.code("Fetch siann's repository at the build's commit", 0, TESTS_FETCH.format(sha=sha))
    s.shell("siann's NVIDIA tests", 4, "python -m pytest -v -p no:cacheprovider "
            + " ".join(f"siann-src/*/python/tests/{t}" for t in TESTS))
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    s.shell("The platform's versions against those last verified", 0, "python -u nvidia_gpu_check.py versions")
    s.parallel("GloVe and SIFT: the graphs built on the GPUs, exact neighbors", 2,
               [(name, f"python -u nvidia_gpu_check.py build {name}") for name in DATASETS])
    s.parallel("GloVe and SIFT: the Triton graph search against the CPU's, a dozen widths, every query", 5,
               [(name, f"python -u nvidia_gpu_check.py check {name}") for name in DATASETS])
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
