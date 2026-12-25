"""Writes benchmarks/notebooks/nvidia_triton.ipynb, for Kaggle with a T4 GPU: siann's Triton graph search as Metal's
(a table of vectors already computed, one sorted merge a step) checked and timed on an NVIDIA GPU. siann from TestPyPI
(--siann-test, a development build of the commit, --sha), FAISS's GPU package and cuVS (where missing); then, in
order of what a session cut short would lose:

1. siann's NVIDIA tests (test_torch_nvidia.py, test_cuvs.py, test_cuvs_entries.py), from the repository at the
   build's commit: the kernel's results on a real GPU (through Triton's interpreter they take hours);
2. its speed at a wide search: GloVe-100 at 64 links (width about 330), the width alone against the GPU's rules on
   the same graph, interleaved, one build a step (nvidia_degree_rules.py --rows rules --builds 1), twice;
3. cuVS's graph of SIFT1M searched by cuVS and by siann (nvidia_three_way.py), the narrow case.
A last step lists every step's outcome.

The scripts are embedded, so that the notebook and the scripts cannot drift apart.

    python make_notebook_nvidia_triton.py --siann-test 4.0.0.dev35 --sha <commit>
"""
import argparse
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from make_notebook_nvidia_all import CUVS
from make_notebook_nvidia_release import SELF_CHECK, TESTS, TESTS_FETCH, check_build
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
SCRIPTS = ("timing.py", "provenance.py", "nvidia_graph.py", "nvidia_degree_rules.py", "nvidia_three_way.py")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", required=True, help="the development build on TestPyPI, such as 4.0.0.dev35")
    p.add_argument("--sha", required=True, help="the commit it was built from (its tests are run)")
    a = p.parse_args()
    check_build(a.siann_test, a.sha)
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {a.siann_test!r}", 1)
    assert install != INSTALL
    s = Steps(35 * 60)
    s.md(f"""
# siann {a.siann_test}'s Triton graph search on an NVIDIA GPU: its tests, then its speed at a wide search

Run on Kaggle (Settings, Accelerator, GPU T4; internet on), then Run all: about 30-35 minutes, the steps in order of
what a session cut short would lose (the tests first), each printing the time of day as it starts and finishes and
its progress every few minutes. Copy the whole output back. Risks named: the GloVe builds' time on the T4 was
373 s with the old kernel's calibration; with the new one it should be shorter, not measured yet.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann, FAISS and cuVS", 3, install + 'pip("h5py", "pytest")\n' + CUVS + SELF_CHECK.format(
        version=a.siann_test, sha=a.sha))
    s.code("Fetch siann's repository at the build's commit", 0, TESTS_FETCH.format(sha=a.sha))
    s.shell("siann's NVIDIA tests", 4, "python -m pytest -q -p no:cacheprovider "
            + " ".join(f"siann-src/*/python/tests/{t}" for t in TESTS))
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    for b in (1, 2):
        s.shell(f"Triton at a wide search: GloVe-100, build {b}, the width alone against the GPU's rules", 9,
                "python -u nvidia_degree_rules.py --dataset glove --n 1200000 --rows rules --builds 1 "
                "--timing-budget 300")
    s.shell("cuVS's graph of SIFT1M: cuVS's search against siann's", 5,
            "python -u nvidia_three_way.py --n 1000000 --budget 600")
    s.summary()
    out = HERE / "notebooks" / "nvidia_triton.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
