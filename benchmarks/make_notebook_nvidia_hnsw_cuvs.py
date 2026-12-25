"""Writes benchmarks/notebooks/nvidia_hnsw_cuvs.ipynb, for Kaggle with a T4 GPU: FAISS's HNSW graph carried to cuVS by
siann and searched there by cuVS, against cuVS's own graph of the same vectors (nvidia_hnsw_cuvs.py), on SIFT1M.
siann from TestPyPI (--siann-test, a development build), FAISS's GPU package and cuVS (where missing); then the
script's steps, each a few minutes and each saving what it made, the first comparison as soon as one graph of each
kind exists (a session cut short keeps it), the second builds after. A last step lists every step's outcome.

The scripts are embedded, so that the notebook and the scripts cannot drift apart.

    python make_notebook_nvidia_hnsw_cuvs.py --siann-test 4.0.0.dev34 --sha <commit>
"""
import argparse
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from make_notebook_nvidia_all import CUVS
from make_notebook_nvidia_release import SELF_CHECK, check_build
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
SCRIPTS = ("timing.py", "provenance.py", "nvidia_graph.py", "nvidia_hnsw_cuvs.py")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", required=True, help="the development build on TestPyPI, such as 4.0.0.dev34")
    p.add_argument("--sha", required=True, help="the commit it was built from")
    a = p.parse_args()
    check_build(a.siann_test, a.sha)
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {a.siann_test!r}", 1)
    assert install != INSTALL
    s = Steps(25 * 60)
    s.md(f"""
# FAISS's HNSW graph on an NVIDIA GPU: carried to cuVS by siann {a.siann_test}, against cuVS's own graph

Run on Kaggle (Settings, Accelerator, GPU T4; internet on), then Run all: about 20-25 minutes, every step a few
minutes, each printing the time of day as it starts and finishes. The first comparison comes as soon as one graph
of each kind exists; the second builds follow, then the comparison of all four. Copy the whole output back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann, FAISS and cuVS", 3, install + CUVS + SELF_CHECK.format(version=a.siann_test, sha=a.sha))
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    s.shell("SIFT1M and its exact neighbors", 3, "python -u nvidia_hnsw_cuvs.py data")
    s.shell("cuVS's graph, build 1", 2, "python -u nvidia_hnsw_cuvs.py cuvs 1")
    s.shell("FAISS's HNSW, build 1, carried to cuVS by siann", 4, "python -u nvidia_hnsw_cuvs.py faiss 1")
    s.shell("cuVS's search of both graphs, one build each", 3, "python -u nvidia_hnsw_cuvs.py compare --budget 300")
    s.shell("cuVS's graph, build 2", 2, "python -u nvidia_hnsw_cuvs.py cuvs 2")
    s.shell("FAISS's HNSW, build 2, carried to cuVS by siann", 4, "python -u nvidia_hnsw_cuvs.py faiss 2")
    s.shell("cuVS's search of all four graphs", 4, "python -u nvidia_hnsw_cuvs.py compare --budget 400")
    s.summary()
    out = HERE / "notebooks" / "nvidia_hnsw_cuvs.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
