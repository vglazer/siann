"""Writes benchmarks/notebooks/nvidia_cuda.ipynb, for Kaggle with a T4 GPU: the experiment that decides whether
siann's NVIDIA graph search should be CUDA (siann.cuda_graph, the Metal kernel's design compiled through NVRTC)
rather than Triton. siann from TestPyPI (--siann-test, a development build of the commit --sha), cuda_graph.py added to
the installed package, then, most important first: CuPy and NVRTC on the platform, the kernel compiled and run on
random data; on GloVe-100 (1.18M, cosine, the hard case) and then SIFT1M, the graph built on the GPU, the CUDA search
against the CPU's at a dozen widths (nvidia_gpu_check.py's criteria), and CUDA, Triton and cuVS timed on the same
graph at the same widths by batch size, interleaved (nvidia_cuda_graph.py). Every step reports as it goes; a last
step lists every step's outcome.

    python make_notebook_nvidia_cuda.py --siann-test 4.0.0.dev38 --sha <commit>
"""
import argparse
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from make_notebook_nvidia_all import CUVS
from make_notebook_nvidia_release import SELF_CHECK, check_build
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
SCRIPTS = ("timing.py", "provenance.py", "nvidia_graph.py", "nvidia_degree_rules.py", "nvidia_gpu_check.py",
           "nvidia_cuda_graph.py")
# the widths timed: about the calibrated width for recall 0.95 at 64 links, and a narrower one
WIDTHS = {"glove": (128, 332), "sift": (32, 64)}

ADD_KERNEL = '''
# siann.cuda_graph, which the installed build does not have, added to it (the branch's file, verbatim)
from pathlib import Path

import siann

source = {source}
target = Path(siann.__file__).parent / "cuda_graph.py"
target.write_text(source, encoding="utf-8", newline="\\n")
print(f"wrote {{target}}: {{len(source.splitlines())}} lines", flush=True)
'''


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", required=True, help="the development build on TestPyPI, such as 4.0.0.dev38")
    p.add_argument("--sha", required=True, help="the commit it was built from")
    a = p.parse_args()
    check_build(a.siann_test, a.sha)
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {a.siann_test!r}", 1)
    assert install != INSTALL
    kernel = (HERE.parent / "python" / "siann" / "cuda_graph.py").read_text(encoding="utf-8")
    s = Steps(30 * 60)
    s.md(f"""
# siann's graph search in CUDA against Triton and cuVS, on an NVIDIA GPU

siann {a.siann_test} with `siann.cuda_graph` added (the Metal kernel's design translated to CUDA, compiled at run time
through NVRTC). Run on Kaggle (Settings, Accelerator, GPU T4; internet on), then Run all: about 30 minutes, most
important first (the platform, then GloVe-100, the hard case, then SIFT1M); if Run all stops partway, run the resume
cell near the end. Each width of the correctness check runs in a process of its own with a time limit, so a hang costs
one width and is named. Risk not covered by earlier sessions: CuPy's NVRTC on Kaggle's image (the first step checks
it). Copy the whole output back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    s.code("Install siann, FAISS and cuVS", 3, install + 'pip("h5py")\n' + CUVS + SELF_CHECK.format(
        version=a.siann_test, sha=a.sha))
    s.code("Add siann.cuda_graph to the installed siann", 0, ADD_KERNEL.format(source=json.dumps(kernel)))
    for name in SCRIPTS:
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    s.shell("CuPy and NVRTC; the CUDA kernel compiled and run on random data", 1, "python -u nvidia_cuda_graph.py env")
    for name in ("glove", "sift"):
        s.shell(f"{name}: the graph built on the GPU, exact neighbors of 10,000 queries", 3,
                f"SIANN_CHECK_Q=10000 python -u nvidia_gpu_check.py build {name}")
        s.shell(f"{name}: the CUDA search against the CPU's, a dozen widths, 1,000 queries", 5,
                f"python -u nvidia_cuda_graph.py check {name}")
        s.shell(f"{name}: CUDA, Triton and cuVS at widths {', '.join(map(str, WIDTHS[name]))}, by batch size", 6,
                f"python -u nvidia_cuda_graph.py time {name} {' '.join(map(str, WIDTHS[name]))}")
    s.summary()
    out = HERE / "notebooks" / "nvidia_cuda.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
