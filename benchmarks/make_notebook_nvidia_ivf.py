"""Writes benchmarks/notebooks/nvidia_ivf.ipynb, for Kaggle or Colab with a T4 GPU, finishing within 5 minutes when
run with Run All: siann installed as for nvidia_exact.ipynb (its latest wheel, the main branch's Python files laid
over it; FAISS's GPU package), then nvidia_ivf.py and nvidia_graph.py, whose helpers it uses (embedded here, so
that the notebook and the scripts cannot drift apart): siann's IVF on the GPU, by its Triton scan and by PyTorch's
built-in operations, checked against its CPU IVF, then timed on SIFT's first 200,000 vectors against FAISS's GPU
IVF at the same recall.

    python make_notebook_nvidia_ivf.py
"""
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from notebook_cells import BUDGET, Steps, notebook

HERE = Path(__file__).parent


def main() -> None:
    s = Steps()
    s.md("""
# siann's IVF on an NVIDIA GPU, against FAISS

Run on Kaggle (Settings, Accelerator, GPU T4) or Colab (Runtime, Change runtime type, T4 GPU), with the internet
on, then Run all: it finishes within 5 minutes. It installs siann (its latest wheel, with the main branch's
Python files) and FAISS's GPU package, checks siann's two GPU scans of the IVF (its Triton kernel, and PyTorch's
built-in operations) against its CPU IVF on small data, then downloads SIFT (about 170 MB) and times them on the
lists `siann.Index` builds over its first 200,000 vectors at recall targets 0.95 and 0.99, against siann's IVF on
the CPU and FAISS's GPU IVF at the same recall, at single queries and batches of 100 and 1,000; last, the graph build's step (each
vector's 64 nearest) by the IVF against exact search. Copy the output of the last step back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann and FAISS", 2, INSTALL + 'pip("h5py")\n')
    s.write("timing.py", (HERE / "timing.py").read_text(encoding="utf-8"))
    s.write("provenance.py", (HERE / "provenance.py").read_text(encoding="utf-8"))   # which siann ran
    s.write("nvidia_graph.py", (HERE / "nvidia_graph.py").read_text(encoding="utf-8"))
    s.write("nvidia_ivf.py", (HERE / "nvidia_ivf.py").read_text(encoding="utf-8"))
    s.shell("Check and benchmark", 3, f"python -u nvidia_ivf.py --budget {BUDGET}")
    out = HERE / "notebooks" / "nvidia_ivf.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
