"""Writes benchmarks/notebooks/nvidia_graph.ipynb, for Kaggle or Colab with a T4 GPU, finishing within 5 minutes when
run with Run All: siann installed as for nvidia_exact.ipynb (its latest wheel, the main branch's Python files laid
over it; FAISS's GPU package), then nvidia_graph.py (embedded here, so that the notebook and the script cannot
drift apart): siann.Index's graph index on SIFT's first 200,000 vectors, built and calibrated on the GPU, searched
there by siann's Triton kernel and on the CPU, against FAISS's GPU IVF at the same recall.

    python make_notebook_nvidia_graph.py
"""
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from notebook_cells import BUDGET, Steps, notebook

HERE = Path(__file__).parent


def main() -> None:
    s = Steps()
    s.md("""
# siann's graph index on an NVIDIA GPU, against FAISS

Run on Kaggle (Settings, Accelerator, GPU T4) or Colab (Runtime, Change runtime type, T4 GPU), with the internet
on, then Run all: it finishes within 5 minutes. It installs siann (its latest wheel, with the main branch's
Python files) and FAISS's GPU package, downloads SIFT (about 170 MB), and builds siann.Index's graph index
(`backend="torch"`, `kind="graph"`) over its first 200,000 vectors at recall targets 0.95 and 0.99: the graph built on
the GPU, its search widths calibrated, searched by siann's Triton kernel on the GPU and by siann's Rust code on the
CPU, each device pinned, against FAISS's GPU IVF at the recall siann reached and both libraries' GPU brute force,
at single queries and batches of 100 and 1,000. Copy the output of the last step back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann and FAISS", 2, INSTALL + 'pip("h5py")\n')
    s.write("timing.py", (HERE / "timing.py").read_text(encoding="utf-8"))
    s.write("provenance.py", (HERE / "provenance.py").read_text(encoding="utf-8"))   # which siann ran
    s.write("nvidia_graph.py", (HERE / "nvidia_graph.py").read_text(encoding="utf-8"))
    s.shell("Build and benchmark", 3, f"python -u nvidia_graph.py --budget {BUDGET}")
    out = HERE / "notebooks" / "nvidia_graph.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
