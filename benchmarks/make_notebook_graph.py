"""Writes benchmarks/notebooks/triton_graph.ipynb, for Kaggle or Colab with a T4 GPU, finishing within 5 minutes when run
with Run All: siann's latest release installed, then triton_graph_probe.py (embedded here, so that the notebook and
the script cannot drift apart): its check on small data, then the benchmark on SIFT's first 200,000 vectors, a
CAGRA graph built there and searched by a beam search in Triton, against siann's exact search on the GPU and
siann's graph search on the CPU, and where cuVS is installed, against cuVS's CAGRA on the same vectors.

    python make_notebook_graph.py
"""
import json
from pathlib import Path

from notebook_cells import BUDGET, Steps, notebook

HERE = Path(__file__).parent

INSTALL = '''
# siann; cuVS only where missing (Colab comes with it), for this CUDA, within 2 minutes or its rows are skipped
import subprocess
import sys


def pip(*args, timeout=None):
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=False, capture_output=True,
                           text=True, encoding="utf-8", timeout=timeout)
    except subprocess.TimeoutExpired:
        print(" ".join(args), "not installed within", timeout, "s", flush=True)
        return False
    print(" ".join(args), "installed" if r.returncode == 0 else
          "not installed: " + (r.stderr.strip().splitlines() or ["?"])[-1], flush=True)
    return r.returncode == 0


def works(stmt):
    return subprocess.run([sys.executable, "-c", stmt], check=False, capture_output=True).returncode == 0


pip("--upgrade", "siann", "h5py")
import siann

import torch

cuda = torch.version.cuda.split(".")[0]
print("siann", siann.__version__, "| PyTorch", torch.__version__, "for CUDA", torch.version.cuda, flush=True)
if not works("from cuvs.neighbors import cagra"):
    print("cuVS missing: installing it (Colab comes with it)", flush=True)
    pip(f"cuvs-cu{cuda}", "--extra-index-url=https://pypi.nvidia.com", timeout=120)
print("cuVS", "works" if works("from cuvs.neighbors import cagra") else "does not work: its rows are skipped")
'''


def main() -> None:
    s = Steps()
    s.md("""
# siann's graph search in Triton, on an NVIDIA GPU

Run on Colab (Runtime, Change runtime type, T4 GPU), which comes with cuVS, or on Kaggle (Settings, Accelerator,
GPU T4), where cuVS is installed if that takes under 2 minutes; with the internet on, then Run all: it finishes
within 5 minutes. It installs siann, checks the Triton beam search on small data, then downloads SIFT (about 170
MB), builds a CAGRA graph over its first 200,000 vectors on the GPU, and times the Triton search at several widths
against siann's exact search on the GPU, siann's graph search on the CPU, and cuVS's CAGRA on the same vectors
(cuVS's search of its own graph, and the Triton search of cuVS's graph), at batches of 100 and 1,000. Copy the
output of the last two steps back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann and cuVS", 2, INSTALL)
    s.write("triton_graph_probe.py", (HERE / "triton_graph_probe.py").read_text(encoding="utf-8"))
    s.shell("Check on small data", 0, "python -u triton_graph_probe.py --check")
    s.shell("Benchmark on SIFT", 3, f"python -u triton_graph_probe.py --bench --budget {BUDGET}")
    out = HERE / "notebooks" / "triton_graph.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
