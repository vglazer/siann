"""Writes benchmarks/colab/triton_graph.ipynb, for Kaggle or Colab with a T4 GPU, finishing within 5 minutes when run
with Run All: siann's latest release installed, then triton_graph_probe.py (embedded here, so that the notebook and
the script cannot drift apart): its check on small data, then the benchmark on SIFT's first 200,000 vectors, a
CAGRA graph built there and searched by a beam search in Triton, against siann's exact search on the GPU and
siann's graph search on the CPU.

    python make_colab_graph.py
"""
import json
from pathlib import Path

from colab_cells import BUDGET, Steps, notebook

HERE = Path(__file__).parent

INSTALL = '''
import subprocess
import sys

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "siann", "h5py"], check=False,
                   capture_output=True, text=True)
print("siann installed" if r.returncode == 0 else "not installed: " + (r.stderr.strip().splitlines() or ["?"])[-1])
import siann
import torch

print("siann", siann.__version__, "| PyTorch", torch.__version__, "for CUDA", torch.version.cuda)
'''


def main() -> None:
    s = Steps()
    s.md("""
# siann's graph search in Triton, on an NVIDIA GPU

Run on Kaggle (Settings, Accelerator, GPU T4) or Colab (Runtime, Change runtime type, T4 GPU), with the internet
on, then Run all: it finishes within 5 minutes. It installs siann, checks the Triton beam search on small data,
then downloads SIFT (about 170 MB), builds a CAGRA graph over its first 200,000 vectors on the GPU, and times the
Triton search at several widths against siann's exact search on the GPU and siann's graph search on the CPU, at
batches of 100 and 1,000. Copy the output of the last two steps back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann", 1, INSTALL)
    s.write("triton_graph_probe.py", (HERE / "triton_graph_probe.py").read_text(encoding="utf-8"))
    s.shell("Check on small data", 0, "python -u triton_graph_probe.py --check")
    s.shell("Benchmark on SIFT", 3, f"python -u triton_graph_probe.py --bench --budget {BUDGET}")
    out = HERE / "colab" / "triton_graph.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
