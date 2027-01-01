"""Writes benchmarks/notebooks/nvidia_cuvs.ipynb, for Kaggle or Colab with a T4 GPU, finishing within 5 minutes when
run with Run All: siann installed as for nvidia_exact.ipynb (its latest wheel, the main branch's Python files laid
over it), cuVS where missing (Colab comes with it), then nvidia_cuvs.py and nvidia_graph.py, whose helpers it
uses (embedded here, so that the notebook and the scripts cannot drift apart): cuVS as siann's plug-in, building
and searching graphs through siann.Index, against siann's own builder and Triton search.

    python make_notebook_nvidia_cuvs.py
"""
import json
from pathlib import Path

from make_notebook_nvidia import FILES
from notebook_cells import BUDGET, Steps, notebook

HERE = Path(__file__).parent

INSTALL = f'''
# siann: a release candidate on TestPyPI where SIANN_TEST names one (such as "1.0.0.dev57"), otherwise its latest
# release on PyPI with the main branch's Python files laid over it
SIANN_TEST = ""
# then cuVS, only where missing, within 2 minutes
import importlib.util
import json
import subprocess
import sys
import urllib.request
from pathlib import Path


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


# h5py at uv.lock's version: INSTALL installs it
if SIANN_TEST:                     # the release candidate, whole: its wheel from TestPyPI, the rest from PyPI
    pip("--index-url", "https://test.pypi.org/simple/", "--extra-index-url", "https://pypi.org/simple/",
        f"siann=={{SIANN_TEST}}")
else:
    pip("--upgrade", "siann")
    sha = json.load(urllib.request.urlopen("https://api.github.com/repos/vglazer/siann/commits/main"))["sha"]
    dest = Path(importlib.util.find_spec("siann").submodule_search_locations[0])
    for name in {FILES!r}:
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/vglazer/siann/{{sha}}/python/siann/{{name}}",
                                   dest / name)
    print(f"siann's Python files from main at {{sha[:7]}} laid over its latest release in {{dest}}", flush=True)
import siann

print("siann", siann.__version__, flush=True)
import torch

cuda = torch.version.cuda.split(".")[0]
print("PyTorch", torch.__version__, "for CUDA", torch.version.cuda, flush=True)
if not works("import cupy; from cuvs.neighbors import cagra"):
    print("cuVS missing: installing it (Colab comes with it)", flush=True)
    pip(f"cuvs-cu{{cuda}}", f"cupy-cuda{{cuda}}x", "--extra-index-url=https://pypi.nvidia.com", timeout=120)
print("cuVS", "works" if works("import cupy; from cuvs.neighbors import cagra") else "does not work")
'''


def main() -> None:
    s = Steps()
    s.md("""
# cuVS as siann's plug-in, on an NVIDIA GPU

Run on Colab (Runtime, Change runtime type, T4 GPU), which comes with cuVS, or on Kaggle (Settings, Accelerator,
GPU T4), where cuVS is installed if that takes under 2 minutes; with the internet on, then Run all: it finishes
within 5 minutes. It installs siann (its latest wheel, with the main branch's Python files), checks cuVS building
and searching graphs through `siann.Index` (`graph_builder="cuvs"`, `graph_search="cuvs"`) on small data, then
downloads SIFT (about 170 MB) and times cuVS's search and siann's Triton search, each calibrated to recall targets
0.95 and 0.99, on cuVS's graph and on siann's, with cuVS's search options, at single queries and batches of 100 and 1,000. Copy the
output of the last step back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann and cuVS", 2, INSTALL)
    s.write("timing.py", (HERE / "timing.py").read_text(encoding="utf-8"))
    s.write("provenance.py", (HERE / "provenance.py").read_text(encoding="utf-8"))   # which siann ran
    s.write("nvidia_graph.py", (HERE / "nvidia_graph.py").read_text(encoding="utf-8"))
    s.write("nvidia_cuvs.py", (HERE / "nvidia_cuvs.py").read_text(encoding="utf-8"))
    s.shell("Check and benchmark", 3, f"python -u nvidia_cuvs.py --budget {BUDGET}")
    out = HERE / "notebooks" / "nvidia_cuvs.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
