"""Writes benchmarks/notebooks/nvidia_exact.ipynb, for Kaggle or Colab with a T4 GPU, finishing within 5 minutes when
run with Run All: siann's latest release installed from PyPI with the Python files of the repository's main
branch laid over it (its wheel serves while the Rust engine is unchanged since that release; building siann
there would take most of the 5 minutes), FAISS's GPU package installed, then nvidia_exact.py (embedded here, so that the notebook and the
script cannot drift apart): siann's exact search through backend="torch" on CUDA, checked against its CPU and timed
against FAISS's GPU brute force.

    python make_notebook_nvidia.py
"""
import json
import subprocess
from pathlib import Path

from notebook_cells import BUDGET, Steps, lock_versions, notebook

HERE = Path(__file__).parent
# the versions every run of siann's uses (Python, PyTorch and its CUDA build, Triton, CuPy, cuVS): the notebooks install them
PLATFORM = json.loads((HERE / "platforms.json").read_text(encoding="utf-8"))
PINS = {k: PLATFORM[k] for k in ("python", "torch", "torch_cuda", "triton", "cupy", "cuvs", "faiss_gpu")}
# every other package the notebooks use, at uv.lock's exact version
LOCKED = lock_versions("numpy", "scipy", "h5py", "pytest")
FILES = sorted(Path(f).name for f in subprocess.run(
    ["git", "ls-files", "python/siann/*.py"], cwd=HERE.parent, check=True, capture_output=True, text=True,
    encoding="utf-8").stdout.split())

INSTALL = f'''
# siann: a release candidate on TestPyPI where SIANN_TEST names one (such as "1.0.0.dev57"), otherwise its latest
# release on PyPI with the main branch's Python files laid over it
SIANN_TEST = ""
# then FAISS's GPU package for this CUDA
import importlib.util
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def pip(*args):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=False, capture_output=True,
                       text=True, encoding="utf-8")
    print(" ".join(args), "installed" if r.returncode == 0 else
          "not installed: " + (r.stderr.strip().splitlines() or ["?"])[-1], flush=True)
    return r.returncode == 0


# the versions every run of siann's uses (benchmarks/platforms.json): Kaggle's Python checked (it cannot be changed
# there); PyTorch's CUDA build installed where Kaggle's differs, before anything imports it, Triton following its pin
PLATFORM = {PINS!r}
from importlib import metadata

if f"{{sys.version_info[0]}}.{{sys.version_info[1]}}" != PLATFORM["python"]:
    raise RuntimeError(f"siann's runs use Python {{PLATFORM['python']}}; this image has {{sys.version.split()[0]}}: "
                       "update benchmarks/platforms.json (and the Mac and the container with it)")
if metadata.version("torch").split("+")[0] != PLATFORM["torch"]:
    print(f"PyTorch {{metadata.version('torch')}} here; installing {{PLATFORM['torch']}} ({{PLATFORM['torch_cuda']}}), "
          "a few minutes", flush=True)
    pip(f"torch=={{PLATFORM['torch']}}", "--index-url", f"https://download.pytorch.org/whl/{{PLATFORM['torch_cuda']}}",
        "--extra-index-url", "https://pypi.org/simple/")
if metadata.version("triton") != PLATFORM["triton"]:
    pip(f"triton=={{PLATFORM['triton']}}")
for name, want in (("torch", PLATFORM["torch"]), ("triton", PLATFORM["triton"])):
    have = metadata.version(name).split("+")[0]
    if have != want:
        raise RuntimeError(f"{{name}} {{have}} installed, {{want}} wanted (benchmarks/platforms.json)")
# every other package the notebooks use, at uv.lock's exact version
LOCKED = {LOCKED!r}
for name, want in LOCKED.items():
    try:
        have = metadata.version(name)
    except metadata.PackageNotFoundError:
        have = None
    if have != want:
        pip(f"{{name}}=={{want}}")
    if metadata.version(name) != want:
        raise RuntimeError(f"{{name}} {{metadata.version(name)}} installed, {{want}} wanted (uv.lock)")
print(f"Python {{sys.version.split()[0]}}, PyTorch {{metadata.version('torch')}}, Triton {{metadata.version('triton')}}, "
      + ", ".join(f"{{n}} {{v}}" for n, v in LOCKED.items()) + ": the versions every run of siann's uses", flush=True)

if SIANN_TEST:                     # the release candidate, whole: its wheel from TestPyPI, the rest from PyPI
    for _try in range(10):         # TestPyPI's index can list an upload minutes after its API does (2027-01-01)
        if pip("--no-cache-dir", "--index-url", "https://test.pypi.org/simple/", "--extra-index-url",
               "https://pypi.org/simple/", f"siann=={{SIANN_TEST}}"):
            break
        print(f"siann {{SIANN_TEST}} not installable yet: trying again in 30 s ({{_try + 1}} of 10)", flush=True)
        time.sleep(30)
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
pip(f"faiss-gpu-cu12=={{PLATFORM['faiss_gpu']}}")     # FAISS's only GPU build: it brings its own CUDA 12 runtime
'''


def main() -> None:
    s = Steps()
    s.md("""
# siann's exact search on an NVIDIA GPU, against FAISS

Run on Kaggle (Settings, Accelerator, GPU T4) or Colab (Runtime, Change runtime type, T4 GPU), with the internet
on, then Run all: it finishes within 5 minutes. It installs siann (its latest wheel, with the main branch's
Python files) and FAISS's GPU package, checks that siann's neighbors on the GPU equal its CPU's for every metric, and
times siann's exact search on the GPU (`backend="torch"`: cuBLAS for L2, cosine and inner product, siann's Triton
kernel for L1 and L-infinity) against FAISS's GPU brute force, at single queries and batches of 100 and 1,000 on 200,000 Gaussian
vectors. Copy the output of the last step back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann and FAISS", 2, INSTALL)
    s.write("timing.py", (HERE / "timing.py").read_text(encoding="utf-8"))
    s.write("provenance.py", (HERE / "provenance.py").read_text(encoding="utf-8"))   # which siann ran
    s.write("nvidia_exact.py", (HERE / "nvidia_exact.py").read_text(encoding="utf-8"))
    s.shell("Check and benchmark", 3, f"python -u nvidia_exact.py --budget {BUDGET}")
    out = HERE / "notebooks" / "nvidia_exact.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
