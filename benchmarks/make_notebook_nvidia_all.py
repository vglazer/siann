"""Writes benchmarks/notebooks/nvidia_all.ipynb, for Kaggle or Colab with a T4 GPU: the NVIDIA notebooks in one, for a
release candidate's runs. siann installed once (from TestPyPI where --siann-test names a build, otherwise as for
nvidia_exact.ipynb), FAISS's GPU package, then nvidia_exact.py, nvidia_ivf.py and nvidia_graph.py, each within its
own budget; then cuVS installed where missing and nvidia_cuvs.py. The scripts are embedded here, so
that the notebook and the scripts cannot drift apart. About 20 minutes.

    python make_notebook_nvidia_all.py --siann-test 1.0.0.dev16
"""
import argparse
import json
from pathlib import Path

from make_notebook_nvidia import INSTALL
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
RUN_BUDGET = 240         # seconds for each script: what each gets in its own notebook, with room
TOTAL = 20 * 60

CUVS = '''
# cuVS, only where missing (Colab comes with it), within 2 minutes
def pip_within(*args, timeout):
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


if not works("import cupy; from cuvs.neighbors import cagra"):
    print("cuVS missing: installing it", flush=True)
    pip_within(f"cuvs-cu{cuda}", f"cupy-cuda{cuda}x", "--extra-index-url=https://pypi.nvidia.com", timeout=120)
print("cuVS", "works" if works("import cupy; from cuvs.neighbors import cagra") else "does not work")
# CuPy and cuVS at the versions every run of siann's uses (benchmarks/platforms.json, written into INSTALL as PLATFORM)
for _mod in ("cupy", "cuvs"):
    _want = globals().get("PLATFORM", {}).get(_mod)
    try:
        _have = __import__(_mod).__version__
    except Exception as _e:  # noqa: BLE001 (the message says what failed)
        _have = f"not importable ({type(_e).__name__})"
    if _want and not str(_have).startswith(_want):
        raise RuntimeError(f"{_mod} {_have} here, {_want} wanted (benchmarks/platforms.json): Kaggle's image changed; "
                           "install the wanted version, or update the file (and every run with it)")
    print(_mod, _have, "as benchmarks/platforms.json wants" if _want else "", flush=True)
'''


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--siann-test", default="", help="a release candidate on TestPyPI, such as 1.0.0.dev16")
    a = p.parse_args()
    install = INSTALL.replace('SIANN_TEST = ""', f"SIANN_TEST = {a.siann_test!r}", 1)
    assert install != INSTALL or not a.siann_test
    s = Steps(TOTAL)
    s.md(f"""
# siann on an NVIDIA GPU, against FAISS: exact search, the IVF and the graph

Run on Kaggle (Settings, Accelerator, GPU T4) or Colab (Runtime, Change runtime type, T4 GPU), with the internet
on, then Run all: about 20 minutes. It installs siann
({f"the release candidate {a.siann_test}, from TestPyPI" if a.siann_test else "its latest wheel, with the main branch's Python files"})
and FAISS's GPU package, downloads SIFT (about 170 MB), and runs nvidia_exact.py, nvidia_ivf.py and
nvidia_graph.py one after another, each within {RUN_BUDGET // 60} minutes, at single queries and batches of 100 and 1,000;
then cuVS as siann's plug-in (nvidia_cuvs.py). Copy the whole output back.
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Install siann and FAISS", 2, install + 'pip("h5py")\n')
    s.write("timing.py", (HERE / "timing.py").read_text(encoding="utf-8"))
    s.write("provenance.py", (HERE / "provenance.py").read_text(encoding="utf-8"))   # which siann ran
    for name in ("nvidia_exact.py", "nvidia_graph.py", "nvidia_ivf.py", "nvidia_cuvs.py"):
        s.write(name, (HERE / name).read_text(encoding="utf-8"))
    s.shell("Exact search against FAISS", 4, f"python -u nvidia_exact.py --budget {RUN_BUDGET}")
    s.shell("The IVF against FAISS", 4, f"python -u nvidia_ivf.py --budget {RUN_BUDGET}")
    s.shell("The graph against FAISS", 4, f"python -u nvidia_graph.py --budget {RUN_BUDGET}")
    s.code("Install cuVS", 2, CUVS)
    s.shell("cuVS as siann's plug-in", 4, f"python -u nvidia_cuvs.py --budget {RUN_BUDGET}")
    out = HERE / "notebooks" / "nvidia_all.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
