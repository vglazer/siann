"""Writes benchmarks/notebooks/nvidia_cuvs_export.ipynb, for Kaggle or Colab with a T4 GPU: graphs built by cuVS alone,
without siann, saved as cuVS saves them (cuvs_export.py, embedded here, so that the notebook and the script cannot
drift apart), for siann's import of outside graphs. cuVS is installed where missing (Kaggle's and Colab's images
come with it). About 5 minutes; the output to keep is cuvs_export.zip. With --glove, nvidia_cuvs_glove.ipynb
instead: cuVS's graph of all of GloVe-100 (normalized, by L2), saved without the vectors, in cuvs_glove.zip.

    python make_notebook_nvidia_cuvs_export.py
    python make_notebook_nvidia_cuvs_export.py --glove
"""
import argparse
import json
from pathlib import Path

from notebook_cells import Steps, notebook

HERE = Path(__file__).parent

INSTALL = '''
# cuVS, only where missing (Kaggle's and Colab's images come with it), within 2 minutes; siann is not installed
import subprocess
import sys


def works(stmt):
    return subprocess.run([sys.executable, "-c", stmt], check=False, capture_output=True).returncode == 0


if not works("import cupy; from cuvs.neighbors import cagra"):
    import torch
    cuda = torch.version.cuda.split(".")[0]
    print("cuVS missing: installing it", flush=True)
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"cuvs-cu{cuda}", f"cupy-cuda{cuda}x",
                        "--extra-index-url=https://pypi.nvidia.com"], check=False, timeout=120)
    except subprocess.TimeoutExpired:
        print("not installed within 120 s", flush=True)
print("cuVS", "works" if works("import cupy; from cuvs.neighbors import cagra") else "does not work", flush=True)
'''


GLOVE_MD = """
# cuVS's graph of GloVe-100, for siann's and cagra-structure's checks

Run on Kaggle (Settings, Accelerator, GPU T4) or Colab (Runtime, Change runtime type, T4 GPU), with the internet
on, then Run all: about 10 minutes. siann is not installed. It downloads GloVe-100 from ann-benchmarks (about
460 MB), normalizes it as siann serves it, has cuVS build its CAGRA graph by L2 (which ranks as cosine on unit
vectors) with its default parameters, and saves the graph without the vectors. Copy the output of the last step
back, and download `cuvs_glove.zip` (about 300 MB; Kaggle: the Output panel, /kaggle/working).
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--glove", action="store_true")
    a = p.parse_args()
    s = Steps()
    if a.glove:
        s.md(GLOVE_MD)
        s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
        s.code("Check cuVS", 1, INSTALL + 'if not works("import h5py"):\n    subprocess.run([sys.executable, "-m", '
               '"pip", "install", "-q", "h5py"], check=False, timeout=120)\n')
        s.write("cuvs_export.py", (HERE / "cuvs_export.py").read_text(encoding="utf-8"))
        s.shell("Build and save GloVe's graph", 8, "python -u cuvs_export.py --glove")
        out = HERE / "notebooks" / "nvidia_cuvs_glove.ipynb"
        out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
        print(out)
        return
    s.md("""
# Graphs built by cuVS alone, for siann to import

Run on Kaggle (Settings, Accelerator, GPU T4) or Colab (Runtime, Change runtime type, T4 GPU), with the internet
on, then Run all: about 5 minutes. siann is not installed: cuVS builds CAGRA graphs on its own and saves them as it
does (`cagra.save`), small Gaussian fixtures for each metric and degree, with and without the vectors, and SIFT's
first 200,000 vectors with cuVS's default parameters. Each file is read back record by record. Copy the output of
the last step back, and download `cuvs_export.zip` (Kaggle: the Output panel, /kaggle/working).
""")
    s.shell("Which GPU", 0, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    s.code("Check cuVS", 1, INSTALL)
    s.write("cuvs_export.py", (HERE / "cuvs_export.py").read_text(encoding="utf-8"))
    s.shell("Build and save the graphs", 3, "python -u cuvs_export.py --n 200000")
    out = HERE / "notebooks" / "nvidia_cuvs_export.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "GPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
