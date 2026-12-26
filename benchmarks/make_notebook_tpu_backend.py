"""Writes benchmarks/notebooks/tpu_backend.ipynb, for Colab with a TPU, finishing within 15 minutes when run with Run All:
TorchTPU installed and checked, siann built from a branch of its repository (its TPU backend is not yet released;
Rust is installed for the build), then tpu_backend_check.py (embedded here, so the notebook and the script cannot
drift apart): siann's TPU backend checked, each check PASS or FAIL, and timed against the CPU.

    python make_notebook_tpu_backend.py
"""
import json
from pathlib import Path

from make_notebook_torchtpu_pallas import READY
from make_notebook_tpu import TORCH_INSTALL, WHICH_TPU
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
TOTAL = 900
BRANCH = "main"

SIANN_INSTALL = f'''
# siann from its repository's branch {BRANCH!r} (its TPU backend is not yet released): Rust for the build, then pip
import os
import subprocess
import sys

BRANCH = {BRANCH!r}
cargo = os.path.expanduser("~/.cargo/bin")
if not os.path.exists(os.path.join(cargo, "cargo")):
    subprocess.run("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", shell=True, check=True,
                   capture_output=True)
os.environ["PATH"] = cargo + os.pathsep + os.environ["PATH"]
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps",
                    f"git+https://github.com/vglazer/siann@{{BRANCH}}"], check=False, capture_output=True, text=True, encoding="utf-8")
print("siann built and installed" if r.returncode == 0 else "the build failed:\\n" + r.stderr[-3000:])
probe = ("import siann, siann.tpu; print('siann', siann.__version__, '| TPU backend found by PyTorch:', "
         "siann.tpu.available())")
r = subprocess.run([sys.executable, "-c", probe], check=False, capture_output=True, text=True, encoding="utf-8")
print((r.stdout + r.stderr).strip()[-2000:])
'''


def main() -> None:
    s = Steps(total=TOTAL)
    s.md(f"""
# siann's TPU backend, checked on a TPU

Run on Colab (Runtime, Change runtime type, a TPU), then Run all: it finishes within 15 minutes. It installs
TorchTPU and checks its Pallas route, builds siann from its repository's branch `{BRANCH}` (installing Rust for the
build, a few minutes), then checks siann's TPU backend: the TPU found, exact search on the TPU against siann's on
the CPU (L2, cosine and inner product; k = 1, 10 and 100; batches of 1 to 5,000), what the TPU does not cover kept
on the CPU, an IVF index's approximate searches kept on the CPU, and exact search timed on the TPU against the
CPU. Copy the output of the last step back.
""")
    s.code("Which TPU", 0, WHICH_TPU)
    s.code("Install TorchTPU", 3, TORCH_INSTALL)
    s.code("TorchTPU's Pallas route", 0, READY)
    s.code("Build and install siann", 6, SIANN_INSTALL)
    s.write("provenance.py", (HERE / "provenance.py").read_text(encoding="utf-8"))   # which siann ran
    s.write("tpu_backend_check.py", (HERE / "tpu_backend_check.py").read_text(encoding="utf-8"))
    s.shell("Check siann's TPU backend", 4, "python -u tpu_backend_check.py")
    out = HERE / "notebooks" / "tpu_backend.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "TPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
