"""Writes benchmarks/notebooks/torchtpu_pallas.ipynb, for Colab with a TPU, finishing within 10 minutes when run with
Run All: TorchTPU installed and checked (the device "tpu", ``torch.tpu.pallas.jax_op``, JAX beside it), then
torchtpu_pallas_probe.py (siann's Pallas kernels from tpu_select_probe.py, run from PyTorch through ``jax_op``,
against PyTorch's own exact search on the TPU), then tpu_select_probe.py (the same kernels from JAX itself, in its
own process, for what the PyTorch route costs). Both scripts are embedded here, so the notebook and the scripts
cannot drift apart.

    python make_notebook_torchtpu_pallas.py
"""
import json
from pathlib import Path

from make_notebook_tpu import TORCH_INSTALL, WHICH_TPU
from notebook_cells import Steps, notebook

HERE = Path(__file__).parent
TOTAL = 600


def budget(end: int) -> str:
    """A probe's --budget: what is left until ``end`` seconds into the notebook."""
    return "{max(30, int(" + str(end) + " - (__import__('time').time() - NB_START)))}"


READY = '''
# TorchTPU's device, its Pallas route and JAX beside it
import subprocess
import sys

r = subprocess.run([sys.executable, "-c", """
import torch
try:
    import torch_tpu
except ImportError:
    torch_tpu = None
import jax
torch.ones(1, device="tpu")
print("TorchTPU", getattr(torch_tpu, "__version__", "?"), "| PyTorch", torch.__version__, "| JAX", jax.__version__)
print("jax_op:", "present" if hasattr(torch.tpu, "pallas") and hasattr(torch.tpu.pallas, "jax_op") else "MISSING")
"""], check=False, capture_output=True, text=True, encoding="utf-8")
print((r.stdout + r.stderr).strip()[-2000:])
if "jax_op: present" not in r.stdout:
    print("TorchTPU's Pallas route is not usable here: the next steps will fail; copy this output back")
'''


def main() -> None:
    s = Steps(total=TOTAL)
    s.md("""
# siann's Pallas kernels from PyTorch on a TPU (TorchTPU)

Run on Colab (Runtime, Change runtime type, a TPU), then Run all: it finishes within 10 minutes. It installs
TorchTPU and checks its Pallas route (`torch.tpu.pallas.jax_op`), then times exact L2 search (k = 10) over 200,000
Gaussian vectors of 128 dimensions at batches of 100 and 1,000 on the TPU: PyTorch's matrix multiply and `topk`
(eager and compiled) against siann's Pallas kernels called from PyTorch, every result checked against NumPy, the
timing interleaved. The last step runs the same kernels from JAX itself, to show what the PyTorch route costs.
Copy the output of the last two steps back.
""")
    s.code("Which TPU", 0, WHICH_TPU)
    s.code("Install TorchTPU", 3, TORCH_INSTALL)
    s.code("TorchTPU's Pallas route", 0, READY)
    s.write("tpu_select_probe.py", (HERE / "tpu_select_probe.py").read_text(encoding="utf-8"))
    s.write("torchtpu_pallas_probe.py", (HERE / "torchtpu_pallas_probe.py").read_text(encoding="utf-8"))
    s.shell("siann's Pallas kernels from PyTorch", 4, f"python -u torchtpu_pallas_probe.py --budget {budget(420)}")
    s.shell("The same kernels from JAX", 2, f"python -u tpu_select_probe.py --budget {budget(570)}")
    out = HERE / "notebooks" / "torchtpu_pallas.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "TPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
