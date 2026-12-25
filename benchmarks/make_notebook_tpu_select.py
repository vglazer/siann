"""Writes benchmarks/notebooks/tpu_select.ipynb, for Colab (or Kaggle) with a TPU, finishing within 5 minutes when run
with Run All: JAX checked to see the TPU (Colab's TPU runtimes come with it), then tpu_select_probe.py (embedded
here, so that the notebook and the script cannot drift apart): siann's selection in Pallas, against JAX's built-in
top-k, for exact search on the TPU, checked first against NumPy.

    python make_notebook_tpu_select.py
"""
import json
from pathlib import Path

from make_notebook_tpu import JAX_INSTALL, WHICH_TPU
from notebook_cells import BUDGET, Steps, notebook

HERE = Path(__file__).parent


def main() -> None:
    s = Steps()
    s.md("""
# siann's selection in Pallas on a TPU, against JAX's top-k

Run on Colab (Runtime, Change runtime type, a TPU) or Kaggle (Settings, Accelerator, TPU), then Run all: it
finishes within 5 minutes. It checks that JAX sees the TPU, checks siann's Pallas kernels against NumPy on small
data, then times exact L2 search (k = 10) over 200,000 Gaussian vectors of 128 dimensions at batches of 100 and
1,000: JAX's matrix multiply with lax.top_k, a two-stage top-k, and approx_min_k, against siann's Pallas selection
(over XLA's distance matrix, or fused with the multiply). Copy the output of the last step back.
""")
    s.code("Which TPU", 0, WHICH_TPU)
    s.code("JAX on the TPU", 1, JAX_INSTALL)
    s.write("tpu_select_probe.py", (HERE / "tpu_select_probe.py").read_text(encoding="utf-8"))
    s.shell("Check and benchmark", 3, f"python -u tpu_select_probe.py --budget {BUDGET}")
    out = HERE / "notebooks" / "tpu_select.ipynb"
    out.write_text(json.dumps(notebook(s.cells(), "TPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
