"""Writes two notebooks for Colab (or Kaggle) with a TPU, each finishing within 5 minutes when run with Run All,
and each writing out its probe (embedded here, so the notebooks and the scripts cannot drift apart):

benchmarks/notebooks/tpu_probe.ipynb: JAX (jax_probe.py), which TPU runtimes come with: exact search through JAX's
built-in operations, and L1 through siann's kernel in Pallas, checked first against exact search.
benchmarks/notebooks/torchtpu_probe.ipynb: PyTorch (tpu_probe.py): TorchTPU installed (or PyTorch/XLA where TorchTPU
cannot run), then exact search through PyTorch's built-in operations.

Each probe's budget is what is left of the notebook's 5 minutes when it starts.

    python make_notebook_tpu.py
"""
import json
from pathlib import Path

from notebook_cells import BUDGET, Steps, lock_versions, notebook

HERE = Path(__file__).parent

WHICH_TPU = '''
# which TPU this runtime has, and Python's version (TorchTPU needs 3.11 or later)
import os
import sys

print(sys.version)
for var in ("TPU_ACCELERATOR_TYPE", "TPU_NAME", "COLAB_TPU_ADDR"):
    print(var, os.environ.get(var))
print("accelerator devices:", sorted(f for f in os.listdir("/dev") if f.startswith(("accel", "vfio"))))
'''
_PLATFORM = json.loads((Path(__file__).parent / "platforms.json").read_text(encoding="utf-8"))
PINS = {k: _PLATFORM[k] for k in ("python", "torch", "jax", "torch_tpu")}
LOCKED = lock_versions("numpy")      # every other package the TPU notebooks use, at uv.lock's exact version
# the versions every run of siann's uses (benchmarks/platforms.json), installed before anything imports them
PLATFORM_INSTALL = f'''
# the versions every run of siann's uses (benchmarks/platforms.json): Colab's Python checked (it cannot be changed
# there); PyTorch (CPU build, as TorchTPU uses), JAX with its TPU build and TorchTPU installed where they differ
import subprocess
import sys
from importlib import metadata

PLATFORM = {PINS!r}
if f"{{sys.version_info[0]}}.{{sys.version_info[1]}}" != PLATFORM["python"]:
    raise RuntimeError(f"siann's runs use Python {{PLATFORM['python']}}; this runtime has {{sys.version.split()[0]}}: "
                       "update benchmarks/platforms.json (and every run with it)")


def version(name):
    try:
        return metadata.version(name).split("+")[0]
    except metadata.PackageNotFoundError:
        return None


PLATFORM.update({LOCKED!r})
for name, spec, extra in ((n, f"{{n}}=={{v}}", []) for n, v in {LOCKED!r}.items()):
    if version(name) != PLATFORM[name]:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec, *extra], check=False)
    if version(name) != PLATFORM[name]:
        raise RuntimeError(f"{{name}} {{version(name)}} installed, {{PLATFORM[name]}} wanted (uv.lock)")
for name, spec, extra in (("torch", f"torch=={{PLATFORM['torch']}}", ["--index-url", "https://download.pytorch.org/whl/cpu"]),
                          ("jax", f"jax[tpu]=={{PLATFORM['jax']}}", []),
                          ("torch_tpu", f"torch_tpu=={{PLATFORM['torch_tpu']}}",
                           ["--extra-index-url", "https://download.pytorch.org/whl/cpu"])):
    if version(name) != PLATFORM[name]:
        print(f"{{name}} {{version(name)}} here; installing {{PLATFORM[name]}}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec, *extra], check=False)
    if version(name) != PLATFORM[name]:
        raise RuntimeError(f"{{name}} {{version(name)}} installed, {{PLATFORM[name]}} wanted (benchmarks/platforms.json)")
print("Python", sys.version.split()[0], "| PyTorch", version("torch"), "| JAX", version("jax"), "| TorchTPU",
      version("torch_tpu"), ": the versions every run of siann's uses", flush=True)
'''
JAX_INSTALL = PLATFORM_INSTALL + '''
# JAX can see the TPU (installed at the pinned version above)

r = subprocess.run([sys.executable, "-c", "import jax; print(jax.__version__, jax.devices())"], check=False,
                   capture_output=True, text=True, encoding="utf-8")
if "Tpu" not in r.stdout and "TPU" not in r.stdout:
    print("JAX cannot see a TPU:", (r.stdout + r.stderr).strip().splitlines()[-1:] or "?", flush=True)
print((r.stdout + r.stderr).strip())
'''
TORCH_INSTALL = PLATFORM_INSTALL + '''
# TorchTPU (validated on TPU v5e, v5p, v6e and v7); where it cannot run here, PyTorch/XLA if the runtime has it
import subprocess
import sys


def works(stmt):
    r = subprocess.run([sys.executable, "-c", stmt], check=False, capture_output=True, text=True, encoding="utf-8")
    return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1]


TPU = "import torch\\ntry:\\n    import torch_tpu\\nexcept ImportError:\\n    pass\\ntorch.ones(1, device='tpu')"
ok, why = works(TPU)
if not ok:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "psutil"],   # TorchTPU's at the pinned version above
                       check=False, capture_output=True, text=True, encoding="utf-8")
    ok, why = works(TPU)
print("TorchTPU", "works" if ok else f"does not work here: {why}")
if not ok:
    ok, why = works("import torch_xla; print(torch_xla.device())")
    print("PyTorch/XLA", "works: the probe uses it" if ok else f"does not work either: {why}")
'''


def save(name, steps):
    out = HERE / "notebooks" / name
    out.write_text(json.dumps(notebook(steps.cells(), "TPU"), indent=1) + "\n", encoding="utf-8")
    print(out)


def main() -> None:
    s = Steps()
    s.md("""
# siann's TPU probe: JAX and Pallas

Run on a TPU (Colab: Runtime, Change runtime type, TPU; Kaggle: Accelerator, TPU), then Run all: it finishes within
5 minutes. TPU runtimes come with JAX, so nothing is installed. siann's L1 kernel in Pallas is checked against
exact search, then exact search through JAX's built-in operations (L2 and inner product by a matrix multiply and
`lax.top_k` or the TPU's `lax.approx_min_k`; L1 by tiles) is timed against the Pallas kernel on 200,000 Gaussian
vectors, every result checked against NumPy; the benchmark stops itself at what is left of the 5 minutes. Copy
the output of the last two steps back.
""")
    s.code("Which TPU", 0, WHICH_TPU)
    s.code("JAX for the TPU", 1, JAX_INSTALL)
    s.write("jax_probe.py", (HERE / "jax_probe.py").read_text(encoding="utf-8"))
    s.shell("Check the Pallas kernel against exact search", 1, "python -u jax_probe.py --check")
    s.shell("JAX benchmark", 3, f"python -u jax_probe.py --budget {BUDGET}")
    save("tpu_probe.ipynb", s)

    s = Steps()
    s.md("""
# siann's TPU probe: PyTorch

Run on a TPU (Colab: Runtime, Change runtime type, TPU), then Run all: it finishes within 5 minutes. It installs
TorchTPU (validated on TPU v5e and newer; where it cannot run, it tries PyTorch/XLA), then times exact search
through PyTorch's built-in operations on 200,000 Gaussian vectors, eagerly and compiled, every result checked
against NumPy; the benchmark stops itself at what is left of the 5 minutes, so a slow install shortens it. Copy
the output of the last step back.
""")
    s.code("Which TPU", 0, WHICH_TPU)
    s.code("TorchTPU or PyTorch/XLA", 3, TORCH_INSTALL)
    s.write("tpu_probe.py", (HERE / "tpu_probe.py").read_text(encoding="utf-8"))
    s.shell("PyTorch benchmark", 2, f"python -u tpu_probe.py --budget {BUDGET}")
    save("torchtpu_probe.ipynb", s)


if __name__ == "__main__":
    main()
