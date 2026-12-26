"""One version set for every run of siann's (benchmarks/platforms.json): the Mac's environment, the Docker container,
CI's interpreter job and the Kaggle notebooks all use it, and siann's declared PyTorch floor is its PyTorch. Each test
fails, naming the place, where a pin elsewhere differs from the file (2026-12-26: the container and CI ran Triton 3.9.0
and PyTorch 2.15.0 against Kaggle's 3.6.0 and 2.11.0, and NVIDIA code was verified on versions nothing else ran)."""
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLATFORM = json.loads((ROOT / "benchmarks" / "platforms.json").read_text(encoding="utf-8"))


def test_the_mac_s_python_is_the_platforms():
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == PLATFORM["python"]


def test_siann_s_pytorch_pins_are_the_platforms():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["optional-dependencies"]["torch"] == [f"torch>={PLATFORM['torch']}"]   # the floor
    bench = [d for d in project["dependency-groups"]["bench"] if d.startswith("torch")]
    assert bench == [f"torch=={PLATFORM['torch']}"]                                                  # the Mac's own
    faiss = [d.split("#")[0].strip() for d in project["dependency-groups"]["bench"] if d.startswith("faiss")]
    assert faiss == [f"faiss-cpu=={PLATFORM['faiss_cpu']}"]                                         # the baseline
    dev = [d.split(";")[0].strip() for d in project["dependency-groups"]["dev"] if d.startswith("jax")]
    assert dev == [f"jax=={PLATFORM['jax']}"]                                                        # Pallas's tests


def test_the_lockfile_resolves_the_platforms_pytorch_and_triton():
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    for name in ("torch", "triton", "jax", "jaxlib"):
        versions = set(re.findall(rf'\[\[package\]\]\nname = "{name}"\nversion = "([^"]+)"', lock))
        assert versions == {PLATFORM["jax" if name == "jaxlib" else name]}, f"uv.lock resolves {name} {sorted(versions)}"


def test_ci_s_interpreter_job_reads_the_file():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "benchmarks/platforms.json" in ci
    assert not re.search(r"(torch|triton|jax)[=>]=\d", ci), "ci.yml pins PyTorch, Triton or JAX itself"


def test_the_container_builds_from_the_file():
    script = (ROOT / "scripts" / "container_tests.sh").read_text(encoding="utf-8")
    assert "benchmarks/platforms.json" in script
    assert not re.search(r"(torch|triton|jax)[=>]=\d", script), "container_tests.sh pins PyTorch, Triton or JAX itself"


def test_the_notebooks_install_and_check_the_file_s_versions():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import make_notebook_nvidia
    import nvidia_gpu_check
    assert make_notebook_nvidia.PINS == {k: PLATFORM[k] for k in make_notebook_nvidia.PINS}
    assert repr(make_notebook_nvidia.PINS) in make_notebook_nvidia.INSTALL
    assert nvidia_gpu_check.EXPECTED == {k: PLATFORM[k] for k in nvidia_gpu_check.EXPECTED}


def test_the_tpu_notebooks_install_the_file_s_versions():
    """Colab's TPU runs (PyTorch with TorchTPU, JAX for Pallas) install the same set, every TPU notebook's install
    starting with it."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import make_notebook_tpu
    assert make_notebook_tpu.PINS == {k: PLATFORM[k] for k in make_notebook_tpu.PINS}
    for snippet in (make_notebook_tpu.JAX_INSTALL, make_notebook_tpu.TORCH_INSTALL):
        assert snippet.startswith(make_notebook_tpu.PLATFORM_INSTALL)
        assert repr(make_notebook_tpu.PINS) in snippet
        assert '"-U", "jax[tpu]"' not in snippet and '"psutil", "torch_tpu"' not in snippet   # never the newest
