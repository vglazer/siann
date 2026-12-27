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


def test_rust_is_the_platforms():
    toolchain = tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))["toolchain"]
    assert toolchain["channel"] == PLATFORM["rust"]


def test_the_container_installs_the_lockfile():
    """The container's environment is uv.lock exported, not whatever is newest."""
    script = (ROOT / "scripts" / "container_tests.sh").read_text(encoding="utf-8")
    assert "uv export --frozen" in script and "-r /tmp/siann-requirements.txt" in script


def test_the_notebooks_install_the_lockfile_s_versions():
    """Every package a notebook installs is pinned: the version set's, or uv.lock's exact version."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import make_notebook_nvidia
    import make_notebook_tpu
    from notebook_cells import lock_versions
    for gen in (make_notebook_nvidia, make_notebook_tpu):
        assert gen.LOCKED == lock_versions(*gen.LOCKED)
    assert repr(make_notebook_nvidia.LOCKED) in make_notebook_nvidia.INSTALL
    assert repr(make_notebook_tpu.LOCKED) in make_notebook_tpu.PLATFORM_INSTALL
    for p in (ROOT / "benchmarks").glob("make_notebook_*.py"):        # no package installed at whatever is newest
        text = p.read_text(encoding="utf-8")
        assert not re.search(r'pip\("(h5py|pytest|numpy|scipy)"', text), f"{p.name} installs a package unpinned"



def test_platforms_states_the_supported_versions():
    """PLATFORMS.md's table of supported and installable versions is what scripts/tested_versions.py writes from
    platforms.json, uv.lock and pyproject.toml: rerun it after changing any of them."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tested_versions", ROOT / "scripts" / "tested_versions.py")
    tv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tv)
    assert tv.current((ROOT / "PLATFORMS.md").read_text(encoding="utf-8")) == tv.table(ROOT)
