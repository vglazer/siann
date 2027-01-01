"""GPU kernels on main are ones a real GPU verified: each Triton kernel file's current content (sha256) must have a
passing record in benchmarks/results/gpu_verified.json, written from a run of siann's NVIDIA tests and the generated
correctness notebook on a real GPU. Through Triton's interpreter a kernel can pass everything and still crash or hang
on a GPU (2026-12-25), so a changed kernel fails this test until it has been run on one."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "benchmarks" / "results" / "gpu_verified.json"
KERNELS = ("python/siann/triton_graph.py", "python/siann/triton_kernels.py", "python/siann/ivf_triton.py")
# NVIDIA's CUDA kernels (CUDA C compiled by NVRTC through CuPy), verified by the same NVIDIA coverage
CUDA = ("python/siann/cuda_graph.py",)
# Apple's: the Metal kernels' source and the files that compile it, verified by the Apple coverage on a Mac
# (benchmarks/kernel_coverage.py run, merge, then record --backend apple)
APPLE = tuple(f"python/siann/{n}" for n in ("_metal.py", "graph_metal.py", "ivf_mlx.py", "ivf_torch.py",
                                             "mlx_kernels.py", "torch_kernels.py"))


@pytest.mark.parametrize("path", KERNELS + CUDA + APPLE)
def test_each_gpu_kernel_was_verified_on_a_gpu(path):
    record = json.loads(RECORD.read_text(encoding="utf-8"))["files"]
    digest = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()   # LF everywhere: .gitattributes
    runs = [r for r in record.get(path, []) if r["sha256"] == digest]
    how = ("on a Mac: cd benchmarks; kernel_coverage.py run, merge, then record --backend apple" if path in APPLE
           else "run the correctness notebook (benchmarks/make_notebook_nvidia_check.py) on a development build of "
                "this commit and add the record it prints")
    assert any(r["outcome"] == "pass" for r in runs), (
        f"{path} (sha256 {digest[:12]}) has not been verified on a real GPU: {how} ({RECORD.relative_to(ROOT)})")


def test_every_kernel_file_is_listed():
    """A new Triton kernel module is covered too: every python/siann/*.py that uses Triton's JIT is in KERNELS."""
    jit = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "python" / "siann").glob("*.py")
                 if "@triton.jit" in p.read_text(encoding="utf-8"))
    assert jit == sorted(KERNELS)


def test_every_cuda_kernel_file_is_listed():
    """A new CUDA kernel module is covered too: every python/siann/*.py that compiles CUDA C through CuPy is in CUDA."""
    raw = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "python" / "siann").glob("*.py")
                 if "RawModule" in p.read_text(encoding="utf-8"))
    assert raw == sorted(CUDA)


def test_every_apple_kernel_file_is_listed():
    """A new file holding Metal kernels is covered too: the kernels' source (_metal.py) and every file importing it."""
    users = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "python" / "siann").glob("*.py")
                   if "from ._metal import" in p.read_text(encoding="utf-8")
                   or "from . import _metal" in p.read_text(encoding="utf-8"))
    assert sorted(["python/siann/_metal.py", *users]) == sorted(APPLE)


def test_the_coverage_script_records_the_same_apple_files():
    import importlib.util
    spec = importlib.util.spec_from_file_location("kernel_coverage", ROOT / "benchmarks" / "kernel_coverage.py")
    assert spec is not None
    text = (ROOT / "benchmarks" / "kernel_coverage.py").read_text(encoding="utf-8")
    for path in APPLE:
        assert f'"{path.rsplit("/", 1)[1]}"' in text
