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


@pytest.mark.parametrize("path", KERNELS)
def test_each_gpu_kernel_was_verified_on_a_gpu(path):
    record = json.loads(RECORD.read_text(encoding="utf-8"))["files"]
    digest = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()   # LF everywhere: .gitattributes
    runs = [r for r in record.get(path, []) if r["sha256"] == digest]
    assert any(r["outcome"] == "pass" for r in runs), (
        f"{path} (sha256 {digest[:12]}) has not been verified on a real GPU: run the correctness notebook "
        f"(benchmarks/make_notebook_nvidia_check.py) on a development build of this commit and add the record it "
        f"prints to {RECORD.relative_to(ROOT)}")


def test_every_kernel_file_is_listed():
    """A new Triton kernel module is covered too: every python/siann/*.py that uses Triton's JIT is in KERNELS."""
    jit = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "python" / "siann").glob("*.py")
                 if "@triton.jit" in p.read_text(encoding="utf-8"))
    assert jit == sorted(KERNELS)
