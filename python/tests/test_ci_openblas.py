"""CI builds siann with the OpenBLAS the release builds its wheels with: the same version in both workflows (each
names it; this keeps them equal), so CI's CPU coverage checks the BLAS paths users get."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def version(workflow: str) -> str:
    text = (ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
    return re.search(r'OPENBLAS_VERSION: "([^"]+)"', text).group(1)


def test_ci_and_the_release_build_the_same_openblas():
    assert version("ci.yml") == version("release.yml")


def test_ci_builds_siann_with_it_and_expects_a_blas():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "MATURIN_PEP517_ARGS: --features openblas" in text and "SIANN_OPENBLAS_DIR:" in text
    assert 'SIANN_EXPECT_BLAS: "1"' in text


def test_the_windows_openblas_names_the_avx2_kernels_only():
    """OpenBLAS's AVX-512 kernels (SKYLAKEX) crash siann's exact search on AVX-512 CPUs in the Windows build (clang-cl),
    not in the Linux build (gcc), which ran every case correctly on the same CPUs (2026-12-31, siann's register): the
    Windows build lists HASWELL and ZEN only; Linux's x86-64 builds list all three, the same in every workflow."""
    ps1 = (ROOT / "scripts" / "build_openblas.ps1").read_text(encoding="utf-8")
    assert '-DDYNAMIC_LIST="HASWELL;ZEN"' in ps1 and "SKYLAKEX;" not in ps1 and ";SKYLAKEX" not in ps1
    linux = {".github/workflows/ci.yml": 'OPENBLAS_X86_KERNELS: "HASWELL SKYLAKEX ZEN"',
             ".github/workflows/release.yml": '"list": "HASWELL SKYLAKEX ZEN"',
             ".github/workflows/x86_bench.yml": 'list: "HASWELL SKYLAKEX ZEN"',
             "scripts/qemu_x86.sh": 'HASWELL "HASWELL SKYLAKEX ZEN"'}
    for path, wanted in linux.items():
        assert wanted in (ROOT / path).read_text(encoding="utf-8"), path
