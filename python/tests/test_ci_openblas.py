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
