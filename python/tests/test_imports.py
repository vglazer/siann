"""Every siann module a tracked script, example or test imports exists: 4.0.0 renamed exact to exact_mlx (with
ivf_gpu and knn_kernels) and left three benchmark scripts importing the old name, which only check_kernels.py's run on
the Mac found (2026-12-27). Read from the files' syntax, so a script nothing runs in CI is checked too."""
import ast
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULES = {p.stem for p in (ROOT / "python" / "siann").glob("*.py")} | {"_cpu"}     # _cpu: the Rust extension


def siann_imports(source: str) -> list[tuple[int, str]]:
    """(line, module) for each ``import siann.x`` and ``from siann.x import ...``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("siann."):
            found.append((node.lineno, node.module.split(".")[1]))
        elif isinstance(node, ast.Import):
            found += [(node.lineno, a.name.split(".")[1]) for a in node.names if a.name.startswith("siann.")]
    return found


@pytest.mark.skipif(shutil.which("git") is None, reason="lists the tracked files with git")
def test_every_siann_module_imported_exists():
    names = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           check=True).stdout.split()
    missing = [f"{name}:{line}: siann.{module}" for name in names
               for line, module in siann_imports((ROOT / name).read_text(encoding="utf-8")) if module not in MODULES]
    assert not missing, "imports of siann modules that do not exist:\n" + "\n".join(missing)


def test_the_check_reads_both_import_forms():
    assert siann_imports("import siann.exact\nfrom siann.ivf_mlx import x\nfrom siann import Index\n") == \
        [(1, "exact"), (2, "ivf_mlx")]
