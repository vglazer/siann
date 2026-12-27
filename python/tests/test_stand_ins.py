"""Tests that write an executable script as a stand-in (a fake nvidia-smi, say: text starting "#!") run it through
a POSIX shell, which Windows lacks, so each must be marked to skip there (CI's Windows job failed on one unmarked,
2026-12-26). Read from the test files' syntax, so a new stand-in without the mark fails here on every platform."""
import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent


def _skips_windows(decorator: ast.expr, module: ast.Module) -> bool:
    """A decorator skipping on Windows: a skipif naming win32, or a name bound to one at the module's top level."""
    if "win32" in ast.unparse(decorator):
        return True
    if isinstance(decorator, ast.Name):
        for node in module.body:
            if (isinstance(node, ast.Assign) and any(getattr(t, "id", None) == decorator.id for t in node.targets)
                    and "win32" in ast.unparse(node.value)):
                return True
    return False


def unmarked_stand_ins(source: str) -> list[str]:
    """The functions in a test file that write a "#!" script without a decorator skipping them on Windows."""
    module = ast.parse(source)
    found = []
    for node in ast.walk(module):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        writes_script = any(isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("#!")
                            for n in ast.walk(node))
        if writes_script and not any(_skips_windows(d, module) for d in node.decorator_list):
            found.append(node.name)
    return found


def test_every_shell_script_stand_in_is_marked_posix_only():
    unmarked = {path.name: names for path in sorted(TESTS.glob("*.py"))
                if path.name != Path(__file__).name
                and (names := unmarked_stand_ins(path.read_text(encoding="utf-8")))}
    assert not unmarked, f"stand-in scripts in tests that do not skip on Windows: {unmarked}"


def test_the_check_tells_marked_from_unmarked():
    marked = ('import sys, pytest\nposix = pytest.mark.skipif(sys.platform == "win32", reason="sh")\n'
              '@posix\ndef test_a(p):\n    p.write_text("#!/bin/sh\\necho")\n'
              '@pytest.mark.skipif(sys.platform == "win32", reason="sh")\ndef test_b(p):\n'
              '    p.write_text("#!/usr/bin/env bash\\n")\n')
    unmarked = 'def test_c(p):\n    p.write_text("#!/bin/sh\\necho")\n@other\ndef test_d(p):\n    x = "#!/bin/sh"\n'
    assert unmarked_stand_ins(marked) == []
    assert unmarked_stand_ins(unmarked) == ["test_c", "test_d"]
