"""The documentation convention (siann's CLAUDE.md, "Comments and docstrings"): every name siann exports, and every
public method and property of its classes, has a docstring; every Python file of the repository starts with one."""
import ast
import inspect
from pathlib import Path

import siann

import pytest

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ("python/siann", "python/tests", "benchmarks", "scripts")


def _members(obj):
    """An exported class's public methods and properties: (name, the object whose docstring counts)."""
    for name, v in vars(obj).items():
        if name.startswith("_"):
            continue
        if isinstance(v, property):
            yield name, v.fget
        elif isinstance(v, (staticmethod, classmethod)):
            yield name, v.__func__
        elif inspect.isfunction(v):
            yield name, v


def test_every_exported_name_and_public_member_has_a_docstring():
    missing = []
    for name in siann.__all__:
        obj = getattr(siann, name)
        if inspect.ismodule(obj):
            continue
        if not inspect.getdoc(obj):
            missing.append(name)
        if inspect.isclass(obj):
            missing += [f"{name}.{m}" for m, f in _members(obj) if not (f.__doc__ or "").strip()]
    assert not missing, f"without a docstring: {missing}"


@pytest.mark.parametrize("folder", FOLDERS)
def test_every_python_file_starts_with_a_docstring(folder):
    files = sorted((ROOT / folder).glob("*.py"))
    assert files
    missing = [p.name for p in files if not ast.get_docstring(ast.parse(p.read_text(encoding="utf-8")))]
    assert not missing, f"{folder}: without a module docstring: {missing}"
