"""The README's checkable bounds (scripts/readme_check.py): within its line budget, no version numbers."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("readme_check", ROOT / "scripts" / "readme_check.py")
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)


def test_the_readme_stays_within_its_bounds():
    found = rc.problems((ROOT / "README.md").read_text(encoding="utf-8"))
    assert not found, "\n".join(found)


def test_the_check_finds_length_and_versions():
    assert rc.problems("a line\n" * rc.BUDGET) == []
    assert "over its budget" in rc.problems("a line\n" * (rc.BUDGET + 1))[0]
    assert rc.problems("siann 4.1.0 is out\nPython 3.12 or later\n") == [
        "README.md:1: names version 4.1.0 (the other pages and the results files carry them)"]
