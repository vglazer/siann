"""The README is siann's front door: short, about what siann does now, its detail on the other pages (PLATFORMS,
BACKENDS, PLUGINS, TUNING, BENCHMARKS, IMPLEMENTATION). The parts of that a script can check: its length stays within
BUDGET lines (it was held near 165), and it names no version numbers (the pages and the results files carry them).
python/tests/test_readme.py runs this; so does a hook on the maintainer's machine whenever the README changes.

    python scripts/readme_check.py               # what is out of bounds, if anything; exit 1 if so
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 170                                   # lines
VERSION = re.compile(r"\b\d+\.\d+\.\d+\b")     # a three-part version, such as a release's


def problems(text: str) -> list[str]:
    found = []
    lines = text.splitlines()
    if len(lines) > BUDGET:
        found.append(f"README.md has {len(lines)} lines, over its budget of {BUDGET}: move detail to the other pages")
    for n, line in enumerate(lines, 1):
        for m in VERSION.finditer(line):
            found.append(f"README.md:{n}: names version {m.group(0)} (the other pages and the results files carry them)")
    return found


def main() -> None:
    found = problems((ROOT / "README.md").read_text(encoding="utf-8"))
    print("\n".join(found) if found else f"README.md: within {BUDGET} lines, no version numbers")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
