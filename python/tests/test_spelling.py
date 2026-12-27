"""American spelling in every tracked text file (scripts/spelling.py: the British and Canadian forms that kept slipping
in, with GitHub's own "cancelled" left alone where code names it), and the checker itself."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("spelling", ROOT / "scripts" / "spelling.py")
spelling = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(spelling)


@pytest.mark.skipif(shutil.which("git") is None, reason="lists the tracked files with git")
def test_every_tracked_text_file_is_spelled_the_american_way():
    names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           check=True).stdout.split()
    found = [line for name in names if not spelling.SKIP.search(name) for line in spelling.check_file(ROOT / name)]
    assert not found, "British or Canadian spellings (scripts/spelling.py names the American form):\n" + "\n".join(found)


@pytest.mark.parametrize("line, found", [
    ("The colour and behaviour of Neighbours", ["color", "behavior", "Neighbors"]),
    ("it was greyed out; we normalise and analyse", ["grayed", "normalize", "analyze"]),
    ("canceled after 15 minutes, cancelled before", ["canceled"]),
    ("modelling, labelled, travelled; emphasised", ["modeling", "labeled", "traveled", "emphasized"]),
    ('if job["conclusion"] == "cancelled": ...', []),                 # GitHub's value, as code must spell it
    ("!cancelled() && needs.tests.result", []),                       # GitHub's function
    ("the `colour` option of another library", []),                    # a name in backticks
    ("analyses of the emphasis; otherwise precise; exercise, compromise, rise", []),
])
def test_the_checker_finds_british_forms_and_leaves_names_alone(line, found):
    assert [american for _, american in spelling.find_line(line)] == found


def test_results_logs_and_citations_are_kept_as_they_are():
    for name in ("benchmarks/results/x.txt", "paper/refs.bib", "uv.lock", "logs/step-01.log"):
        assert spelling.SKIP.search(name)
    assert not spelling.SKIP.search("DEVELOPMENT.md")
