"""scripts/find_rehearsal.py: when a release may skip the CI tests a rehearsal already ran (on fakes of GitHub's
API: no network), and that the release workflow and the script agree on the job and file names."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("find_rehearsal", ROOT / "scripts" / "find_rehearsal.py")
fr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fr)

PASSED = [{"name": "tests / Python (macos-latest)", "conclusion": "success"},
          {"name": "tests / Rust (ubuntu-latest)", "conclusion": "success"},
          {"name": "Wheel (ubuntu-latest, x86_64)", "conclusion": "success"}]


def rehearsal(sha, run_id=1, **fields):
    return {"event": "workflow_dispatch", "conclusion": "success", "head_sha": sha, "id": run_id, **fields}


def jobs(listed):
    return lambda run_id: listed


def compare(files, status="ahead"):
    return lambda base, head: {"status": status, "files": [{"filename": f} for f in files]}


def no_compare(base, head):
    raise AssertionError("the same commit needs no comparison")


@pytest.mark.parametrize("case, runs, listed, diff, found", [
    ("the rehearsed commit", [rehearsal("A")], PASSED, no_compare, True),
    ("only the release machinery changed", [rehearsal("B")], PASSED,
     compare([".github/workflows/release.yml", "scripts/find_rehearsal.py"]), True),
    ("code changed too", [rehearsal("B")], PASSED,
     compare([".github/workflows/release.yml", "python/siann/_graph.py"]), False),
    ("the released commit is older than the rehearsal", [rehearsal("B")], PASSED, compare([], "behind"), False),
    ("diverged from the rehearsal", [rehearsal("B")], PASSED,
     compare([".github/workflows/release.yml"], "diverged"), False),
    ("a development build: no test jobs", [rehearsal("A")], PASSED[2:], no_compare, False),
    ("a test job failed", [rehearsal("A")], PASSED + [{"name": "tests / Lint", "conclusion": "failure"}],
     no_compare, False),
    ("a test job skipped", [rehearsal("A")], PASSED + [{"name": "tests / Lint", "conclusion": "skipped"}],
     no_compare, False),
    ("a release run, not a rehearsal", [rehearsal("A", event="release")], PASSED, no_compare, False),
    ("a failed rehearsal", [rehearsal("A", conclusion="failure")], PASSED, no_compare, False),
])
def test_a_release_skips_the_tests_only_after_a_passing_rehearsal_of_its_code(case, runs, listed, diff, found):
    sha = "A" if diff is no_compare else "C"
    assert (fr.find(sha, runs, jobs(listed), diff) is not None) == found, case


def test_the_newest_passing_rehearsal_is_the_one_reported():
    runs = [rehearsal("A", 3, conclusion="failure"), rehearsal("A", 2), rehearsal("A", 1)]
    assert fr.find("A", runs, jobs(PASSED), no_compare)["id"] == 2


def test_the_workflow_and_the_script_agree():
    """The job the script reads the tests from, the script's own path and the files it lets differ all exist as
    the release workflow names them: a renamed job or file would make every release run the tests (or worse)."""
    workflow = (ROOT / fr.WORKFLOW).read_text(encoding="utf-8")
    assert fr.TESTS_PREFIX == "tests / " and "\n  tests:\n" in workflow
    assert "uses: ./.github/workflows/ci.yml" in workflow
    assert "python3 scripts/find_rehearsal.py" in workflow
    assert all((ROOT / path).is_file() for path in fr.MAY_DIFFER)
