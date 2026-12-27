"""scripts/ci_runs.py: when a release or rehearsal may skip the tests a CI run or rehearsal already passed, when it
waits for the commit's own CI run, and when a failed run is retried (on fakes of GitHub's API, shaped as it
answered on 2026-12-26: no network); and that the workflows and the script agree on names."""
import importlib.util
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ci_runs", ROOT / "scripts" / "ci_runs.py")
ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci)

NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)


def job(name, conclusion="success", runner="GitHub Actions 1000006145", steps=12):
    return {"name": name, "conclusion": conclusion, "runner_name": runner, "steps": [{}] * steps}


# a job GitHub cancelled after 15 minutes without a runner, as the API reported five on 2026-12-26
RUNNERLESS = job("Rust (macos-latest)", "cancelled", runner="", steps=0)
CI_PASSED = [job("Lint (Python)"), job("Python (macos-latest)"), job("Rust (ubuntu-latest)")]
REHEARSAL_PASSED = [job("tests / Python (macos-latest)"), job("tests / Rust (ubuntu-latest)"),
                    job("Wheel (ubuntu-latest, x86_64)")]


def run(sha, run_id=1, event="push", conclusion="success", **fields):
    return {"event": event, "conclusion": conclusion, "head_sha": sha, "id": run_id, "status": "completed",
            "run_attempt": 1, **fields}


def rehearsal(sha, run_id=1, **fields):
    return run(sha, run_id, event="workflow_dispatch", **fields)


def jobs(listed):
    return lambda run_id: listed


def compare(files, status="ahead"):
    return lambda base, head: {"status": status, "files": [{"filename": f} for f in files]}


def no_compare(base, head):
    raise AssertionError("the same commit needs no comparison")


MACHINERY = [".github/workflows/release.yml", ".github/workflows/retry.yml", "scripts/ci_runs.py"]


@pytest.mark.parametrize("case, ci_runs, rehearsals, listed, diff, found", [
    ("CI passed on the commit", [run("A")], [], CI_PASSED, no_compare, True),
    ("CI started by hand passed on the commit", [run("A", event="workflow_dispatch")], [], CI_PASSED, no_compare,
     True),
    ("a rehearsal passed on the commit", [], [rehearsal("A")], REHEARSAL_PASSED, no_compare, True),
    ("CI passed on an ancestor differing in the release machinery", [run("B")], [], CI_PASSED,
     compare(MACHINERY), True),
    ("CI passed on an ancestor differing in code", [run("B")], [], CI_PASSED,
     compare([".github/workflows/release.yml", "python/siann/_graph.py"]), False),
    ("the commit is older than the passing run", [run("B")], [], CI_PASSED, compare([], "behind"), False),
    ("the commit diverged from the passing run", [run("B")], [], CI_PASSED, compare(MACHINERY, "diverged"), False),
    ("a pull request's CI (it tests a merge, not the commit)", [run("A", event="pull_request")], [], CI_PASSED,
     no_compare, False),
    ("CI failed", [run("A", conclusion="failure")], [], CI_PASSED, no_compare, False),
    ("a CI job failed", [run("A")], [], CI_PASSED + [job("Docs", "failure")], no_compare, False),
    ("a CI job skipped", [run("A")], [], CI_PASSED + [job("Docs", "skipped")], no_compare, False),
    ("a development build: no test jobs", [], [rehearsal("A")], REHEARSAL_PASSED[2:], no_compare, False),
    ("a rehearsal whose tests were skipped (CI had passed)", [], [rehearsal("A")],
     [job("tests", "skipped")] + REHEARSAL_PASSED[2:], no_compare, False),
    ("a release run, not a rehearsal", [], [run("A", event="release")], REHEARSAL_PASSED, no_compare, False),
    ("nothing ran", [], [], [], no_compare, False),
])
def test_the_tests_are_skipped_only_after_they_passed_on_the_same_code(case, ci_runs, rehearsals, listed, diff,
                                                                        found):
    sha = "A" if diff is no_compare else "C"
    assert (ci.find(sha, ci_runs, rehearsals, jobs(listed), diff) is not None) == found, case


def test_the_newest_passing_ci_run_is_reported_first():
    runs = [run("A", 3, conclusion="failure"), run("A", 2), run("A", 1)]
    assert ci.find("A", runs, [rehearsal("A", 9)], jobs(CI_PASSED), no_compare)["id"] == 2


@pytest.mark.parametrize("case, state, listed, due", [
    ("only a runner-less job failed", {}, CI_PASSED + [RUNNERLESS], True),
    ("runner-less, the jobs after it skipped", {}, CI_PASSED + [RUNNERLESS, job("Publish", "skipped")], True),
    ("a real failure beside it", {}, CI_PASSED + [RUNNERLESS, job("Python (windows-latest)", "failure")], False),
    ("a job cancelled after it had a runner", {}, CI_PASSED + [job("Python (macos-latest)", "cancelled")], False),
    ("already retried once", {"run_attempt": 2}, CI_PASSED + [RUNNERLESS], False),
    ("the whole run cancelled (a newer push superseded it)", {"conclusion": "cancelled"},
     CI_PASSED + [RUNNERLESS], False),
    ("the run passed", {"conclusion": "success"}, CI_PASSED, False),
])
def test_a_failed_run_is_retried_only_when_github_gave_jobs_no_runner(case, state, listed, due):
    failed = run("A", conclusion="failure") | state
    assert ci.retry_due(failed, listed) == due, case


@pytest.mark.parametrize("case, own, listed, waits", [
    ("CI still running", [run("A", status="in_progress", conclusion=None)], CI_PASSED, True),
    ("CI queued", [run("A", status="queued", conclusion=None)], CI_PASSED, True),
    ("CI passed", [run("A")], CI_PASSED, False),
    ("CI failed for real", [run("A", conclusion="failure")], [job("Lint", "failure")], False),
    ("CI just failed through a runner-less job: its retry is coming",
     [run("A", conclusion="failure", updated_at=(NOW - timedelta(minutes=2)).isoformat())],
     CI_PASSED + [RUNNERLESS], True),
    ("the same, long ago: no retry came",
     [run("A", conclusion="failure", updated_at=(NOW - timedelta(minutes=30)).isoformat())],
     CI_PASSED + [RUNNERLESS], False),
    ("no CI run of the commit", [], [], False),
])
def test_the_lookup_waits_for_the_commits_own_ci_run(case, own, listed, waits):
    assert bool(ci.still_coming(own, jobs(listed), NOW)) == waits, case


def test_the_workflows_and_the_script_agree():
    """The job the tests run as, the commands the workflows call, the workflow names the retry listens to and the
    files the lookup lets differ all exist as named: a rename would make every release run the tests, or no run
    be retried."""
    release = (ROOT / ci.RELEASE).read_text(encoding="utf-8")
    retry = (ROOT / ci.RETRY).read_text(encoding="utf-8")
    assert ci.TESTS_PREFIX == "tests / " and "\n  tests:\n" in release
    assert "uses: ./.github/workflows/ci.yml" in release
    assert 'python3 scripts/ci_runs.py tested "${{ github.sha }}"' in release
    assert "python3 scripts/ci_runs.py retry" in retry
    names = {re.search(r"^name: (.+)$", (ROOT / path).read_text(encoding="utf-8"), re.MULTILINE).group(1)
             for path in (".github/workflows/ci.yml", ci.RELEASE)}
    assert f"workflows: [{', '.join(sorted(names))}]" in retry
    assert all((ROOT / path).is_file() for path in ci.MAY_DIFFER)
