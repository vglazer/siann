"""Finds a passing rehearsal of a release, so the release need not run the tests again.

A rehearsal is a run of the release workflow started by hand with wheels "all": it runs the CI tests,
builds every wheel and publishes a development version to TestPyPI. When one has passed, every test job
included, on the commit being released, or on an ancestor that differs from it only in the release workflow
or this script, the code was tested as it is and the release builds and publishes without repeating the tests
(about 26 minutes). Without such a rehearsal, or if this lookup fails, the release runs the tests.

Run in the release workflow (python scripts/find_rehearsal.py SHA), with GH_TOKEN and GITHUB_REPOSITORY set;
writes rehearsed=true or false to $GITHUB_OUTPUT, the run it found to $GITHUB_STEP_SUMMARY.
"""
import json
import os
import sys
import urllib.request
from collections.abc import Callable, Iterable

WORKFLOW = ".github/workflows/release.yml"
# the release workflow's job id for the CI tests: GitHub names their jobs "tests / ..."
TESTS_PREFIX = "tests / "
# files a commit may change after its rehearsal without the tests running again: the release machinery alone
MAY_DIFFER = frozenset({WORKFLOW, "scripts/find_rehearsal.py"})


def tests_passed(jobs: Iterable[dict]) -> bool:
    """Whether a run's CI test jobs ran and every one of them succeeded (the latest attempt of each)."""
    tests = [job for job in jobs if job["name"].startswith(TESTS_PREFIX)]
    return bool(tests) and all(job["conclusion"] == "success" for job in tests)


def same_code(rehearsed: str, sha: str, compare: Callable[[str, str], dict]) -> bool:
    """Whether sha is the rehearsed commit, or descends from it changing only files in MAY_DIFFER."""
    if rehearsed == sha:
        return True
    diff = compare(rehearsed, sha)
    return diff["status"] == "ahead" and all(f["filename"] in MAY_DIFFER for f in diff["files"])


def find(sha: str, runs: Iterable[dict], jobs: Callable[[int], list[dict]],
         compare: Callable[[str, str], dict]) -> dict | None:
    """The newest successful rehearsal whose tests passed on the same code as sha, or None."""
    for run in runs:
        if run["event"] != "workflow_dispatch" or run["conclusion"] != "success":
            continue
        if same_code(run["head_sha"], sha, compare) and tests_passed(jobs(run["id"])):
            return run
    return None


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: find_rehearsal.py SHA")
    sha, repo, token = sys.argv[1], os.environ["GITHUB_REPOSITORY"], os.environ["GH_TOKEN"]

    def get(path: str) -> dict:
        request = urllib.request.Request(f"https://api.github.com/repos/{repo}/{path}", headers={
            "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    runs = get("actions/workflows/release.yml/runs?event=workflow_dispatch&status=success&per_page=30")
    run = find(sha, runs["workflow_runs"],
               lambda run_id: get(f"actions/runs/{run_id}/jobs?filter=latest&per_page=100")["jobs"],
               lambda base, head: get(f"compare/{base}...{head}"))
    if run is None:
        line = f"No passing rehearsal of {sha[:12]} found: the release runs the tests."
    else:
        line = (f"Rehearsal [{run['id']}]({run['html_url']}) passed the tests on {run['head_sha'][:12]}: "
                f"the release skips them.")
    print(line)
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            out.write(f"rehearsed={'true' if run else 'false'}\n")
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(line + "\n")


if __name__ == "__main__":
    main()
