"""Reads GitHub Actions' record of siann's test runs, so the tests run once per commit and a run GitHub broke is
retried (python scripts/ci_runs.py COMMAND ARG, with GH_TOKEN and GITHUB_REPOSITORY set):

  tested SHA    release.yml's first job, for a release and for a rehearsal (wheels "all"): whether the CI tests
                already passed on this code, in a CI run (ci.yml, pushed or started by hand) or a rehearsal, on the
                commit or on an ancestor that differs from it only in the release machinery (MAY_DIFFER). A CI run
                of the commit still going, or about to be retried, is waited for (up to WAIT_MINUTES). Writes
                tested=true or false to $GITHUB_OUTPUT and what it found to $GITHUB_STEP_SUMMARY; the workflow
                runs the tests unless true, so a failed lookup runs them.
  retry RUN_ID  retry.yml, when a CI or release run ends: reruns a failed run's jobs, once, if every job that did
                not succeed is one GitHub cancelled without ever giving it a runner (no runner, no steps, cancelled
                after 15 minutes: macOS jobs, five times on 2026-12-26). A run with a real failure is left alone,
                and so is one cancelled whole (a newer push superseded it).
"""
import json
import os
import sys
import time
import urllib.request
from collections.abc import Callable, Iterable
from datetime import UTC, datetime

RELEASE = ".github/workflows/release.yml"
RETRY = ".github/workflows/retry.yml"
# release.yml's job id for the CI tests: GitHub names their jobs "tests / ..."; a CI run's jobs have no prefix
TESTS_PREFIX = "tests / "
# files a commit may change after its tests passed without them running again: the release machinery alone
MAY_DIFFER = frozenset({RELEASE, RETRY, "scripts/ci_runs.py"})
# how long the lookup waits for the commit's own CI run (CI's slowest job took 26 minutes, plus a queue)
WAIT_MINUTES = 75
# how long after a run failed its retry may still be on the way
RETRY_GRACE_MINUTES = 10
SETTLED = ("success", "skipped", "neutral")


def runnerless(job: dict) -> bool:
    """A job GitHub cancelled without ever giving it a runner."""
    return job["conclusion"] == "cancelled" and not job.get("runner_name") and not job.get("steps")


def retry_due(run: dict, jobs: Iterable[dict]) -> bool:
    """Whether a finished run failed only through runner-less jobs, at its first attempt."""
    if run["conclusion"] != "failure" or run["run_attempt"] != 1:
        return False
    unsettled = [job for job in jobs if job["conclusion"] not in SETTLED]
    return bool(unsettled) and all(runnerless(job) for job in unsettled)


def passed(jobs: Iterable[dict], prefix: str) -> bool:
    """Whether the test jobs (names starting with prefix) ran and every one succeeded (latest attempts)."""
    tests = [job for job in jobs if job["name"].startswith(prefix)]
    return bool(tests) and all(job["conclusion"] == "success" for job in tests)


def same_code(tested: str, sha: str, compare: Callable[[str, str], dict]) -> bool:
    """Whether sha is the tested commit, or descends from it changing only files in MAY_DIFFER."""
    if tested == sha:
        return True
    diff = compare(tested, sha)
    return diff["status"] == "ahead" and all(f["filename"] in MAY_DIFFER for f in diff["files"])


def find(sha: str, ci_runs: Iterable[dict], rehearsals: Iterable[dict], jobs: Callable[[int], list[dict]],
         compare: Callable[[str, str], dict]) -> dict | None:
    """The newest CI run, or else rehearsal, whose tests passed on the same code as sha; None if there is none."""
    candidates = [(run, "") for run in ci_runs if run["event"] in ("push", "workflow_dispatch")]
    candidates += [(run, TESTS_PREFIX) for run in rehearsals if run["event"] == "workflow_dispatch"]
    for run, prefix in candidates:
        if (run["conclusion"] == "success" and same_code(run["head_sha"], sha, compare)
                and passed(jobs(run["id"]), prefix)):
            return run
    return None


def still_coming(own_runs: Iterable[dict], jobs: Callable[[int], list[dict]], now: datetime) -> list[dict]:
    """The commit's own CI runs worth waiting for: still going, or failed so recently that a retry is coming."""
    waiting = []
    for run in own_runs:
        if run["status"] != "completed":
            waiting.append(run)
        elif retry_due(run, jobs(run["id"])):
            ended = datetime.fromisoformat(run["updated_at"])
            if (now - ended).total_seconds() < RETRY_GRACE_MINUTES * 60:
                waiting.append(run)
    return waiting


def _api(repo: str, token: str) -> Callable[..., dict]:
    def call(path: str, method: str = "GET") -> dict:
        request = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/{path}", method=method,
            data=b"" if method == "POST" else None,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
        return json.loads(body) if body else {}
    return call


def _report(line: str, output: str | None = None) -> None:
    print(line, flush=True)
    if output is not None and "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            out.write(output + "\n")
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(line + "\n")


def tested(sha: str, api: Callable[..., dict]) -> None:
    def jobs(run_id: int) -> list[dict]:
        return api(f"actions/runs/{run_id}/jobs?filter=latest&per_page=100")["jobs"]

    deadline = time.monotonic() + WAIT_MINUTES * 60
    while time.monotonic() < deadline:
        own = api(f"actions/workflows/ci.yml/runs?head_sha={sha}&per_page=30")["workflow_runs"]
        waiting = still_coming(own, jobs, datetime.now(UTC))
        if not waiting:
            break
        print(f"waiting for CI run {waiting[0]['id']} on {sha[:12]} ({waiting[0]['status']})", flush=True)
        time.sleep(60)
    ci = api("actions/workflows/ci.yml/runs?status=success&per_page=30")["workflow_runs"]
    rehearsals = api("actions/workflows/release.yml/runs?event=workflow_dispatch&status=success&per_page=30")
    run = find(sha, ci, rehearsals["workflow_runs"], jobs, lambda base, head: api(f"compare/{base}...{head}"))
    if run is None:
        _report(f"No passing test run of {sha[:12]}'s code found: the tests run here.", "tested=false")
    else:
        _report(f"{run['name']} run [{run['id']}]({run['html_url']}) passed the tests on {run['head_sha'][:12]}: "
                f"they are skipped here.", "tested=true")


def retry(run_id: str, api: Callable[..., dict]) -> None:
    run = api(f"actions/runs/{run_id}")
    jobs = api(f"actions/runs/{run_id}/jobs?filter=latest&per_page=100")["jobs"]
    if not retry_due(run, jobs):
        _report(f"Run {run_id} ({run['conclusion']}, attempt {run['run_attempt']}): not retried.")
        return
    api(f"actions/runs/{run_id}/rerun-failed-jobs", method="POST")
    names = ", ".join(job["name"] for job in jobs if runnerless(job))
    _report(f"Run {run_id}: GitHub gave no runner to {names}; its failed jobs are rerun (attempt 2).")


def main() -> None:
    commands = {"tested": tested, "retry": retry}
    if len(sys.argv) != 3 or sys.argv[1] not in commands:
        raise SystemExit("usage: ci_runs.py tested SHA | retry RUN_ID")
    commands[sys.argv[1]](sys.argv[2], _api(os.environ["GITHUB_REPOSITORY"], os.environ["GH_TOKEN"]))


if __name__ == "__main__":
    main()
