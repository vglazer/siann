"""A GPU session run in order, from a pushed commit: the TestPyPI development build of that commit, the notebook
generated for that build, the run started at once, the commit's CI watched meanwhile, and a passing run's
verification record added to benchmarks/results/gpu_verified.json. The order is the point: a run
needs only the build (scripts/kaggle_run.py uploads the local notebook; GitHub plays no part), while pushing the
notebook waits for CI (a push cancels the branch's running CI). Waiting for CI before running cost the 4.2 session 40
minutes (2026-12-31). It never commits or pushes: when CI has passed it says the notebook may be committed.

    python scripts/gpu_session.py nvidia_check                  # run on Kaggle through its API (kaggle_run.py)
    python scripts/gpu_session.py nvidia_check --by-hand        # generate it, say how to run it on Kaggle by hand
    python scripts/gpu_session.py nvidia_check --build 4.1.0.dev51   # a build of this commit that exists: no new one
    python scripts/gpu_session.py nvidia_cuvs_graphs --no-build      # a notebook that installs no siann: run it alone
    python scripts/gpu_session.py nvidia_check --branch cuda-graph   # a pushed branch's head (kernels verified first)

The notebook is one of benchmarks/make_notebook_<name>.py that takes a build (--siann-test, --sha); with --no-build,
one that takes none (it installs no siann, such as cuVS's own graphs): generated from the checkout and run, with no
build and no CI to wait for. The commit is
main's head, pushed (release.yml builds main), or with --branch a branch's head, pushed: a kernel file is verified on a
branch before it reaches main (python/tests/test_gpu_verified.py fails on main without its record), and CI, which runs
on pushes to main alone, is started on the branch by hand. Kaggle's run: --queue minutes before a run still queued is deleted,
--limit minutes followed (kaggle_run.py's options)."""
from __future__ import annotations

import argparse
import calendar
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = ROOT / "benchmarks"


def stamp() -> str:
    return time.strftime("%H:%M:%S UTC", time.gmtime())


def say(text: str) -> None:
    print(f"{stamp()} {text}", flush=True)


def generators() -> list[str]:
    """The notebooks bound to a build: the generators that take --siann-test."""
    return sorted(p.stem.removeprefix("make_notebook_") for p in BENCHMARKS.glob("make_notebook_*.py")
                  if "--siann-test" in p.read_text(encoding="utf-8"))


class Shell:
    """Every outside command the session runs, in one place (the tests replace it)."""

    def out(self, *cmd: str, cwd: Path = ROOT, both: bool = False) -> str:
        """A command's output (stdout; with ``both``, stdout and stderr together, where gh prints some of it)."""
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=False)
        if r.returncode:
            raise SystemExit(f"{' '.join(cmd)} failed: {(r.stderr or r.stdout).strip()}")
        return (r.stdout + ("\n" + r.stderr if both else "")).strip()

    def run(self, *cmd: str, cwd: Path = ROOT) -> int:
        return subprocess.run(cmd, cwd=cwd, check=False).returncode

    def start(self, *cmd: str, cwd: Path = ROOT):
        """A command left running (the Kaggle run): an object with wait() -> exit code."""
        return subprocess.Popen(cmd, cwd=cwd)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def now(self) -> float:
        return time.time()


def crate_version(root: Path = ROOT) -> str:
    text = (root / "crates" / "siann-py" / "Cargo.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"', text, flags=re.MULTILINE).group(1)


def find_run(sh: Shell, workflow: str, commit: str, after: float, event: str | None = None, tries: int = 20) -> dict:
    """The newest run of ``workflow`` for ``commit`` created after ``after`` (a time.time() value): its id and number,
    retried while GitHub registers it."""
    for _ in range(tries):
        fields = "databaseId,number,headSha,createdAt,event"
        runs = json.loads(sh.out("gh", "run", "list", "--workflow", workflow, "--commit", commit, "--limit", "10",
                                 "--json", fields))
        for r in runs:
            created = calendar.timegm(time.strptime(r["createdAt"], "%Y-%m-%dT%H:%M:%SZ"))
            if r["headSha"] == commit and created >= after - 60 and (event is None or r["event"] == event):
                return r
        sh.sleep(5)
    raise SystemExit(f"no {workflow} run for {commit[:12]} appeared on GitHub")


VERIFIED = ROOT / "benchmarks" / "results" / "gpu_verified.json"


def run_log(out: Path) -> str:
    """The text a Kaggle run printed, from the log kaggle_run.py downloaded into ``out`` (a JSON list of
    {"stream_name", "time", "data"}; plain text where it is not)."""
    text = []
    for log in sorted(out.glob("*.log")):
        raw = log.read_text(encoding="utf-8", errors="replace")
        try:
            text.append("".join(e.get("data", "") for e in json.loads(raw)))
        except (json.JSONDecodeError, AttributeError):
            text.append(raw)
    return "".join(text)


def add_record(text: str, verified: Path = VERIFIED) -> list[str]:
    """Adds the run's verification record (its "GPU-VERIFIED {...}" line) to ``verified`` where every entry's outcome
    is pass, each kernel file's entry once (by commit and hash); returns the files it added entries for. A failed run's
    record is never added (the gate's test must keep failing on a kernel no passing run covers)."""
    m = re.search(r"GPU-VERIFIED (\{.*\})", text)
    if not m:
        return []
    record = json.loads(m.group(1))
    if not all(e.get("outcome") == "pass" for entries in record.values() for e in entries):
        return []
    data = json.loads(verified.read_text(encoding="utf-8"))
    added = []
    for path, entries in record.items():
        have = data["files"].setdefault(path, [])
        for e in entries:
            if not any(x.get("commit") == e["commit"] and x.get("sha256") == e["sha256"] for x in have):
                have.append(e)
                added.append(path)
    if added:
        verified.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return added


def dispatched(sh: Shell, said: str, commit: str) -> dict | None:
    """The run ``gh workflow run`` started, from the URL it prints (gh 2.108 does): its id and number, checked to be this
    commit's. None where it printed none (an older gh): the caller then looks the run up, which can pick another
    manual run of the same commit started at the same moment, such as a rehearsal (2026-12-31: avoided by seconds)."""
    m = re.search(r"/actions/runs/(\d+)", said)
    if not m:
        return None
    run = json.loads(sh.out("gh", "run", "view", m.group(1), "--json", "databaseId,number,headSha"))
    if run["headSha"] != commit:
        raise SystemExit(f"run {m.group(1)} is of {run['headSha'][:12]}, not {commit[:12]}")
    return run


def session(name: str, by_hand: bool, queue: float, limit: float, sh: Shell | None = None,
            build: str | None = None, branch: str = "main", notebook_args: tuple[str, ...] = ()) -> int:
    sh = sh or Shell()
    if name not in generators():
        raise SystemExit(f"{name}: not a notebook bound to a build; one of {', '.join(generators())}")
    sh.out("git", "fetch", "-q", "origin")
    commit = sh.out("git", "rev-parse", "HEAD")
    if sh.out("git", "rev-parse", f"origin/{branch}") != commit:
        raise SystemExit(f"HEAD ({commit[:12]}) is not {branch}'s head on GitHub: push it first (release.yml builds "
                         f"the branch's head)")
    if sh.out("git", "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("the checkout has uncommitted changes: the notebook is generated from the commit's code")

    # 1. the development build of the commit, the Linux x86-64 wheel alone (what Kaggle installs), unless one exists
    if build:
        version = build                                            # the generator checks it is this commit's
        say(f"reusing siann {version} (the generator checks it is on TestPyPI and built from {commit[:12]})")
    else:
        t0 = sh.now()
        said = sh.out("gh", "workflow", "run", "release.yml", "--ref", branch, "-f", "publish=testpypi", "-f",
                      "wheels=linux-x86_64", both=True)
        run = dispatched(sh, said, commit) or find_run(sh, "release.yml", commit, t0, event="workflow_dispatch")
        say(f"the development build of {commit[:12]}: release run {run['databaseId']} (a few minutes)")
        if sh.run("gh", "run", "watch", str(run["databaseId"]), "--exit-status", "--interval", "15") != 0:
            raise SystemExit(f"the development build failed: gh run view {run['databaseId']} --log-failed")
        version = f"{crate_version()}.dev{run['number']}"          # set_dev_version.py, from the run's number
        say(f"built siann {version}")

    # 2. the notebook for that build (its generator checks the build on TestPyPI and the commit on GitHub)
    sh.out(sys.executable, f"make_notebook_{name}.py", "--siann-test", version, "--sha", commit, *notebook_args,
           cwd=BENCHMARKS)
    notebook = BENCHMARKS / "notebooks" / f"{name}.ipynb"
    say(f"generated {notebook.relative_to(ROOT)} for siann {version}")

    # 3. the run, at once: it needs the build alone, not the notebook on GitHub, nor CI
    kaggle = None
    if by_hand:
        say(f"run it now: import {notebook.relative_to(ROOT)} from this checkout in Kaggle (GPU T4 x2, internet on), "
            "then Run all")
    else:
        kaggle = sh.start(sys.executable, "-u", str(ROOT / "scripts" / "kaggle_run.py"), str(notebook),
                          "--queue", str(queue), "--limit", str(limit))
        say("the Kaggle run started (kaggle_run.py), while the commit's CI runs")

    # 4. the commit's CI, meanwhile: only pushing the notebook waits for it (on a branch, started here: CI runs on
    # pushes to main alone)
    # A CI that cannot be found or ran on another commit (the branch pushed to meanwhile: 2027-01-01) fails the
    # session's verdict, never its following of the Kaggle run: the run's outputs are still downloaded
    try:
        if branch == "main":
            ci = find_run(sh, "ci.yml", commit, 0)
        else:
            t0 = sh.now()
            said = sh.out("gh", "workflow", "run", "ci.yml", "--ref", branch, both=True)
            ci = dispatched(sh, said, commit) or find_run(sh, "ci.yml", commit, t0, event="workflow_dispatch")
            say(f"CI started on {branch} at {commit[:12]}: run {ci['databaseId']}")
    except SystemExit as e:
        ci = None
        say(f"CI of {commit[:12]} not checked ({e}); do not push to {branch} during a session: the Kaggle run is "
            "still followed")
    passed = ci is not None and sh.run("gh", "run", "watch", str(ci["databaseId"]), "--exit-status", "--interval",
                                       "30") == 0
    if passed:
        say(f"CI passed on {commit[:12]}: the notebook may be committed and pushed now "
            f"(git add {notebook.relative_to(ROOT)}; pushing no longer cancels a CI run of this commit)")
    elif ci is not None:
        say(f"CI failed on {commit[:12]} (gh run view {ci['databaseId']} --log-failed): keep the notebook out of main "
            "until it is fixed")

    code = kaggle.wait() if kaggle is not None else 0
    if kaggle is not None:
        out = BENCHMARKS / "kaggle-output" / name
        say(f"the Kaggle run ended (exit code {code}); its outputs are in {out.relative_to(ROOT)}/")
        added = add_record(run_log(out)) if out.is_dir() else []
        if added:
            say(f"its verification record added to {VERIFIED.relative_to(ROOT)} for {', '.join(sorted(set(added)))}: "
                "commit it with the notebook")
    return 0 if passed and code == 0 else 1


def unbuilt() -> list[str]:
    """The notebooks that install no siann: the generators that take no --siann-test."""
    return sorted(p.stem.removeprefix("make_notebook_") for p in BENCHMARKS.glob("make_notebook_*.py")
                  if "--siann-test" not in p.read_text(encoding="utf-8"))


def session_unbuilt(name: str, by_hand: bool, queue: float, limit: float, sh: Shell | None = None) -> int:
    """A notebook that installs no siann: generated from the checkout, then run through kaggle_run.py (or by hand).
    No development build and no CI: nothing of siann's runs there."""
    sh = sh or Shell()
    if name not in unbuilt():
        raise SystemExit(f"{name}: not a notebook without a build (a notebook bound to a build runs without "
                         f"--no-build); one of {', '.join(unbuilt())}")
    commit = sh.out("git", "rev-parse", "HEAD")
    sh.out(sys.executable, f"make_notebook_{name}.py", cwd=BENCHMARKS)
    notebook = BENCHMARKS / "notebooks" / f"{name}.ipynb"
    say(f"generated {notebook.relative_to(ROOT)} from the checkout (HEAD {commit[:12]}; no siann installed there)")
    if by_hand:
        say(f"run it now: import {notebook.relative_to(ROOT)} from this checkout in Kaggle (GPU T4 x2, internet on), "
            "then Run all")
        return 0
    kaggle = sh.start(sys.executable, "-u", str(ROOT / "scripts" / "kaggle_run.py"), str(notebook),
                      "--queue", str(queue), "--limit", str(limit))
    say("the Kaggle run started (kaggle_run.py)")
    code = kaggle.wait()
    say(f"the Kaggle run ended (exit code {code}); its outputs are in "
        f"{(BENCHMARKS / 'kaggle-output' / name).relative_to(ROOT)}/")
    return code


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("notebook", help="a notebook bound to a build: " + ", ".join(generators()))
    p.add_argument("--no-build", action="store_true", help="a notebook that installs no siann: " + ", ".join(unbuilt()))
    p.add_argument("--by-hand", action="store_true", help="generate it and say how to run it, instead of the API")
    p.add_argument("--queue", type=float, default=30, help="minutes a Kaggle run may wait queued before it is deleted")
    p.add_argument("--limit", type=float, default=90, help="minutes the Kaggle run is followed")
    p.add_argument("--build", help="a development build of this commit that exists (VERSION.devN): no new build")
    p.add_argument("--branch", default="main", help="the pushed branch whose head is built and run (default main)")
    p.add_argument("--notebook-args", default="", help="more options for the notebook's generator, such as "
                   "\"--datasets nytimes music100\"")
    a = p.parse_args()
    if a.no_build:
        sys.exit(session_unbuilt(a.notebook, a.by_hand, a.queue, a.limit))
    sys.exit(session(a.notebook, a.by_hand, a.queue, a.limit, build=a.build, branch=a.branch,
                     notebook_args=tuple(a.notebook_args.split())))


if __name__ == "__main__":
    main()
