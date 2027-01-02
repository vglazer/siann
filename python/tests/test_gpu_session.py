"""scripts/gpu_session.py runs a GPU session in order: the Kaggle run starts once the build is ready, before the
commit's CI has finished (the run needs the build alone), and nothing is committed or pushed (a push would cancel CI,
and committing is the user's call)."""
import importlib.util
import json
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("gpu_session", ROOT / "scripts" / "gpu_session.py")
gs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gs)

COMMIT = "c" * 40


class Stand:
    """A stand-in shell: records every command in order, answers as git and gh would."""

    def __init__(self, head=COMMIT, main=COMMIT, dirty="", ci_passes=True, url=True, run_sha=COMMIT):
        self.events, self.head, self.main, self.dirty, self.ci_passes = [], head, main, dirty, ci_passes
        self.url, self.run_sha = url, run_sha

    def out(self, *cmd, cwd=None, both=False):
        self.events.append(("out", cmd))
        if cmd[:3] == ("gh", "workflow", "run"):
            return f"https://github.com/o/r/actions/runs/{2 if 'ci.yml' in cmd else 1}" if self.url else ""
        if cmd[:3] == ("gh", "run", "view"):
            return json.dumps({"databaseId": int(cmd[3]), "number": 77, "headSha": self.run_sha})
        if cmd[:2] == ("git", "rev-parse"):
            return self.head if cmd[2] == "HEAD" else self.main
        if cmd[:2] == ("git", "status"):
            return self.dirty
        if cmd[:3] == ("gh", "run", "list"):
            workflow = cmd[cmd.index("--workflow") + 1]
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 5))
            run = {"databaseId": 1 if workflow == "release.yml" else 2, "number": 77 if not self.url else 99,
                   "headSha": COMMIT,
                   "createdAt": now, "event": "workflow_dispatch" if workflow == "release.yml" else "push"}
            return json.dumps([run])
        return ""

    def run(self, *cmd, cwd=None):
        self.events.append(("run", cmd))
        if cmd[:3] == ("gh", "run", "watch") and cmd[3] == "2":       # CI's watch: it ends here
            self.events.append(("ci ended", ()))
            return 0 if self.ci_passes else 1
        return 0

    def start(self, *cmd, cwd=None):
        self.events.append(("start", cmd))
        stand = self

        class Run:
            def wait(self):
                stand.events.append(("kaggle ended", ()))
                return 0
        return Run()

    def sleep(self, seconds):
        pass

    def now(self):
        return time.time()


def names(sh):
    return [e[0] if e[0] in ("start", "ci ended", "kaggle ended") else " ".join(e[1][:3]) for e in sh.events]


def test_the_run_starts_before_ci_ends_and_nothing_is_pushed():
    sh = Stand()
    assert gs.session("nvidia_check", by_hand=False, queue=30, limit=90, sh=sh) == 0
    order = names(sh)
    assert order.index("gh workflow run") < order.index("start") < order.index("ci ended")
    generate = next(e for e in sh.events if any("make_notebook_nvidia_check.py" in str(c) for c in e[1]))
    assert f"{gs.crate_version()}.dev77" in generate[1] and COMMIT in generate[1]   # the build's version and commit
    kaggle = next(e for e in sh.events if e[0] == "start")
    assert "--queue" in kaggle[1] and kaggle[1][kaggle[1].index("--queue") + 1] == "30"
    commands = [" ".join(map(str, e[1])) for e in sh.events]
    assert not any(c.startswith(("git push", "git commit", "git add")) for c in commands)


def test_a_branch_is_built_from_its_head_and_its_ci_started_by_hand():
    """A kernel is verified on a branch before it reaches main: the build and CI are both started on the branch."""
    sh = Stand()
    assert gs.session("nvidia_check", by_hand=False, queue=30, limit=90, sh=sh, branch="cuda-graph") == 0
    commands = [e[1] for e in sh.events]
    assert ("git", "rev-parse", "origin/cuda-graph") in commands
    release = next(c for c in commands if c[:4] == ("gh", "workflow", "run", "release.yml"))
    ci = next(c for c in commands if c[:4] == ("gh", "workflow", "run", "ci.yml"))
    assert release[release.index("--ref") + 1] == ci[ci.index("--ref") + 1] == "cuda-graph"
    assert names(sh).index("start") < names(sh).index("ci ended")


def test_a_ci_run_of_another_commit_still_follows_the_kaggle_run(capsys):
    """The branch pushed to during a session (2027-01-01): CI's run is of another commit. The session's verdict fails,
    but the Kaggle run is followed to its end, so its outputs are still downloaded."""
    class Pushed(Stand):
        def out(self, *cmd, cwd=None, both=False):
            if cmd[:3] == ("gh", "run", "view") and cmd[3] == "2":
                self.events.append(("out", cmd))
                return json.dumps({"databaseId": 2, "number": 77, "headSha": "e" * 40})
            return super().out(*cmd, cwd=cwd, both=both)
    sh = Pushed()
    assert gs.session("nvidia_check", by_hand=False, queue=30, limit=90, sh=sh, branch="cuda-graph") == 1
    assert "kaggle ended" in names(sh)
    assert "do not push to cuda-graph during a session" in capsys.readouterr().out


def test_by_hand_starts_nothing_and_still_waits_for_ci_before_saying_commit(capsys):
    sh = Stand()
    assert gs.session("nvidia_check", by_hand=True, queue=30, limit=90, sh=sh) == 0
    assert "start" not in names(sh)
    out = capsys.readouterr().out
    assert out.index("run it now") < out.index("CI passed") and "may be committed" in out


def test_a_failed_ci_says_keep_the_notebook_out():
    sh = Stand(ci_passes=False)
    assert gs.session("nvidia_check", by_hand=False, queue=30, limit=90, sh=sh) == 1


@pytest.mark.parametrize("stand, match", [(Stand(main="d" * 40), "not main's head"),
                                          (Stand(dirty=" M x.py"), "uncommitted changes")])
def test_it_refuses_a_commit_not_built_from(stand, match):
    with pytest.raises(SystemExit, match=match):
        gs.session("nvidia_check", by_hand=False, queue=30, limit=90, sh=stand)
    assert not any(e[1][:3] == ("gh", "workflow", "run") for e in stand.events)


def test_only_notebooks_bound_to_a_build():
    assert "nvidia_check" in gs.generators() and "tpu" not in gs.generators()
    with pytest.raises(SystemExit, match="not a notebook bound to a build"):
        gs.session("tpu", by_hand=True, queue=30, limit=90, sh=Stand())


def test_an_existing_build_is_reused_without_a_new_one():
    sh = Stand()
    assert gs.session("nvidia_check", by_hand=False, queue=30, limit=90, sh=sh, build="9.9.9.dev5") == 0
    assert not any(e[1][:3] == ("gh", "workflow", "run") for e in sh.events)
    generate = next(e for e in sh.events if any("make_notebook_nvidia_check.py" in str(c) for c in e[1]))
    assert "9.9.9.dev5" in generate[1]
    order = names(sh)
    assert order.index("start") < order.index("ci ended")


def test_the_build_is_the_run_gh_started_not_the_newest_of_the_commit():
    """A rehearsal of the same commit started a moment later is the newest manual run in the list (number 99 here):
    the session takes its build from the URL gh printed (run 1, number 77), checked to be this commit's."""
    sh = Stand()
    assert gs.session("nvidia_check", by_hand=True, queue=30, limit=90, sh=sh) == 0
    generate = next(e for e in sh.events if any("make_notebook_nvidia_check.py" in str(c) for c in e[1]))
    assert f"{gs.crate_version()}.dev77" in generate[1]
    assert not any(e[1][:3] == ("gh", "run", "list") and "release.yml" in e[1] for e in sh.events)


def test_a_run_of_another_commit_is_refused():
    with pytest.raises(SystemExit, match="not cccccccccccc"):
        gs.session("nvidia_check", by_hand=True, queue=30, limit=90, sh=Stand(run_sha="d" * 40))


def test_without_a_url_the_run_is_looked_up():
    sh = Stand(url=False)
    assert gs.session("nvidia_check", by_hand=True, queue=30, limit=90, sh=sh) == 0
    assert any(e[1][:3] == ("gh", "run", "list") and "release.yml" in e[1] for e in sh.events)


def test_a_passing_run_s_record_is_added_once_and_a_failing_one_never(tmp_path):
    verified = tmp_path / "gpu_verified.json"
    verified.write_text(json.dumps({"_about": ".", "files": {"python/siann/k.py": []}}), encoding="utf-8")
    entry = {"sha256": "ab", "commit": "c1", "outcome": "pass"}
    log = [{"stream_name": "stdout", "time": 1.0, "data": "... GPU-VERIFIED " + json.dumps(
        {"python/siann/k.py": [entry]}) + "\n"}]
    (tmp_path / "run.log").write_text(json.dumps(log), encoding="utf-8")
    text = gs.run_log(tmp_path)
    assert gs.add_record(text, verified) == ["python/siann/k.py"]
    assert gs.add_record(text, verified) == []                        # the same entry: not twice
    assert json.loads(verified.read_text(encoding="utf-8"))["files"]["python/siann/k.py"] == [entry]
    failed = "GPU-VERIFIED " + json.dumps({"python/siann/k.py": [{**entry, "commit": "c2", "outcome": "fail"}]})
    assert gs.add_record(failed, verified) == []
    assert gs.add_record("no record here", verified) == []


def test_a_notebook_without_a_build_runs_alone_with_no_build_and_no_ci():
    sh = Stand()
    assert "nvidia_cuvs_graphs" in gs.unbuilt() and "nvidia_check" not in gs.unbuilt()
    assert gs.session_unbuilt("nvidia_cuvs_graphs", by_hand=False, queue=30, limit=60, sh=sh) == 0
    commands = [" ".join(map(str, e[1])) for e in sh.events]
    assert not any(c.startswith(("gh workflow", "gh run watch", "git push", "git add")) for c in commands)
    generate = next(e for e in sh.events if any("make_notebook_nvidia_cuvs_graphs.py" in str(c) for c in e[1]))
    assert "--siann-test" not in generate[1]
    assert names(sh)[-2:] == ["start", "kaggle ended"]


def test_no_build_refuses_a_notebook_bound_to_a_build():
    with pytest.raises(SystemExit, match="not a notebook without a build"):
        gs.session_unbuilt("nvidia_check", by_hand=True, queue=30, limit=60, sh=Stand())
