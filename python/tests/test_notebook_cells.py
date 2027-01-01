"""The notebooks' generator (benchmarks/notebook_cells.py) and the runner it writes into them
(benchmarks/notebook_run.py): shell steps run through the runner, which leaves out the platforms' known noise and
nothing else; generating a notebook fails where a script would write a cuVS file without naming its format."""
import io
import json
import re
import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

import notebook_cells
import notebook_run

# the runner drives bash on Kaggle's Linux (process groups, pgrep): not on Windows
posix_runner = pytest.mark.skipif(sys.platform == "win32", reason="the notebook runner runs bash on Linux")

# what cuVS 26.06 printed on Kaggle after a clean comparison (2026-12-25), four indexes freed at shutdown
SHUTDOWN = """# done 16:36:59 UTC
TypeError: 'NoneType' object is not callable
Exception ignored in: 'cuvs.neighbors.cagra.cagra.Index.__dealloc__'
TypeError: 'NoneType' object is not callable
TypeError: 'NoneType' object is not callable
Exception ignored in: 'cuvs.neighbors.cagra.cagra.Index.__dealloc__'
TypeError: 'NoneType' object is not callable
"""


STAMP = re.compile(r"^\d\d:\d\d:\d\d ", re.MULTILINE)


@pytest.fixture(autouse=True)
def _logs_in_tmp(tmp_path, monkeypatch):
    """The runner's step logs written to the test's own folder, not the checkout's."""
    monkeypatch.setattr(notebook_run, "LOGS", tmp_path / "logs")


def unstamped(text):
    """The output without the time of day each line starts with (checked: every line has one)."""
    lines = text.splitlines()
    assert all(STAMP.match(line) for line in lines), text
    return STAMP.sub("", text)


def filtered(text):
    out = io.StringIO()
    q = notebook_run.Quiet(out)
    for line in text.splitlines(keepends=True):
        q.feed(line)
    q.end()
    return unstamped(out.getvalue())


def test_cuvs_s_shutdown_errors_are_left_out():
    assert filtered(SHUTDOWN) == "# done 16:36:59 UTC\n"


def test_a_real_type_error_is_kept():
    real = ("Traceback (most recent call last):\n  File \"x.py\", line 1, in <module>\n"
            "TypeError: 'NoneType' object is not callable\n")
    assert filtered(real) == real
    assert filtered(real + SHUTDOWN) == real + "# done 16:36:59 UTC\n"


def test_the_named_noise_is_left_out_and_nothing_else():
    text = "start\nwarning: get_mempolicy: Operation not permitted\nresult 0.95\nGDS is unavailable here\nend\n"
    assert filtered(text) == "start\nresult 0.95\nend\n"


@posix_runner
def test_run_passes_the_output_through_and_returns_the_exit_code(capsys):
    code = notebook_run.run(f"{sys.executable} -u -c \"import sys; print('a'); print('GDS is unavailable'); "
                            f"print('b', file=sys.stderr); sys.exit(3)\"")
    assert code == 3
    assert unstamped(capsys.readouterr().out) == "a\nb\n"


def test_shell_steps_run_through_the_runner_which_the_notebook_writes_first():
    s = notebook_cells.Steps()
    s.code("Install", 1, "print('installed')")
    s.shell("Run", 2, "python -u x.py --budget 10")
    s.shell("Again", 2, "echo again")
    cells = [c for c in s.cells() if c["cell_type"] == "code"]
    sources = ["".join(c["source"]) for c in cells]
    assert "Write notebook_run.py" in sources[1] and "Run (" in sources[2]
    assert sum(t.startswith("# Step") and ": Write notebook_run.py (" in t.splitlines()[0] for t in sources) == 1
    assert "from notebook_run import run\n\n_exit_code = run('python -u x.py --budget 10', log='step-03')" in sources[2]
    for t in sources:                                 # every cell is valid Python (no IPython "!")
        compile(t, "cell", "exec")
    assert "started {__import__('time').strftime('%H:%M:%S UTC'" in sources[2]     # the time of day, start and end
    assert "done {__import__('time').strftime('%H:%M:%S UTC'" in sources[2]


def test_a_command_s_expressions_are_expanded_as_ipython_did():
    s = notebook_cells.Steps()
    s.shell("Budget", 1, f"python -u x.py --budget {notebook_cells.BUDGET}")
    body = next(b for _, title, _, b, _ in (i for i in s._items if i[0] == "step") if title == "Budget")
    assert body.startswith(notebook_cells.SHELL + 'f"""')
    compile(body, "cell", "exec")


def test_a_cuvs_file_without_its_format_is_refused(tmp_path, monkeypatch):
    (tmp_path / "bad.py").write_text("index.to_cagra(path)\n", encoding="utf-8")
    (tmp_path / "good.py").write_text("index.to_cagra(path, version=fmt)\nwrite_cagra(p, l, 4, 'l2', version=5)\n",
                                      encoding="utf-8")
    monkeypatch.setattr(notebook_cells, "HERE", tmp_path)
    s = notebook_cells.Steps()
    s.write("good.py", "")
    s.check_cuvs_files()
    s.write("bad.py", "")
    with pytest.raises(ValueError, match=r"bad\.py:1 to_cagra"):
        s.check_cuvs_files()



def test_a_conversion_to_cuvs_without_its_format_is_refused(tmp_path, monkeypatch):
    """siann.convert writes FAISS's format or cuVS's: a call that may write cuVS's names its version; one that
    plainly writes FAISS's (to="faiss", a .faiss or .index target) needs none."""
    (tmp_path / "ok.py").write_text("siann.convert(a, 'g.faiss')\nsiann.convert(a, b, to='faiss')\n"
                                    "siann.convert(a, path, dtype='int8', version=fmt)\n", encoding="utf-8")
    (tmp_path / "unnamed.py").write_text("siann.convert(a, path, dtype='int8')\n", encoding="utf-8")
    monkeypatch.setattr(notebook_cells, "HERE", tmp_path)
    s = notebook_cells.Steps()
    s.write("ok.py", "")
    s.check_cuvs_files()
    s.write("unnamed.py", "")
    with pytest.raises(ValueError, match=r"unnamed\.py:1 convert"):
        s.check_cuvs_files()


def test_every_notebook_script_names_its_cuvs_format():
    """The benchmarks' own scripts pass the check (a notebook embedding any of them can be generated)."""
    s = notebook_cells.Steps()
    for p in sorted(BENCHMARKS.glob("*.py")):
        if not p.name.startswith("make_notebook_"):
            s.write(p.name, "")
    s.check_cuvs_files()


@posix_runner
def test_a_patch_cell_reports_its_start_and_end(capsys):
    cell = notebook_cells.patch_cell("rerun", 1, "x = 1", command=f"{sys.executable} -c \"print('hi')\"")
    sys.path.insert(0, str(BENCHMARKS))
    exec(compile(cell, "patch", "exec"), {})  # noqa: S102 - the cell as the notebook runs it
    out = capsys.readouterr().out
    assert out.startswith("patch: rerun, about 1 min: started ") and re.search(r"^\d\d:\d\d:\d\d hi$", out, re.MULTILINE)
    assert "patch: rerun: ok, done in " in out


def test_a_quiet_pytest_step_is_refused():
    """The runner reads a line at a time, so pytest's dots would show only once a line of them ends."""
    s = notebook_cells.Steps()
    with pytest.raises(ValueError, match="-v"):
        s.shell("Tests", 2, "python -m pytest -q tests")
    s.shell("Tests", 2, "python -m pytest -v tests")


@posix_runner
def test_run_reports_the_pipeline_s_failure():
    """pipefail: a failing command before a pipe is the step's outcome, not the last command's."""
    assert notebook_run.run("false | cat") == 1
    assert notebook_run.run("true | cat") == 0


@posix_runner
def test_run_prints_a_heartbeat_while_a_command_is_silent(capsys):
    assert notebook_run.run("sleep 3; echo done", heartbeat=1) == 0
    out = unstamped(capsys.readouterr().out)
    assert ". still running:" in out and "without a line" in out and out.rstrip().endswith("done")


@posix_runner
def test_run_turns_the_kernels_diagnostics_on(capsys):
    """Every command a notebook runs has siann's GPU diagnostics on (unless set otherwise) and unbuffered Python."""
    assert notebook_run.run("echo $SIANN_TRITON_STATS $SIANN_TRITON_DUMP $PYTHONUNBUFFERED") == 0
    assert unstamped(capsys.readouterr().out).strip() == "1 1 1"


def _still_running(marker: str) -> bool:
    """Whether a process whose command line names ``marker`` is alive: /proc where it exists (Linux; the container
    has no pgrep), pgrep elsewhere (macOS)."""
    import os
    import subprocess
    if os.path.isdir("/proc"):
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    if marker.encode() in f.read():
                        return True
            except OSError:
                continue
        return False
    return bool(subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True, encoding="utf-8",
                               check=False).stdout.strip())


@posix_runner
def test_run_leaves_nothing_running_when_interrupted():
    """A cell stopped mid-command: the command's whole process group is killed, nothing left on the GPU."""
    import os
    import signal
    import threading
    marker = f"siann-orphan-check-{os.getpid()}"
    timer = threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        notebook_run.run(f"bash -c 'exec -a {marker} sleep 30'")
    assert not _still_running(marker)


def test_steps_and_patch_cells_start_no_threads_of_their_own():
    """A thread a cell starts outlives it and prints on after the cell ends (heartbeats did on Kaggle, 2026-12-25)."""
    s = notebook_cells.Steps()
    s.code("Heartbeat by hand", 1, "import threading\nthreading.Thread(target=print).start()")
    with pytest.raises(ValueError, match="threads"):
        s.cells()
    with pytest.raises(ValueError, match="threads"):
        notebook_cells.patch_cell("by hand", 1, "import threading")
    notebook_cells.patch_cell("writes the runner", 0, "source = 'import threading'\nprint(len(source))")   # text only


def test_the_heartbeat_names_each_gpu():
    """On a machine with several GPUs (Kaggle's two T4s), the heartbeat says which GPU each figure is for."""
    assert notebook_run.gpu_line("0, 100 %, 2375 MiB\n1, 0 %, 3 MiB\n") == "GPU 0: 100 %, 2375 MiB | GPU 1: 0 %, 3 MiB"
    assert notebook_run.gpu_line("") == "GPU -"


def test_pytest_reports_why_tests_did_not_pass():
    """Every pytest a notebook runs prints the reason for each test that did not pass, skips included (-ra added
    where the command has no -r option of its own): on a T4, 42 GPU tests once skipped with no reason shown."""
    s = notebook_cells.Steps()
    s.shell("Tests", 1, "python -m pytest -v -p no:cacheprovider tests/")
    assert " -ra " in s._items[-1][3] and " -p gpu_skips " in s._items[-1][3]
    s.shell("Tests, reasons chosen", 1, "python -m pytest -v -rs tests/")
    assert "-ra" not in s._items[-1][3] and "-rs" in s._items[-1][3]
    patch = notebook_cells.patch_cell("rerun", 1, command="python -m pytest -v tests/")
    assert " -ra " in patch and " -p gpu_skips " in patch
    s.shell("Not a test", 0, "nvidia-smi")
    assert "-ra" not in s._items[-1][3]
    assert "Write gpu_skips.py" in "".join("".join(c["source"]) for c in s.cells())   # the plugin goes with them


@posix_runner                              # its stand-in nvidia-smi is a shell script; the plugin runs on Linux
def test_a_gpu_test_skipped_on_a_gpu_machine_fails_the_run(tmp_path):
    """gpu_skips.py: where nvidia-smi lists a GPU, a test skipped for want of one fails pytest's run (on a T4, every
    NVIDIA test once skipped and the step passed); other skips, or no GPU, leave the run as it was."""
    import os
    import subprocess
    (tmp_path / "test_gpu.py").write_text(
        "import pytest\n"
        "pytestmark = pytest.mark.skipif(True, reason=\"PyTorch's NVIDIA path is not active (no CUDA)\")\n"
        "def test_on_the_gpu():\n    pass\n", encoding="utf-8")
    (tmp_path / "test_apple.py").write_text(
        "import pytest\n@pytest.mark.skipif(True, reason='no Apple GPU (MLX)')\ndef test_on_mlx():\n    pass\n",
        encoding="utf-8")
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho 'GPU 0: Tesla T4 (UUID: GPU-0)'\n", encoding="utf-8")
    (fake / "nvidia-smi").chmod(0o755)

    def run(files, gpu):
        env = dict(os.environ, PYTHONPATH=str(BENCHMARKS))
        if gpu:
            env["PATH"] = f"{fake}{os.pathsep}{env['PATH']}"
        return subprocess.run([sys.executable, "-m", "pytest", "-p", "gpu_skips", "-q", "-p", "no:cacheprovider",
                               *files], cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8",
                              check=False)
    r = run(["test_gpu.py", "test_apple.py"], gpu=True)
    assert r.returncode == 1 and "GPU TESTS SKIPPED ON A GPU MACHINE" in r.stdout and "test_on_the_gpu" in r.stdout
    assert "test_on_mlx" not in r.stdout.split("GPU TESTS SKIPPED")[1]
    assert run(["test_apple.py"], gpu=True).returncode == 0                # another reason: left alone
    if not __import__("shutil").which("nvidia-smi"):
        assert run(["test_gpu.py"], gpu=False).returncode == 0            # no NVIDIA GPU here: nothing to say


def test_text_opened_without_its_encoding_is_refused_at_generation(tmp_path, monkeypatch):
    """By construction: a notebook whose steps or scripts open text without naming its encoding is never generated
    (CI makes the default encoding an error; on Windows it is not UTF-8), nor a patch cell that does."""
    for body in ('open("x.txt").read()', 'import subprocess\nsubprocess.run(["ls"], text=True)',
                 'from pathlib import Path\nPath("x").read_text()'):
        s = notebook_cells.Steps()
        s.code("Reads text", 1, body)
        with pytest.raises(ValueError, match="without its encoding"):
            s.cells()
        with pytest.raises(ValueError, match="without its encoding"):
            notebook_cells.patch_cell("reads text", 1, body)
    s = notebook_cells.Steps()
    s.code("Reads bytes and text", 1, 'open("x", "rb").read()\nopen("y", encoding="utf-8").read()')
    s.cells()                                                        # binary, or the encoding named: fine
    script = "import subprocess\nsubprocess.run(['ls'], capture_output=True, text=True)\n"
    monkeypatch.setattr(notebook_cells, "HERE", tmp_path)
    (tmp_path / "bad.py").write_text(script, encoding="utf-8")
    s = notebook_cells.Steps()
    s.write("bad.py", script)
    with pytest.raises(ValueError, match=r"bad\.py:2 subprocess run"):
        s.cells()


def test_written_files_have_unix_line_endings():
    """The files a notebook writes get LF line endings on every platform."""
    s = notebook_cells.Steps()
    s.write("x.py", "print(1)\n")
    assert "newline='\\n'" in s._items[-1][3]


def test_the_resume_cell_runs_the_steps_not_yet_run(capsys):
    """Kaggle's Run all can stop after a long cell: the resume cell, before the summary, runs only what is left."""
    s = notebook_cells.Steps()
    s.code("First", 0, "MARK = ['first']")
    s.code("Second", 0, "MARK.append('second')")
    s.summary()
    cells = ["".join(c["source"]) for c in s.cells() if c["cell_type"] == "code"]
    resume = next(c for c in cells if c.startswith("# Resume"))
    assert cells.index(resume) == len(cells) - 2                    # just before the summary
    g = {}
    exec(compile(cells[0], "first", "exec"), g)  # noqa: S102 - the first cell, as Run all ran it
    exec(compile(resume, "resume", "exec"), g)  # noqa: S102 - then the resume cell
    assert g["MARK"] == ["first", "second"] and set(g["STEP_RESULTS"]) == {1, 2}
    exec(compile(resume, "resume", "exec"), g)  # noqa: S102 - again: nothing left
    assert "resume: 0 of 2 steps not yet run" in capsys.readouterr().out


def test_every_notebook_ends_with_the_resume_cell_and_the_summary():
    """By construction, not by each generator remembering summary() (17 of 21 notebooks lacked both, 2026-12-27)."""
    s = notebook_cells.Steps()
    s.code("Only", 0, "x = 1")
    s.md("A note after the last step")
    cells = ["".join(c["source"]) for c in s.cells() if c["cell_type"] == "code"]
    assert cells[-2].startswith("\n# Resume") or cells[-2].lstrip().startswith("# Resume")
    assert cells[-1].lstrip().startswith("# Summary")
    again = notebook_cells.Steps()
    again.code("Only", 0, "x = 1")
    again.summary()
    again.summary()
    assert sum("# Summary" in "".join(c["source"]) for c in again.cells()) == 1


GENERATORS = sorted(BENCHMARKS.glob("make_notebook_*.py"))
NOTEBOOKS = sorted((BENCHMARKS / "notebooks").glob("*.ipynb"))


@pytest.mark.parametrize("generator", GENERATORS, ids=lambda p: p.name)
def test_every_generator_builds_its_notebooks_with_steps(generator):
    """Steps (or numbered, which builds one) gives each notebook its numbered steps, runner, resume cell, summary
    and generation-time checks; a generator assembling cells another way would have none of them."""
    source = generator.read_text(encoding="utf-8")
    assert re.search(r"^from notebook_cells import .*\b(Steps|numbered)\b", source, re.MULTILINE), generator.name


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_committed_notebook_has_the_steps_machinery(path):
    """Every code cell a numbered step, then the resume cell and the summary, last; and some generator writes it
    (a notebook no generator makes cannot be regenerated)."""
    import json
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]).lstrip() for c in cells if c["cell_type"] == "code"]
    assert code[-2].startswith("# Resume") and code[-1].startswith("# Summary"), path.name
    assert all(re.match(r"# Step \d+ of \d+", c) for c in code[:-2]), path.name
    assert any(path.name in g.read_text(encoding="utf-8") for g in GENERATORS), path.name


def test_a_shell_line_inside_a_python_step_is_refused():
    """An IPython "!command" in a Python step would bypass notebook_run.run (cuvs_cagra.ipynb had one until
    2026-12-27); a shell step is the way."""
    s = notebook_cells.Steps()
    s.code("Mixed", 1, "import os\n!python -u probe.py")
    with pytest.raises(ValueError, match="outside the runner"):
        s.cells()
    ok = notebook_cells.Steps()
    ok.shell("Probe", 1, "python -u probe.py")
    ok.cells()


def _meet(me, other, folder):
    """A job that marks itself started, then succeeds only if the other job starts within 5 s: both succeed only
    when they run at the same time."""
    return (f"touch {folder}/{me}; met=3; for i in $(seq 50); do [ -f {folder}/{other} ] && {{ met=0; break; }}; "
            f"sleep 0.1; done; [ $met = 0 ] || exit 3")


@posix_runner
def test_jobs_on_two_gpus_run_at_the_same_time_each_pinned_to_its_own(tmp_path, capsys):
    codes = notebook_run.run_jobs([("glove", _meet("a", "b", tmp_path) + "; echo gpu=$CUDA_VISIBLE_DEVICES"),
                                   ("sift", _meet("b", "a", tmp_path) + "; echo gpu=$CUDA_VISIBLE_DEVICES")],
                                  devices=["0", "1"])
    assert codes == {"glove": 0, "sift": 0}
    out = unstamped(capsys.readouterr().out)
    assert "[glove, GPU 0] gpu=0" in out and "[sift, GPU 1] gpu=1" in out
    assert "> glove, GPU 0: started" in out and "> sift, GPU 1: ok in" in out


@posix_runner
def test_jobs_beyond_the_gpus_wait_for_one_to_free(tmp_path, capsys):
    """Three jobs on two GPUs: the third starts when a GPU frees; on one device they run one after another (so the
    two that wait for each other cannot meet: the first fails, which shows they did not overlap)."""
    codes = notebook_run.run_jobs([("a", "sleep 0.5"), ("b", "sleep 0.5"), ("c", "echo third on $CUDA_VISIBLE_DEVICES")],
                                  devices=["0", "1"])
    assert codes == {"a": 0, "b": 0, "c": 0}
    assert re.search(r"\[c, GPU [01]\] third on [01]", unstamped(capsys.readouterr().out))
    one = notebook_run.run_jobs([("x", _meet("x", "y", tmp_path)), ("y", _meet("y", "x", tmp_path))], devices=["0"])
    assert one == {"x": 3, "y": 0}


@posix_runner
def test_a_failed_job_leaves_the_others_running_and_is_named(capsys):
    codes = notebook_run.run_jobs([("bad", "echo oops; exit 2"), ("good", "sleep 0.3; echo fine")], devices=["0", "1"])
    assert codes == {"bad": 2, "good": 0}
    out = unstamped(capsys.readouterr().out)
    assert "> bad, GPU 0: FAILED (exit code 2)" in out and "[good, GPU 1] fine" in out


@posix_runner
def test_run_jobs_leaves_nothing_running_on_any_gpu_when_interrupted():
    import os
    import signal
    import threading
    marker = f"siann-orphans-{os.getpid()}"
    timer = threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        notebook_run.run_jobs([(g, f"bash -c 'exec -a {marker}-{g} sleep 30'") for g in ("one", "two")],
                              devices=["0", "1"])
    assert not _still_running(marker)


def test_the_gpus_come_from_nb_gpus_or_nvidia_smi(monkeypatch):
    monkeypatch.setenv("NB_GPUS", "0, 1")
    assert notebook_run.gpus() == ["0", "1"]
    monkeypatch.setenv("NB_GPUS", "")
    assert notebook_run.gpus() == [None]                    # none: one slot, the machine as it is


@posix_runner
def test_a_parallel_step_records_each_job_and_names_the_failed(monkeypatch, capsys):
    """The generated cell itself, run as the notebook runs it, on two stand-in GPUs."""
    monkeypatch.setenv("NB_GPUS", "0,1")
    s = notebook_cells.Steps()
    s.parallel("Checks", 1, [("glove", "echo glove done"), ("sift", "echo sift failed; exit 4")])
    cells = ["".join(c["source"]) for c in s.cells() if c["cell_type"] == "code"]
    step = next(c for c in cells if ": Checks (" in c.splitlines()[0])
    assert "Write notebook_run.py" in cells[0]                 # the runner written before the parallel step
    g = {}
    exec(compile(step, "step", "exec"), g)  # noqa: S102 - the generated step, as the notebook runs it
    assert g["STEP_RESULTS"][2] == ("Checks", "FAILED (sift: exit code 4)")
    assert re.search(r"^\d\d:\d\d:\d\d \[glove, GPU 0\] glove done$", capsys.readouterr().out, re.MULTILINE)


@posix_runner
def test_a_failed_gate_skips_every_later_command(monkeypatch, capsys, tmp_path):
    """The generated cells, run as the notebook runs them: a gate that fails skips the shell and parallel steps after
    it (recorded as skipped, so the summary fails the run); a gate that passes skips nothing."""
    monkeypatch.setenv("NB_GPUS", "")
    monkeypatch.chdir(tmp_path)                       # the cells write notebook_run.py where they run, as on Kaggle
    marker = tmp_path / "ran"
    s = notebook_cells.Steps()
    s.shell("Before", 0, "echo before")
    s.shell("Tests", 0, "echo tests failed; exit 1", gate=True)
    s.shell("After", 0, f"touch {marker}")
    s.parallel("Side by side", 0, [("a", f"touch {marker}")])
    cells = ["".join(c["source"]) for c in s.cells() if c["cell_type"] == "code"]
    g = {}
    for c in cells:
        if c.startswith(("# Resume", "# Summary")):
            continue
        exec(compile(c, "cell", "exec"), g)  # noqa: S102 - the generated steps, in order, as Run all runs them
    results = {t: r for t, r in g["STEP_RESULTS"].values()}
    assert results["Before"] == "ok" and results["Tests"] == "FAILED (exit code 1)"
    assert results["After"].startswith("skipped") and results["Side by side"].startswith("skipped")
    assert not marker.exists() and "a gate failed" in capsys.readouterr().out
    s2 = notebook_cells.Steps()
    s2.shell("Tests", 0, "echo tests passed", gate=True)
    s2.shell("After", 0, f"touch {marker}")
    g = {}
    for c in ["".join(c["source"]) for c in s2.cells() if c["cell_type"] == "code"]:
        if not c.startswith(("# Resume", "# Summary")):
            exec(compile(c, "cell", "exec"), g)  # noqa: S102
    assert marker.exists() and all(r == "ok" for _, r in g["STEP_RESULTS"].values())


def test_a_parallel_step_needs_distinct_labels():
    s = notebook_cells.Steps()
    with pytest.raises(ValueError, match="distinct"):
        s.parallel("Twice", 1, [("a", "true"), ("a", "true")])
    with pytest.raises(ValueError, match="distinct"):
        s.parallel("None", 1, [])


@posix_runner
def test_the_heartbeat_names_every_running_job(capsys):
    assert notebook_run.run_jobs([("a", "sleep 2.5"), ("b", "sleep 2.5")], devices=["0", "1"], heartbeat=1) == \
        {"a": 0, "b": 0}
    beats = [line for line in unstamped(capsys.readouterr().out).splitlines() if line.startswith(". still running")]
    assert beats and all("a, GPU 0 " in b and " | b, GPU 1 " in b and "without a line" in b for b in beats)


@posix_runner
def test_the_leftover_check_sees_a_live_process():
    """The control for the interrupt tests: their check finds a process that is running, and not once it is gone."""
    import os
    import subprocess
    marker = f"siann-live-check-{os.getpid()}"
    p = subprocess.Popen(["bash", "-c", f"exec -a {marker} sleep 30"])
    try:
        deadline = __import__("time").time() + 5
        while not _still_running(marker) and __import__("time").time() < deadline:
            __import__("time").sleep(0.05)
        assert _still_running(marker)
    finally:
        p.kill()
        p.wait()
    assert not _still_running(marker)


def test_the_gpu_check_records_a_pass_only_with_every_dataset_checked(tmp_path, monkeypatch):
    """GloVe and SIFT are checked side by side, so each saves its widths to a file of its own (one shared file,
    read and rewritten by both, could lose one's), and a dataset whose results are missing fails the record; so does
    one whose CUDA kernel's check (nvidia_cuda_graph.py check, its own file) is missing or failed."""
    import nvidia_gpu_check as g
    monkeypatch.setattr(g, "WORK", tmp_path)
    for name in g.DATASETS:
        (tmp_path / f"cuda_check_{name}.json").write_text(json.dumps([{"width": 10, "pass": True}]), encoding="utf-8")
    g.save_results("glove", [{"width": 10, "pass": True}])
    assert g.load_results() == ({"glove": [{"width": 10, "pass": True}]}, False)      # sift not checked: no pass
    g.save_results("sift", [{"width": 10, "pass": True}, {"width": 16, "pass": False}])
    assert g.load_results()[1] is False                                              # a failed width
    g.save_results("sift", [{"width": 10, "pass": True}])
    assert g.load_results()[1] is True
    (tmp_path / "cuda_check_sift.json").write_text(json.dumps([{"width": 10, "pass": False}]), encoding="utf-8")
    assert g.load_results()[1] is False                                              # a CUDA width failed
    (tmp_path / "cuda_check_sift.json").unlink()
    assert g.load_results()[1] is False                                              # CUDA not checked on SIFT
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cuda_check_glove.json", "results_glove.json",
                                                          "results_sift.json"]


@pytest.mark.skipif(__import__("shutil").which("git") is None,
                    reason="the NVIDIA generators list siann's files with git (the Linux container has none)")
def test_the_correctness_notebook_checks_its_datasets_side_by_side():
    """The generator's steps, without its build check (which needs GitHub and TestPyPI): GloVe and SIFT built, then
    checked by the Triton kernel, then by the CUDA kernel, each as one parallel step over the datasets the record
    requires."""
    import make_notebook_nvidia_check as m
    import nvidia_gpu_check as g
    s = m.steps("4.0.0.dev99", "0" * 40)
    cells = ["".join(c["source"]) for c in s.cells() if c["cell_type"] == "code"]
    parallel = [c for c in cells if notebook_cells.PARALLEL in c]
    assert len(parallel) == 4 and m.DATASETS == g.DATASETS
    assert all(f"('{name}', 'python -u nvidia_gpu_check.py " in c for c in parallel[:2] for name in g.DATASETS)
    assert all(f"('{name}', 'python -u nvidia_cuda_graph.py check {name}')" in parallel[2] for name in g.DATASETS)
    shares = [f"('share {i} of 2', 'python -u kernel_coverage.py run --share {i}/2')" for i in (1, 2)]
    assert all(s in parallel[3] for s in shares) and g.COVERAGE_SHARES == 2
    assert any("kernel_coverage.py merge --shares 2" in c for c in cells)
    tests = next(c for c in cells if "python -m pytest" in c)        # the record passes only after the tests did
    assert f"&& mkdir -p gpu_check && touch gpu_check/{g.TESTS_PASSED}" in tests
    later = cells[cells.index(tests) + 1:]                             # the tests gate every later command
    assert all("skip=_skip" in c for c in later if "_exit_code = run(" in c or "_exit_codes = run_jobs(" in c)
    assert not any("--backend cpu" in c for c in cells)                 # no CPU check on a borrowed GPU machine
    assert "Write kernel_coverage.py" in "".join(cells) and "Write shares.py" in "".join(cells)


def test_shares_split_units_evenly_and_merge_only_when_all_are_in(tmp_path, monkeypatch):
    import shares
    monkeypatch.setattr(shares, "WORK", tmp_path)
    units = list(range(7))
    assert shares.mine(units, "1/2") == [0, 2, 4, 6] and shares.mine(units, "2/2") == [1, 3, 5]
    assert sorted(shares.mine(units, "1/3") + shares.mine(units, "2/3") + shares.mine(units, "3/3")) == units
    for bad in ("0/2", "3/2", "two"):
        with pytest.raises(ValueError):
            shares.parse(bad)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    shares.save("x", "2/2", [{"id": 1}])
    with pytest.raises(SystemExit, match="share 1/2"):               # a share's job that never finished
        shares.merge("x", 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    shares.save("x", "1/2", [{"id": 0}])
    assert shares.merge("x", 2) == [{"id": 0, "gpu": "0"}, {"id": 1, "gpu": "1"}]


def test_a_timing_share_must_time_every_candidate(tmp_path, monkeypatch):
    """Two GPUs are two devices: candidates are compared within a GPU, never one on each."""
    import shares
    monkeypatch.setattr(shares, "WORK", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    shares.save("t", "1/2", [{"candidate": "a", "s": 1.0}, {"candidate": "b", "s": 2.0}])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    shares.save("t", "2/2", [{"candidate": "a", "s": 1.1}])
    with pytest.raises(SystemExit, match="did not time b"):
        shares.merge_timing("t", 2, ["a", "b"])
    shares.save("t", "2/2", [{"candidate": "a", "s": 1.1}, {"candidate": "b", "s": 2.1}])
    assert sorted(shares.merge_timing("t", 2, ["a", "b"])) == ["0", "1"]


def test_a_shares_step_runs_one_job_per_share():
    s = notebook_cells.Steps()
    s.shares("Units", 3, "python -u x.py run", n=2)
    body = s._items[-1][3]
    assert body.startswith(notebook_cells.PARALLEL)
    assert "('share 1 of 2', 'python -u x.py run --share 1/2')" in body and "--share 2/2" in body


def test_the_coverage_passes_only_with_every_unit_and_kernel(tmp_path, monkeypatch):
    import kernel_coverage as tc
    import nvidia_gpu_check as g
    import shares
    monkeypatch.setattr(shares, "WORK", tmp_path)
    all_units = tc.units()
    kernels = tc.BACKENDS["nvidia"].kernels
    every = [{**u, "pass": True, "why": "", "seconds": 1.0, "kernels": sorted(kernels)} for u in all_units]
    shares.save("coverage-nvidia", "1/2", tc.mine(every, "1/2"))
    shares.save("coverage-nvidia", "2/2", tc.mine(every, "2/2"))
    assert tc.summary(2)[0] is True
    passed, how = g.coverage()                                         # the GPU's coverage alone: no CPU check here
    assert passed and "coverage (nvidia)" in how and "cpu" not in how
    no_beam = [{**r, "kernels": [k for k in r["kernels"] if k != "_beam"]} for r in every]
    shares.save("coverage-nvidia", "2/2", tc.mine(no_beam, "2/2"))
    shares.save("coverage-nvidia", "1/2", tc.mine(no_beam, "1/2"))
    passed, lines = tc.summary(2)
    assert not passed and "triton_graph.py _beam: NEVER RAN" in lines
    failed = [{**r, "pass": r["id"] != 5} for r in every]
    shares.save("coverage-nvidia", "1/2", tc.mine(failed, "1/2"))
    shares.save("coverage-nvidia", "2/2", tc.mine(failed, "2/2"))
    assert tc.summary(2)[0] is False
    (tmp_path / "coverage-nvidia.2-of-2.json").unlink()
    assert g.coverage() == (False, "not run")                         # a share missing: the record cannot pass


def test_a_unit_a_backend_does_not_support_is_a_gap_not_a_failure(tmp_path, monkeypatch):
    """A backend reports the units it cannot run (pass None) as gaps, named in the summary; the merge passes when every
    supported unit passed and every kernel ran, and fails on a failure as before."""
    import kernel_coverage as tc
    import shares
    monkeypatch.setattr(shares, "WORK", tmp_path)

    class NoL1(tc.Backend):
        name, kernels = "test-backend", {"_k": "k.py"}

        def supports(self, u):
            return u["metric"] != "l1"
    monkeypatch.setitem(tc.BACKENDS, "test-backend", NoL1())
    results = [{**u, "pass": True if u["metric"] != "l1" else None, "why": "", "seconds": 1.0,
                "kernels": ["_k"] if u["metric"] != "l1" else []} for u in tc.units()]
    shares.save("coverage-test-backend", "1/1", results)
    passed, lines = tc.summary(1, "test-backend")
    gap = next(line for line in lines if line.startswith("not supported by test-backend"))
    assert passed and "exact l1" in gap and "graph l1" in gap and "l2" not in gap
    results[0]["pass"] = False
    shares.save("coverage-test-backend", "1/1", results)
    assert tc.summary(1, "test-backend")[0] is False


def test_ci_s_smoke_coverage_takes_a_unit_of_each_kind(monkeypatch):
    """CI runs these through the interpreter (a minute): one of each kind launches all four kernels; the graph index
    is left out (its calibration takes minutes interpreted)."""
    import kernel_coverage as tc
    monkeypatch.setattr(tc, "ONLY", "smoke")
    smoke = tc.units()
    assert [u["kind"] for u in smoke] == ["exact", "dense", "ivf", "graph"]
    monkeypatch.setattr(tc, "ONLY", "")
    every = tc.units()
    assert all(every[u["id"]] == u for u in smoke)                    # the same units, seeds and all


@pytest.mark.skipif(not __import__("os").path.isdir("/proc"), reason="the heartbeat counts CPU from Linux's /proc")
def test_the_heartbeat_s_cpu_counts_exited_children_and_never_goes_negative(capsys):
    """A step running each piece in a process of its own (the GPU check's widths): when one ends, its CPU time stays
    counted (it read "its CPU -9 s in 30 s" on Kaggle, 2026-12-26)."""
    busy = f"{sys.executable} -c \"import time; t = time.time()\nwhile time.time() - t < 1.5: pass\""
    assert notebook_run.run(f"{busy}; sleep 1.2; {busy}; sleep 2.5", heartbeat=1) == 0
    used = [int(m) for m in re.findall(r"its CPU (-?\d+) s in", unstamped(capsys.readouterr().out))]
    assert used and min(used) >= 0
    assert sum(used) >= 2                         # the two busy children's 3 s, less the last beat's rounding


@posix_runner
def test_a_step_s_lines_are_also_written_to_its_log(capsys):
    """Kaggle's display can freeze while cells run on (2026-12-26): each step's lines are kept in a file too."""
    assert notebook_run.run("echo one; echo GDS is unavailable; echo two", log="step-04") == 0
    shown = capsys.readouterr().out
    logged = (notebook_run.LOGS / "step-04.log").read_text(encoding="utf-8")
    assert logged == shown and "one" in logged and "GDS" not in logged     # as shown: stamped, noise left out


@posix_runner
def test_a_parallel_step_logs_its_display_and_each_job(capsys):
    notebook_run.run_jobs([("glove", "echo g"), ("sift", "echo s")], devices=["0", "1"], log="step-05")
    shown = capsys.readouterr().out
    step = (notebook_run.LOGS / "step-05.log").read_text(encoding="utf-8")
    assert sorted(step.splitlines()) == sorted(shown.splitlines())          # jobs interleaved, as shown
    assert "[glove, GPU 0] g" in (notebook_run.LOGS / "step-05.glove.log").read_text(encoding="utf-8")
    assert "[sift, GPU 1] s" in (notebook_run.LOGS / "step-05.sift.log").read_text(encoding="utf-8")


def test_steps_and_patch_cells_name_their_logs():
    s = notebook_cells.Steps()
    s.code("Setup", 0, "x = 1")
    s.shell("Run", 1, "echo hi")
    s.parallel("Both", 1, [("a", "true"), ("b", "true")])
    cells = ["".join(c["source"]) for c in s.cells() if c["cell_type"] == "code"]
    assert any("run('echo hi', log='step-03')" in c for c in cells)         # step 2 writes the runner
    assert any("log='step-04')" in c and "run_jobs(" in c for c in cells)
    assert not any(notebook_cells.STEP_LOG in c for c in cells)
    assert "log='patch-rerun-the-tests')" in notebook_cells.patch_cell("Rerun the tests", 1, command="echo x")


def test_the_cpu_coverage_catches_a_wrong_answer(monkeypatch):
    """The CPU backend's checks against NumPy fail where siann's CPU search is wrong: an exact search whose last
    neighbor is replaced, an IVF path that differs from siann._reference's, a graph search that does not find the
    reference's rows."""
    import siann
    import siann._cpu

    import kernel_coverage as tc
    import numpy as np
    monkeypatch.setattr(tc, "SCALE", "small")
    cpu = tc.BACKENDS["cpu"]
    exact = {"id": 0, "kind": "exact", "metric": "l2", "d": 33, "n": 500, "k": 10, "nq": 5}
    assert cpu.check(exact, "cpu")[0] is True
    real = siann.Index.search

    def wrong(self, xq, k, **kw):
        r = real(self, xq, k, **kw)
        r.indices[:, -1] = (r.indices[:, -1] + 1) % self.n                    # a neighbor that is not the 10th
        return r
    monkeypatch.setattr(siann.Index, "search", wrong)
    ok, why = cpu.check(exact, "cpu")
    assert not ok and ("differ from NumPy" in why or "repeated" in why), why
    monkeypatch.setattr(siann.Index, "search", real)
    from siann._ivf import IVF
    real_ivf = IVF.search
    def one_path_off(self, q, k, nprobe, path, *a, **kw):
        found = real_ivf(self, q, k, nprobe, path, *a, **kw)
        return (found + 1) % len(self.x) if path == "cpu-list" else found          # cpu-list alone wrong
    monkeypatch.setattr(IVF, "search", one_path_off)
    ivf = {"id": 1, "kind": "ivf", "metric": "l1", "storage": "float32", "d": 3, "n": 800, "nq": 5}
    ok, why = cpu.check(ivf, "cpu")
    assert not ok and "cpu-list" in why, why
    graph = {"id": 2, "kind": "graph", "metric": "l2", "d": 33, "n": 3000, "nq": 12}
    ok, why = cpu.check(graph, "cpu")
    assert ok, why                                       # siann's graph search: the reference's rows, query for query
    real_graph = siann._cpu.graph_candidates
    monkeypatch.setattr(siann._cpu, "graph_candidates", lambda x, links, metric, xq, k, ef: (np.asarray(
        real_graph(x, links, metric, xq, k, ef)) + 1) % len(x))            # valid, unique, but not the neighbors
    ok, why = cpu.check(graph, "cpu")
    assert not ok and "the reference's rows on 0%" in why, why
    assert cpu.supports({"kind": "dense"}) is False and cpu.supports({"kind": "ivf", "storage": "float16"}) is False


def test_numpy_s_distances_are_the_metrics():
    import kernel_coverage as tc
    import numpy as np
    rng = np.random.default_rng(0)
    q, b = rng.standard_normal((3, 5)), rng.standard_normal((4, 5))
    for metric, want in (("l2", ((q[:, None] - b[None]) ** 2).sum(-1)), ("l1", np.abs(q[:, None] - b[None]).sum(-1)),
                         ("linf", np.abs(q[:, None] - b[None]).max(-1)), ("ip", -(q @ b.T)),
                         ("cosine", -(q / np.linalg.norm(q, axis=1, keepdims=True))
                          @ (b / np.linalg.norm(b, axis=1, keepdims=True)).T)):
        np.testing.assert_allclose(tc._np_distances(q, b, metric), want, atol=1e-12)


def test_the_apple_coverage_catches_a_wrong_gpu_answer(monkeypatch):
    """On Apple's GPU (skipped elsewhere): the Apple backend passes a correct exact search on each framework and fails
    one whose GPU result is off, naming the framework."""
    import siann

    import kernel_coverage as tc

    apple = tc.BACKENDS["apple"]
    if not apple.frameworks():
        pytest.skip("no Apple GPU framework (MLX, or PyTorch with MPS)")
    monkeypatch.setattr(tc, "SCALE", "small")
    exact = {"id": 0, "kind": "exact", "metric": "l1", "d": 33, "n": 500, "k": 10, "nq": 5}
    ok, why = apple.check(exact, "mps")
    assert ok, why
    real = siann.Index.search

    def gpu_off(self, xq, k, device=None, **kw):
        r = real(self, xq, k, device=device, **kw)
        if device == "gpu":
            r.indices[:, -1] = (r.indices[:, -1] + 1) % self.n
        return r
    monkeypatch.setattr(siann.Index, "search", gpu_off)
    ok, why = apple.check(exact, "mps")
    assert not ok and why.split(":")[0] in ("mlx", "torch"), why
    assert apple.supports({"kind": "dense"}) is False


def test_a_share_resumes_only_for_the_same_siann(tmp_path):
    """A stopped share resumes its units; results written for another siann (or scale, or selection) are discarded,
    so a run on frozen code never passes on an older commit's results."""
    import json

    import kernel_coverage as tc
    progress = tmp_path / "p.jsonl"
    key = {"siann": "abc", "scale": "full", "only": ""}
    assert tc._resume(progress, key) == 0 and json.loads(progress.read_text(encoding="utf-8")) == {"run": key}
    tc._append(progress, {"id": 0, "pass": True})
    assert tc._resume(progress, key) == 1                             # the same siann: resumed
    assert tc._resume(progress, {**key, "siann": "def"}) == 0         # another siann: started over
    assert progress.read_text(encoding="utf-8").count("pass") == 0
    assert len(tc.fingerprint()) == 16


def test_a_build_without_a_blas_says_so_rather_than_counting_its_blas_paths(tmp_path, monkeypatch):
    """A plain build on Linux or Windows calls no BLAS (siann-linux's did, 2026-12-31, while its coverage counted the
    BLAS paths as run): the CPU backend leaves them out of what must run, names them in the summary, never counts
    them, and with SIANN_EXPECT_BLAS=1 refuses to start."""
    import kernel_coverage as tc
    import shares
    monkeypatch.setattr(shares, "WORK", tmp_path)
    monkeypatch.setattr(tc, "SCALE", "small")
    cpu = tc.BACKENDS["cpu"]
    monkeypatch.setattr(type(cpu), "blas", staticmethod(lambda: False))
    kernels, left_out = cpu.required()
    assert "exact-blas" not in kernels and "cpu-query-blas" not in kernels and "no BLAS in this build" in left_out[0]
    cpu.hits = set()
    ok, why = cpu.check({"id": 0, "kind": "exact", "metric": "l2", "d": 17, "n": 300, "k": 10, "nq": 4}, "cpu")
    assert ok and cpu.hits == {"exact"}, why
    results = [{**u, "pass": True if cpu.supports(u) else None, "why": "", "seconds": 1.0,
                "kernels": sorted(kernels) if cpu.supports(u) else []} for u in tc.units("cpu")]
    shares.save("coverage-cpu", "1/1", results)
    passed, lines = tc.summary(1, "cpu")
    assert passed and any(line.startswith("no BLAS in this build") for line in lines)
    monkeypatch.setenv("SIANN_EXPECT_BLAS", "1")
    with pytest.raises(SystemExit, match="calls no BLAS"):
        cpu.preflight()
    monkeypatch.setattr(type(cpu), "blas", staticmethod(lambda: True))
    cpu.preflight()                                                    # with a BLAS: nothing to refuse
    assert cpu.required() == (dict(cpu.kernels), [])


def test_the_exact_gpu_checks_catch_a_wrong_answer(monkeypatch):
    """A float16 IVF held to NumPy's exact search over the rounded vectors fails on a wrong row; on Apple's GPU (skipped
    elsewhere), a graph search held to siann._reference from its own starts fails where its expansions differ."""
    import kernel_coverage as tc
    import numpy as np
    rng = np.random.default_rng(0)
    xb, xq = rng.standard_normal((400, 9), dtype=np.float32), rng.standard_normal((5, 9), dtype=np.float32)
    dist = tc._np_all(xq, xb.astype(np.float16).astype(np.float32), "l2")
    right = np.argsort(dist, axis=1)[:, :10]
    assert tc._rounded_exact(xb, xq, right, 10, "l2")[0]
    wrong = right.copy()
    wrong[:, -1] = np.argsort(dist, axis=1)[:, 50]                     # a far vector for the 10th
    assert not tc._rounded_exact(xb, xq, wrong, 10, "l2")[0]
    apple = tc.BACKENDS["apple"]
    if "mlx" not in apple.frameworks():
        pytest.skip("no Apple GPU through MLX")
    from siann import graph_metal
    monkeypatch.setattr(tc, "SCALE", "small")
    unit = {"id": 122, "kind": "graph", "metric": "l2", "d": 3, "n": 1500, "nq": 6}
    monkeypatch.setattr(apple, "frameworks", lambda: ["mlx"])
    ok, why = apple.check(unit, "mps")
    assert ok, why
    real = graph_metal.mlx_search

    def one_expansion_more(*a, **kw):
        found, work = real(*a, **kw)
        work = work.copy()
        work[0, 0] += 1
        return found, work
    monkeypatch.setattr(graph_metal, "mlx_search", one_expansion_more)
    ok, why = apple.check(unit, "mps")
    assert not ok and "expansions" in why, why
