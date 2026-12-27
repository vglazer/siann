"""The notebooks' generator (benchmarks/notebook_cells.py) and the runner it writes into them
(benchmarks/notebook_run.py): shell steps run through the runner, which leaves out the platforms' known noise and
nothing else; generating a notebook fails where a script would write a cuVS file without naming its format."""
import io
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
    assert "from notebook_run import run\n\n_exit_code = run('python -u x.py --budget 10')" in sources[2]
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
    import subprocess
    left = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True, encoding="utf-8", check=False).stdout.strip()
    assert not left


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
