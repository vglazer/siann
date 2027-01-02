"""Cells for the notebooks the user runs on Colab or Kaggle (make_notebook_*.py): every code cell says, when it
starts and when it ends, which step it is out of how many, about how long it takes, and what to run next.

    steps = Steps()
    steps.code("Install cuVS", 3, "...python...")
    steps.write("cuvs_probe.py", source)          # a script written to disk, reported (not %%writefile)
    steps.shell("Capabilities", 5, "python -u cuvs_probe.py --capabilities")
    cells = steps.cells()                          # markdown and code cells, numbered

Shell steps run through notebook_run.run (written into the notebook before the first of them), which leaves out the
platforms' known noise; generating a notebook fails where its scripts would write a cuVS file in a format the
session's cuVS may not read. ``patch_cell`` makes a cell to hand over during a session, reporting as steps do.
"""
import ast
import json
import re
from pathlib import Path

HERE = Path(__file__).parent

SHELL = "from notebook_run import run\n\n_exit_code = run("     # how a shell step's body starts
PARALLEL = "from notebook_run import run_jobs\n\n_exit_codes = run_jobs("     # and a parallel step's
STEP_LOG = "__STEP_LOG__"      # a shell or parallel step's log name, "step-NN", filled in once the steps are numbered
TOTAL = 300          # seconds: every notebook, run with Run All, finishes within this
# a probe's --budget: what is left of the notebook's TOTAL, less a margin for the steps after it
BUDGET = "{max(20, int(270 - (__import__('time').time() - NB_START)))}"


# The summary step's code (Steps.summary): each step's outcome as its cell recorded it in STEP_RESULTS
SUMMARY = """
# Summary: every step's outcome
_results = globals().get("STEP_RESULTS", {})
_bad = []
for _k in range(1, N_STEPS + 1):
    _title, _how = _results.get(_k, ("?", "not run"))
    print(f"step {_k}: {_how}: {_title}", flush=True)
    if _how != "ok":
        _bad.append(_k)
print("every step ok" if not _bad else f"FAILED or not run: steps {_bad}", flush=True)
"""


# The resume cell (before the summary): every step not yet run, in order, run as its own cell runs it. Kaggle's Run
# all can stop queueing cells after a long one (2026-12-25); this one cell then runs the rest.
RESUME = """
# Resume: the steps not yet run, in order (Kaggle's Run all can stop after a long step: run this cell then)
_STEPS = STEPS_JSON
_done = globals().get("STEP_RESULTS", {})
_left = [s for s in _STEPS if s[0] not in _done]
print(f"resume: {len(_left)} of {len(_STEPS)} steps not yet run" + (f": steps {[s[0] for s in _left]}" if _left else ""), flush=True)
for _k, _t, _src in _left:
    exec(compile(_src, f"step {_k}: {_t}", "exec"), globals())  # noqa: S102 (the resume cell runs the notebook's own steps)
"""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def _code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def pytest_flags(command: str, where: str) -> str:
    """A notebook's pytest command as it must run: refused without -v (notebook_run reads a line at a time, so
    pytest's quiet dots stay unseen until a line of them ends), and given -ra where it has no -r option of its own, so
    that the summary names the reason for every test that did not pass, skips included (2026-12-26: 42 GPU tests
    skipped on a T4 with no reason shown); and given -p gpu_skips, whose plugin (gpu_skips.py, written into every
    notebook that runs pytest) fails the run where a GPU test skips on a machine with an NVIDIA GPU."""
    if not re.search(r"(^|[\s;&|/])pytest(\s|$)", command):
        return command
    if " -v" not in command:
        raise ValueError(f"{where}: pytest in a notebook runs with -v (a line per test, seen as it ends)")
    if not re.search(r"\s-r[a-zA-Z]+", command):
        command = re.sub(r"(pytest)(\s)", r"\1 -ra\2", command, count=1)
    if "-p gpu_skips" not in command:              # a GPU test skipped on a GPU machine fails the run (gpu_skips.py)
        command = re.sub(r"(pytest)(\s)", r"\1 -p gpu_skips\2", command, count=1)
    return command


def uses_threads(code: str) -> bool:
    """Whether ``code`` imports or names the threading module (parsed, so that a script embedded as a string, such as
    notebook_run.py written into a session, does not count); code that does not parse is judged by its text."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "threading" in code
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] == "threading" for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "threading":
            return True
        if isinstance(n, ast.Name) and n.id == "threading":
            return True
    return False


def lock_versions(*names: str) -> dict:
    """The exact versions uv.lock pins for ``names`` (each pinned once): what every run of siann's installs, the
    notebooks included."""
    import tomllib
    lock = tomllib.loads((HERE.parent / "uv.lock").read_text(encoding="utf-8"))
    found = {}
    for pkg in lock["package"]:
        if pkg["name"] in names:
            if found.get(pkg["name"], pkg["version"]) != pkg["version"]:
                raise ValueError(f"uv.lock pins {pkg['name']} at more than one version")
            found[pkg["name"]] = pkg["version"]
    missing = set(names) - set(found)
    if missing:
        raise ValueError(f"uv.lock pins no {', '.join(sorted(missing))}")
    return found


SUBPROCESS_TEXT = ("run", "Popen", "check_output", "call", "check_call")


def text_io_without_encoding(tree) -> list[tuple[int, str]]:
    """The calls in ``tree`` that open text without ``encoding=``: (line, what)."""
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        keys = {k.arg: k.value for k in n.keywords}
        if "encoding" in keys:
            continue
        if name == "open" and isinstance(f, ast.Name) or (isinstance(f, ast.Attribute) and name == "open"
                                                          and isinstance(f.value, ast.Name) and f.value.id == "io"):
            mode = keys.get("mode", n.args[1] if len(n.args) > 1 else None)
            if not (isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" in mode.value):
                out.append((n.lineno, "open"))
        elif name in ("read_text", "write_text") and isinstance(f, ast.Attribute):
            out.append((n.lineno, name))
        elif name in SUBPROCESS_TEXT and any(isinstance(keys.get(k), ast.Constant) and keys[k].value is True
                                             for k in ("text", "universal_newlines")):
            out.append((n.lineno, f"subprocess {name}(text=True)"))
    return out


def _writes_faiss(call: ast.Call) -> bool:
    """Whether a ``siann.convert`` call writes FAISS's format, on its face: ``to="faiss"``, or a target named
    ``.faiss`` or ``.index``."""
    for k in call.keywords:
        if k.arg == "to" and isinstance(k.value, ast.Constant) and k.value.value == "faiss":
            return True
    target = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "target"), None)
    return isinstance(target, ast.Constant) and isinstance(target.value, str) and \
        target.value.lower().endswith((".faiss", ".index"))


class Steps:
    """The notebook's cells in order; code steps are numbered once all are known."""

    def __init__(self, total=TOTAL):
        self._items = []                   # ("md", text) or ("step", title, minutes, body, optional)
        self.total = total                 # seconds the notebook takes in all, run with Run All
        self._gates = set()                # titles of the steps whose failure skips every later command

    def md(self, text):
        self._items.append(("md", text))

    def code(self, title, minutes, body, optional=False):
        """A Python step."""
        self._items.append(("step", title, minutes, body.strip(), optional))

    def shell(self, title, minutes, command, optional=False, gate=False):
        """A step running one shell command (unbuffered Python, so its lines appear as they come), through
        notebook_run.run: the platforms' known noise left out, the exit code recorded. ``gate``: where it fails, every
        later shell and parallel step is skipped (recorded as skipped, so the summary fails the run): a result the
        rest cannot change is known at once, not after the whole notebook."""
        if gate:
            self._gates.add(title)
        command = pytest_flags(command, f"step {title!r}")
        # IPython's "!" expanded {expressions} in a command (BUDGET's); an f-string expands them alike
        text = f'f"""{command}"""' if "{" in command else repr(command)
        assert '"""' not in command
        self._items.append(("step", title, minutes, f"{SHELL}{text}, log={STEP_LOG})", optional))

    def parallel(self, title, minutes, jobs, optional=False):
        """A step running shell commands side by side, one per GPU (notebook_run.run_jobs: each pinned to its GPU,
        the next started as one frees, every line labeled with its job): ``jobs`` is a list of (label, command),
        ``minutes`` the step's expected wall time. Its outcome names the jobs that failed. Where there is one GPU or
        none, the jobs run one after another."""
        labels = [label for label, _ in jobs]
        if not jobs or "" in labels or len(set(labels)) != len(labels):
            raise ValueError(f"step {title!r}: a parallel step needs jobs with distinct, non-empty labels")
        texts = []
        for label, command in jobs:
            command = pytest_flags(command, f"step {title!r}, job {label!r}")
            assert '"""' not in command
            texts.append(f"({label!r}, " + (f'f"""{command}"""' if "{" in command else repr(command)) + ")")
        self._items.append(("step", title, minutes, f"{PARALLEL}[{', '.join(texts)}], log={STEP_LOG})", optional))

    def shares(self, title, minutes, command, n=2, optional=False):
        """A parallel step running ``command`` as ``n`` jobs (``--share 1/n`` to ``--share n/n``), one per GPU: a
        script splitting its units through shares.py (Kaggle's sessions have two GPUs: n=2). The script's merge step
        follows as a shell step of its own."""
        self.parallel(title, minutes, [(f"share {i} of {n}", f"{command} --share {i}/{n}") for i in range(1, n + 1)],
                      optional)

    def write(self, name, source):
        """A step writing a script to disk, with its size reported."""
        body = (f"source = {json.dumps(source)}\n"
                f"with open({name!r}, 'w', encoding='utf-8', newline='\\n') as f:\n"
                f"    f.write(source)\n"
                f"print(f\"wrote {name}: {{len(source.splitlines())}} lines\")")
        self._items.append(("step", f"Write {name}", 0, body, False))

    def summary(self):
        """A last step listing every step's outcome (a shell step by its exit code: a failed script does not stop
        the notebook, and its error is easy to miss in the output), with the resume cell before it. cells() adds
        them where a generator did not: every notebook has both."""
        if ("summary",) not in self._items:
            self._items.append(("summary",))

    def check_imports(self):
        """Refuses a notebook whose embedded scripts import a module of benchmarks/ that it does not write too (as
        happened with provenance.py): each script's imports, parsed, against the scripts written."""
        names = self._written()
        local = {p.stem for p in HERE.glob("*.py")}
        missing = {}
        for name in names:
            if not name.endswith(".py"):
                continue
            tree = ast.parse((HERE / name).read_text(encoding="utf-8"))
            mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
            mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
                     and n.level == 0}
            need = sorted(m for m in mods & local if f"{m}.py" not in names)
            if need:
                missing[name] = need
        if missing:
            raise ValueError("the notebook's scripts import modules it does not write: "
                             + "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(missing.items())))

    def check_cuvs_files(self):
        """Refuses a notebook whose scripts write a cuVS file without naming its format (``to_cagra`` or
        ``write_cagra`` without ``version=``, or ``siann.convert`` without it where the target may be a cuVS file: no
        ``to="faiss"`` and no target named ``.faiss`` or ``.index``): each cuVS reads its own format alone, and the
        platform's may not be the newest (Kaggle's 26.06 reads format 5; a script that wrote siann's default, 6,
        failed there)."""
        bad = []
        for name in self._written():
            if not name.endswith(".py"):
                continue
            tree = ast.parse((HERE / name).read_text(encoding="utf-8"))
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    f = n.func
                    called = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
                    versioned = any(k.arg == "version" for k in n.keywords)
                    if called in ("to_cagra", "write_cagra") and not versioned or called == "convert" and not versioned and not _writes_faiss(n):
                        bad.append(f"{name}:{n.lineno} {called}")
        if bad:
            raise ValueError("cuVS files written without naming their format (pass version=format_for(cuvs_version()), "
                             "siann._cuvs): " + ", ".join(bad))

    def check_text_io(self):
        """Refuses a notebook whose scripts or steps open text without naming its encoding (``open`` in a text mode,
        ``read_text``/``write_text``, a subprocess with ``text=True`` or ``universal_newlines=True``): the default is
        the platform's, and CI makes it an error (EncodingWarning), so such code fails there or reads wrongly
        elsewhere. Every notebook carries notebook_run.py, so the runner is held to this too."""
        bad = []
        sources = [(name, (HERE / name).read_text(encoding="utf-8")) for name in sorted(self._written())
                   if name.endswith(".py")]
        sources += [(f"step {i[1]!r}", i[3]) for i in self._items if i[0] == "step" and not i[1].startswith("Write ")]
        for where, source in sources:
            # a step's IPython lines ("!", "%") are not Python: left out of the parse
            text = "\n".join("" if line.lstrip().startswith(("!", "%")) else line for line in source.splitlines())
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            bad += [f"{where}:{line} {what}" for line, what in text_io_without_encoding(tree)]
        if bad:
            raise ValueError("text opened without its encoding (pass encoding=\"utf-8\"): " + ", ".join(bad))

    def _written(self):
        return {i[1].removeprefix("Write ") for i in self._items if i[0] == "step" and i[1].startswith("Write ")}

    def _with_gpu_skips(self):
        """gpu_skips.py written before the first step that runs pytest (where there is one), for its -p gpu_skips."""
        first = next((k for k, i in enumerate(self._items) if i[0] == "step" and "-p gpu_skips" in i[3]), None)
        if first is None or "gpu_skips.py" in self._written():
            return
        self.write("gpu_skips.py", (HERE / "gpu_skips.py").read_text(encoding="utf-8"))
        self._items.insert(first, self._items.pop())

    def _with_runner(self):
        """The items with notebook_run.py written before the first shell step (where there is one)."""
        first = next((k for k, i in enumerate(self._items)
                      if i[0] == "step" and i[3].startswith((SHELL, PARALLEL))), None)
        if first is None or "notebook_run.py" in self._written():
            return
        source = (HERE / "notebook_run.py").read_text(encoding="utf-8")
        self.write("notebook_run.py", source)
        self._items.insert(first, self._items.pop())

    def check_no_threads(self):
        """Refuses a notebook whose steps start threads of their own: a step's heartbeat is notebook_run.run's, which
        prints only while its command runs; a thread a cell starts outlives the cell and prints on after it ends."""
        bad = [i[1] for i in self._items if i[0] == "step" and "threading" in i[3]
               and not i[1].startswith("Write ")]
        if bad:
            raise ValueError("steps start threads of their own (use notebook_run.run's heartbeat): " + ", ".join(bad))

    def check_shell_lines(self):
        """Refuses a Python step with an IPython shell line ("!command") or magic ("%..."): it would run outside
        notebook_run.run (no heartbeat, no noise filter, no exit code in the summary). Give it as a shell step."""
        for item in self._items:
            if item[0] == "step" and not item[3].startswith((SHELL, PARALLEL)):
                bad = [line.strip() for line in item[3].splitlines() if line.lstrip().startswith(("!", "%"))]
                if bad:
                    raise ValueError(f"step {item[1]!r} runs {bad[0]!r} outside the runner: make it a shell step "
                                     f"(Steps.shell, or a cell of its own starting with ! for numbered)")

    def cells(self):
        if ("summary",) in self._items:
            self._items.remove(("summary",))
        self._items.append(("summary",))           # always, and always last: the resume cell and the summary
        self._with_gpu_skips()
        self._with_runner()
        self.check_imports()
        self.check_cuvs_files()
        self.check_no_threads()
        self.check_text_io()
        self.check_shell_lines()
        steps = [i for i in self._items if i[0] == "step"]
        n = len(steps)
        out, k = [], 0
        sources, resume_at = [], None
        for item in self._items:
            if item[0] == "md":
                out.append(md(item[1]))
                continue
            if item[0] == "summary":
                resume_at = len(out)                   # the resume cell goes just before the summary
                out.append(_code(SUMMARY.replace("N_STEPS", str(n))))
                continue
            _, title, minutes, body, optional = item
            k += 1
            body = body.replace(STEP_LOG, repr(f"step-{k:02d}"))     # notebook_run writes the step's lines there too
            shell, parallel = body.startswith(SHELL), body.startswith(PARALLEL)
            command = shell or parallel
            gated = command and any(i[1] in self._gates for i in steps[:k - 1])   # a gate before it
            if gated:                                      # notebook_run skips it where that gate failed
                body = body.replace(f"log={f'step-{k:02d}'!r})", f"log={f'step-{k:02d}'!r}, skip=_skip)")
            nxt = steps[k] if k < n else None              # optional steps named too: Run all runs them
            after = (f"next: step {k + 1} of {n}{' (optional)' if nxt[4] else ''}, {nxt[1]}" if nxt
                     else "that was the last step")
            took = "seconds" if minutes == 0 else f"about {minutes} min"
            tag = " (optional)" if optional else ""
            head = (f"# Step {k} of {n}{tag}: {title} ({took})\n"
                    f"_t0 = __import__(\"time\").time()\n"
                    f"NB_START = globals().get(\"NB_START\", _t0)   # the notebook's clock: {self.total} s in all\n"
                    f"print(f\"step {k} of {n}{tag}: {title}, {took}: started "
                    f"{{__import__('time').strftime('%H:%M:%S UTC', __import__('time').gmtime(_t0))}} "
                    f"({{(_t0 - NB_START) / 60:.1f}} min into the notebook's {self.total // 60})\", flush=True)\n"
                    f"_skip = globals().get(\"_STOPPED\")   # a gate's failure: (its step, its title)\n")
            if shell:
                outcome = ("(\"ok\" if globals().get(\"_exit_code\", 0) == 0 else "
                           "f\"FAILED (exit code {globals().get('_exit_code')})\")")
            elif parallel:
                outcome = ("(\"ok\" if all(c == 0 for c in _exit_codes.values()) else \"FAILED (\" + \", \".join("
                           "f\"{j}: exit code {c}\" for j, c in _exit_codes.items() if c) + \")\")")
            else:
                outcome = "\"ok\""
            if gated:
                outcome = f"(f\"skipped (step {{_skip[0]}} failed)\" if _skip else {outcome})"
            tail = (f"\nSTEP_RESULTS = globals().get(\"STEP_RESULTS\", {{}})\n"
                    f"STEP_RESULTS[{k}] = ({title!r}, {outcome})\n"
                    f"print(f\"step {k} of {n}: {title}: {{STEP_RESULTS[{k}][1]}}, done "
                    f"{{__import__('time').strftime('%H:%M:%S UTC', __import__('time').gmtime())}} in "
                    f"{{(__import__('time').time() - _t0) / 60:.1f}} min; {after}\", flush=True)")
            if title in self._gates:
                tail += (f"\nif STEP_RESULTS[{k}][1] != \"ok\" and not _skip:\n"
                         f"    _STOPPED = ({k}, {title!r})\n"
                         f"    print(\"a gate failed: every later command is skipped\", flush=True)")
            out.append(_code(head + body + tail))
            sources.append([k, title, head + body + tail])
        if sources and resume_at is not None:
            out.insert(resume_at, _code(RESUME.replace("STEPS_JSON", json.dumps(sources))))
        return out


def patch_cell(title, minutes, body="", command=None):
    """A cell to hand over during a session (a fix, a rerun), reporting as the generated steps do: a line when it
    starts, with its expected duration and the time of day, and its outcome and duration when it ends. ``command``:
    a shell command run through notebook_run.run (after ``body``, if any), its exit code the outcome."""
    if uses_threads(body):
        raise ValueError("a patch cell does not start threads of its own: give its command as command=, whose "
                         "notebook_run.run prints the heartbeat while it runs and stops with it")
    try:
        found = text_io_without_encoding(ast.parse(body))
    except SyntaxError:
        found = []
    if found:
        raise ValueError("a patch cell opens text without its encoding (pass encoding=\"utf-8\"): "
                         + ", ".join(f"line {line} {what}" for line, what in found))
    if command:
        command = pytest_flags(command, f"patch cell {title!r}")
    took = "seconds" if minutes == 0 else f"about {minutes} min"
    slug = "".join(c if c.isalnum() else "-" for c in title.lower()).strip("-")[:40]
    run = f"\nfrom notebook_run import run\n\n_rc = run({command!r}, log={'patch-' + slug!r})" if command else "\n_rc = 0"
    return (f"# patch: {title} ({took})\n"
            f"import time as _time\n"
            f"_p0 = _time.time()\n"
            f"print(f\"patch: {title}, {took}: started {{_time.strftime('%H:%M:%S UTC', _time.gmtime())}}\", "
            f"flush=True)\n"
            f"{body.strip()}{run}\n"
            f"print(f\"patch: {title}: {{'ok' if _rc == 0 else f'FAILED (exit code {{_rc}})'}}, done in "
            f"{{(_time.time() - _p0) / 60:.1f}} min ({{_time.strftime('%H:%M:%S UTC', _time.gmtime())}})\", "
            f"flush=True)\n")


def notebook(cells, accelerator):
    return {"cells": cells, "metadata": {"accelerator": accelerator,
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def numbered(cells, plan):
    """The same notebook with every code cell made a numbered step: ``plan`` gives, for each code cell in order,
    (title, minutes) or (title, minutes, "optional"). A %%writefile cell becomes a step that writes the file and
    reports it; a "!command" cell stays a shell step."""
    codes = [c for c in cells if c["cell_type"] == "code"]
    if len(codes) != len(plan):
        raise ValueError(f"{len(codes)} code cells, {len(plan)} entries in the plan")
    steps, it = Steps(), iter(plan)
    for c in cells:
        text = "".join(c["source"])
        if c["cell_type"] == "markdown":
            steps.md(text)
            continue
        title, minutes, *opt = next(it)
        optional = bool(opt)
        if text.startswith("!"):
            steps.shell(title, minutes, text[1:].strip(), optional)
        elif text.startswith("%%writefile "):
            name, _, source = text.partition("\n")
            steps.write(name.split(maxsplit=1)[1].strip(), source if source.endswith("\n") else source + "\n")
            steps._items[-1] = ("step", title, minutes, steps._items[-1][3], optional)
        else:
            steps.code(title, minutes, text, optional)
    return steps.cells()
