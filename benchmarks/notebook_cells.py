"""Cells for the notebooks the user runs on Colab or Kaggle (make_notebook_*.py): every code cell says, when it
starts and when it ends, which step it is out of how many, about how long it takes, and what to run next.

    steps = Steps()
    steps.code("Install cuVS", 3, "...python...")
    steps.write("cuvs_probe.py", source)          # a script written to disk, reported (not %%writefile)
    steps.shell("Capabilities", 5, "python -u cuvs_probe.py --capabilities")
    cells = steps.cells()                          # markdown and code cells, numbered
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).parent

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


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def _code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


class Steps:
    """The notebook's cells in order; code steps are numbered once all are known."""

    def __init__(self, total=TOTAL):
        self._items = []                   # ("md", text) or ("step", title, minutes, body, optional)
        self.total = total                 # seconds the notebook takes in all, run with Run All

    def md(self, text):
        self._items.append(("md", text))

    def code(self, title, minutes, body, optional=False):
        """A Python step."""
        self._items.append(("step", title, minutes, body.strip(), optional))

    def shell(self, title, minutes, command, optional=False):
        """A step running one shell command (unbuffered Python, so its lines appear as they come)."""
        self._items.append(("step", title, minutes, "!" + command, optional))

    def write(self, name, source):
        """A step writing a script to disk, with its size reported."""
        body = (f"source = {json.dumps(source)}\n"
                f"with open({name!r}, 'w', encoding='utf-8') as f:\n"
                f"    f.write(source)\n"
                f"print(f\"wrote {name}: {{len(source.splitlines())}} lines\")")
        self._items.append(("step", f"Write {name}", 0, body, False))

    def summary(self):
        """A last step listing every step's outcome (a shell step by its exit code: a failed script does not stop
        the notebook, and its error is easy to miss in the output)."""
        self._items.append(("summary",))

    def check_imports(self):
        """Refuses a notebook whose embedded scripts import a module of benchmarks/ that it does not write too (as
        happened with provenance.py): each script's imports, parsed, against the scripts written."""
        names = {i[1].removeprefix("Write ") for i in self._items if i[0] == "step" and i[1].startswith("Write ")}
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

    def cells(self):
        self.check_imports()
        steps = [i for i in self._items if i[0] == "step"]
        n = len(steps)
        out, k = [], 0
        for item in self._items:
            if item[0] == "md":
                out.append(md(item[1]))
                continue
            if item[0] == "summary":
                out.append(_code(SUMMARY.replace("N_STEPS", str(n))))
                continue
            _, title, minutes, body, optional = item
            k += 1
            nxt = steps[k] if k < n else None              # optional steps named too: Run all runs them
            after = (f"next: step {k + 1} of {n}{' (optional)' if nxt[4] else ''}, {nxt[1]}" if nxt
                     else "that was the last step")
            took = "seconds" if minutes == 0 else f"about {minutes} min"
            tag = " (optional)" if optional else ""
            head = (f"# Step {k} of {n}{tag}: {title} ({took})\n"
                    f"_t0 = __import__(\"time\").time()\n"
                    f"NB_START = globals().get(\"NB_START\", _t0)   # the notebook's clock: {self.total} s in all\n"
                    f"print(f\"step {k} of {n}{tag}: {title}, {took}: started, {{(_t0 - NB_START) / 60:.1f}} min into "
                    f"the notebook's {self.total // 60}\", flush=True)\n")
            shell = body.startswith("!")
            outcome = ("(\"ok\" if globals().get(\"_exit_code\", 0) == 0 else "
                       "f\"FAILED (exit code {globals().get('_exit_code')})\")") if shell else "\"ok\""
            tail = (f"\nSTEP_RESULTS = globals().get(\"STEP_RESULTS\", {{}})\n"
                    f"STEP_RESULTS[{k}] = ({title!r}, {outcome})\n"
                    f"print(f\"step {k} of {n}: {title}: {{STEP_RESULTS[{k}][1]}}, done in "
                    f"{{(__import__('time').time() - _t0) / 60:.1f}} min; {after}\", flush=True)")
            out.append(_code(head + body + tail))
        return out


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
        if text.startswith("%%writefile "):
            name, _, source = text.partition("\n")
            steps.write(name.split(maxsplit=1)[1].strip(), source if source.endswith("\n") else source + "\n")
            steps._items[-1] = ("step", title, minutes, steps._items[-1][3], optional)
        else:
            steps.code(title, minutes, text, optional)
    return steps.cells()
