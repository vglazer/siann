"""Every test run checks text encodings as CI does: siann's own code (its package, these tests, the benchmark scripts
they import) opening a file, pipe or subprocess as text without an encoding fails (EncodingWarning raised as an
error), on every machine, not only on CI's. Other libraries' encoding warnings are silenced: made errors, one inside
PyTorch's start on an NVIDIA GPU was swallowed by siann's device check, which then reported no GPU, and every NVIDIA
test skipped on a T4 (2026-12-26). Python warns of a missing encoding only when started with -X
warn_default_encoding (or PYTHONWARNDEFAULTENCODING=1), so a run started without it starts itself again with it, its
arguments unchanged (xdist's workers inherit it)."""
import os
import re
import sys
import warnings
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
# the modules whose missing encodings are errors: siann's package, the tests, the benchmark scripts
OWN = (r"(?:siann|conftest|test_\w+|" + "|".join(sorted(re.escape(p.stem) for p in BENCHMARKS.glob("*.py")))
       + r")(?:\.|$)")


def pytest_configure(config):
    # set here, beneath the filters pytest applies per test (ini and -W), so that each test starts from them; each
    # call goes in front, so the last is checked first: siann's own missing encodings are errors, everyone else's are
    # silenced (other libraries' warnings say nothing siann can act on: 506 of them, PyTorch's, Triton's, CuPy's and
    # cuVS's, filled a T4 run's summary on 2026-12-26), as is Triton's deprecation of how it builds Python's AST
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"triton(\.|$)")
    warnings.filterwarnings("ignore", category=EncodingWarning)
    warnings.filterwarnings("error", category=EncodingWarning, module=OWN)
    # PyTorch warns once per process when handed a read-only NumPy array (siann's builder returns its links so):
    # siann's own code passes a writable copy, and a test that does not fails rather than printing it
    warnings.filterwarnings("error", message="The given NumPy array is not writable", category=UserWarning, module=OWN)
    if sys.flags.warn_default_encoding or hasattr(config, "workerinput"):
        return
    main = sys.modules.get("__main__")
    from_command_line = (getattr(getattr(main, "__spec__", None), "name", "") in ("pytest", "pytest.__main__")
                         or Path(sys.argv[0]).name.startswith(("pytest", "py.test")))
    if not from_command_line:              # pytest.main() in another program: never replace that process
        raise pytest.UsageError("siann's tests check text encodings as CI does: start Python with "
                                "-X warn_default_encoding (or set PYTHONWARNDEFAULTENCODING=1)")
    os.environ["PYTHONWARNDEFAULTENCODING"] = "1"
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, "-m", "pytest", *config.invocation_params.args])
