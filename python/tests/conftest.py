"""Every test run checks text encodings as CI does: a file, pipe or subprocess opened as text without an encoding
fails (EncodingWarning, an error by pyproject's filterwarnings), on every machine, not only on CI's. Python warns of
it only when started with -X warn_default_encoding (or PYTHONWARNDEFAULTENCODING=1), so a run started without it
starts itself again with it, its arguments unchanged (xdist's workers inherit it)."""
import os
import sys
from pathlib import Path

import pytest


def pytest_configure(config):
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
