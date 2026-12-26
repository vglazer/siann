"""Which siann a benchmark ran: its version and, where siann is imported from this checkout (as `uv run` imports it,
rebuilt from the sources), the commit, marked "-dirty" where siann's sources (python/, crates/, pyproject.toml)
have uncommitted changes. The version alone does not say which code ran: it stays the last release's while the
next is developed. From a wheel installed elsewhere (Colab, Kaggle) the commit is unknown: None."""
import functools
import subprocess
from pathlib import Path

import siann

REPO = Path(__file__).resolve().parent.parent


@functools.cache
def siann_commit() -> str | None:
    """The checkout's commit (12 hex digits, "-dirty" with uncommitted changes to siann's sources), or None where
    siann is not imported from this checkout or git cannot say."""
    if not Path(siann.__file__).resolve().is_relative_to(REPO / "python"):
        return None
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                              text=True, encoding="utf-8", check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "python", "crates",
                                "pyproject.toml"], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if dirty else "")


def siann_label() -> str:
    """siann's version and commit, as a result's header states them: "3.3.0 (commit 6d03aec1b2c3)"."""
    commit = siann_commit()
    return siann.__version__ + (f" (commit {commit})" if commit else "")


def siann_record() -> dict:
    """siann's version and commit, as a result file records them: {"siann": ..., "siann_commit": ...}."""
    return {"siann": siann.__version__, "siann_commit": siann_commit()}
