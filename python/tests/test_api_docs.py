"""siann's API is the names it exports (``siann.__all__``), and the API reference on Read the Docs (docs/api.md,
rendered by mkdocstrings from the docstrings) documents each of them. A name added to ``__all__`` without an entry
there, or an entry for a name no longer exported, fails here."""
import re
from pathlib import Path

import siann

API_MD = Path(__file__).resolve().parents[2] / "docs" / "api.md"


def documented() -> set[str]:
    return set(re.findall(r"^::: siann\.(\w+)\s*$", API_MD.read_text(encoding="utf-8"), flags=re.MULTILINE))


def test_every_exported_name_is_in_the_api_reference():
    missing = set(siann.__all__) - {"__version__"} - documented()
    assert not missing, f"exported but not in docs/api.md: {sorted(missing)}"


def test_the_api_reference_names_only_exported_names():
    stale = documented() - set(siann.__all__)
    assert not stale, f"in docs/api.md but not exported: {sorted(stale)}"
