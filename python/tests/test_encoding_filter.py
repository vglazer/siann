"""The encoding check (conftest.py) holds siann's own code to naming its encodings, and leaves other libraries'
warnings as warnings: on a T4, a missing encoding inside PyTorch's start, made an error, made siann report no GPU and
every NVIDIA test skip (2026-12-26)."""
import importlib.util
import sys
import warnings

import pytest


def _module(tmp_path, name):
    """A module named ``name`` whose read() opens a text file without an encoding."""
    (tmp_path / "data.txt").write_text("x", encoding="utf-8")
    (tmp_path / f"{name}.py").write_text(
        f"def read():\n    with open({str(tmp_path / 'data.txt')!r}) as f:\n        return f.read()\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, tmp_path / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not sys.flags.warn_default_encoding, reason="Python started without -X warn_default_encoding")
def test_another_library_s_missing_encoding_is_only_a_warning(tmp_path):
    lib = _module(tmp_path, "some_library")
    with warnings.catch_warnings(record=True) as seen:         # keeps the filters as configured (pytest.warns resets them)
        assert lib.read() == "x"                               # no error
    assert not [w for w in seen if issubclass(w.category, EncodingWarning)]   # and nothing printed: silenced


@pytest.mark.skipif(not sys.flags.warn_default_encoding, reason="Python started without -X warn_default_encoding")
def test_siann_s_own_missing_encoding_fails(tmp_path):
    own = _module(tmp_path, "test_probe_module")            # a test module's name: siann's own
    with pytest.raises(EncodingWarning):
        own.read()
    with pytest.raises(EncodingWarning):
        open(tmp_path / "data.txt").close()


def test_triton_s_ast_deprecation_is_silenced():
    """Triton builds Python's AST nodes the way Python 3.15 will refuse (an AnnAssign without ``simple``), and
    Python 3.13 warns each time: 147 such warnings filled a T4 run's summary. pyproject.toml silences that warning;
    pytest's own per-test filters are in force here, so it must not reach the record."""
    import ast
    with warnings.catch_warnings(record=True) as seen:          # the filters as configured, recorded
        ast.AnnAssign(target=ast.Name("x"), annotation=ast.Name("int"), value=None)
    if sys.version_info[:2] >= (3, 13):                         # Python 3.12 has no such warning to silence
        assert not [w for w in seen if issubclass(w.category, DeprecationWarning)]
