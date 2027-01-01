"""scripts/local_wheel.py's check of the macOS wheel built on the Mac (the release workflow runs it before publishing),
and the release workflow as 4.1 made it: no macOS runner in its path, the crate checked before anything is
published."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("local_wheel", ROOT / "scripts" / "local_wheel.py")
lw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lw)

COMMIT = "a" * 40
VERSION = "4.1.0"
NAME = f"siann-{VERSION}-cp312-abi3-macosx_11_0_arm64.whl"


def release_files(folder: Path, name=NAME, **record) -> list[Path]:
    wheel = folder / name
    wheel.write_bytes(b"a wheel's bytes")
    fields = {"wheel": name, "sha256": hashlib.sha256(b"a wheel's bytes").hexdigest(), "commit": COMMIT,
              "version": VERSION, "smoke_tested": ["3.12", "3.14"], **record}
    (folder / (name + ".json")).write_text(json.dumps(fields), encoding="utf-8")
    return sorted(folder.iterdir())


def test_a_wheel_built_and_tested_from_the_commit_passes(tmp_path):
    assert lw.verify(release_files(tmp_path), COMMIT, VERSION) == []


@pytest.mark.parametrize("record, wrong", [
    ({"commit": "b" * 40}, "not the commit being released"),
    ({"sha256": "0" * 64}, "hash"),
    ({"smoke_tested": ["3.12"]}, "smoke-tested"),
    ({"wheel": "siann-4.0.9-cp312-abi3-macosx_11_0_arm64.whl"}, "the record describes"),
])
def test_a_wheel_not_as_built_and_tested_is_refused(tmp_path, record, wrong):
    problems = lw.verify(release_files(tmp_path, **record), COMMIT, VERSION)
    assert any(wrong in p for p in problems), problems


def test_the_wheel_must_be_this_version_for_apple_silicon(tmp_path):
    for name in ("siann-4.0.1-cp312-abi3-macosx_11_0_arm64.whl", f"siann-{VERSION}-cp312-abi3-macosx_14_0_arm64.whl",
                 f"siann-{VERSION}-cp313-cp313-macosx_11_0_arm64.whl"):
        folder = tmp_path / name
        folder.mkdir()
        assert lw.verify(release_files(folder, name=name), COMMIT, VERSION)
    assert lw.wheel_name_ok(f"siann-{VERSION}.dev202612271800-cp312-abi3-macosx_11_0_arm64.whl",
                            f"{VERSION}.dev202612271800")


def test_exactly_one_wheel_and_its_record(tmp_path):
    files = release_files(tmp_path)
    (tmp_path / "extra.whl").write_bytes(b"x")
    assert lw.verify(sorted(tmp_path.iterdir()), COMMIT, VERSION)
    assert lw.verify([f for f in files if f.suffix == ".whl"], COMMIT, VERSION)          # no record


def test_the_release_workflow_publishes_only_what_was_checked():
    """No macOS runner in the release's path; the macOS wheel and the crate checked before publishing."""
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "macos-latest" not in text and "windows-latest" in text                # the Windows wheel kept
    assert "python3 scripts/local_wheel.py verify" in text
    publish = text[text.index("\n  publish:\n"):text.index("\n  crate:\n")]
    assert "needs: [wheels, sdist, macos-wheel, crate-check]" in publish
    assert "needs.macos-wheel.result == 'success' && needs.crate-check.result == 'success'" in publish
    check = text[text.index("\n  crate-check:\n"):text.index("\n  publish:\n")]
    assert "cargo publish --dry-run" in check and "github.event_name == 'release'" in check


def test_the_wheel_is_built_with_the_abi3_floor():
    """maturin builds with Python BUILD_PYTHON, not whatever the shell's path gives it (an active environment once
    gave it 3.13): the floor pyo3's abi3 feature names, the wheel's cp tag, and the oldest Python smoke-tested."""
    import re
    floor = re.search(r'"abi3-py3(\d+)"', (ROOT / "crates" / "siann-py" / "Cargo.toml").read_text(encoding="utf-8"))
    assert lw.BUILD_PYTHON == f"3.{floor.group(1)}" == min(lw.PYTHONS, key=lambda v: tuple(map(int, v.split("."))))
    assert f"cp3{floor.group(1)}-abi3" in NAME and lw.wheel_name_ok(NAME, VERSION)
    source = (ROOT / "scripts" / "local_wheel.py").read_text(encoding="utf-8")
    assert '"--interpreter", interpreter' in source and '"uv", "python", "find", BUILD_PYTHON' in source
