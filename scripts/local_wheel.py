"""The macOS wheel, built on the maintainer's Mac rather than by GitHub (whose macOS runners failed to start a release's
job twice in a row, 2026-12-27), and checked by the release workflow before it publishes.

build: from a clean copy of a commit already on GitHub (a temporary git worktree, so nothing local slips in), PyPI's
README and, for a rehearsal, a development version applied as the workflow applies them; maturin builds the abi3 wheel
for Apple silicon (macOS 11 on, as GitHub's runner built it; Accelerate, so no OpenBLAS); the wheel is smoke-tested on
Python 3.12 and 3.14 in fresh environments (scripts/smoke_test.py, a BLAS required), then attached, with a record of
its commit, version and hash, to the GitHub release named (a draft: create the real release as a draft, attach, then
publish it; a rehearsal gets a draft of its own, created here). verify (the workflow's macos-wheel job): the release's
one macOS wheel has the record's hash, was built from the commit being released, and has the version being released.

    python scripts/local_wheel.py build --release v4.1.0                          # the real release, a draft
    python scripts/local_wheel.py build --release rehearsal-4.1.0.dev202612271800 --dev 202612271800 --commit <sha>
    python scripts/local_wheel.py verify --dir dist --commit <sha> --version 4.1.0
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist-local"                       # git-ignored: the built wheel and its record
TAG = "macosx_11_0_arm64"                       # the platform tag GitHub's runner gave the wheel (4.0.1)
PYTHONS = ("3.12", "3.14")                      # as the workflow smoke-tests every wheel
BUILD_PYTHON = "3.12"                           # maturin builds with the abi3 floor (pyo3's abi3-py312), whatever
                                                # Python the shell's path or an active environment would give it


def run(*cmd, cwd=None, env=None, capture=False) -> str:
    r = subprocess.run(cmd, cwd=cwd, env=env, check=True, text=True, encoding="utf-8",
                       stdout=subprocess.PIPE if capture else None)
    return (r.stdout or "").strip()


def crate_version(root: Path) -> str:
    text = (root / "crates" / "siann-py" / "Cargo.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "(\d+\.\d+\.\d+)"', text, re.MULTILINE).group(1)


def wheel_name_ok(name: str, version: str) -> bool:
    """The macOS abi3 wheel of this version, as GitHub's runner named it."""
    return name == f"siann-{version}-cp312-abi3-{TAG}.whl"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(files: list[Path], commit: str, version: str) -> list[str]:
    """What is wrong with the release's macOS wheel, if anything (empty: nothing)."""
    wheels = [f for f in files if f.suffix == ".whl"]
    records = [f for f in files if f.name.endswith(".whl.json")]
    if len(wheels) != 1 or len(records) != 1:
        return [f"expected one macOS wheel and its record, found {[f.name for f in files]}"]
    wheel, record = wheels[0], json.loads(records[0].read_text(encoding="utf-8"))
    problems = []
    if not wheel_name_ok(wheel.name, version):
        problems.append(f"{wheel.name} is not siann-{version}-cp312-abi3-{TAG}.whl")
    if record.get("wheel") != wheel.name:
        problems.append(f"the record describes {record.get('wheel')}, not {wheel.name}")
    if record.get("sha256") != sha256(wheel):
        problems.append("the wheel's hash is not the one recorded when it was built and tested")
    if record.get("commit") != commit:
        problems.append(f"built from {str(record.get('commit'))[:12]}, not the commit being released ({commit[:12]})")
    if not record.get("smoke_tested") or sorted(record["smoke_tested"]) != sorted(PYTHONS):
        problems.append(f"not smoke-tested on Python {', '.join(PYTHONS)}")
    return problems


def build(release: str, commit: str, dev: str | None) -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("the macOS wheel is built on an Apple silicon Mac")
    commit = run("git", "rev-parse", commit, cwd=ROOT, capture=True)
    run("git", "fetch", "-q", "origin", cwd=ROOT)
    if not run("git", "branch", "-r", "--contains", commit, cwd=ROOT, capture=True):
        raise SystemExit(f"{commit[:12]} is not on GitHub: push it first (the workflow checks the wheel's commit)")
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="siann-wheel-") as tmp:
        tree = Path(tmp) / "siann"
        run("git", "worktree", "add", "-q", "--detach", str(tree), commit, cwd=ROOT)
        try:
            run(sys.executable, "scripts/make_pypi_readme.py", "--apply", cwd=tree)
            version = crate_version(tree)
            if dev:
                version = run(sys.executable, "scripts/set_dev_version.py", dev, cwd=tree, capture=True)
            print(f"building siann {version} for macOS from {commit[:12]}", flush=True)
            dist = Path(tmp) / "dist"
            env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": "11.0"}
            env.pop("VIRTUAL_ENV", None)
            maturin = shutil.which("maturin", path=str(ROOT / ".venv" / "bin")) or "maturin"
            interpreter = run("uv", "python", "find", BUILD_PYTHON, capture=True, env=env).strip()
            run(maturin, "build", "--release", "--out", str(dist), "--target", "aarch64-apple-darwin",
                "--interpreter", interpreter, cwd=tree, env=env)
            wheel = next(dist.glob("*.whl"))
            if not wheel_name_ok(wheel.name, version):
                raise SystemExit(f"maturin made {wheel.name}, not siann-{version}-cp312-abi3-{TAG}.whl")
            tested = []
            for py in PYTHONS:
                venv = Path(tmp) / f"py{py}"
                run("uv", "venv", "-q", "--python", py, str(venv), env=env)
                run("uv", "pip", "install", "-q", "--python", str(venv / "bin" / "python"), str(wheel), env=env)
                run(str(venv / "bin" / "python"), "-I", str(tree / "scripts" / "smoke_test.py"),
                    env={**env, "SIANN_EXPECT_BLAS": "1"}, cwd=tmp)
                tested.append(py)
            final = OUT / wheel.name
            shutil.copyfile(wheel, final)
            record = {"wheel": wheel.name, "sha256": sha256(final), "commit": commit, "version": version,
                      "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "macos": platform.mac_ver()[0], "rustc": run("rustc", "--version", cwd=tree, capture=True),
                      "maturin": run(maturin, "--version", capture=True),
                      "built_with": run(interpreter, "--version", capture=True).strip(), "smoke_tested": tested}
            record_path = OUT / (wheel.name + ".json")
            record_path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        finally:
            run("git", "worktree", "remove", "--force", str(tree), cwd=ROOT)
    problems = verify([final, record_path], commit, version)
    if problems:
        raise SystemExit("; ".join(problems))
    exists = subprocess.run(["gh", "release", "view", release], cwd=ROOT, capture_output=True, check=False).returncode == 0
    if not exists:
        if not release.startswith("rehearsal-"):
            raise SystemExit(f"no release {release}: create it as a draft first (gh release create {release} --draft "
                             f"--target {commit} ...), then attach the wheel")
        run("gh", "release", "create", release, "--draft", "--target", commit, "--title", release,
            "--notes", "A rehearsal's macOS wheel (scripts/local_wheel.py); deleted after the rehearsal.", cwd=ROOT)
    run("gh", "release", "upload", release, str(final), str(record_path), "--clobber", cwd=ROOT)
    print(f"attached {final.name} and its record to the release {release}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("build", "verify"))
    p.add_argument("--release", help="build: the GitHub release (a draft) to attach the wheel to")
    p.add_argument("--commit", default="HEAD")
    p.add_argument("--dev", help="build: a rehearsal's development number (the workflow's dev input)")
    p.add_argument("--dir", help="verify: the folder the release's macOS wheel and record were downloaded to")
    p.add_argument("--version", help="verify: the version being released")
    a = p.parse_args()
    if a.step == "build":
        if not a.release:
            raise SystemExit("build needs --release")
        build(a.release, a.commit, a.dev)
        return
    problems = verify(sorted(Path(a.dir).iterdir()), a.commit, a.version)
    for line in problems:
        print(f"::error::{line}", flush=True)
    if problems:
        sys.exit(1)
    print(f"the macOS wheel was built from {a.commit[:12]}, is version {a.version} and has its recorded hash")


if __name__ == "__main__":
    main()
