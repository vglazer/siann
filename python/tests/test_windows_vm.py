"""scripts/windows_vm.sh builds siann's x86-64 Windows wheel in a Windows VM as the release builds it: the same flags
(x86-64-v3, the openblas feature, siann._build requiring AVX2 and FMA3), the same OpenBLAS (the release's version,
from openblas_windows.yml, named the way windows_vm.sh looks for it) and the Rust rust-toolchain.toml pins. These
keep the copies equal, since a check that builds differently from the release checks something else."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def windows_entry() -> dict:
    """The release's Windows wheel in release.yml's build matrix (the full list of wheels)."""
    text = read(WORKFLOWS / "release.yml")
    lists = re.findall(r"'(\[\{.*?\}\])'", text)
    entries = [e for lst in lists for e in json.loads(lst)]
    return next(e for e in entries if e["os"].startswith("windows"))


def test_the_vm_builds_with_the_release_s_flags():
    release = read(WORKFLOWS / "release.yml")
    ps1 = read(ROOT / "scripts" / "windows_vm.ps1")
    entry = windows_entry()
    assert entry.get("v3") is True and entry.get("openblas")
    assert "RUSTFLAGS: ${{ matrix.v3 && '-C target-cpu=x86-64-v3' || '' }}" in release
    assert "$env:RUSTFLAGS = '-C target-cpu=x86-64-v3'" in ps1
    assert "matrix.openblas && '--features openblas'" in release and "--features openblas" in ps1
    assert 'X86_FEATURES: tuple[str, ...] = ("AVX2", "FMA3")' in release
    assert "'X86_FEATURES: tuple[str, ...] = (\"AVX2\", \"FMA3\")'" in ps1
    assert "$target = 'x86_64-pc-windows-msvc'" in ps1


def test_the_vm_s_openblas_is_the_release_s():
    version = re.compile(r'OPENBLAS_VERSION: "([^"]+)"')
    release = version.search(read(WORKFLOWS / "release.yml")).group(1)
    assert version.search(read(WORKFLOWS / "openblas_windows.yml")).group(1) == release
    workflow = read(WORKFLOWS / "openblas_windows.yml")
    assert "scripts/build_openblas.ps1 -Dir openblas-lib -Version $env:OPENBLAS_VERSION" in workflow
    assert "scripts/build_openblas.ps1 -Dir openblas-lib -Version $env:OPENBLAS_VERSION" in read(WORKFLOWS / "release.yml")
    # the artifact's name, made by the workflow and looked for by the script: the version and 12 hex digits of the
    # build script's sha256
    assert 'openblas-windows-$OPENBLAS_VERSION-$(sha256sum scripts/build_openblas.ps1 | cut -c1-12)' in workflow
    sh = read(ROOT / "scripts" / "windows_vm.sh")
    assert 'key="openblas-windows-$openblas-$(shasum -a 256 "$ROOT/scripts/build_openblas.ps1" | cut -c1-12)"' in sh
    assert """openblas=$(awk -F'"' '/OPENBLAS_VERSION: "/ {print $2; exit}' "$ROOT/.github/workflows/release.yml")""" in sh


def test_the_vm_uses_the_pinned_rust_and_locked_packages():
    sh = read(ROOT / "scripts" / "windows_vm.sh")
    assert """rust=$(awk -F'"' '/^channel = "/ {print $2; exit}' "$ROOT/rust-toolchain.toml")""" in sh
    assert re.search(r'^channel = "[^"]+"$', read(ROOT / "rust-toolchain.toml"), re.MULTILINE)
    for package in ("maturin", "numpy"):
        assert f'/^name = "{package}"$/' in sh
        assert f'\nname = "{package}"\nversion = "' in read(ROOT / "uv.lock")
    ps1 = read(ROOT / "scripts" / "windows_vm.ps1")
    assert "rustup.exe target add --toolchain $Rust $target" in ps1
