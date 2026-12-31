# The Windows half of scripts/windows_vm.sh (run there, not by hand): in a Windows on ARM VM, builds siann's x86-64
# Windows wheel from the copied checkout as the release builds it (release.yml: x86-64-v3, the openblas feature,
# siann._build requiring AVX2 and FMA3; test_windows_vm.py keeps the two equal), then runs it under Windows' x86-64
# emulation (Prism: AVX2, no AVX-512, so OpenBLAS runs its Haswell kernel there): OpenBLAS's kernel, the smoke test,
# then benchmarks/kernel_coverage.py's CPU backend at small size. Rust compiles natively on ARM, for the x86-64 target.
# Stops at the first step that fails, with its exit code.
param(
  [Parameter(Mandatory)][string]$Src,        # the copied checkout
  [Parameter(Mandatory)][string]$OpenBLAS,   # the folder holding openblas.lib
  [Parameter(Mandatory)][string]$Rust,       # rust-toolchain.toml's channel
  [Parameter(Mandatory)][string]$Maturin,    # uv.lock's versions
  [Parameter(Mandatory)][string]$Numpy,
  [string]$Python = 'C:\py64\python.exe'     # an x86-64 Python of benchmarks/platforms.json's version
)
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
function Say([string]$Text) { "$((Get-Date).ToUniversalTime().ToString('HH:mm:ss')) $Text" }
function Check([string]$What) { if ($LASTEXITCODE) { Say "FAILED: $What (exit code $LASTEXITCODE)"; exit $LASTEXITCODE } }
$cargo = Join-Path $env:USERPROFILE '.cargo\bin'
$env:PATH = "$cargo;$env:PATH"
$target = 'x86_64-pc-windows-msvc'

if (-not (Test-Path $Python)) { Say "no x86-64 Python at $Python (python.org's amd64 installer, TargetDir there)"; exit 2 }
if (-not (Test-Path "$cargo\rustup.exe")) { Say "no rustup (rustup-init.exe for aarch64-pc-windows-msvc, and Visual Studio's Build Tools)"; exit 2 }
if (-not (Test-Path "$OpenBLAS\openblas.lib")) { Say "no openblas.lib in $OpenBLAS"; exit 2 }

Say "Python: $(& $Python -c 'import platform, sys; print(sys.version.split()[0], platform.python_compiler())')"
# native commands through cmd, which hands their stderr on as text (PowerShell 5 turns it into error records)
cmd /c "`"$Python`" -m pip install -q --disable-pip-version-check --no-warn-script-location maturin==$Maturin numpy==$Numpy 2>&1"
Check "installing maturin $Maturin and NumPy $Numpy"
# the toolchain siann pins, with the x86-64 target (rustup installs the pinned toolchain on first use, without targets)
cmd /c "rustup.exe toolchain install $Rust --profile minimal 2>&1" | Select-Object -Last 1
Check "installing Rust $Rust"
cmd /c "rustup.exe target add --toolchain $Rust $target 2>&1" | Select-Object -Last 1
Check "adding $target to Rust $Rust"

Say "building siann for x86-64-v3 (Rust $Rust, maturin $Maturin)"
Set-Location $Src
$build = 'python\siann\_build.py'
(Get-Content $build) -replace '^X86_FEATURES: tuple\[str, \.\.\.\] = \(\)$', 'X86_FEATURES: tuple[str, ...] = ("AVX2", "FMA3")' | Set-Content $build
if (-not (Select-String -Path $build -Pattern '^X86_FEATURES: tuple\[str, \.\.\.\] = \("AVX2", "FMA3"\)$' -Quiet)) { Say "FAILED: setting X86_FEATURES"; exit 1 }
$env:SIANN_OPENBLAS_DIR = $OpenBLAS
$env:RUSTFLAGS = '-C target-cpu=x86-64-v3'
$wheels = Join-Path $Src 'wheels'
cmd /c "`"$(Split-Path $Python)\Scripts\maturin.exe`" build --release --features openblas --target $target -i `"$Python`" --out `"$wheels`" 2>&1" |
  Where-Object { $_ -match '^(error|warning: unused)|Built wheel|Finished' }
Check "building the wheel"
Remove-Item Env:RUSTFLAGS
$wheel = (Get-ChildItem "$wheels\siann-*.whl")[0].FullName
cmd /c "`"$Python`" -m pip install -q --disable-pip-version-check --force-reinstall --no-deps `"$wheel`" 2>&1"
Check "installing the wheel"

# from outside the checkout, so that the installed wheel is what runs
$run = Join-Path $env:TEMP 'siann-vm-run'
New-Item -ItemType Directory -Force $run | Out-Null
Set-Location $run
$env:PYTHONUNBUFFERED = '1'
$env:OPENBLAS_VERBOSE = '2'
$core = cmd /c "`"$Python`" -I -c `"import siann; print('siann', siann.__version__, 'BLAS linked:', siann._cpu.blas_available())`" 2>&1"
Remove-Item Env:OPENBLAS_VERBOSE
$core | ForEach-Object { Say $_ }
if (-not ($core -match 'BLAS linked: True')) { Say "FAILED: no BLAS linked"; exit 1 }

Say "smoke test"
$env:SIANN_EXPECT_BLAS = '1'
cmd /c "`"$Python`" -I `"$Src\scripts\smoke_test.py`" 2>&1"
Check "the smoke test"

Say "the CPU coverage at small size"
$env:SIANN_COVERAGE_SCALE = 'small'
cmd /c "`"$Python`" -X warn_default_encoding `"$Src\benchmarks\kernel_coverage.py`" run --backend cpu 2>&1" | Where-Object { $_ -notmatch ': pass \(' }
Check "the CPU coverage"
cmd /c "`"$Python`" `"$Src\benchmarks\kernel_coverage.py`" merge --backend cpu 2>&1"
Check "merging the coverage"
Say "done"
