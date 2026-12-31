# Builds OpenBLAS on Windows as a static library (openblas.lib), single-threaded (USE_THREAD=0; USE_LOCKING=1
# keeps it safe to call from several threads at once), without Fortran or LAPACK, with CMake, Ninja and clang-cl
# (for OpenBLAS's optimized kernels), kernels for the processors in DYNAMIC_LIST chosen at run time (AVX2 only:
# OpenBLAS's AVX-512 kernels (SKYLAKEX) crash siann's exact search on AVX-512 CPUs in this build, not in Linux's); into
# $Dir,
# unless it is there already (restored from a cache). Run from a shell with MSVC's environment.
#
#     scripts/build_openblas.ps1 -Dir openblas -Version 0.3.34
param([string]$Dir, [string]$Version)
$ErrorActionPreference = "Stop"
if (Test-Path "$Dir\openblas.lib") { "OpenBLAS $Version already built in $Dir"; exit 0 }
$t = Get-Date
$src = Join-Path ([System.IO.Path]::GetTempPath()) "openblas-src"
New-Item -ItemType Directory -Force $src | Out-Null
Invoke-WebRequest "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$Version/OpenBLAS-$Version.tar.gz" -OutFile "$src\ob.tar.gz"
tar -xzf "$src\ob.tar.gz" -C $src
cmake -S "$src\OpenBLAS-$Version" -B "$src\build" -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=clang-cl -DNOFORTRAN=1 -DBUILD_WITHOUT_LAPACK=ON -DBUILD_LAPACK_DEPRECATED=OFF `
  -DUSE_THREAD=0 -DUSE_LOCKING=1 -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DBUILD_TESTING=OFF `
  -DDYNAMIC_ARCH=ON -DDYNAMIC_LIST="HASWELL;ZEN" -DTARGET=HASWELL
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cmake --build "$src\build" --config Release
if ($LASTEXITCODE) { exit $LASTEXITCODE }
New-Item -ItemType Directory -Force $Dir | Out-Null
Copy-Item (Get-ChildItem "$src\build" -Recurse -Filter openblas*.lib | Select-Object -First 1).FullName "$Dir\openblas.lib"
"OpenBLAS $Version built in $([int]((Get-Date) - $t).TotalSeconds) s"
